"""Initial places and same-order pulls in [0, 1]^d; preserves graded parthood."""
import math
import torch
from HostReads import free
from torch.nn.functional import normalize


def _draw(identity, shape):
    generator = torch.Generator(device='cpu').manual_seed(int(identity))
    return torch.randn(shape, generator=generator, device='cpu')


def seed(identity, like):
    scale = math.sqrt(max(1, like.shape[-1]))
    return (_draw(identity, like.shape).abs() / scale).clamp(0., 1.).to(like)


def reserved_seeds(identities, like):
    """Take the ordinary identity-seeded draws to the device in one transfer."""
    if not len(identities):
        return like.new_empty((0, *like.shape))
    scale = math.sqrt(max(1, like.shape[-1]))
    draws = torch.stack([_draw(identity, like.shape) for identity in identities])
    return (draws.abs() / scale).clamp(0., 1.).to(like)


def positions(owner):
    bank = owner.similarity_codebook
    derived = getattr(bank, 'mereology', None)
    return bank.W if derived is None else derived.placement


def _sparse_projection(heads, features, weight, count):
    """Apply a sparse incidence Gram matrix without a head-by-head array."""
    def project(x):
        grouped = x.new_zeros(count, x.shape[1])
        grouped.index_add_(0, features, weight[:, None] * x[heads])
        return torch.zeros_like(x).index_add_(0, heads, weight[:, None] * grouped[features])
    return project


def _profiles(store, order, at, start, width, table, *, symbols_only=False):
    """Positive parent membership and Pi composition, in separate bases."""
    parent = store.order_sigma(order + 1) if not symbols_only and hasattr(store, 'order_sigma') else None
    parents = table.new_empty((0, len(at)))
    products = table.new_empty((len(at), 0))
    projections = []
    if hasattr(parent, 'full_start'):
        current = parent.candidate_weight.index_select(1, at).to(table).clamp_min(0.)
        neg = getattr(parent, 'candidate_against', None)
        if neg is not None:
            mass = current.sum(1, keepdim=True) + neg.index_select(1, at).to(table).clamp_min(0.).sum(1, keepdim=True)
            parents = current / mass.clamp_min(1e-12)
        else:
            parents = normalize(current, p=1, dim=1).relu()

    symbols = getattr(store, 'symbol_table', None)
    covered = symbols is not None and symbols.covered
    if covered or getattr(parent, 'nnz', 0):
        lookup = at.new_full((width,), -1)
        lookup[at - start] = torch.arange(len(at), device=at.device)
    if getattr(parent, 'nnz', 0):
        # Exclude the bias and delayed columns. Combine repeated places
        # before calculating each parent's share of positive evidence.
        pairs = parent.entry_addresses().to(at)
        targets, cols = pairs.T
        valid = (cols >= start) & (cols < start + width)
        heads = lookup[(cols - start).clamp(0, width - 1)]
        valid &= heads >= 0
        edges, reverse = torch.unique(targets[valid] * len(at) + heads[valid], return_inverse=True)
        w = table.new_zeros(len(edges)).index_add_(0, reverse, parent.w(occupied_only=True)[valid].to(table))
        ids = edges // len(at)
        mass = table.new_zeros(parent.nOutput).index_add_(0, ids, w.abs())
        grade = w.relu() / mass[ids].clamp_min(1e-12)
        projections.append(_sparse_projection(edges % len(at), ids, grade, parent.nOutput))

    # A field product supersedes the stated symbol in exactly the same
    # seats as OrderFieldPi.forward. A plain principal has its own input.
    stated = torch.ones_like(at, dtype=torch.bool)
    if hasattr(store, 'field_pi'):
        pi = store.field_pi[order]
        local = at - start
        matrix = getattr(pi, '_graph_matrix', None)
        if symbols_only and matrix is not None and not covered:
            # The published Pi contains both promoted rows and the wide
            # candidate pool. A principal without a replacement is one-hot.
            op = matrix.op
            seats = at.new_full((pi.nOutput,), len(op.rows))
            seats[op.rows] = torch.arange(len(op.rows), device=at.device)
            index = seats[local]
            source = torch.nn.functional.pad(op.weight.float(), (0, 0, 0, 1))[index]
            gain = torch.nn.functional.pad(pi.candidate_gain.float().clamp(0., 1.),
                                           (op.narrow, 1), value=0.) if pi.n_candidates else None
            direct = (index == len(op.rows)).float()
            if gain is not None:
                blend = gain[index]
                source = source * (1 - blend[:, None])
                direct = direct + blend
            source.scatter_add_(1, local[:, None], direct[:, None])
            return parents, normalize(source, dim=1), projections, None
        indices = pi.coordinates[local]
        stated = indices[:, 0] < 0
        products = table.new_zeros(len(at), pi.nInput)
        products.scatter_add_(1, indices.clamp_min(0), pi.exponents[local].to(table).relu() * (indices >= 0))
        if hasattr(pi, 'full_start') and pi.n_candidates:
            slots = local - pi.full_start
            full = (slots >= 0) & (slots < pi.n_candidates)
            candidates = pi.candidate_weight.index_select(0, slots.clamp(0, pi.n_candidates - 1))
            products = torch.where(full[:, None], candidates.to(table).relu(), products)
            stated &= ~full
        products = normalize(products, dim=1)

    if covered:
        pi = symbols.pi
        r, c = pi.entry_row[:pi.nnz], pi.entry_input[:pi.nnz]
        keep = (r >= start) & (r < start + width) & (c >= start) & (c < start + width)
        heads = lookup[(r - start).clamp(0, width - 1)]
        keep &= (heads >= 0) & stated[heads]
        heads = heads[keep]
        w = symbols.weights()[:pi.nnz][keep].to(table)
        norm = table.new_zeros(len(at)).index_add_(0, heads, w.square()).sqrt()
        overlap = _sparse_projection(heads, c[keep] - start, w / norm[heads].clamp_min(1e-12), width)
    else:
        def overlap(x):
            return stated[:, None] * x
    return parents, products, projections, overlap


def _motion(direction, weights, parents, products, projections=(), overlap=None, *, parent_activity=None):
    """Apply shared membership minus mean symbolic contrast in factored form."""
    n = len(direction)
    # Append mass so each pair contributes a difference of directions.
    # The diagonal cancels. A weak response keeps its absolute strength.
    # Large inventories use reading strips instead of a seat square.
    basis = torch.cat((direction, direction.new_ones(n, 1)), 1)
    delta = torch.zeros_like(direction)
    weights = weights * (weights.gt(0).sum(1, keepdim=True) > 1)
    def advance(delta, strip, live=None):
        x = (strip.T[:, :, None] * basis[:, None]).flatten(1)
        grouped = parents @ x
        if live is not None:
            grouped = (grouped.view(len(parents), len(strip), basis.size(1)) * live.T[..., None]).flatten(1)
        shared = parents.T @ grouped
        for project in projections:
            shared += project(x)
        similar = products @ (products.T @ x)
        if overlap is not None:
            similar += overlap(x)
        force = shared - (x.sum(0) - similar) / n
        force = (strip.T[:, :, None] * force.view(n, len(strip), -1)).sum(1)
        return delta + (force[:, :-1] - force[:, -1:] * direction)

    if parent_activity is not None:
        # Collapse the observation axis before touching the code width.
        # Only occupied seats participate. Bound the live parent scratch
        # independently of the number of lanes and pumps in this commit.
        with torch.autocast(direction.device.type, enabled=False):
            if n <= 512 and not projections and overlap is None:
                contrast = (products @ products.T - 1.) / n
                force = (weights.T @ weights) * contrast
                if len(parents):
                    tile = max(1, (1 << 22) // parents.numel())
                    for a, live in zip(weights.split(tile), parent_activity.split(tile), strict=True):
                        x = a[:, None] * parents[None]
                        force.addmm_(x.flatten(0, 1).T, (x * live[..., None]).flatten(0, 1))
                delta = force @ direction - force.sum(1, keepdim=True) * direction
            else:
                tile = max(1, (1 << 22) // (max(n, len(parents), products.size(1)) * basis.size(1)))
                for a, live in zip(weights.split(tile), parent_activity.split(tile), strict=True):
                    delta = advance(delta, a, live)
    elif 0 < n <= 512 and not torch.is_grad_enabled() and len(weights) > 8:
        # Opening has no per-reading parent activity. All of its linear
        # projections commute with the sum over readings, so evaluate the
        # small seat kernel once, including the sparse projections.
        with torch.autocast(direction.device.type, enabled=False):
            shared = parents.T @ parents
            similar = products @ products.T
            if projections or overlap is not None:
                eye = torch.eye(n, device=direction.device, dtype=direction.dtype)
                for project in projections:
                    shared = shared + project(eye)
                if overlap is not None:
                    similar = similar + overlap(eye)
            force = (weights.T @ weights) * (shared + (similar - 1.) / n)
            delta = force @ direction - force.sum(1, keepdim=True) * direction
    elif torch.compiler.is_compiling():
        # split() specializes the graph on ceil(batch * extents / 8).
        # Keep bounded scratch space and the original accumulation order.
        padded = torch.nn.functional.pad(weights, (0, 0, 0, 7))
        offsets = torch.arange(8, device=weights.device)
        def step(i, total):
            strip = padded.index_select(0, offsets + i)
            return i + 8, advance(total, strip)
        _, delta = torch.while_loop(lambda i, total: i < weights.shape[0], step,
                                    (offsets.new_zeros(()), delta.contiguous()))
    else:
        for strip in weights.split(8):
            delta = advance(delta, strip)
    delta /= weights.gt(0).sum(0).amax().clamp_min(1)
    return delta / delta.norm(dim=1, keepdim=True).clamp_min(1)


def _edge_bounds(values, relation, edges, *, lower):
    """Reduce only present neighbors. Empty neighborhoods impose no constraint."""
    neutral = 0. if lower else 1.
    if edges is not None:
        dst, src = edges if lower else edges[::-1]
        out = torch.full_like(values, neutral)
        return out.scatter_reduce_(0, dst[:, None].expand(-1, values.shape[1]),
                                   values.index_select(0, src), 'amax' if lower else 'amin')
    # Capture uses fixed tiles, including for dense neighborhoods.
    rows = relation if lower else relation.T
    reduce = torch.amax if lower else torch.amin
    return torch.cat([reduce(torch.where(tile[..., None], values[None], neutral), 1)
                      for tile in rows.split(32)])


@torch.no_grad()
def em_placement_step(codes, *, delta=None, parts=None, wholes=None, rate=0.1):
    """Order-preserving EM step in [0, 1]^d.

    E-step moves toward neighborhood targets (attraction/repulsion delta plus any
    part/whole neighborhood centroids). M-step projects each row into the
    mereological feasibility box [max(parts), min(wholes)] inside [0, 1]^d and
    reconciles simultaneous opposite moves so existing coordinatewise inclusions
    c(part) <= c(self) <= c(whole) hold strictly after the step.
    """
    codes = codes.clamp(0., 1.)
    n = len(codes)
    if not n:
        return codes
    compiling = torch.compiler.is_compiling()
    rel = None
    if parts is not None:
        rel = parts.to(dtype=torch.bool, device=codes.device)
    if wholes is not None:
        w_rel = wholes.to(dtype=torch.bool, device=codes.device).T
        rel = w_rel if rel is None else (rel | w_rel)
    if rel is not None:
        rel = rel & ~torch.eye(n, dtype=torch.bool, device=codes.device)

    target = codes if delta is None else (codes + float(rate) * delta)
    edges = None
    if rel is not None and free(codes):
        # Avoid a dense graph's potentially larger int64 edge list.
        if torch.count_nonzero(rel) <= 8 * n:
            edges = rel.nonzero(as_tuple=True)
            if not len(edges[0]):
                return target.clamp(0., 1.)
    # E-step: gentle neighborhood centroid blend over structural parts and wholes.
    if rel is not None:
        if edges is not None:
            src = torch.cat(edges)
            dst = torch.cat(edges[::-1])
            counts = torch.bincount(dst, minlength=n)
        if edges is not None and counts.max() <= 1:
            # Disjoint pairs need neither an adjacency matrix nor a sum.
            deg = counts[:, None]
            centroid = torch.zeros_like(codes).index_copy_(0, dst, codes.index_select(0, src))
        else:
            # Preserve the original fp32 summation order for shared nodes.
            adj = (rel | rel.T).to(codes)
            deg = adj.sum(1, keepdim=True)
            centroid = (adj @ codes) / deg.clamp_min(1.)
            del adj
        target = torch.where(deg > 0, (1. - float(rate)) * target + float(rate) * centroid, target)
    target = target.clamp(0., 1.)

    # M-step: project into [lower, upper] defined by represented parts and wholes.
    if rel is None or (not compiling and not bool(rel.any())):
        return target
    lower = _edge_bounds(codes, rel, edges, lower=True)
    upper = _edge_bounds(codes, rel, edges, lower=False)
    feasible = lower <= upper
    clamped = target.clamp(lower, upper)
    midpoint = (0.5 * (lower + upper)).clamp(0., 1.)
    out = torch.where(feasible, clamped, midpoint).clamp(0., 1.)

    # Reconcile simultaneous part/whole moves that could cross each other, then
    # sweep upward so out[part] <= out[whole] holds to machine precision.
    passes = max(2, min(n, 8))
    for _ in range(passes):
        max_part = _edge_bounds(out, rel, edges, lower=True)
        min_whole = _edge_bounds(out, rel, edges, lower=False)
        low_v = out < max_part - 1e-7
        high_v = out > min_whole + 1e-7
        if not compiling and not bool((low_v | high_v).any()):
            break
        out = torch.where(low_v, 0.5 * (out + max_part), out)
        out = torch.where(high_v, 0.5 * (out + min_whole), out)
    for _ in range(min(n, 8)):
        max_part = _edge_bounds(out, rel, edges, lower=True)
        if not compiling and not bool((out < max_part).any()):
            break
        out = torch.maximum(out, max_part)
    return out.clamp(0., 1.)


def _same_order_mereology(owner, store, order, at, start, width, *, device_only=False):
    """Boolean [n, n] (parts, wholes) masks from nonnegative same-order Sigma edges."""
    if order == 0:
        # Order zero reads basic percept columns, never order-zero concept rows.
        return None, None
    n = len(at)
    compiling = device_only or torch.compiler.is_compiling()
    orders = getattr(store, 'orders', ())
    layer = orders[order - 1] if 0 < order <= len(orders) else None
    if layer is None or not getattr(layer, 'nnz', 0):
        return None, None
    lookup = at.new_full((width,), -1)
    lookup[at - start] = torch.arange(n, device=at.device)
    pairs = layer.entry_addresses().to(at)
    targets, cols = pairs.T
    # Targets in this order correspond to global rows [start, start + width).
    t_local = targets
    c_local = cols - start
    valid = (t_local >= 0) & (t_local < width) & (c_local >= 0) & (c_local < width)
    if not compiling and not bool(valid.any()):
        return None, None
    ti = lookup[t_local.clamp(0, width - 1)]
    ci = lookup[c_local.clamp(0, width - 1)]
    places = layer.occupied_places()
    if getattr(layer, 'four_routes', None) is not None:
        w = layer.four_routes.detach().index_select(0, places.to(layer.four_routes.device))[:, 0, 0].to(at.device)
    else:
        w = layer.w(occupied_only=True).to(at.device)
    keep = valid & (ti >= 0) & (ci >= 0) & (ti != ci) & (w > 0)
    if not compiling and not bool(keep.any()):
        return None, None
    parts = torch.zeros((n + 1, n + 1), dtype=torch.bool, device=at.device)
    ti_idx = torch.where(keep, ti.clamp(0, n - 1), n)
    ci_idx = torch.where(keep, ci.clamp(0, n - 1), n)
    parts[ti_idx, ci_idx] = True
    parts = parts[:n, :n] & ~torch.eye(n, dtype=torch.bool, device=at.device)
    return parts, parts.T


@torch.no_grad()
def opening_moves(owner, activity, present, *, rows=None):
    """Shared Sigma parents collect, distinct Pi products disperse, preserving parthood."""
    from util import TheXMLConfig
    table = positions(owner)
    rate = float(TheXMLConfig.space('ConceptualSpace', 'placementRate'))
    moves = []
    if table.shape[1] == 0 or not rate:
        return moves
    store = owner._concept_allocator.layer(0)
    occupied = sorted(store._tensor_row_keys)
    frozen = owner._frozen_rows()
    # Reuse one inventory across orders and presentations. Frozen rows can
    # change without a layout change, so key their mask independently.
    from RoundTensors import row_table
    addresses = row_table(owner, 'opening_addresses', occupied, table.device)
    writable_rows = row_table(owner, 'opening_writable', [r not in frozen for r in occupied],
                              table.device, torch.bool)
    # The geometric update must stay float32 under AMP autocast.
    with torch.autocast(device_type=table.device.type, enabled=False):
        strength = activity.detach().to(table.dtype).relu() * present[None, :, None, None].to(table)
        if rows is not None:
            if rows.ndim == 1:
                rows = rows[:, None].expand(-1, strength.shape[1])
            # Only occupied seats need temporary space, even for a large
            # reserved inventory. A spare slot absorbs packing padding.
            lookup = rows.new_full((owner.nVectors + 1,), len(occupied))
            lookup[addresses] = torch.arange(len(occupied), device=rows.device)
            packed = strength.new_zeros(len(occupied) + 1, *strength.shape[1:])
            packed.scatter_reduce_(0, lookup[rows][..., None, None].expand_as(strength), strength, 'amax')
            strength = packed
        offset = start = 0
        for order, width in enumerate(owner._order_caps()):
            block = [row for row in occupied if start <= row < start + width]
            start += width
            at = addresses[offset:offset + len(block)]
            writable = writable_rows[offset:offset + len(block)]
            selected = strength[offset:offset + len(block)] if rows is not None else strength.index_select(0, at)
            offset += len(block)
            if len(block) < 2:
                continue
            weights = selected[..., 0].reshape(len(block), -1).T.to(table)
            original = table.index_select(0, at).clamp(0., 1.)
            profiles = _profiles(store, order, at, start - width, width, table)
            delta = _motion(original, weights, *profiles)
            parts, wholes = _same_order_mereology(owner, store, order, at, start - width, width)
            observed = selected.any((1, 2, 3)) & writable
            move = observed & weights.gt(0).any(0) & delta.ne(0).any(1)
            moved = em_placement_step(original, delta=delta, parts=parts, wholes=wholes, rate=rate)
            moves.append((at, moved, move, observed))
    return moves


@torch.no_grad()
def apply_moves(owner, moves):
    """Publish the OA estimate without re-reading trained weights or FA evidence."""
    table = positions(owner)
    derived = getattr(owner.similarity_codebook, 'mereology', None)
    for at, destination, move, observed in moves:
        current = table.index_select(0, at)
        table.index_copy_(0, at, torch.where(move[:, None], destination, current))
        if derived is not None:
            derived.placement_dirty[at] |= move
            derived.placement_witnesses[at] += observed.to(derived.placement_witnesses)


def embed_opening(owner, activity, present, *, rows=None):
    apply_moves(owner, opening_moves(owner, activity, present, rows=rows))


@torch.no_grad()
def initialize(owner, identity, row, *, initial=None):
    """Seat a new identity without borrowing the geometry of its members."""
    table = positions(owner)
    table[row].copy_(seed(identity, table[row]) if initial is None else initial)
    derived = getattr(owner.similarity_codebook, 'mereology', None)
    if derived is not None:
        derived.placement_dirty[row] = True


@torch.no_grad()
def identity_start(owner, identity, words):
    """Words select neighbours; only their objects at this order set the place."""
    alloc, table = owner._concept_allocator, positions(owner)
    row, order = owner._concept_row_of(identity), alloc.order_of(identity)
    count = owner.object_start_neighbours
    objects = set()
    for word in sorted(words):
        own = owner._concept_row_of(word)
        candidates = sorted(cid for cid, kinds in alloc.symbol_types.items()
            if 'word' in kinds and cid != word and owner._concept_row_of(cid) is not None
            and alloc.order_of(cid) == alloc.order_of(word))
        if own is None or not candidates:
            continue
        rows = [owner._concept_row_of(cid) for cid in candidates]
        scores = normalize(table[rows], dim=-1) @ normalize(table[own], dim=-1)
        selected = scores.argsort(descending=True, stable=True)[:count].tolist()
        objects.update(cid for index in selected
            for cid in owner.definitions.objects(candidates[index])
            if alloc.order_of(cid) == order and owner._concept_row_of(cid) is not None)
    if objects:
        value = table[[owner._concept_row_of(cid) for cid in sorted(objects)]].mean(0)
        if bool(value.norm() > 0):
            table[row].copy_(value.clamp(0., 1.))
    derived = getattr(owner.similarity_codebook, 'mereology', None)
    if derived is not None:
        derived.placement_dirty[row] = True


def promotion_seat(owner, order, *, context):
    """Automatic promotion may lapse in MTM; explicit allocations still fail."""
    from Spaces import ConceptRowCapacityError
    try:
        owner._preflight_concept_row(order, context=context)
    except ConceptRowCapacityError:
        import warnings
        counts = owner.__dict__.setdefault('_promotion_refusals', {})
        counts[order] = counts.get(order, 0) + 1
        warned = owner.__dict__.setdefault('_promotion_refusal_warned', set())
        if order not in warned:
            warned.add(order)
            caps = owner._order_caps()
            size = caps[order] if 0 <= order < len(caps) else 0
            warnings.warn(f'concept order {order} block ({size} rows) is full; '
                          f'{context} refused; entry remains in MTM until it lapses',
                          RuntimeWarning, stacklevel=3)
        return False
    return True


def class_groups(owner, context):
    """Active classes, and words with their objects, select same-order member groups."""
    from ConceptHierarchy import members
    alloc = owner._concept_allocator
    active = {owner.concept_id_at_row(row) for row in (context > 0).nonzero().flatten().tolist()}
    active.discard(None)
    groups = []

    def collect(identities, key, *, objects_only=False):
        by_order = {}
        for cid in identities:
            row = owner._concept_row_of(cid)
            if row is not None:
                by_order.setdefault(owner._row_order(row), []).append((cid, row))
        for order, entries in by_order.items():
            # One member at an order has no peer to pull it. In particular,
            # a word and its higher-order object cannot move one another.
            if len(entries) < 2:
                continue
            movers = tuple(row for cid, row in entries if cid in active and
                (not objects_only or 'object' in alloc.symbol_types.get(cid, ())))
            if movers:
                groups.append((movers, tuple(row for _, row in entries), (*key, order)))

    for parent in sorted(active):
        collect(members(owner, parent), ('class', parent), objects_only=True)
    index = owner.definitions
    pairs = {(word, obj) for word in active for obj in index.objects(word)}
    pairs.update((word, obj) for obj in active for word in index.words(obj))
    for word, obj in sorted(pairs):
        collect((word, obj), ('definition', word, obj))
    return groups


class PumpPlacement:
    """One positive concept observation per occupied seat, lane and focused tick.

    Use the same field Attention sees. A parent's observed activation already
    includes the partitioned Pi response. Never treat a silent or opposing
    parent as evidence for shared membership.
    """
    def __init__(self, owner, batch, rounds):
        self.owner = owner
        self.store = owner._concept_allocator.layer(0)
        self.rows = sorted(self.store._tensor_row_keys)
        table = positions(owner)
        self.at = torch.tensor(self.rows, device=table.device, dtype=torch.long)
        self.pages = []
        self.begin_page(batch, rounds)

    def begin_page(self, batch, rounds):
        # Each walk knows its exact upper bound before recording begins.
        # Grouped updates own all pages, including a short final batch.
        self.samples = torch.zeros(rounds, batch, len(self.rows), device=self.at.device, dtype=torch.float32)
        self.pages.append(self.samples)
        self.turn = self.at.new_zeros(1)

    def observations(self):
        if len(self.pages) == 1:
            return self.samples.flatten(0, 1)
        return torch.cat([page.flatten(0, 1) for page in self.pages])

    @torch.no_grad()
    def observe(self, field, active):
        current = field[..., 0].index_select(1, self.at)
        self.samples.index_copy_(0, self.turn, torch.where(active[:, None], current, 0.).float()[None])
        self.turn.add_(1)

    @torch.no_grad()
    def stage(self, updates):
        from util import TheXMLConfig
        from bisect import bisect_left
        owner, store = self.owner, self.store
        table = positions(owner)
        rate = float(TheXMLConfig.space('ConceptualSpace', 'placementRate'))
        if not table.size(1) or not rate:
            return
        derived = getattr(owner.similarity_codebook, 'mereology', None)
        frozen = owner._frozen_rows()
        writable = torch.tensor([i not in frozen for i in self.rows], device=table.device, dtype=torch.bool)
        seen = self.observations()
        moved = table.clone()
        dirty = torch.zeros(len(table), device=table.device, dtype=torch.bool)
        with torch.autocast(device_type=table.device.type, enabled=False):
            for order, width in enumerate(owner._order_caps()):
                start, end = owner.order_slice(order)
                block = slice(bisect_left(self.rows, start), bisect_left(self.rows, end))
                at = self.at[block]
                if len(at) < 2:
                    continue
                q = table.index_select(0, at).float()
                weights = seen[:, block]
                parent = getattr(store.order_sigma(order + 1), '_graph_matrix', None)
                if parent is None:
                    # The terminal order still owns the complete journal.
                    # An empty parent axis leaves just the Pi contrast.
                    parents = q.new_empty(0, len(at))
                    live = weights[:, :0]
                else:
                    # Direction is a parent's relative positive support across
                    # its members. Neither delay nor bias counts as a member.
                    routes = parent.op.weight.index_select(1, at).float()
                    parents = routes.relu() / routes.abs().sum(1, keepdim=True).clamp_min(1.e-12)
                    lookup = self.at.new_full((owner.nVectors,), len(self.at))
                    lookup[self.at] = torch.arange(len(self.at), device=table.device)
                    live = torch.nn.functional.pad(seen, (0, 1)).index_select(1, lookup[parent.op.rows + end])
                _, products, _, overlap = _profiles(store, order, at, start, width, q, symbols_only=True)
                delta = _motion(q, weights, parents, products, overlap=overlap, parent_activity=live)
                proposed = (q + rate * delta).clamp(0., 1.)
                parts, _ = _same_order_mereology(owner, store, order, at, start, width, device_only=True)
                if parts is not None:
                    proposed = preserve_inclusions(q, proposed, parts)
                change = writable[block] & (weights > 0).any(0) & (proposed != q).any(1)
                moved.index_copy_(0, at, torch.where(change[:, None], proposed, q).to(table))
                dirty[at] = change
        updates[table] = moved
        if derived is not None:
            updates[derived.placement_dirty] = derived.placement_dirty | dirty
            updates[derived.placement_witnesses] = derived.placement_witnesses.index_add(
                0, self.at, ((seen > 0).any(0) & writable).long())


def preserve_inclusions(before, proposed, parts):
    """Protect feasible edges and correct inverted coordinates simultaneously.

    A valid incident edge limits movement to its old midpoint. For a
    violated edge each endpoint aims halfway toward that midpoint. Where
    demands conflict, average the two repair targets inside the safe box.
    """
    # Keep a representable gap at the midpoint wherever the original
    # endpoints differ. Sentinels leave unconstrained coordinates free.
    low = torch.full_like(before, -1.)
    high = torch.full_like(before, 2.)
    for start in range(0, len(before), 32):
        sl = slice(start, start + 32)
        mid = (before[sl, None] + before[None]) * .5
        valid = before[sl, None] >= before[None]
        low[sl] = torch.where(parts[sl, :, None] & valid, mid, -1.).amax(1)
        high[sl] = torch.where(parts.T[sl, :, None] & (before[sl, None] <= before[None]), mid, 2.).amin(1)
    eps = torch.finfo(before.dtype).eps
    low = (low + eps).minimum(before).clamp_min(0.)
    high = (high - eps).maximum(before).clamp_max(1.)
    lower = _edge_bounds(before, parts, None, lower=True)
    upper = _edge_bounds(before, parts, None, lower=False)
    repair = before + .25 * ((lower - before).relu() - (before - upper).relu())
    target = torch.where((lower > before) | (upper < before), repair, proposed)
    return target.clamp(low, high)
