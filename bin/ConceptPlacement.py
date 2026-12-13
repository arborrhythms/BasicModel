"""Initial places and same-order pulls; membership never copies a position."""
import torch
from torch.nn.functional import normalize


def _draw(identity, shape):
    generator = torch.Generator(device='cpu').manual_seed(int(identity))
    return torch.randn(shape, generator=generator, device='cpu')


def seed(identity, like):
    return normalize(_draw(identity, like.shape).abs(), dim=-1).to(like)


def reserved_seeds(identities, like):
    """Take the ordinary identity-seeded draws to the device in one transfer."""
    if not len(identities):
        return like.new_empty((0, *like.shape))
    draws = torch.stack([_draw(identity, like.shape) for identity in identities])
    return normalize(draws.abs(), dim=-1).to(like)


def positions(owner):
    bank = owner.similarity_codebook
    derived = getattr(bank, 'mereology', None)
    return bank.W if derived is None else derived.placement


@torch.no_grad()
def embed_opening(owner, activity, present, *, rows=None):
    """Rotate concepts toward their coactive peers and sampled peers toward their antipode.

    Each stream and reading supplies its own context. Every update uses the
    directions at the opening, so the update is independent of row order.
    """
    from util import TheXMLConfig
    table = positions(owner)
    rate = float(TheXMLConfig.space('ConceptualSpace', 'placementRate'))
    negatives = int(TheXMLConfig.space('ConceptualSpace', 'placementNegatives'))
    repel = float(TheXMLConfig.space('ConceptualSpace', 'placementNegativeWeight'))
    if table.shape[1] == 0 or not rate:
        return
    store = owner._concept_allocator.layer(0)
    occupied = sorted(store._tensor_row_keys)
    frozen = owner._frozen_rows()
    derived = getattr(owner.similarity_codebook, 'mereology', None)
    # In-place unit-direction geometric update must stay float32 under AMP autocast.
    with torch.autocast(device_type=table.device.type, enabled=False):
        strength = activity.detach().to(table.dtype).amax(-1) * present[None, :, None].to(table)
        if rows is not None:
            if rows.ndim == 1:
                rows = rows[:, None].expand(-1, strength.shape[1])
            # Only occupied seats need temporary space, even for a large
            # reserved inventory. A spare slot absorbs packing padding.
            addresses = rows.new_tensor(occupied)
            lookup = rows.new_full((owner.nVectors + 1,), len(occupied))
            lookup[addresses] = torch.arange(len(occupied), device=rows.device)
            packed = strength.new_zeros(len(occupied) + 1, *strength.shape[1:])
            packed.scatter_reduce_(0, lookup[rows][..., None].expand_as(strength), strength, 'amax')
            strength = packed
        offset = start = 0
        for width in owner._order_caps():
            block = [row for row in occupied if start <= row < start + width]
            start += width
            selected = strength[offset:offset + len(block)] if rows is not None else strength[block]
            offset += len(block)
            if len(block) < 2:
                continue
            at = torch.tensor(block, device=table.device)
            weights = selected.reshape(len(block), -1).T.to(table)
            direction = normalize(table.index_select(0, at), dim=-1)
            context = weights @ direction
            # O(readings * rows), without a matrix of every pair of concepts.
            peers = weights.sum(-1, keepdim=True) - weights
            delta = weights.T @ context - weights.square().sum(0)[:, None] * direction
            mass = (weights * peers).sum(0)
            if negatives and repel:
                eligible = weights == 0
                has_peer = (weights > 0).any(-1) & eligible.any(-1)
                samples = has_peer.nonzero().flatten()
                sampled = torch.multinomial(eligible.index_select(0, samples).to(table),
                                            negatives, replacement=True).flatten()
                target = -normalize(context.index_select(0, samples), dim=-1).repeat_interleave(negatives, dim=0)
                delta.index_add_(0, sampled, repel * target.to(delta.dtype))
                mass.index_add_(0, sampled, mass.new_full(sampled.shape, repel))
            writable = torch.tensor([row not in frozen for row in block], device=table.device)
            move = (mass > 0) & writable
            # Preserve the trusted radius. Only the unit direction is trained.
            original = table.index_select(0, at)
            divisor = torch.where(move, mass, 1.)
            moved = normalize(direction + rate * delta / divisor[:, None], dim=-1)
            table.index_copy_(0, at, torch.where(move[:, None], moved * original.norm(dim=-1, keepdim=True), original))
            if derived is not None:
                derived.placement_dirty[at] |= move
                derived.placement_witnesses[at] += move.to(derived.placement_witnesses)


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
            table[row].copy_(normalize(value, dim=-1))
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
