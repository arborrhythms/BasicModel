"""Sparse structural coordinates, packed separately for each Sigma space.

A coordinate is an aligned Pi product (including its two lane selectors).
The row's Sigma coefficients are its graded direct membership code. Read
one block per order, without dereferencing nodes or computing a closure.
Only integer coordinates are cached. Never retain an autograd graph, a
previous tick's activation or a learned weight across calls.
"""
from typing import NamedTuple
import torch


class Block(NamedTuple):
    targets: torch.Tensor
    entries: torch.Tensor
    groups: torch.Tensor
    members: torch.Tensor
    powers: torch.Tensor
    valid: torch.Tensor
    bias: torch.Tensor
    delayed: torch.Tensor


def _pack(store, rows, device):
    """Align the store's revisioned column codes to the live field once."""
    lookup = {r: i for i, r in enumerate(rows) if 0 <= r < store.nOutput}
    by_order = {}
    for (row, column), entry in store._index.items():
        if row not in lookup:
            continue
        order = store.row_order(row)
        if not order:
            continue
        delayed = store.delayed_of_column(column)
        bias = column == store.bias_column()
        if delayed is None and not bias:
            _, sources, complete, powers = store._thing_spec(column)
            members = tuple(lookup.get(s, -1) for s in sources)
            valid = complete and bool(members) and members[0] >= 0
        else:
            members, powers, valid = (), (), bias
        items = by_order.setdefault(order, {})
        items.setdefault(lookup[row], []).append(
            (entry, members, powers, valid, bias, -1 if delayed is None else delayed))

    def tensor(x):
        return torch.tensor(x, device=device, dtype=torch.long)

    blocks = []
    for order in sorted(by_order):
        items = by_order[order]
        entries = [item for group in items.values() for item in group]
        width = max(1, max(len(e[1]) for e in entries))
        def padded(k):
            return tensor([list(item[k]) + [-1] * (width - len(item[k])) for item in entries])
        blocks.append(Block(tensor(list(items)), tensor([e[0] for e in entries]),
                            tensor([i for i, group in enumerate(items.values()) for _ in group]),
                            padded(1), padded(2), tensor([e[3] for e in entries]).bool(),
                            tensor([e[4] for e in entries]).bool(), tensor([e[5] for e in entries])))
    return tuple(blocks)


def blocks(store, rows, device):
    if torch.is_tensor(rows):
        rows = rows.tolist()
    rows = tuple(rows)
    key = (rows, device, store._column_key(), id(store.symbol_table),
           tuple(layer._topology for layer in store.orders))
    cached = store.__dict__.get('_structural_coordinates')
    if cached is None or cached[0] != key:
        with torch.inference_mode(False):
            cached = (key, _pack(store, rows, device))
        store.__dict__['_structural_coordinates'] = cached
    return cached[1]


def seated_blocks(store, addresses):
    """Bind sparse structural edges to a fixed-width device case bank.

    Invert the selected seats once. Missing targets never send a request,
    and missing members route to the same sink as structural padding.
    """
    size = store.nOutput
    slots = torch.arange(len(addresses), device=addresses.device)
    index = addresses.new_full((size + 1,), -1)
    index.scatter_reduce_(0, torch.where(addresses >= 0, addresses, size), slots, 'amax')
    index = index[:size]
    result = []
    for block in blocks(store, range(size), addresses.device):
        targets = index[block.targets]
        members = torch.where(block.members >= 0, index[block.members.clamp_min(0)], -1)
        valid = block.valid & (targets[block.groups] >= 0)
        valid = valid & (block.bias | (members[:, 0] >= 0))
        result.append(block._replace(targets=targets.clamp_min(0), members=members, valid=valid))
    return tuple(result)


def _products(table, block, field, weights):
    # Members [entry, factor], field [seat, readings, pole].
    seats = block.members
    members = field[seats.clamp_min(0)]
    present = seats >= 0
    members = torch.where(present[..., None, None], members, 0.)
    if weights is not None:
        idx = block.powers
        members = table.pi.operands(members, idx)
        powers = torch.where(idx >= 0, weights[idx.clamp_min(0)], 1.)
        present = present | (idx >= 0)
        members = torch.where(present[..., None, None], members, 1.)
        exponent = powers[..., None, None]
        # The derivative of 0**p is singular for 0 < p < 1. An absent
        # factor supplies zero credit there. Keep the derivative at p=1
        # and preserve the neutral factor for an exponent of zero.
        singular = (members == 0) & (exponent > 0) & (exponent < 1)
        members = members.masked_fill(singular, 1.).pow(exponent).masked_fill(singular, 0.)
    return torch.where(present[..., None, None], members, 1.).prod(1) * block.valid[:, None, None]


def upper(owner, rows, evidence, percepts=None, *, geometric=False, present_only=False, codes=None):
    """Evaluate graded upper profiles using the live Sigma and Pi parameters."""
    from Layers import NotLayer, counted_lanes, lane_coefficients, signed_lanes
    store = owner._concept_allocator.layer(0)
    if not len(rows):
        return evidence
    # Placement supplies a single pair per seat. Sentence reads may
    # additionally carry batch and extent dimensions.
    field = evidence.reshape(len(rows), -1, 2)
    reduced = bool(store.negation.scale)
    if percepts is not None and store.percept_entries:
        at = {int(p): i for i, p in enumerate(percepts[1])}
        seats = {int(r): i for i, r in enumerate(rows)}
        bound = [(seats[r], at[p], w) for (r, p), w in store.percept_entries.items()
                 if r in seats and p in at and w]
        if bound:
            dest, src, weight = zip(*bound)
            weights = field.new_tensor(weight)[:, None]
            signal = percepts[0][list(src), ..., 0].reshape(len(src), -1).to(field) * weights
            if not reduced:
                signal = signed_lanes(signal)
            total = signal.new_zeros(len(rows), *signal.shape[1:]).index_add(
                0, torch.tensor(dest, device=field.device), signal)
            read = store.negation.chart(total) if reduced else store.negation.from_sums(total)
            field = torch.maximum(field, read)

    if codes is None:
        codes = blocks(store, rows, field.device)
    if not codes:
        return field.reshape_as(evidence)
    values, shifts = store.values, store.contrary_adjustments
    table = store.symbol_table
    powers = table.weights().to(field) if table.covered else None
    for block in codes:
        w = values[block.entries].to(field)[:, None]
        shift = shifts[block.entries].to(field)[:, None]
        pairs = _products(table, block, field, powers)
        if geometric:
            pairs = pairs.masked_fill(block.bias[:, None, None], 0.)
        else:
            pairs = torch.where(block.bias[:, None, None], field.new_tensor([1., 0.]), pairs)
            if not present_only and store.__dict__.get('_delayed_columns'):
                batch = evidence.shape[1] if evidence.ndim > 2 else 1
                kept = owner.delayed_concepts(block.delayed.clamp_min(0), batch, field.device)
                kept = kept[:, :, None].expand(-1, -1, field.shape[1] // batch, -1)
                pairs = torch.where((block.delayed >= 0)[:, None, None],
                                    kept.flatten(1, 2).to(field), pairs)
        active = (w != 0) | (shift != 0)
        pairs = torch.where(active[..., None], pairs, 0.)
        def add(terms):
            return terms.new_zeros(len(block.targets), *terms.shape[1:]).index_add(0, block.groups, terms)
        if reduced:
            total = add(w * NotLayer.difference(pairs)) + add(shift * pairs[..., 1])
            read = store.negation.chart(total)
        else:
            read = store.negation.from_sums(add(counted_lanes(pairs, lane_coefficients(w, shift))))
        # Unwritten coordinates must pass the original gradient intact,
        # including ties at zero. A bias cannot witness a geometric claim.
        enabled = active & (~block.bias[:, None] if geometric else block.valid[:, None])
        if not geometric and not present_only:
            enabled = enabled | (active & (block.delayed[:, None] >= 0))
        live = add(enabled.to(field)) > 0
        if geometric:
            witnessed = add(pairs.ne(0).any(-1).to(field)) > 0
            read = torch.where(witnessed[..., None], read, 0.)
        previous = field[block.targets]
        result = torch.where(live[..., None], torch.maximum(previous, read), previous)
        field = field.index_copy(0, block.targets, result)
    return field.reshape_as(evidence)


def lower(owner, rows, evidence, *, observed=None, strongest=False, direct=False, codes=None):
    """Read lower profiles. Reconstruction may restrict to the strongest case
    or cap each factor by observed evidence. Grammar asks for all witnesses.
    """
    from Layers import _member_requests, _requested_inputs, lane_coefficients, signed_lanes
    store = owner._concept_allocator.layer(0)
    if codes is None:
        codes = blocks(store, rows, evidence.device)
    if not codes:
        return torch.zeros_like(evidence) if direct else evidence.clamp_min(0)
    values, shifts = store.values.detach(), store.contrary_adjustments.detach()
    table = store.symbol_table
    powers = table.weights().to(evidence) if observed is not None and table.covered else None
    field = evidence.flatten(1, 2)
    seed = field
    if direct:
        field = torch.zeros_like(seed)
    for block in reversed(codes):
        entry = block.entries
        routes = signed_lanes(lane_coefficients(values[entry], shifts[entry])).to(field)
        chosen = block.valid
        if strongest:
            sizes = torch.where(chosen, routes.amax((-1, -2)), -1.)
            best = sizes.new_full((len(block.targets),), -1.).scatter_reduce(
                0, block.groups, sizes, 'amax')
            first = torch.where(sizes == best[block.groups], entry, len(values))
            chosen = entry == first.new_full(best.shape, len(values)).scatter_reduce(
                0, block.groups, first, 'amin')[block.groups]
        source = seed if direct else field
        requests = _requested_inputs(source[block.targets[block.groups]], routes)
        if observed is not None:
            requests = torch.minimum(requests, _products(table, block, observed.flatten(1, 2), powers))
        elif not strongest:
            requests = requests.clamp_max(1.)
        targets = block.members
        lanes = table.pi.member_routes(block.powers) if table.covered else None
        offers = _member_requests(requests, targets, lanes).flatten(0, 1)
        valid = ((targets >= 0) & chosen[:, None] & routes.ne(0).any((-1, -2))[:, None]).flatten()
        # Padding must never compete with a real zero for its gradient.
        seats = torch.where(valid, targets.flatten(), len(field))[:, None, None].expand_as(offers)
        padded = torch.cat((field, field.new_zeros(1, *field.shape[1:])))
        field = padded.scatter_reduce(0, seats, offers, 'amax')[:-1]
    return field.reshape_as(evidence)


def structural_profiles(allocator, names, depth):
    """Positive symbolic inclusion codes for a bounded set of seed identities.

    Raw percept entries and negative-only assertions do not license symbolic
    inclusion. Each column is one requested constituent, so working storage
    scales with the number of requests, not the squared global inventory.
    """
    parents, children = allocator.symbolic_part_edges()
    ids = parents.new_tensor(names)
    basis, packed = torch.cat((ids, parents, children)).unique(sorted=True, return_inverse=True)
    seeds, high, low = packed.split((len(ids), len(parents), len(children)))
    profile = (basis[:, None] == ids[None]).int()
    if len(parents):
        target = high[:, None].expand(-1, len(ids))
        for _ in range(min(depth, len(basis) - 1)):
            profile = profile.scatter_reduce(0, target, profile[low], 'amax')
    return profile[seeds].bool()


def boundary_witnesses(owner, a, b, like):
    """Exact immediate constituent sets for named operands. None when
    neither operand pair has a common positive definition to inspect.
    Distinct rungs of one identity count only once.
    """
    from FieldProjection import inventory, seated_names
    if a == b:
        return None
    store = owner._concept_allocator.layer(0)
    rows = inventory(owner)
    codes = blocks(store, rows, like.device)
    if not codes:
        return None
    names, _ = seated_names(owner._concept_allocator, owner.nVectors, like)
    names = names[like.new_tensor(rows, dtype=torch.long)]
    weights = store.values.detach().to(like)
    support = like.new_zeros(len(rows), 3)
    for block in codes:
        member = names[block.members.clamp_min(0)]
        active = (block.members >= 0) & block.valid[:, None] & (member >= 0)
        group = torch.where(member == a, 0, torch.where(member == b, 1, 2))
        dest = block.targets[block.groups, None] * 3 + group
        strength = weights[block.entries, None].clamp(0, 1) * active
        support.view(-1).scatter_reduce_(0, dest.flatten(), strength.flatten(), 'amax')
    common = support[:, :2].amin(-1)
    if not common.any():
        return None
    rejected = torch.minimum(common, support[:, 2])
    accepted = common.masked_fill(support[:, 2] > 0, 0.)
    best = int((accepted if accepted.any() else rejected).argmax())
    point = owner.similarity_codebook.lookup_rows([rows[best]])[0].detach().clone()
    return point, float(accepted[best]), float(rejected[best]), (int(names[best]),)
