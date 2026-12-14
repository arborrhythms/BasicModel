"""Content projection and definition closure over the known concept inventory."""
import torch
from FieldLogic import reduce
from ConceptualMatch import match
from Understanding import ConceptualField


def reachable_rows(active, rows, standing, sources, targets, rounds, size, delayed=None):
    """Propagate each stream's occupied rows through its definition edges.

    ``delayed`` (the unit delay, item 1.4) is ``(targets, back)``: the rows
    holding the entries on concepts one step back ``[D]``, and whether each
    entry's concept was active one step back in each stream ``[D, B]``. A
    row holding such an entry on a concept that was active is reached, as
    a row is reached from what is active now, and the rounds carry on from
    it."""
    counts = torch.zeros(size + 1, active.shape[1], dtype=torch.int32, device=active.device)
    reached = counts.index_add(0, rows, active.int()).gt(0)
    reached = reached.index_fill(0, standing, True)
    if delayed is not None:
        reached = reached | counts.index_add(0, delayed[0], delayed[1].int()).gt(0)
    for _ in range(rounds):
        parents = counts.index_add(0, targets, reached.index_select(0, sources).int())
        reached = reached | parents.gt(0)
    return reached[:size]


def seated_names(allocator, size, like):
    """Concept name and retirement status at every physical field seat."""
    cached = getattr(allocator, '_field_seated_names', None)
    if torch.compiler.is_compiling() and cached is not None:
        return cached[1:]
    stamp = (size, like.device, tuple((id(layer._tensor_row_keys), len(layer._tensor_row_keys))
                                     for layer in allocator._layers.values()), frozenset(allocator.retired))
    if cached is None or cached[0] != stamp:
        # Later layers have precedence, as in concept_id_at_row.
        seats = {}
        for layer in allocator._layers.values():
            # A column's raised rows hold its concept; a concept made for
            # room holds none of a name.
            named = ((row, layer.concept_of_row(row)) for row in layer._tensor_row_keys if 0 <= row < size)
            seats.update((row, name) for row, name in named if name is not None)
        names = like.new_full((size + 1,), -1, dtype=torch.long)
        live = torch.ones(size, dtype=torch.bool, device=like.device)
        if seats:
            rows, ids = like.new_tensor(list(seats.items()), dtype=torch.long).T
            names.index_copy_(0, rows, ids)
            retired = [row for row, name in seats.items() if name in allocator.retired]
            if retired:
                live.index_fill_(0, rows.new_tensor(retired), False)
        cached = allocator._field_seated_names = stamp, names, live
    return cached[1:]


def field_seats(reached, blocks, minimum, *, live_caps=None):
    """Pack each page's reachable seats in physical order within each block."""
    batch = reached.shape[1]
    offset = 0
    groups = []
    for width in blocks:
        groups.append(reached[offset:offset + width])
        offset += width
    if live_caps is not None:
        caps = tuple(live_caps)
        identical = False
    else:
        counts = [group.long().sum(0).amax() for group in groups] if batch else [
            reached.new_zeros((), dtype=torch.long) for _ in groups]
        counts[0] = counts[0].clamp_min(minimum)
        shared = (reached[:offset] == reached[:offset, :1]).all() if batch else reached.new_tensor(False)
        *caps, identical = torch.stack([*counts, shared.long()]).tolist()
    if not batch:
        return reached.new_empty(0, dtype=torch.long), tuple(caps)
    rows, offset = [], 0
    for group, cap in zip(groups, caps, strict=True):
        if cap:
            positions = torch.where(group, group.long().cumsum(0) - 1, cap)
            source = torch.arange(offset, offset + len(group), device=group.device)[:, None].expand_as(positions)
            packed = positions.new_full((cap + 1, batch), -1)
            packed.scatter_reduce_(0, positions, source, 'amax')
            rows.append(packed[:cap])
        offset += len(group)
    table = torch.cat(rows) if rows else reached.new_empty((0, batch), dtype=torch.long)
    return (table[:, 0] if identical else table), tuple(caps)


def inventory(owner):
    store = owner._concept_allocator.layer(0)
    return sorted(row for row in store._tensor_row_keys
                  if owner.concept_id_at_row(row) is not None)


def close(owner, rows, evidence, percepts=None, *, geometric=False, present_only=False):
    """Read each definition once in dependency order. A signed entry
    routes its source lanes onto the concept's for and against piles.
    A basic percept contributes presence on its for lane alone."""
    from Layers import NotLayer, counted_lanes, lane_coefficients, sigma_sums, signed_lanes
    store = owner._concept_allocator.layer(0)
    positions = {int(row): i for i, row in enumerate(rows)}
    values = store.values
    adjustments = store.contrary_adjustments
    definitions = {row: [] for row in positions}
    # The entries on concepts one step back (item 1.4): ``(source, index)``.
    delayed = {row: [] for row in positions}
    behind = store.delayed_of_column if store.__dict__.get('_delayed_columns') else None
    # Each member's weight in its symbol's Pi, where any symbol covers
    # another concept; otherwise every weight is one.
    table = store.symbol_table
    pi_weights = table.weights() if table.covered else None
    entries = [(row, column, index) for (row, column), index in store._index.items()]
    entries = [entry for entry in entries if entry[0] in positions]
    if values is not None and entries:
        indices = torch.tensor([entry[2] for entry in entries], device=values.device)
        if torch.compiler.is_compiling():
            active = [True] * len(entries)
        else:
            active = (values.detach().index_select(0, indices).ne(0) |
                      adjustments.detach().index_select(0, indices).ne(0)).tolist()
        for (row, column, index), enabled in zip(entries, active, strict=True):
            if enabled and behind is not None and behind(column) is not None:
                if not geometric and not present_only:
                    delayed[row].append((behind(column), index))
            elif enabled:
                sources = None if store.thing_of_column(column) is None else store.column_rows(column)
                if sources is not None or not geometric:
                    definitions[row].append((sources, index))
    # Each basic percept's place among the lanes given.
    percept_at = {} if percepts is None else {int(p): i for i, p in enumerate(percepts[1])}
    done, pending = {}, set(positions)
    while pending:
        ready = [row for row in sorted(pending) if all(
            source not in positions or source in done
            for sources, _ in definitions[row] for source in (sources or ()))]
        if not ready:
            raise ValueError('cyclic concept field definitions')
        for row in ready:
            value = evidence[positions[row]]
            edges = definitions[row]
            bound = [(percept_at[percept], weight) for (target, percept), weight in store.percept_entries.items()
                     if target == row and weight and percept in percept_at]
            if edges or bound or delayed[row]:
                operands = []
                for sources, _ in edges:
                    if sources is None:
                        item = torch.zeros_like(value)
                        item[..., 0] = 1.
                    elif not sources:
                        # A symbol whose concepts hold no row reads nothing.
                        item = torch.zeros_like(value)
                    elif pi_weights is None:
                        # A symbol is the product of the concepts it holds.
                        held = [done.get(source, torch.zeros_like(value)) for source in sources]
                        item = torch.stack(held).prod(0) if held else torch.zeros_like(value)
                    else:
                        # Each raised to its weight in the symbol's Pi.
                        held = [done.get(source, torch.zeros_like(value)) for source in sources]
                        at_pi = torch.tensor(table.entries_on(sources[0], sources), device=pi_weights.device)
                        power = torch.where(at_pi >= 0, pi_weights[at_pi.clamp_min(0)], 1.).to(value)
                        members = table.pi.operands(torch.stack(held), at_pi)
                        item = members.pow(power.reshape(-1, *([1] * value.ndim))).prod(0)
                    operands.append(item)
                if delayed[row]:
                    # A concept one step back: its kept lanes in each stream.
                    sources = torch.tensor([source for source, _ in delayed[row]], device=value.device)
                    kept = owner.delayed_concepts(sources, value.shape[0], value.device).to(value)
                    operands.extend(kept[:, :, None].expand(-1, -1, value.shape[1], -1))
                    edges = edges + [(None, index) for _, index in delayed[row]]
                # Preserve the classical sum's evaluation order, including
                # the separate sum of entries on basic percepts.
                reduced = bool(store.negation.scale)
                total = value.new_zeros(value.shape[:-1] if reduced else value.shape)
                edge_active = None
                if operands:
                    pairs = torch.stack(operands)
                    indices = torch.tensor([index for _, index in edges], dtype=torch.long, device=values.device)
                    weight = values.index_select(0, indices).to(value)
                    shift = adjustments.index_select(0, indices).to(value)
                    shift = shift.reshape(-1, *([1] * (pairs.ndim - 2)))
                    if reduced:
                        read = NotLayer.difference(pairs)
                        total = sigma_sums(weight, torch.zeros_like(indices), torch.arange(len(indices),
                                           device=indices.device), read, 1)[0]
                        total = total + (shift * pairs[..., 1]).sum(0)
                        if geometric:
                            edge_active = weight.reshape_as(shift).ne(0) | shift.ne(0)
                    else:
                        w = weight.reshape_as(shift)
                        total = counted_lanes(pairs, lane_coefficients(w, shift)).sum(0)
                        if geometric:
                            edge_active = w.ne(0) | shift.ne(0)
                if bound:
                    indices = torch.tensor([i for i, _ in bound], device=percepts[0].device)
                    presence = percepts[0].index_select(0, indices)[..., 0].to(value)
                    w = value.new_tensor([float(w) for _, w in bound]).reshape(-1, *([1] * (value.ndim - 1)))
                    if reduced:
                        total = total + (w * presence).sum(0)
                    else:
                        total = total + signed_lanes(w * presence).sum(0)
                read = signed_lanes(torch.tanh(total)) if reduced else store.negation.from_sums(total)
                if geometric and operands:
                    # A learned bias/floor may light an unobserved concept
                    # during cognition. A restriction follows a witnessed path.
                    support = (pairs.ne(0).any(-1) & edge_active).any(0)
                    read = torch.where(support[..., None], read, 0.)
                value = torch.maximum(value, read)
            done[row] = value
            pending.remove(row)
    return torch.stack([done[int(row)] for row in rows]) if rows else evidence


def close_bracket(owner, field, bracket):
    """Add the definition read over the union of a bracket's readings.

    Located readings stay intact. The derived reading belongs to the
    containing bracket; a definition does not move its members' locations.
    """
    from dataclasses import replace
    if field.concept_ids.ndim != 1:
        raise ValueError('bracket closure requires shared concept identities')
    bracket = torch.as_tensor(bracket, device=field.where.device, dtype=field.where.dtype)
    if bracket.shape != (field.evidence.shape[1], 2):
        raise ValueError('a bracket has two endpoints for each stream')
    inside = ((field.where[..., 0] >= bracket[:, None, 0]) &
              (field.where[..., 1] <= bracket[:, None, 1]) &
              (field.where[..., 1] > field.where[..., 0]))
    joined = reduce(field.evidence, operation='union', dim=2, mask=inside[None])
    rows = [owner._concept_row_of(int(cid)) for cid in field.concept_ids]
    folded = close(owner, rows, joined[:, :, None])
    start = torch.where(inside, field.when[..., 0], torch.iinfo(field.when.dtype).max).amin(1)
    end = torch.where(inside, field.when[..., 1], torch.iinfo(field.when.dtype).min).amax(1)
    when = torch.where(inside.any(1)[:, None], torch.stack((start, end), -1), 0)
    return replace(field, evidence=torch.cat((field.evidence, folded), 2),
        where=torch.cat((field.where, bracket[:, None]), 1),
        when=torch.cat((field.when, when[:, None]), 1))


def at_order(owner, point, *, order):
    """The two-lane field of a new point at its own order, before projection."""
    return _project(owner, point, order, None, None, lower=False, upper=False)


def project_parts(owner, field, addresses):
    """Follow all eligible Σ entries and their Π members from the seeded nodes."""
    return owner.cs_reverse_presence(field, observed=torch.ones_like(field), inventory_rows=addresses)


def parts(owner, point, *, order=0, where=None, when=None):
    """Illuminate constituents through the native reverse hierarchy."""
    return _project(owner, point, order, where, when, lower=True, upper=False)


def wholes(owner, point, *, order=0, where=None, when=None):
    """Illuminate containing concepts through forward definition closure."""
    return _project(owner, point, order, where, when, lower=False, upper=True)





def extend(owner, point, *, order=0, where=None, when=None, with_wholes=False):
    """Read parts, or (parts, wholes) from a single match of the bound point."""
    return _project(owner, point, order, where, when, lower=True, upper=with_wholes)


def _point_seed(owner, rows, point, order):
    requested = torch.as_tensor(order, device=point.device, dtype=torch.long)
    if point.ndim == 1:
        point = point[None, None]
    elif point.ndim == 2:
        point = point[:, None]
        if requested.ndim == 1:
            requested = requested[:, None]
    if point.ndim != 3:
        raise ValueError('point projection expects batch by reading by code')
    requested = torch.broadcast_to(requested, point.shape[:2])
    native = requested.new_tensor([owner._row_order(row) for row in rows])
    # A point is compared with the codes of the orders it is read at only.
    compared = torch.isin(native, requested.flatten().unique()).nonzero().flatten()
    direct = point.new_zeros(len(rows), *point.shape[:2], 2)
    if len(compared):
        codes = owner.similarity_codebook.lookup_rows([rows[i] for i in compared.tolist()]).to(point)
        positive, _ = match(point[None], codes[:, None, None],
                            codebook=owner.similarity_codebook, lane=0)
        negative, _ = match(point[None], codes[:, None, None],
                            codebook=owner.similarity_codebook, lane=1)
        direct[compared] = torch.stack((positive, negative), -1).to(direct)
    # Percept collections share the native boundary reader before closure.
    collections = {}
    if hasattr(owner, 'basic_percepts'):
        from PerceptCollections import read
        collections = read(owner, point)
        if collections:
            direct = torch.stack([collections.get(row, direct[i]) for i, row in enumerate(rows)])
    direct = direct * (native[:, None, None] == requested)[..., None]
    return direct, requested, collections


def _project(owner, point, order, where, when, *, lower, upper):
    from CodeMereology import CodeDomain
    if isinstance(owner, CodeDomain):
        return _project_codes(owner, point, where, when, lower, upper)
    rows = inventory(owner)
    if isinstance(point, int):
        # An identified concept illuminates its own seat; two nodes may have
        # identical codes and different connections.
        row = owner._concept_row_of(point)
        if row not in rows:
            raise KeyError(f'unknown concept identity {point}')
        direct = owner.similarity_codebook.W.new_zeros(len(rows), 1, 1, 2)
        direct[rows.index(row), 0, 0, 0] = 1
        requested = torch.tensor([[owner._row_order(row)]], device=direct.device)
        collections = {}
    else:
        direct, requested, collections = _point_seed(owner, rows, point, order)
    if lower:
        below = direct
        if rows and bool((requested > 0).any()):
            addresses = requested.new_tensor(rows)
            descended = project_parts(owner, direct, addresses)
            below = torch.where((requested > 0)[None, ..., None], descended, direct)
    if upper:
        above = close(owner, rows, direct)
    B, E = direct.shape[1:3]
    if where is None:
        where = torch.zeros(B, E, 2, device=direct.device, dtype=torch.long)
    if when is None:
        when = torch.zeros_like(where)
    # Raised seats can carry the same concept as its original seat. They
    # take part in closure above, but a published field has one entry per
    # identity. Use the declared percept boundary for a native collection.
    names = [owner.concept_id_at_row(row) for row in rows]
    groups = {}
    for index, name in enumerate(names):
        groups.setdefault(name, []).append(index)
    ids = torch.tensor(list(groups), device=direct.device, dtype=torch.long)

    def publish(evidence):
        if len(names) != len(groups):
            native_collection = {owner.concept_id_at_row(row): i for i, row in enumerate(rows)
                                 if row in collections}
            evidence = torch.stack([evidence[native_collection[name]] if name in native_collection
                                    else evidence[indices].amax(0) for name, indices in groups.items()])
        return ConceptualField(ids, evidence, where, when, None)

    if lower and upper:
        return publish(below), publish(above)
    if not lower and not upper:
        return publish(direct)
    return publish(below if lower else above)


def orders(owner, field, *, stream=None):
    """Orders represented by evidence, read from their allocated blocks."""
    ids = field.concept_ids
    if ids.ndim == 1:
        evidence = field.evidence if stream is None else field.evidence[:, stream]
        active = evidence.flatten(1).ne(0).any(-1)
    else:
        evidence = field.evidence.amax((-1, -2)).ne(0)
        ids, active = ((ids.flatten(), evidence.flatten()) if stream is None else
                       (ids[:, stream], evidence[:, stream]))
    rows = owner._concept_allocator.layer(0).concept_rows(ids[active])
    return tuple(sorted({owner._row_order(row) for row in rows.tolist() if row >= 0}))


def key(owner, field, *, order):
    """A centroid at the requested order; the complete field stays intact."""
    ids = field.concept_ids
    if ids.ndim != 1:
        raise ValueError('field key requires shared concept identities')
    rows = [owner._concept_row_of(int(cid)) if int(cid) >= 0 else None for cid in ids]
    valid = torch.tensor([row is not None and owner._row_order(row) == order for row in rows], device=ids.device)
    codes = owner.similarity_codebook.lookup_rows([0 if row is None else row for row in rows]).to(field.evidence)
    weights = field.evidence.amax(-1) * valid[:, None, None]
    mass = weights.sum(0)[...,None]
    value = torch.einsum('cbe,cd->bed', weights, codes)
    centroid = value / torch.where(mass > 0, mass, 1.)
    if bool(valid.any()):
        # Matmul and sum accumulate in different orders. Roundoff must not
        # take a convex combination beyond its input coordinates (notably
        # the exact membership rails consumed by the identity chart).
        centroid = centroid.clamp(codes[valid].amin(0), codes[valid].amax(0))
    return torch.where(mass > 0, centroid, 0.)


def structural_projection(domain, ids, evidence, *, downward):
    """Propagate each occurrence's lanes through licensed code inclusion."""
    from StructureRead import structural_witnesses
    mask = structural_witnesses(domain, ids, downward=downward)
    shape = (len(domain.ids), *evidence.shape[1:])
    if not len(ids):
        return evidence.new_zeros(shape)
    gate = mask.reshape(*mask.shape, *([1] * (evidence.ndim - 1)))
    return torch.where(gate, evidence[:, None], 0.).amax(0)

def _project_codes(domain, point, where, when, lower, upper):
    """Illuminate named seats of a frozen structural inventory in parallel."""
    ids = torch.as_tensor(point, device=domain.ids.device, dtype=torch.long)
    if ids.ndim > 2:
        raise ValueError('expected an identity or [stream, extent] identities')
    ids = ids.reshape(-1, 1) if ids.ndim < 2 else ids
    if where is None:
        where = ids.new_zeros(*ids.shape, 2)
    if when is None:
        when = torch.zeros_like(where)

    def publish(mask):
        evidence = mask.movedim(-1, 0).to(domain.native)
        return ConceptualField(domain.ids, torch.stack((evidence, torch.zeros_like(evidence)), -1),
                               where, when, None)

    from StructureRead import structural_witnesses
    if lower:
        below = publish(structural_witnesses(domain, ids, downward=True))
    if upper:
        above = publish(structural_witnesses(domain, ids, downward=False))
    if lower and upper:
        return below, above
    if lower or upper:
        return below if lower else above
    return publish(ids[..., None] == domain.ids)
