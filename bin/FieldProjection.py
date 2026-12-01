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
    compiling = torch.compiler.is_compiling()
    counts = torch.zeros(size + (1 if compiling else 0), active.shape[1], dtype=torch.int32, device=active.device)
    reached = counts.index_add(0, rows, active.int()).gt(0)
    reached = reached.index_fill(0, standing, True)
    if delayed is not None:
        reached = reached | counts.index_add(0, delayed[0], delayed[1].int()).gt(0)
    for _ in range(rounds):
        parents = counts.index_add(0, targets, reached.index_select(0, sources).int())
        reached = reached | parents.gt(0)
    return reached[:size] if compiling else reached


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
            seats.update((row, key[1] if isinstance(key, tuple) else key)
                         for row, key in layer._tensor_row_keys.items() if 0 <= row < size
                         and not (isinstance(key, tuple) and key[0] == layer.CONTINUES))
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


def close(owner, rows, evidence, percepts=None):
    from CandidateGrowth import read_streams
    return read_streams(owner, lambda: _close(owner, rows, evidence, percepts), axis=1)


def _close(owner, rows, evidence, percepts=None):
    """Read each definition once, in dependency order: each kind's entries,
    each on its column's for less against through its symbol's Not number,
    summed by the store's Sigma and stored as one signed value on two
    lanes. Where the
    basic percepts' lanes are given (``percepts``, ``(lanes [P, B, E, 2],
    rows [P])``), a definition's entry on a basic percept's row
    (``store.percept_entries``) reads that row's presence (its for lane; a
    basic percept has nothing against) by the entry's signed weight, with
    no Not, added to the same sum."""
    from Layers import NotLayer3, sigma_sums, signed_lanes
    from CandidateGrowth import visible_store
    store = visible_store(owner._concept_allocator.layer(0))
    positions = {int(row): i for i, row in enumerate(rows)}
    values, nots = store.values, store.nots
    definitions = {row: [] for row in positions}
    # The entries on concepts one step back (item 1.4): ``(source, index)``.
    delayed = {row: [] for row in positions}
    behind = store.delayed_of_column if store.__dict__.get('_delayed_columns') else None
    # Each member's weight in its symbol's Pi, where any symbol covers
    # another concept; otherwise every weight is one.
    table = store.symbol_table
    pi_weights = table.weights() if table.covered else None
    # The entries of a row that continues a concept are the concept's.
    heads = store.chain_heads('cpu').tolist() if store.continued else None
    entries = [(row if heads is None else heads[row], column, index) for (row, column), index in store._index.items()]
    entries = [entry for entry in entries if entry[0] in positions]
    if values is not None and entries:
        indices = torch.tensor([entry[2] for entry in entries], device=values.device)
        active = values.detach().index_select(0, indices).ne(0).tolist()
        for (row, column, index), enabled in zip(entries, active, strict=True):
            if enabled and behind is not None and behind(column) is not None:
                delayed[row].append((behind(column), index))
            elif enabled:
                sources = None if store.thing_of_column(column) is None else store.column_rows(column)
                definitions[row].append((sources, index))
    # Each basic percept's place among the lanes given.
    at = {} if percepts is None else {int(p): i for i, p in enumerate(percepts[1])}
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
            bound = [(at[percept], weight) for (target, percept), weight in store.percept_entries.items()
                     if target == row and weight and percept in at]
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
                        power = pi_weights[at_pi.clamp_min(0)].to(value)
                        item = (torch.stack(held).pow(power.reshape(-1, *([1] * value.ndim))).prod(0)
                                if held else torch.zeros_like(value))
                    operands.append(item)
                if delayed[row]:
                    # A concept one step back: its kept lanes in each stream.
                    sources = torch.tensor([source for source, _ in delayed[row]], device=value.device)
                    kept = owner.delayed_concepts(sources, value.shape[0], value.device).to(value)
                    operands.extend(kept[:, :, None].expand(-1, -1, value.shape[1], -1))
                    edges = edges + [(None, index) for _, index in delayed[row]]
                total = value.new_zeros(value.shape[:-1])
                if operands:
                    read = NotLayer3.difference(torch.stack(operands))
                    at = torch.tensor([index for _, index in edges], dtype=torch.long, device=values.device)
                    entry, degree = values.index_select(0, at).to(read), nots.index_select(0, at).to(read)
                    total = sigma_sums(entry, degree, torch.zeros(len(entry), dtype=torch.long, device=read.device),
                                       torch.arange(len(entry), device=read.device), read, 1)[0]
                if bound:
                    # A basic percept's row: its presence (its for lane; it
                    # has nothing against) by the signed weight, with no Not,
                    # as order zero reads it.
                    lanes = percepts[0].index_select(0, torch.tensor([i for i, _ in bound], device=percepts[0].device))
                    presence = lanes[..., 0].to(total)
                    weight = total.new_tensor([float(w) for _, w in bound]).reshape(-1, *([1] * total.ndim))
                    total = total + (weight * presence).sum(0)
                read = torch.tanh(total)
                # A row without direct evidence takes its definition. Direct
                # perceptual evidence and a definition are independent sources.
                value = torch.maximum(value, signed_lanes(read))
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


def stimulate(owner, point, *, order=0, where=None, when=None):
    """Candidate coverage on each lane, then upward definition closure."""
    if point.ndim == 2:
        point = point[:, None]
    if point.ndim != 3:
        raise ValueError('stimulate expects batch by reading by code')
    rows = inventory(owner)
    requested = torch.as_tensor(order, device=point.device, dtype=torch.long)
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
    if hasattr(owner, 'basic_percepts'):
        from PerceptCollections import read
        collections = read(owner, point)
        if collections:
            direct = torch.stack([collections.get(row, direct[i]) for i, row in enumerate(rows)])
    direct = direct * (native[:, None, None] == requested)[..., None]
    evidence = close(owner, rows, direct)
    B, E = point.shape[:2]
    if where is None:
        where = torch.zeros(B, E, 2, device=point.device, dtype=torch.long)
    if when is None:
        when = torch.zeros_like(where)
    ids = torch.tensor([owner.concept_id_at_row(row) for row in rows], device=point.device, dtype=torch.long)
    return ConceptualField(ids, evidence, where, when, None)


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
    return tuple(sorted({owner._row_order(row) for cid, live in zip(ids, active)
        if bool(live) and int(cid) >= 0 and (row := owner._concept_row_of(int(cid))) is not None}))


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
