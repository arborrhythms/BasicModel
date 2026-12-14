"""Pre-migration definition reader used only for equality checks."""
import torch


def _reference_close(owner, rows, evidence, percepts=None, *, geometric=False, present_only=False):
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
