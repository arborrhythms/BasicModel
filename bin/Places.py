"""A bounded register of sensory places on the first Pi.

Each occupied bracket contributes to the cone at its where address.
The cone retains common parts and the least enclosing whole. The Pi
row reads only where and when. It has no associated concept by default.
"""
import torch


def readings(bank):
    """The where wires of each reading's bracket ``[B, readings, width]``,
    whether the reading has one, and its code on the what columns ``[B,
    readings, what]``."""
    span = bank.span
    same = ((span[:, None, :, 0] == bank.where[..., :1]) & (span[:, None, :, 1] == bank.where[..., 1:])
            & (span[:, None, :, 1] > span[:, None, :, 0]))                       # [B, K, O]
    has = same.any(-1)
    # A reading with no occurrence (and a bank with none) reads a row of
    # nothing, one past the occurrences.
    O = same.shape[-1]
    at = torch.where(has, torch.nn.functional.pad(same, (0, 1)).int().argmax(-1), O)
    from BasicPercepts import what_of, where_of
    columns = torch.nn.functional.pad(where_of(bank.table, bank.width)[..., 0], (0, 0, 0, 1))
    wires = columns.gather(1, at[..., None].expand(-1, -1, columns.shape[-1]))
    what = torch.nn.functional.pad(what_of(bank.table, bank.width), (0, 0, 0, 1))
    what = what.gather(1, at[..., None].expand(-1, -1, what.shape[-1]))
    return wires, has, what


def cone_prefixes(points, predecessors, parts_end, rounds):
    """Meet the observations of each place through the current visit, in parallel."""
    for _ in range(rounds):
        before = points.index_select(0, predecessors)
        points = torch.cat((torch.minimum(points[:, :parts_end], before[:, :parts_end]),
                            torch.maximum(points[:, parts_end:], before[:, parts_end:])), 1)
        predecessors = predecessors.index_select(0, predecessors)
    return points


def definition_keys(plus, minus, what):
    """Existing Pi address keys for the integer membership and rounded where wires."""
    width = plus.shape[-1]
    columns = (plus, minus) if what is None else (plus, minus, what.ne(0))
    return [('place', tuple(round(v, 6) for v in row[:width]),
             tuple(round(v, 6) for v in row[width:2*width]),
             tuple(i for i, live in enumerate(row[2*width:]) if live))
            for row in torch.cat(columns, -1).tolist()]


def _quantize_keys(c):
    """Canonical binary32 where-wire key rows, ``[*, width]`` int64 at 1e-6."""
    return torch.round(c.detach().float() * 1e6).to(torch.int64)


def _host_key(qrow):
    """Host tuple key derived from a quantized int64 row of ``_quantize_keys``."""
    return tuple(int(v) / 1e6 for v in qrow)


def sync_compiled_places(owner, *, promoted=None):
    """Expose new native place rows from the compiled cone table."""
    basic = getattr(owner, 'basic_percepts', None)
    if basic is None or not hasattr(basic, '_place_cone_used'):
        return []
    registry = basic._place_cone_rows
    start = len(registry)
    used = min(int(basic._place_cone_used), len(basic._place_cone_keys))
    if used <= start:
        return []
    for seat, wires in enumerate(basic._place_cone_keys[start:used].tolist(), start):
        registry[_host_key(wires)] = seat
    from BasicPercepts import WHERE_WIRES
    points = basic._place_cone_bits.view(torch.float32)[start:used]
    plus, minus, _ = points.split((WHERE_WIRES, WHERE_WIRES, basic.width), -1)
    return _publish_places(owner, plus, minus, promoted)


def _publish_places(owner, plus, minus, promoted):
    """A native place row can participate in the Pi without a named concept."""
    made = []
    for i, key in enumerate(definition_keys(plus, minus, None)):
        options = {} if promoted is None else dict(promoted=promoted)
        row = admit(owner, plus[i], minus[i], key=key, **options)
        if row is not None:
            made.append(row)
    return made


def _meet_tensor(owner, basic, c, has, what):
    """Compiled fullgraph tensor update of pre-allocated place-cone buffers."""
    B, K, width = c.shape
    iw = int(basic.identity_width)
    c = c.detach().float()
    N = B * K
    live = has.reshape(N)
    qkeys = _quantize_keys(c).reshape(N, width)
    keys_buf = basic._place_cone_keys
    M = keys_buf.shape[0]
    used = basic._place_cone_used
    used_mask = torch.arange(M, device=c.device) < used
    matches_existing = (
        (qkeys[:, None, :] == keys_buf[None, :, :]).all(-1) & used_mask[None, :] & live[:, None])
    has_existing = matches_existing.any(-1)
    existing_row = matches_existing.long().argmax(-1)
    tri = torch.tril(torch.ones(N, N, dtype=torch.bool, device=c.device), diagonal=-1)
    matches_prev = (qkeys[:, None, :] == qkeys[None, :, :]).all(-1) & tri & (live[:, None] & live[None, :])
    has_prev = matches_prev.any(-1)
    novel = live & ~has_existing & ~has_prev
    novel_seat = used + novel.long().cumsum(0) - 1
    first_idx = torch.where(matches_prev, torch.arange(N, device=c.device)[None, :], N).amin(-1)
    first_novel_seat = novel_seat.gather(0, first_idx.clamp(0, max(0, N - 1)))
    seat = torch.where(has_existing, existing_row, torch.where(has_prev, first_novel_seat, novel_seat))
    valid_seat = live & (seat < M)
    safe_seat = seat.clamp(0, M - 1)
    obs = torch.cat((c, 1 - c, what.detach().float()), -1).reshape(N, -1)
    split = 2 * width + iw
    storage = basic._place_cone_bits.view(torch.float32)
    cur_parts = storage[:, :split].clone()
    cur_wholes = storage[:, split:].clone()
    is_new_seat = valid_seat & ~has_existing
    ones = torch.ones_like(cur_parts)
    init_parts = torch.where(
        (torch.arange(M, device=c.device) < used)[:, None], cur_parts, ones)
    zeros = torch.zeros_like(cur_wholes)
    init_wholes = torch.where(
        (torch.arange(M, device=c.device) < used)[:, None], cur_wholes, zeros)
    obs_parts = torch.where(valid_seat[:, None], obs[:, :split], 1.0)
    obs_wholes = torch.where(valid_seat[:, None], obs[:, split:], 0.0)
    new_parts = init_parts.scatter_reduce(0, safe_seat[:, None].expand(-1, split), obs_parts, reduce='amin', include_self=True)
    new_wholes = init_wholes.scatter_reduce(
        0, safe_seat[:, None].expand(-1, obs.shape[1] - split), obs_wholes, reduce='amax', include_self=True)
    updated = torch.cat((new_parts, new_wholes), -1)
    storage.copy_(updated)
    # Deterministic new-seat key write without scatter_ races on duplicate or inactive rows.
    slot_match = (safe_seat[:, None] == torch.arange(M, device=c.device)[None, :]) & is_new_seat[:, None]
    has_write = slot_match.any(0)
    write_src = slot_match.long().argmax(0)
    keys_buf.copy_(torch.where(has_write[:, None], qkeys.index_select(0, write_src), keys_buf))
    basic._place_cone_used.add_(novel.long().sum().clamp_max((M - used).clamp_min(0)))
    return []


def meet(owner, bank, *, promoted=None):
    """Read the bank into the bounded table of place cones."""
    basic = getattr(owner, 'basic_percepts', None)
    if basic is None or bank.registry is None or not bank.token.shape[1]:
        return []
    c, has, what = readings(bank)
    if torch.compiler.is_compiling():
        return _meet_tensor(owner, basic, c, has, what)
    promoted = None if promoted is None else set(promoted)
    made = sync_compiled_places(owner, promoted=promoted)
    iw = bank.identity_width
    c = c.detach().float()
    width, readings_per_page = c.shape[-1], c.shape[1]
    # Both host and compiled paths share the same quantized int64 key table.
    qrows = _quantize_keys(c).tolist()
    has_rows = has.tolist()
    visits, positions, prior_rows, predecessors = [], [], [], []
    last, depth = {}, {}
    room = len(basic._place_cone_keys) - len(basic._place_cone_rows)
    for b, (occ_row, qpage) in enumerate(zip(has_rows, qrows)):
        for k, (occupied, wires) in enumerate(zip(occ_row, qpage)):
            if not occupied:
                continue
            key = _host_key(wires)
            at = len(visits)
            if key in last:
                before = last[key]
            elif key in basic._place_cone_rows:
                prior_rows.append(basic._place_cone_rows[key])
                before = -len(prior_rows)
            elif room > 0:
                room -= 1
                before = at
            else:
                # The original occurrence still carries its where wires.
                continue
            depth[key] = depth.get(key, 0) + int(before != at)
            predecessors.append(before)
            visits.append((b, key))
            positions.append(b * readings_per_page + k)
            last[key] = at
    if not visits:
        return made

    registry = basic._place_cone_rows
    for key in last:
        if key not in registry:
            registry[key] = len(registry)
    storage = basic.place_cone_storage(len(registry))
    if registry:
        keys_t = basic._place_cone_keys
        keys_ver = None if torch.compiler.is_compiling() or keys_t.is_inference() else getattr(keys_t, '_version', None)
        keys_state = basic.__dict__.get('_place_cone_keys_state')
        cur_base = (id(keys_t), keys_ver, c.device)
        if keys_state is not None and keys_state[:3] == cur_base and keys_ver is not None:
            prev_uploaded = keys_state[3]
        else:
            prev_uploaded = 0
        total_reg = len(registry)
        if total_reg > prev_uploaded:
            new_items = list(registry.items())[prev_uploaded:]
            row_ids = [seat for _k, seat in new_items]
            key_rows = torch.tensor([[round(v * 1e6) for v in k] for k, _s in new_items],
                                    dtype=torch.int64, device=c.device)
            keys_t.index_copy_(0, key_rows.new_tensor(row_ids), key_rows)
            basic._place_cone_used.fill_(total_reg)
        new_ver = None if torch.compiler.is_compiling() or keys_t.is_inference() else getattr(keys_t, '_version', None)
        basic.__dict__['_place_cone_keys_state'] = (id(keys_t), new_ver, c.device, total_reg)
    observations = torch.cat((c, 1 - c, what.detach().float()), -1).flatten(0, 1)
    seats = torch.tensor(positions, dtype=torch.long, device=c.device)
    points = observations.index_select(0, seats)
    if prior_rows:
        points = torch.cat((points, storage.index_select(0, seats.new_tensor(prior_rows))), 0)
    parents = seats.new_tensor([len(visits) - 1 - p if p < 0 else p for p in predecessors]
                               + list(range(len(visits), len(points))))
    points = cone_prefixes(points, parents, 2 * width + iw, max(depth.values()).bit_length())
    storage.index_copy_(0, seats.new_tensor([registry[key] for key in last]),
                        points.index_select(0, seats.new_tensor(list(last.values()))))
    # Each occurrence sees only its own prefix, even on a repeated address.
    plus, minus, _ = points[:len(visits)].split((width, width, basic.width), -1)
    return made + _publish_places(owner, plus, minus, promoted)


def admit(owner, plus, minus, *, key=None, promoted=None):
    """Reserve only a first-Pi sensory row, within the native capacity."""
    basic = owner.basic_percepts
    try:
        row = basic.reserve_place(plus, minus, key=key)
    except OverflowError:
        return None
    return basic.observe(row)


def register_percepts(basic, percepts):
    """Expose each observed native value or shape to the common Pi reader."""
    rows, counts = percepts.unique(return_counts=True)
    for row, count in zip(rows.tolist(), counts.tolist(), strict=True):
        if row >= 0:
            basic.observe(row, count=count)
