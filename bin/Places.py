"""A bounded register of sensory places on the first Pi.

Each occupied bracket contributes to the cone at its where address.
The cone retains common parts and the least enclosing whole. The Pi
row reads only where and when. It has no associated concept by default.
"""
import torch


def readings(bank, *, audit=None):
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
    if audit is not None:
        from architecture import WHERE_WIRES
        audit(span=span, bracket=bank.where, has=has, first_match=at,
              muxed_slice=bank.table[..., bank.width:bank.width + 2 * WHERE_WIRES],
              unflatten_select=where_of(bank.table, bank.width)[..., 0],
              where_columns=columns, gathered_wires=wires)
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


def _meet_tensor(owner, basic, c, has, what, *, visits=False, audit=None):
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
    if visits:
        # The inverse can already read newly admitted rows. Keep the precise
        # prefix at every visit, even when two observations round to one
        # address. No content or feature vectors go into the report.
        positions = torch.arange(N, device=c.device)
        prior = torch.where(matches_prev, positions[None], -1).amax(1)
        parent = torch.where(has_prev, prior, positions)
        wires = obs[:, :2 * width]
        initial = storage.index_select(0, safe_seat)[:, :2 * width]
        wires = torch.where(has_existing[:, None], torch.minimum(wires, initial), wires)
        prefixes = cone_prefixes(wires, parent, 2 * width, (N - 1).bit_length())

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
    if audit is not None:
        audit(input_wires=c, rounded_keys=qkeys, prior_count=used, prior_keys=keys_buf,
              prior_wires=storage, existing=has_existing, duplicate=has_prev, novel=novel,
              assigned=seat, accepted=valid_seat, observed_parts=obs_parts,
              scatter_min=new_parts, scatter_max=new_wholes)
    storage.copy_(updated)
    # Deterministic new-seat key write without scatter_ races on duplicate or inactive rows.
    slot_match = (safe_seat[:, None] == torch.arange(M, device=c.device)[None, :]) & is_new_seat[:, None]
    has_write = slot_match.any(0)
    write_src = slot_match.long().argmax(0)
    next_keys = torch.where(has_write[:, None], qkeys.index_select(0, write_src), keys_buf)
    if audit is not None:
        audit(write_mask=has_write, write_source=write_src, selected_keys=next_keys)
    keys_buf.copy_(next_keys)
    basic._place_cone_used.add_(novel.long().sum().clamp_max((M - used).clamp_min(0)))
    if visits:
        return prefixes, qkeys, torch.where(valid_seat, seat, -1)
    return []


def sentence_rows(basic, rows, delivery):
    """Intersect known text places with the ring's delivered brackets.

    Keep unlocated and pre-index checkpoint rows. The caller still expands
    conjunction dependencies and keeps global physical addresses unchanged.
    """
    lanes = getattr(delivery, '_sentence_slots', None)
    tile = getattr(delivery, '_unit_span_fn', None)
    addresses = getattr(getattr(basic, 'place_rows', None), 'brackets', None)
    if not lanes or not addresses:
        return rows
    if tile is None:
        from Meronomy import percept_spans as tile
    pitch = 1 + max((len(s) for lane in lanes for s in lane), default=0)
    spans = {(i * pitch + lo, i * pitch + hi)
             for lane in lanes for i, text in enumerate(lane)
             for lo, hi in tile(text.encode('ascii', 'replace'))}
    return [r for r in rows if r not in addresses or not spans.isdisjoint(addresses[r])]


def meet(owner, bank, *, promoted=None, text=False):
    """Read the bank into the bounded table of place cones."""
    basic = getattr(owner, 'basic_percepts', None)
    if basic is None or bank.registry is None or not bank.token.numel():
        return []
    c, has, what = readings(bank)
    if not has.numel():
        return []
    if torch.compiler.is_compiling():
        return _meet_tensor(owner, basic, c, has, what)
    from BreakPacket import current
    packet = current()
    made = [] if packet is not None else sync_compiled_places(owner, promoted=promoted)
    prefixes, qkeys, seats = _meet_tensor(owner, basic, c, has, what, visits=True)
    width = c.shape[-1]
    plus, minus = prefixes.split(width, 1)
    options = {} if promoted is None else dict(promoted=set(promoted))

    # The cone address and the first-Pi definition have different rounding
    # rules. Preserve the binary32 prefix for Python decimal key rounding.
    # Only structural addresses travel at the break. The weight initializer
    # reads the device prefix itself, never a reconstructed host vector.
    import struct
    keys = torch.cat((seats[:, None], qkeys, prefixes.contiguous().view(torch.int32).long()), 1)
    if text:
        keys = torch.cat((keys, bank.where.reshape(-1, 2).long()), 1)
    stride = keys.shape[1]
    bits = struct.Struct('=' + str(2 * width) + 'i')
    values = struct.Struct('=' + str(2 * width) + 'f')

    def publish(data):
        registry = basic._place_cone_rows
        for visit, offset in enumerate(range(0, len(data), stride)):
            seat = data[offset]
            if seat < 0:
                continue
            start = offset + 1
            if seat == len(registry):
                registry[_host_key(data[start:start + width])] = seat
            point = values.unpack(bits.pack(*data[start + width:start + 3 * width]))
            key = ('place', tuple(round(v, 6) for v in point[:width]),
                   tuple(round(v, 6) for v in point[width:]), ())
            row = admit(owner, plus[visit], minus[visit], key=key, **options)
            if row is not None:
                if text:
                    basic.place_rows.brackets.setdefault(row, set()).add(tuple(data[offset+stride-2:offset+stride]))
                made.append(row)

    if packet is None:
        publish(keys.flatten().tolist())
    else:
        packet.report_place_keys(keys, publish)
    return made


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


def motor_rows(basic, stamps, registry, *, intensity=False):
    """Reserve the same first-Pi definitions as meet, without claiming a visit.

    Compute their learned dorsal responses at the fixed stamps once per
    opening. Only a powered column can supply evidence or publish a visit.
    """
    from BasicPercepts import place_factor_by_axis
    plus = stamps.detach().float()
    minus = 1. - plus
    # Recreate structural keys on the host from the same integer grid.
    # No device read or accelerator synchronization at brick opening.
    addresses = registry.motor_addresses(len(stamps), intensity=intensity)
    table = torch.tensor(registry._box_rows, device='cpu')
    corner = registry.encoding.encode_place(registry.place(addresses, table=table)).float()
    wires = torch.cat((corner, corner), -1)
    keys = definition_keys(wires, 1. - wires, None)
    rows = []
    for i, key in enumerate(keys):
        try:
            row = basic.reserve_place(plus[i], minus[i], key=key)
            # A motor place cannot be a bracket of the delivered text.
            basic.place_rows.brackets.setdefault(row, set())
            rows.append(row)
        except OverflowError:
            rows.append(-1)
    ids = torch.tensor(rows, device=plus.device, dtype=torch.long)
    entries, _ = basic._entries(ids.clamp_min(0), plus)
    lanes = torch.stack((plus, minus), -1)
    # Each stamp reads its own place row, not a sensory occurrence.
    response = place_factor_by_axis(lanes[None], entries).squeeze(1).diagonal()
    return ids, response.masked_fill(ids < 0, 0.).clamp(0., 1.)


def observe_motor(basic, rows, power):
    """Publish only actual visits at the same break as the sensory cones."""
    from BreakPacket import current
    def publish(data):
        for row, count in zip(data[::2], data[1::2]):
            if row >= 0 and count:
                basic.observe(row, count=count)
    counts = (power.reshape(-1, len(rows)) > 0).long().sum(0)
    report = torch.stack((rows, counts), 1)
    packet = current()
    if packet is None:
        publish(report.flatten().tolist())
    else:
        packet.report_place_keys(report, publish)
