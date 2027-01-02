"""Shape-polymorphic tensor programs for the native training boundary.

These programs run on the tensors' existing device. Keep RNG, Python object
ownership and the decision to publish outside the scripted regions.
"""
from typing import List, Optional

import torch

script = torch.jit.script


@script
def parents(names: torch.Tensor, refs: torch.Tensor, live: torch.Tensor, fallback: torch.Tensor):
    """Resolve both ends by durable name. The last live edge wins as in row order."""
    if names.numel() == 0 or refs.numel() == 0:
        return fallback
    keys, order = names.sort()
    ix = torch.searchsorted(keys, refs).clamp_max(len(names) - 1)
    valid = live & (keys[ix] == refs).all(1)
    seats = order[ix]
    handles = torch.arange(len(refs), device=refs.device)
    last = torch.full_like(names, -1).scatter_reduce(
        0, seats[:, 0], torch.where(valid, handles, -1), 'amax')
    return torch.where(last >= 0, seats[last.clamp_min(0), 1], fallback)


@script
def finite(values: List[torch.Tensor]):
    checks = [value.isfinite().all() for value in values]
    return torch.stack(checks).all()


@script
def publish(destinations: List[torch.Tensor], proposals: List[torch.Tensor]):
    for i in range(len(destinations)):
        destinations[i].copy_(proposals[i])


@script
def lanes(values: List[torch.Tensor], selected: torch.Tensor, fills: List[int]):
    result = torch.jit.annotate(List[torch.Tensor], [])
    for i in range(len(values)):
        x = values[i]
        mask = selected.reshape(selected.shape + [1] * (x.dim() - selected.dim()))
        if fills[i] == -2:  # ClauseScope's unbound referent
            blank = -(torch.arange(x.size(-1), device=x.device) == 1).long()
            result.append(torch.where(mask, blank, x))
        else:
            result.append(torch.where(mask, fills[i], x))
    return result


@script
def tally(rows: torch.Tensor):
    """Count equal length-prefixed bytes, ignoring trailing padding.

    Sort by exact 7-byte keys, then scatter each run's count back to the
    first witness. Fixed space linear in the number of observations.
    """
    n = len(rows)
    if n == 0:
        return rows.new_zeros((0,), dtype=torch.long)
    pos = torch.arange(n, device=rows.device)
    offsets = torch.arange(rows.size(1), device=rows.device)
    raw = torch.where(offsets[None] <= rows[:, :1], rows.long(), 0)
    order = pos
    for start in range(1, rows.size(1), 7):
        chunk = raw[:, start:start + 7]
        shifts = torch.arange(chunk.size(1), device=rows.device) * 8
        key = (chunk << shifts).sum(1)
        order = order[torch.argsort(key[order], stable=True)]
    order = order[torch.argsort(raw[order, 0], stable=True)]
    sorted_rows = raw[order]
    change = (sorted_rows != sorted_rows.roll(1, 0)).any(1) | (pos == 0)
    group = change.long().cumsum(0) - 1
    counts = torch.zeros_like(pos).scatter_add(0, group, (sorted_rows[:, 0] > 0).long())
    return torch.zeros_like(pos).scatter(0, order, torch.where(change, counts[group], 0))


@script
def decode(ids: torch.Tensor, values: torch.Tensor, at: torch.Tensor, width: int,
           said_at: Optional[torch.Tensor], said_in: Optional[torch.Tensor],
           said_ids: Optional[torch.Tensor]):
    """Strongest reconstruction per place, retaining the decoder's tie order."""
    batch = len(ids)
    strength = values.new_zeros((batch, width)).scatter_reduce(1, at, values, 'amax')
    live = (values == strength.gather(1, at)) & (values > 0)
    selected = ids.new_zeros((batch, width)).scatter(
        1, torch.where(live, at, width - 1), torch.where(live, ids.clamp_min(0), 0))
    if said_at is not None and said_in is not None and said_ids is not None:
        strength = strength.scatter_reduce(1, said_at, said_in.to(strength), 'amax')
        selected = selected.scatter(1, torch.where(said_in, said_at, width - 1),
                                    torch.where(said_in, said_ids.clamp_min(0),
                                                selected.gather(1, torch.full_like(said_at, width - 1))))
    return selected, strength


def pack(columns):
    """Bit-preserving transfer slab with aligned views, including empty columns."""
    parts = []
    layout = []
    for x in columns:
        flat = x.detach().contiguous().reshape(-1)
        # A singleton column is contiguous even with a non-unit stride.
        # Reinterpreting its bytes requires an explicit unit stride.
        if flat.stride(0) != 1:
            flat = flat.as_strided(flat.shape, (1,))
        raw = flat.view(torch.uint8)
        layout.append((x.dtype, x.shape, raw.numel()))
        parts.append(raw)
        if raw.numel() % 8:
            parts.append(raw.new_zeros(8 - raw.numel() % 8))
    return torch.cat(parts).view(torch.long), layout


def unpack(slab, layout):
    raw = slab.view(torch.uint8)
    offset = 0
    result = []
    for dtype, shape, size in layout:
        result.append(raw[offset:offset + size].view(dtype).reshape(shape))
        offset += (size + 7) // 8 * 8
    return result


def stage(model, packet):
    """Attach final witnesses before the local step closes the packet."""
    from MemoryCache import IdeaCache
    if hasattr(model, '_concept_owner'):
        cache = getattr(model._concept_owner().mtm, 'idea_cache', None)
        if isinstance(cache, IdeaCache) and cache.open:
            cache.stage_break(packet)
    ps = getattr(model, 'perceptualSpace', None)
    store = getattr(ps, 'percept_store', None)
    batches = getattr(store, '_form_batches', None)
    if not batches:
        return
    # Remove trial witnesses now so rejection cannot replay them.
    witnesses = tuple(batches)
    batches.clear()
    last = getattr(ps, '_last_brick_unit_tensor', None)
    for rows in witnesses:
        roots = getattr(rows, '_observed_roots', None)
        hot = None
        cold = rows
        if roots is not None:
            seats = roots.clamp_min(0).long()
            known = ((roots >= 0) & (rows[:, 0] > 0) & (ps.form_word_rows[seats] >= 0)
                     & (ps.form_links.count[seats] >= ps.form_links.threshold))
            hot = torch.where(known, seats, -1)
            cold = rows.masked_fill(known[:, None], 0)
        counts = tally(cold)
        # Retain lane positions for the cold word's delay witnesses. Sending
        # lengths separately keeps the spelling bytes lossless at width 256.
        def accepted(fields, rows=rows, hot=hot):
            if hot is not None:
                ps.__dict__.setdefault('_accepted_form_roots', []).append(hot)
                ps.__dict__.setdefault('_accepted_host_roots', []).append(fields[3])
            frequency, lengths, spelling = fields[:3]
            for i in frequency.nonzero().flatten().tolist():
                raw = bytes(spelling[i, :int(lengths[i])].tolist())
                store._form_hits[raw] = store._form_hits.get(raw, 0) + int(frequency[i])
            if last is not None and last[-1] is rows and getattr(ps, '_last_brick_unit_tensor', None) is last:
                ps._last_brick_unit_tensor = (*last[:-1], torch.cat((lengths[:, None], spelling.long()), 1))

        columns = [counts, cold[:, 0], cold[:, 1:].byte()]
        if hot is not None:
            columns.append(hot)
        packet.report_tensors(columns, accepted)
