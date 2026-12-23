"""Fixed-capacity publication of each stream's head at its own model tick."""
import torch


def publish(rows, ticks, heads):
    """Merge one head per stream, retaining the latest write at each coordinate.

    ``rows`` is sorted by tick, with all unused rows filled with -1. Storage
    and stream columns are reserved at the host boundary. Empty heads (-1 or
    0) leave previous writes intact. Ticks may differ between streams and may
    precede ticks already present in the index.
    """
    capacity, columns = rows.shape
    batch = len(heads)
    if not batch:
        return rows
    if columns < batch + 1:
        raise ValueError('sentence root index has no reserved stream columns')
    valid = (heads != -1) & (heads != 0)
    torch._assert_async((~valid | (ticks >= 0)).all(), 'a sentence root requires a nonnegative tick')
    if ticks.ndim == 0:
        # An ordinary sentence close has just one clock for the entire
        # batch. Insert one row or replace its occupied columns in place
        # in the result. No stream-by-stream expansion or sort.
        keys = rows[:, 0]
        active = valid.any()
        insert = active & ~(keys == ticks).any()
        at = ((keys >= 0) & (keys < ticks)).long().sum()
        torch._assert_async(~insert | (keys < 0).any(), 'sentence root index exceeds reserved tick capacity')
        positions = torch.arange(capacity, device=rows.device)
        source = positions - (insert & (positions > at)).long()
        shifted = rows.index_select(0, source)
        if not capacity:
            return shifted
        previous = rows.index_select(0, at.clamp_max(capacity - 1).reshape(1))[0]
        old = torch.where(insert, -1, previous[1:])
        values = torch.cat((ticks.reshape(1), torch.where(valid, heads, old[:batch]), old[batch:]))
        return torch.where((active & (positions == at))[:, None], values, shifted)

    # Sort tick keys alone. Each existing row has a unique tick and each
    # incoming write has a unique stream, even when their ticks coincide.
    ticks = ticks.expand_as(heads)
    top = torch.iinfo(rows.dtype).max
    keys = torch.cat((rows[:, 0], torch.where(valid, ticks, -1)))
    ordered, order = torch.where(keys >= 0, keys, top).sort(stable=True)
    live = ordered != top
    first = live & torch.cat((live.new_ones(1), ordered[1:] != ordered[:-1]))
    groups = first.long().cumsum(0) - 1
    torch._assert_async(first.sum() <= capacity, 'sentence root index exceeds reserved tick capacity')
    # Invert the permutation. The last row absorbs masked writes and is
    # discarded. This keeps the graph independent of occupied tick count.
    target = order.new_empty(order.shape).scatter(0, order, torch.where(live, groups, capacity))
    blank = keys.new_full((capacity + 1,), -1)
    merged = blank.scatter_reduce(0, target, keys, 'amax')
    source = blank.scatter_reduce(0, target[:capacity], torch.arange(capacity, device=rows.device), 'amax')
    prior = torch.cat((rows[:, 1:], rows.new_full((1, columns - 1), -1)))
    values = prior.index_select(0, torch.where(source >= 0, source, capacity))
    address = target[capacity:] * (columns - 1) + torch.arange(batch, device=rows.device)
    values = values.flatten().scatter(0, address, heads).view_as(values)
    return torch.cat((merged[:-1, None], values[:-1]), 1)
