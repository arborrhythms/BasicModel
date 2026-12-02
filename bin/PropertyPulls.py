"""WholeSpace observations used when a primitive property divides at reset."""
import torch
from torch import nn


def byte_counts(surface, spans):
    """Count byte occurrences per unit, including a masked byte inside a live unit."""
    lo, hi = spans.unbind(-1)
    batch, units = lo.shape
    ids = torch.arange(1, units + 1, device=surface.device).expand_as(lo)
    changes = surface.new_zeros((batch, surface.shape[1] + 1), dtype=torch.long)
    # The tiling is disjoint. A boundary can close one unit and open the
    # following unit at the same byte. Seat zero owns the uncovered bytes.
    changes.scatter_add_(1, lo, ids)
    changes.scatter_add_(1, hi, -ids)
    owner = changes[:, :-1].cumsum(1)
    address = owner * 256 + surface.long()
    counts = surface.new_zeros((batch, (units + 1) * 256), dtype=torch.int32)
    counts.scatter_add_(1, address, torch.ones_like(address, dtype=torch.int32))
    return counts.view(batch, units + 1, 256)[:, 1:]


class PropertyPulls(nn.Module):
    """Decayed displacement statistics per row, and per seat the sum over bytes.

    Every statistic follows one law with one rate, ``decay``: each
    observation of a row (one unit the row holds) first multiplies the
    row's past by ``1 - decay``, so an observation's share after ``n``
    later ones is ``(1 - decay)**n``, and a row not observed keeps its
    statistics as they are. With ``decay`` zero they are the plain ones.

    ``count[row]`` is the decayed number of observations: ``(1 - decay)``
    times itself plus one, tending to ``1 / decay``. ``moments[:, row]``
    holds the decayed mean of the displacements (as a float and the part of
    it the float rounds away) and their decayed variance about that mean,
    each updated per observation from the new count ``n``, with ``a = 1/n``
    and ``x - mean`` taken before the update::

        mean += a * (x - mean)
        var = (1 - a) * (var + a * (x - mean)**2)

    which is the mean and variance under the weights ``(1 - decay)**k`` of
    the observations ``k`` back, and the population mean and variance at
    ``decay`` zero. The variance is never a difference of large sums, so it
    keeps its digits when the mean is large next to the spread.

    ``byte_pulls[seat, b]`` is the decayed sum, over the observations of the
    row since it last started again, of the unit's count of byte ``b``
    times the unit's displacement from the row. A division sends a byte to
    the negative side when that sum, projected on the division's direction,
    is below zero.

    The displacement statistics are kept for every row; the byte sums by
    seat. With ``SEATS`` rows or fewer a row's seat is itself: an
    observation reads every row, and nothing of it is read back to the
    host. With more (a wide whole space has 65,536 rows) an observation
    reads only the rows some unit holds, at the cost of one read of how
    many those are, and a row takes a seat when it is observed: a free one,
    or else the seat of the row observed longest ago, which starts again
    from nothing (its count and its statistics, as at :meth:`reset_row`).
    An observation that holds more rows than there are seats observes the
    first ``SEATS`` of them.
    """
    SEATS = 1024

    def __init__(self, weights, decay):
        super().__init__()
        self.keep = 1. - float(decay)
        rows, width = weights.shape
        seats = min(rows, self.SEATS)
        bits = torch.int64 if weights.dtype == torch.float64 else torch.int32
        def column(name, shape, dtype):
            self.register_buffer(name, weights.new_zeros(shape, dtype=dtype), persistent=False)
        # The accumulators are held as the bits of their floats, so
        # model.half() and device moves keep their precision.
        # moments: the mean, the part of the mean its float rounds away, and
        # the variance.
        column('moments', (3, rows, width), bits)
        column('byte_pulls', (seats, 256, width), bits)
        column('tally', (rows,), bits)
        column('first', (rows,), torch.long)
        column('clock', (), torch.long)
        # Each row's seat for its byte sums: the row itself where every row
        # has one. Otherwise -1 until the row is observed, with the row on
        # each seat (-1 while it is free) and the clock at which the seat
        # was last observed (-1 while it never was).
        wide = seats < rows
        unseated = torch.full((seats,), -1, dtype=torch.long, device=weights.device) if wide else None
        self.register_buffer('seat_of', torch.full((rows,), -1, dtype=torch.long, device=weights.device) if wide
                             else torch.arange(rows, device=weights.device), persistent=False)
        self.register_buffer('row_of', unseated, persistent=False)
        self.register_buffer('seen', None if unseated is None else unseated.clone(), persistent=False)

    @property
    def precision(self):
        return torch.float64 if self.moments.dtype == torch.int64 else torch.float32

    @property
    def count(self):
        """The decayed number of observations per row, a float view of ``tally``."""
        return self.tally.view(self.precision)

    def seats(self, rows, now):
        """The seats of ``rows`` at the clock ``now``.

        ``rows`` are distinct, and no more of them than there are seats, so
        each without a seat is given one that no row of ``rows`` is on: the
        seats are taken longest unobserved first, the free ones before any.
        The row a seat is taken from, and the row that takes it, start again
        from nothing: count, displacement statistics and byte sums. Every operand
        keeps its shape, and nothing is read back to the host.
        """
        if self.row_of is None:
            return rows
        seat = self.seat_of[rows]
        new = seat < 0
        none = torch.full_like(seat, -1)
        # The seats observed now are the latest, so none of them is taken.
        self.seen.scatter_reduce_(0, seat.clamp_min(0), torch.where(new, none, now), reduce='amax')
        pick = torch.argsort(self.seen)[(new.cumsum(0) - 1).clamp_min(0)]
        before = self.row_of[pick]
        evicted = new & (before >= 0)
        # Distinct addresses: a row whose seat is taken is not among ``rows``.
        index = torch.where(evicted, before, rows)
        self.seat_of[index] = torch.where(evicted, none, self.seat_of[index])
        for at, started in ((index, evicted), (rows, new)):
            self.tally[at] = self.tally[at] * (~started).to(self.tally.dtype)
            sums = self.moments[:, at]
            self.moments[:, at] = sums * (~started)[None, :, None].to(sums.dtype)
        seat = torch.where(new, pick, seat)
        # The seats are distinct, so each taken seat is marked once. Its byte
        # sums are cleared in place: zero bits are a float zero.
        taken = torch.zeros_like(self.seen, dtype=torch.bool)
        taken[seat] = new
        self.byte_pulls.masked_fill_(taken[:, None, None], 0)
        self.seat_of[rows] = seat
        self.row_of[seat] = rows
        self.seen[seat] = now
        return seat

    @torch.no_grad()
    def observe(self, held, codes, weights, spellings):
        """Observe units in page and reading order, with all operands on device.

        ``spellings`` holds each unit's count of each byte, (units, 256).
        """
        units, rows = held.shape
        if not units or not rows:
            return
        if weights.dtype == torch.float64 and self.precision != torch.float64:
            for name in ('moments', 'byte_pulls', 'tally'):
                setattr(self, name, getattr(self, name).view(torch.float32).double().view(torch.int64))
        if self.row_of is None:
            # Every row has its own seat: all are read, as they stand.
            active, at = self.seat_of, slice(None)
        else:
            # Only the rows some unit holds are read or written: every other
            # row's statistics stand as they were.
            active = at = held.any(0).nonzero().flatten()[:self.byte_pulls.shape[0]]
            if not len(active):
                self.clock.add_(units)
                return
            held = held[:, active]
        seat = self.seats(active, self.clock + units)
        width = min(codes.shape[-1], weights.shape[-1])
        delta = (codes[:, None, :width].to(weights) - weights[None, at, :width]).to(self.precision)
        moment = self.moments.view(self.precision)
        mean, rest, var = moment[:, at, :width].unbind(0)
        n = self.count[at]
        unit = torch.arange(units, device=codes.device)
        first = torch.where(held, unit[:, None], units).amin(0)
        self.first[at] = torch.where((n == 0) & held.any(0), self.clock + first, self.first[at])
        self.clock.add_(units)
        # One unit at a time, in order: the step of each depends on the
        # count and mean its predecessors leave. The mean is held as a float
        # and the part of it the float rounds away: each step is added to
        # that part, and what the float sum ``mean + step`` rounds away,
        # ``step - (total - mean)`` (exact while the mean's exponent is at
        # least the step's), becomes the new part.
        for value, mask in zip(delta.unbind(), held.unbind()):
            grown = n * self.keep + 1
            a = grown.reciprocal()[:, None]
            gap = value - mean - rest
            step = rest + a * gap
            total = mean + step
            observed = mask[:, None]
            rest = torch.where(observed, step - (total - mean), rest)
            mean = torch.where(observed, total, mean)
            var = torch.where(observed, (1 - a) * (var + a * gap.square()), var)
            n = torch.where(mask, grown, n)
        moment[:, at, :width] = torch.stack((mean, rest, var))
        self.count[at] = n
        # Byte sums, as if the units came one at a time: with k units of a
        # row in this presentation, its sums are multiplied by keep**k and
        # its j-th unit enters times keep**(k - 1 - j). The per-unit factor
        # scales the held displacements, and one matrix product of
        # (256, units) byte counts with them (units, rows * width) sums
        # them, so nothing larger than the displacements and one
        # (rows, 256, width) product is built.
        prefix = held.T.cumsum(-1)
        amount = prefix[:, -1]
        later = (amount[:, None] - prefix).T.to(self.precision)
        factor = torch.pow(self.keep, later).masked_fill_(~held, 0)
        delta = delta.mul_(factor[..., None])
        product = spellings.to(self.precision).T @ delta.flatten(1)
        stored = self.byte_pulls.view(self.precision)
        # Only the seats observed now decay, each by its own row's k, in place.
        scale = stored.new_ones(stored.shape[0])
        scale[seat] = torch.pow(self.keep, amount.to(self.precision))
        stored.mul_(scale[:, None, None])
        stored[..., :width].index_add_(0, seat, product.view(256, len(seat), width).transpose(0, 1))

    RECORD = frozenset(('n', 'mean', 'var', 'bytes'))

    def restore_records(self, records):
        """Read WholeSpace row records in insertion order.

        A record holds what a row holds: ``n``, the decayed count; ``mean``
        and ``var``, the decayed mean and variance of the displacements,
        (width,); and ``bytes``, the byte sums, (256, width). A record in any
        other form is refused.
        """
        moments = self.moments.view(self.precision)
        stored = self.byte_pulls.view(self.precision)
        for row, record in records.items():
            if set(record) != self.RECORD:
                raise ValueError(
                    f'property row record {row} holds {sorted(record)}: '
                    f'a record holds n, mean, var and bytes')
            self.first[row] = self.clock
            self.clock.add_(1)
            # A row is seated before its statistics are written: taking a
            # seat starts a row again.
            seat = int(self.seats(self.seat_of.new_tensor([int(row)]), self.clock.clone())[0])
            self.count[row] = float(record['n'])
            mean = torch.as_tensor(record['mean']).to(moments)
            var = torch.as_tensor(record['var']).to(moments)
            width = mean.numel()
            # The record's mean is the held float; its remainder starts at zero.
            moments[:, row, :width].copy_(torch.stack((mean, torch.zeros_like(mean), var)))
            stored[seat, :, :width].copy_(record['bytes'])

    def mean(self, row):
        """The decayed mean displacement of ``row``: the float and its remainder."""
        held, rest = self.moments.view(self.precision)[:2, row]
        return held + rest

    def variance(self):
        """The decayed variance of the displacements, (rows, width)."""
        return self.moments.view(self.precision)[2]

    def pending(self, minimum, threshold=None):
        """At reset, offer eligible rows in their original insertion order."""
        live = self.count >= minimum
        if threshold is not None:
            live = live & ~(self.variance().amax(-1) < threshold)
        ordered = torch.argsort(self.first, stable=True)
        return ordered[live[ordered]].tolist()

    def reset_row(self, row):
        """Start ``row`` again: its count and every statistic of it go to zero."""
        self.tally[row] = 0
        self.moments[:, row].zero_()
        seat = int(self.seat_of[row])
        if seat >= 0:
            self.byte_pulls[seat].zero_()

    def split_bytes(self, row, direction):
        """Per byte, whether its sum projected on ``direction`` is below zero."""
        seat = int(self.seat_of[row])
        if seat < 0:
            # A row never observed has no byte sums and votes for no byte.
            return torch.zeros(256, dtype=torch.bool, device=self.byte_pulls.device)
        sums = self.byte_pulls.view(self.precision)[seat, :, :direction.shape[-1]]
        return sums @ direction.to(sums) < 0
