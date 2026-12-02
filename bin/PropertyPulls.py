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
    """Running displacement sums per row, and per seat the sum over bytes.

    ``byte_pulls[seat, b]`` is the sum, over every observation of a unit the
    row holds since the row last started again, of the unit's count of byte
    ``b`` times the unit's displacement from the row, each observation of
    the row first multiplying the row's byte sums by ``1 - decay``: an
    observation's share after ``n`` later ones is ``(1 - decay)**n``, and a
    row not observed keeps its sums as they are. A division sends a byte to
    the negative side when that sum, projected on the division's direction,
    is below zero.

    The displacement sums are kept for every row; the byte sums by seat.
    With ``SEATS`` rows or fewer a row's seat is itself: an observation reads
    every row, and nothing of it is read back to the host. With more (a wide
    whole space has 65,536 rows) an observation reads only the rows some unit
    holds, at the cost of one read of how many those are, and a row takes a
    seat when it is observed: a free one, or else the seat of the row
    observed longest ago, which starts again from nothing (its count and its
    sums, as at :meth:`reset_row`). An observation that holds more rows than
    there are seats observes the first ``SEATS`` of them.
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
        # Preserve the accumulator precision across model.half() and device moves.
        column('moments', (2, rows, width), bits)
        column('byte_pulls', (seats, 256, width), bits)
        column('count', (rows,), torch.long)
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

    def seats(self, rows, now):
        """The seats of ``rows`` at the clock ``now``.

        ``rows`` are distinct, and no more of them than there are seats, so
        each without a seat is given one that no row of ``rows`` is on: the
        seats are taken longest unobserved first, the free ones before any.
        The row a seat is taken from, and the row that takes it, start again
        from nothing: count, displacement sums and byte sums. Every operand
        keeps its shape, and nothing is read back to the host.
        """
        if self.row_of is None:
            return rows
        seat = self.seat_of[rows]
        new = seat < 0
        none, zero = torch.full_like(seat, -1), torch.zeros_like(seat)
        # The seats observed now are the latest, so none of them is taken.
        self.seen.scatter_reduce_(0, seat.clamp_min(0), torch.where(new, none, now), reduce='amax')
        pick = torch.argsort(self.seen)[(new.cumsum(0) - 1).clamp_min(0)]
        before = self.row_of[pick]
        evicted = new & (before >= 0)
        # Distinct addresses: a row whose seat is taken is not among ``rows``.
        index = torch.where(evicted, before, rows)
        self.seat_of[index] = torch.where(evicted, none, self.seat_of[index])
        for at, started in ((index, evicted), (rows, new)):
            self.count[at] = torch.where(started, zero, self.count[at])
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
            self.moments = self.moments.view(torch.float32).double().view(torch.int64)
            self.byte_pulls = self.byte_pulls.view(torch.float32).double().view(torch.int64)
        if self.row_of is None:
            # Every row has its own seat: all are read, as they stand.
            active, at = self.seat_of, slice(None)
        else:
            # Only the rows some unit holds are read or written: every other
            # row's sums stand as they were.
            active = at = held.any(0).nonzero().flatten()[:self.byte_pulls.shape[0]]
            if not len(active):
                self.clock.add_(units)
                return
            held = held[:, active]
        seat = self.seats(active, self.clock + units)
        width = min(codes.shape[-1], weights.shape[-1])
        delta = codes[:, None, :width].to(weights) - weights[None, at, :width]
        moment = self.moments.view(self.precision)
        total, square = moment[:, at, :width].unbind(0)
        # The split threshold reads float sums accumulated in observation order.
        for value, mask in zip(delta.unbind(), held.unbind()):
            total = torch.where(mask[:, None], total + value, total)
            square = torch.where(mask[:, None], square + value.square(), square)
        moment[:, at, :width] = torch.stack((total, square))
        prefix = held.T.cumsum(-1)
        amount = prefix[:, -1]
        unit = torch.arange(units, device=codes.device)
        first = torch.where(held, unit[:, None], units).amin(0)
        count = self.count[at]
        self.first[at] = torch.where((count == 0) & (amount > 0), self.clock + first, self.first[at])
        self.clock.add_(units)
        self.count[at] = count + amount
        # Byte sums, as if the units came one at a time: with k units of a
        # row in this presentation, its sums are multiplied by keep**k and
        # its j-th unit (from zero) enters times keep**(k - 1 - j). The
        # per-unit factor scales the held displacements, and one matrix
        # product of (256, units) byte counts with them (units, rows * width)
        # sums them, so nothing larger than the displacements and one
        # (rows, 256, width) product is built.
        later = (amount[:, None] - prefix).T.to(self.precision)
        factor = torch.pow(self.keep, later).masked_fill_(~held, 0)
        delta = delta.to(self.precision).mul_(factor[..., None])
        product = spellings.to(self.precision).T @ delta.flatten(1)
        stored = self.byte_pulls.view(self.precision)
        # Only the seats observed now decay, each by its own row's k, in place.
        scale = stored.new_ones(stored.shape[0])
        scale[seat] = torch.pow(self.keep, amount.to(self.precision))
        stored.mul_(scale[:, None, None])
        stored[..., :width].index_add_(0, seat, product.view(256, len(seat), width).transpose(0, 1))

    def restore_records(self, records):
        """Read WholeSpace row records in insertion order.

        A record holds ``n``, the displacement sums ``sum`` and ``sq`` and
        the byte sums ``bytes``, (256, width).
        """
        moments = self.moments.view(self.precision)
        stored = self.byte_pulls.view(self.precision)
        for row, record in records.items():
            if 'bytes' not in record:
                raise ValueError(
                    f'property row record {row} holds no byte sums: a record has n, sum, sq and bytes')
            self.first[row] = self.clock
            self.clock.add_(1)
            # A row is seated before its sums are written: taking a seat
            # starts a row again.
            seat = int(self.seats(self.seat_of.new_tensor([int(row)]), self.clock.clone())[0])
            self.count[row] = int(record['n'])
            width = record['sum'].numel()
            moments[:, row, :width].copy_(torch.stack((record['sum'], record['sq'])))
            stored[seat, :, :width].copy_(record['bytes'])

    def pending(self, minimum, threshold=None):
        """At reset, offer eligible rows in their original insertion order."""
        live = self.count >= minimum
        if threshold is not None:
            total, squared = self.moments.view(self.precision).unbind(0)
            n = self.count.clamp_min(1)[:, None]
            variance = squared / n - (total / n).square()
            live = live & ~(variance.amax(-1) < threshold)
        ordered = torch.argsort(self.first, stable=True)
        return ordered[live[ordered]].tolist()

    def reset_row(self, row):
        """Start ``row`` again: its count and every sum of it go to zero."""
        self.count[row] = 0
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
