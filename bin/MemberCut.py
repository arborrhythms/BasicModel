"""A code per member percept, and per property two centroids that divide its members.

Each property row divides its members in two by two centroids that compete
for the points of the units it holds: at each unit, the centroid nearer the
point takes it and is drawn toward it. The points are taken less the row's
running mean, so the two centroids are reflections of each other through
the origin; one is stored and the other is its negative, and the plane that
separates their points passes through the origin, normal to the stored one.
Each division halves one property, so repeated divisions lay the members
out as a binary tree: a binary hierarchical decomposition, and potentially a
novel algorithm, in that its parts are known and no published statement of
the whole was found. Its relatives: two centroids with the winner drawn
toward each point is online k-means with two centres; the stored centroid's
step is the online form of L1-norm principal components (Kwak 2008); for two
clusters the k-means solution relaxes to the first principal component
(Ding and He 2004).

The owner is the space whose codebook divides: it supplies, per observed
unit, the count of each member percept in the unit, the property rows that
hold the unit, the unit's code and the rows' weights. Nothing here knows
what the members are (bytes, levels of intensity, ...).
"""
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


# Added to a difference's length before dividing by it, so that a member
# drawn as its own other moves nowhere.
_TINY = 2. ** -10


class MemberCut(nn.Module):
    """Codes of member percepts, and per property row a centroid that divides them.

    Held, all float32 (kept so by ``.half()``) and saved with the model:

    ``codes`` (members, D): each member percept's code, drawn at random
    (normal, scale 2**-4) and moved by use. At each observed unit the members
    present draw toward the unit's mean code by ``code_rate``, then each moves
    away from one member drawn at random by ``code_rate / 4`` along the
    unit-length difference, and a code longer than 1 is shortened to 1. A
    member's count in the unit weights the unit's mean, and moves it once.

    Per property row, over the units it holds (a unit's point ``x`` is the
    count-weighted mean of its members' codes after they moved), with one
    rate ``decay``:

    ``tally`` (rows,): the decayed count, ``n <- n * (1 - decay) + 1``.
    ``mean`` (rows, D): ``mean += (x - mean) / n``, with the new ``n``.
    ``centroid`` (rows, D): one of the row's two centroids in the space less
    the mean; the other is ``-centroid``. Drawn at random (normal, scale
    2**-5). With ``z = x - mean``, the winner is ``s * centroid`` with
    ``s = +1`` when ``centroid . z >= 0`` and ``-1`` otherwise, and it is
    drawn toward the point: ``centroid += 4 * decay * (s * z - centroid)``.
    The step is fixed: ``1 / n`` falls to ``decay`` as the count grows and to
    zero with no decay, and a centroid that stops moving cannot follow
    members whose codes are still moving. Its squared length measures the
    row's separation: the two centroids are ``2 * |centroid|`` apart.
    ``side_sums`` (2, rows, width) and ``side_tally`` (2, rows): for the units
    the positive (0) and the negative (1) centroid won, the decayed sum and
    count of the unit's displacement from the row's weight, in the weights'
    own width. Each side decays at the units on that side, by the count's
    law, so ``side_sums / side_tally`` is their decayed mean.
    ``first`` (rows,) and ``clock`` (): the clock at a row's first observation
    since it last started, so that rows are offered in that order.
    """

    def __init__(self, members, rows, width, *, dimension, decay, code_rate, device=None):
        super().__init__()
        self.decay = float(decay)
        self.keep = 1. - self.decay
        self.code_rate = float(code_rate)
        members, rows, width, dimension = int(members), int(rows), int(width), int(dimension)

        def held(name, value):
            self.register_buffer(name, value)
        # The draws take a generator of their own, started from fresh entropy,
        # so that they leave the draws of the rest of the model as they are.
        self._generators = {}
        codes = torch.randn(members, dimension, generator=self._generator(torch.device('cpu'))).to(device) * 2. ** -4
        held('codes', codes / codes.norm(dim=-1, keepdim=True).clamp_min(1.))
        held('mean', torch.zeros(rows, dimension, device=device))
        held('centroid', self._centroids(rows, dimension).to(device))
        held('tally', torch.zeros(rows, device=device))
        held('side_sums', torch.zeros(2, rows, width, device=device))
        held('side_tally', torch.zeros(2, rows, device=device))
        held('first', torch.zeros(rows, dtype=torch.long, device=device))
        held('clock', torch.zeros((), dtype=torch.long, device=device))

    def _generator(self, device):
        """The generator of the draws on ``device``, seeded once from entropy."""
        device = torch.device(device)
        key = str(device)
        if key not in self._generators:
            generator = torch.Generator(device=device)
            generator.seed()
            self._generators[key] = generator
        return self._generators[key]

    def _centroids(self, rows, dimension):
        # Scale 2**-5: in 8 dimensions the squared length is about 2**-7, and
        # a draw long enough to pass the division threshold before the row
        # has seen a unit is too rare to arise.
        return torch.randn(rows, dimension, generator=self._generator(torch.device('cpu'))) * 2. ** -5

    def _apply(self, fn, recurse=True):
        # A float32 buffer passes through ``fn`` as its bits, so ``.half()``
        # and other dtype changes leave it float32 while a device move moves it.
        def keep(t):
            if t is not None and t.dtype == torch.float32:
                return fn(t.view(torch.int32)).view(torch.float32)
            return fn(t)
        return super()._apply(keep, recurse)

    @torch.no_grad()
    def observe(self, held, unit_codes, weights, counts):
        """Observe units in reading order, on the device, with no read to the host.

        ``held`` (units, rows) bool: the rows that hold each unit.
        ``unit_codes`` (units, width'): each unit's code, compared with
        ``weights`` (rows, width'') on their common width.
        ``counts`` (units, members): each member's count in each unit.
        """
        units, rows = held.shape
        if not units or not rows:
            return
        device = self.codes.device
        held = held.to(device)
        counts = counts.to(device=device, dtype=torch.float32)
        total = counts.sum(-1, keepdim=True)
        present = counts > 0
        members = self.codes.shape[0]
        # One other member per member and unit, drawn by this module's generator on the device.
        others = torch.randint(0, members, (units, members), device=device,
                               generator=self._generator(device))
        codes, mean, centroid, n = self.codes, self.mean, self.centroid, self.tally
        # A fixed step, not 1 / n: 1 / n falls toward decay as the count grows
        # (and to zero with no decay), and a centroid that stops moving cannot
        # follow members whose codes are still moving.
        step = 4. * self.decay
        sides = []
        unit = torch.arange(units, device=device)
        first = torch.where(held, unit[:, None], units).amin(0)
        self.first.copy_(torch.where((n == 0) & held.any(0), self.clock + first, self.first))
        self.clock.add_(units)
        # One unit at a time, in order: each moves the codes and the rows'
        # state that the next one reads.
        for u in range(units):
            weight, here, mask = counts[u], present[u][:, None], held[u]
            centre = (weight @ codes) / total[u].clamp_min(1.)
            drawn = codes + self.code_rate * (centre - codes)
            away = drawn - drawn[others[u]]
            drawn = drawn + self.code_rate / 4 * away / (away.norm(dim=-1, keepdim=True) + _TINY)
            drawn = drawn / drawn.norm(dim=-1, keepdim=True).clamp_min(1.)
            codes = torch.where(here, drawn, codes)
            x = (weight @ codes) / total[u].clamp_min(1.)
            grown = n * self.keep + 1
            a = grown.reciprocal()
            on = mask[:, None]
            mean = torch.where(on, mean + a[:, None] * (x - mean), mean)
            offset = x - mean
            negative = (offset * centroid).sum(-1) < 0
            # The winner, the stored centroid or its reflection, drawn toward the point.
            sign = 1. - 2. * negative.to(torch.float32)
            drawn = centroid + step * (sign[:, None] * offset - centroid)
            centroid = torch.where(on, drawn, centroid)
            n = torch.where(mask, grown, n)
            sides.append(negative)
        self.codes.copy_(codes)
        self.mean.copy_(mean)
        self.centroid.copy_(centroid)
        self.tally.copy_(n)
        # The side sums, as if the units came one at a time: a side holding
        # k units of a row in this presentation multiplies its sum by keep**k,
        # and its j-th unit enters times keep**(k - 1 - j). One matrix product
        # of those factors with the unit codes, less the factors' sum times
        # the row's weight, adds them.
        negative = torch.stack(sides)
        width = min(unit_codes.shape[-1], weights.shape[-1], self.side_sums.shape[-1])
        unit_codes = unit_codes[:, :width].to(device=device, dtype=torch.float32)
        weights = weights[:, :width].to(device=device, dtype=torch.float32)
        for s, on in enumerate((held & ~negative, held & negative)):
            prefix = on.to(torch.float32).cumsum(0)
            amount = prefix[-1]
            factor = torch.pow(self.keep, amount - prefix).masked_fill_(~on, 0)
            scale = torch.pow(self.keep, amount)
            sums = self.side_sums[s]
            sums.mul_(scale[:, None])
            sums[:, :width].add_(factor.T @ unit_codes - factor.sum(0)[:, None] * weights)
            self.side_tally[s].mul_(scale).add_(factor.sum(0))

    def separation(self):
        """Per row, the centroid's squared length."""
        return self.centroid.square().sum(-1)

    def pending(self, minimum, threshold):
        """Rows whose tally is at least ``minimum`` and centroid's squared
        length above ``threshold``, in the order they were first observed."""
        live = (self.tally >= minimum) & (self.separation() > threshold)
        ordered = torch.argsort(self.first, stable=True)
        return ordered[live[ordered]].tolist()

    def direction(self, row):
        """The direction in weight space from the negative side's mean
        displacement to the positive side's, unit length; ``None`` while a
        side has held no unit or the two means coincide."""
        tally = self.side_tally[:, row]
        if not bool((tally > 0).all()):
            return None
        means = self.side_sums[:, row] / tally[:, None]
        gap = means[0] - means[1]
        norm = gap.norm()
        if not bool(norm > 0):
            return None
        return gap / norm

    def cut(self, row):
        """Per member, whether its code less the row's mean lies on the
        negative side of the plane through the origin normal to the row's
        centroid, the side its reflection wins."""
        return (self.codes - self.mean[row]) @ self.centroid[row] < 0

    @torch.no_grad()
    def reset_row(self, row):
        """Start ``row`` again: its mean, tally and side sums go to zero and
        its centroid is drawn again. The codes are the members' own."""
        self.mean[row].zero_()
        self.tally[row] = 0
        self.side_sums[:, row].zero_()
        self.side_tally[:, row] = 0
        self.centroid[row] = self._centroids(1, self.centroid.shape[-1])[0].to(self.centroid.device)
