"""A code per member percept, and a binary tree of properties that divide their members.

Each property row divides its members in two by two centroids that compete
for the points of the units it holds: at each unit, the centroid nearer the
point takes it and is drawn toward it. The points are taken less the row's
decayed mean, so the two centroids are reflections of each other through
the origin; one is stored and the other is its negative, and the plane that
separates their points passes through the origin, normal to the stored one.
The stored centroid is the running mean of the points it has won (a point
the reflection wins counts negated): the first point is taken whole and the
n-th is weighted 1 / n, so its step shrinks as the row's observations grow.
One division is one step of a binary hierarchical decomposition, and
potentially a novel algorithm, in that its parts are known and no published statement of
the whole was found. Its relatives: two centroids with the winner drawn
toward each point is online k-means with two centres; the stored centroid's
step is the online form of L1-norm principal components (Kwak 2008); for two
clusters the k-means solution relaxes to the first principal component
(Ding and He 2004).

The properties form a binary tree. A divided property is the whole, and its
two children are the parts of its members: one child for the stored
centroid's side of the plane and one for its reflection's. The parent's
mean and centroid go on moving after the division, and its plane, as it
stands at a boundary, gives each of its members to one child, once, when the
member has been read in enough units for its code to have a side; a member
given to a child stays there, whatever side of the plane it lies on later.
The parent keeps its members and may gain more; a member that joins it later
goes down the plane as it stands then. The parent never divides again. The
children have centroids of their own and may divide in turn.

Members begin unadmitted: until a member is met, the ignoto holds it, and
it has a slot and a code drawn at random that nothing moves. A member is
admitted when it first occurs in an observed unit, or when its owner admits
it by a rule of its own; only then does use move its code, and only an
admitted member is given to a child. So one module serves any alphabet whose
members are met over time (bytes, levels of intensity, ...).

The owner is the space whose codebook divides: it supplies, per observed
unit, the count of each member percept in the unit, the property rows that
hold the unit, the unit's code and the rows' weights, and it teaches the
children their members. Nothing here knows what the members are.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from random import Random
from concurrent.futures import ThreadPoolExecutor
import os

import torch
from torch import nn


_trial = ContextVar("member_cut_trial", default=None)


@contextmanager
def measurement_draws(seed):
    """Give each new member stream an independent, replayable trial substream."""
    token = _trial.set(Random(seed))
    try:
        yield
    finally:
        _trial.reset(token)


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


def admission_order(met):
    """Stable partition even on a backend that ignores aten.sort.stable.

    Each draw addresses a rank. Breaking ties by the physical byte address
    keeps a rank attached to the same code on both sides of the MLX cut.
    """
    width = met.size(-1)
    address = torch.arange(width, device=met.device, dtype=torch.int32)
    return torch.argsort(address + (~met).to(torch.int32) * width, dim=-1)


class _PingPongHostBuffers:
    """Two alternating preallocated host/device buffer sets for MPS staging.

    Alternating slots prevents consecutive tiles from aliasing the same
    output tensors while avoiding per-tile host/device allocations.
    """

    def __init__(self):
        self._slot = 0
        self._host_in: list[list[torch.Tensor]] = [[], []]
        self._dev_out: list[list[torch.Tensor]] = [[], []]

    @staticmethod
    def _ensure_list(bufs: list[torch.Tensor], specs, *, device) -> None:
        if len(bufs) != len(specs):
            bufs[:] = [torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs]
            return
        for i, s in enumerate(specs):
            dst = bufs[i]
            if dst.shape != s.shape or dst.dtype != s.dtype or dst.device != device:
                bufs[i] = torch.empty(s.shape, dtype=s.dtype, device=device)

    def stage_inputs(self, slot: int, tensors) -> list[torch.Tensor]:
        cpu = torch.device('cpu')
        host = self._host_in[slot]
        self._ensure_list(host, tensors, device=cpu)
        needs_sync = False
        for dst, src in zip(host, tensors):
            if src.device.type == 'mps':
                needs_sync = True
            dst.copy_(src, non_blocking=True)
        if needs_sync and hasattr(torch, 'mps') and hasattr(torch.mps, 'synchronize'):
            torch.mps.synchronize()
        return host

    def stage_outputs(self, slot: int, results, device) -> list[torch.Tensor]:
        dev = self._dev_out[slot]
        self._ensure_list(dev, results, device=device)
        for dst, src in zip(dev, results):
            dst.copy_(src, non_blocking=True)
        return list(dev)

    def submit(self, tensors, rate, keep, device, worker):
        """Transfer on the owner thread. Only the float32 CPU loop may overlap."""
        slot = self._slot
        self._slot ^= 1
        host = self.stage_inputs(slot, tensors)
        # Lend the input buffers until the future completes. Even an
        # abandoned or delayed join cannot let a later tile overwrite them.
        self._host_in[slot] = []
        future = worker.submit(_observe_ordered, host, rate, keep)

        def finish():
            result = future.result()
            self._host_in[slot] = host
            return self.stage_outputs(slot, result, device)
        return finish

    def run(self, tensors, rate, keep, device):
        slot = self._slot
        self._slot ^= 1
        host_in = self.stage_inputs(slot, tensors)
        results = _observe_ordered(host_in, rate, keep)
        return self.stage_outputs(slot, results, device)


_MPS_PING_PONG = _PingPongHostBuffers()
# Threads start only on the first submit.
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='member-cut')


def observe_ordered(tensors, rate, keep):
    """Ordered member updates. The first five tensors carry between tiles.

    The recurrence is one small step per unit, each reading the last: a
    few thousand units of some twenty operations on tensors of a few
    thousand elements. On Metal each operation costs more to issue than to
    compute, so there the whole recurrence runs on the host in the same
    float32 arithmetic using alternating preallocated ping-pong staging
    buffers and its six results return to the device.
    """
    device = tensors[0].device
    if device.type != 'mps':
        return _observe_ordered(tensors, rate, keep)
    return _MPS_PING_PONG.run(tensors, rate, keep, device)


def _observe_ordered(tensors, rate, keep):
    codes, mean, centroid, n, samples, counts, total, present, held, others = tensors
    sides = []
    with torch.autocast(codes.device.type, enabled=False):
        # Counts depend only on the mask. Keep code and centroid recurrence
        # ordered, but issue normalization once per tile instead of per unit.
        visits = held.cumsum(0) + samples
        steps = visits.clamp_min(1).to(torch.float32).reciprocal()
        denominators = total.clamp_min(1.)
        # Resolve the six input views once per tile. Only the recurrence
        # itself depends on the previous unit.
        units = zip(counts.unbind(), present.unsqueeze(-1).unbind(), held.unsqueeze(-1).unbind(),
                    denominators.unbind(), others.unbind(), steps.unsqueeze(-1).unbind(), strict=True)
        n = n.unsqueeze(-1)
        for weight, here, mask, denominator, other, step in units:
            centre = (weight @ codes) / denominator
            drawn = codes + rate * (centre - codes)
            away = drawn - drawn.index_select(0, other)
            drawn = drawn + rate / 4 * away / (torch.linalg.vector_norm(away, dim=-1, keepdim=True) + _TINY)
            drawn = drawn / torch.linalg.vector_norm(drawn, dim=-1, keepdim=True).clamp_min(1.)
            codes = torch.where(here, drawn, codes)
            x = (weight @ codes) / denominator
            grown = n * keep + 1
            a = grown.reciprocal()
            mean = torch.where(mask, mean + a * (x - mean), mean)
            offset = x - mean
            negative = (offset * centroid).sum(-1, keepdim=True) < 0
            # The winner, the stored centroid or its reflection: the stored
            # one is the running mean of the points it won and of the
            # negated points its reflection won.
            reflected = torch.where(negative, -offset, offset)
            drawn = centroid + step * (reflected - centroid)
            centroid = torch.where(mask, drawn, centroid)
            n = torch.where(mask, grown, n)
            sides.append(negative)
    return [codes, mean, centroid, n.squeeze(-1), visits[-1].clone(), torch.stack(sides).squeeze(-1)]


@torch.library.custom_op('basicmodel::member_scan', mutates_args=())
def member_scan(tensors: list[torch.Tensor], rate: float, keep: float) -> list[torch.Tensor]:
    return observe_ordered(tensors, rate, keep)


@member_scan.register_fake
def _scan_result(tensors, rate, keep):
    return [torch.empty_like(x) for x in (*tensors[:5], tensors[8])]



class MemberCut(nn.Module):
    """Codes of member percepts, per property row a centroid that divides
    them, and the binary tree of the divided rows.

    Held and saved with the model; the floating ones are float32 (kept so by
    ``.half()``):

    ``admitted`` (members,) bool: the members met. All are unadmitted at the
    start; a member is admitted the first time it occurs in an observed unit,
    or when its owner admits it (``admit``).
    ``codes`` (members, D): each member's code, drawn at random on admission
    (normal, scale 2**-4) and moved by use once admitted. At each observed
    unit the members present draw toward the unit's mean code by
    ``code_rate``, then each moves away from one admitted member drawn at
    random by ``code_rate / 4`` along the unit-length difference, and a code
    longer than 1 is shortened to 1. A member's count in the unit weights the
    unit's mean, and moves it once. An unadmitted member's code does not move
    and is never the member moved away from.

    Per property row, over the units it holds (a unit's point ``x`` is the
    count-weighted mean of its members' codes after they moved); the
    tally, the mean and the side sums decay at one rate ``decay``, and the
    centroid does not decay:

    ``tally`` (rows,): the decayed count, ``n <- n * (1 - decay) + 1``.
    ``mean`` (rows, D): ``mean += (x - mean) / n``, with the new ``n``.
    ``samples`` (rows,) int64: the plain count of the row's observations,
    with no decay. An exact integer: int64 neither rounds nor overflows below
    2**63, where a float32 count would stop counting at 2**24.
    ``centroid`` (rows, D): one of the row's two centroids in the space less
    the mean; the other is ``-centroid``. Zero at the start. With
    ``z = x - mean``, the winner is ``s * centroid`` with ``s = +1`` when
    ``centroid . z >= 0`` and ``-1`` otherwise, and the stored centroid is
    the running mean of the ``s * z``: ``samples += 1``, then
    ``centroid += (s * z - centroid) / samples``. At a row's first
    observation the mean becomes the point, so ``z`` is zero and the
    centroid stays zero; at the second it becomes half that point's ``z``.
    Its squared length measures the row's separation: the two centroids are
    ``2 * |centroid|`` apart.
    ``side_sums`` (2, rows, width) and ``side_tally`` (2, rows): for the units
    the positive (0) and the negative (1) centroid won, the decayed sum and
    count of the unit's displacement from the row's weight, in the weights'
    own width. Each side decays at the units on that side, by the count's
    law, so ``side_sums / side_tally`` is their decayed mean.
    ``first`` (rows,) and ``clock`` (): the clock at a row's first observation
    since it started, so that rows are offered in that order.

    The tree, int64:

    ``parent`` (rows,): the row a row was divided from, -1 for a row with none.
    ``child`` (rows, 2): the two rows a row divided into, -1 until it
    divides; index 0 is the stored centroid's side, 1 its reflection's (the
    name is singular because ``children()`` is a method of every module). A
    divided row goes on being observed like any other, and is not offered by
    ``pending``.

    Per member, int64:

    ``uses`` (members,): the count of units the member has been read in since
    it was admitted, one per unit it occurs in whatever its count there. An exact integer count:
    int64 neither rounds nor overflows below 2**63 units, which at 2**30
    units a second is about 270 years of reading. A member is placed, and
    can be given to a child, once it is admitted and its ``uses`` is at least
    ``min_uses``.
    """

    def __init__(self, members, rows, width, *, dimension, decay, code_rate, min_uses, device=None):
        super().__init__()
        self.decay = float(decay)
        self.keep = 1. - self.decay
        self.code_rate = float(code_rate)
        self.min_uses = int(min_uses)
        members, rows, width, dimension = int(members), int(rows), int(width), int(dimension)

        def held(name, value):
            self.register_buffer(name, value)
        # The draws take a generator of their own, independent of model draws,
        # so that they leave the draws of the rest of the model as they are.
        self._generators = {}
        held('codes', torch.zeros(members, dimension, device=device))
        held('mean', torch.zeros(rows, dimension, device=device))
        held('centroid', torch.zeros(rows, dimension, device=device))
        held('tally', torch.zeros(rows, device=device))
        held('samples', torch.zeros(rows, dtype=torch.long, device=device))
        held('side_sums', torch.zeros(2, rows, width, device=device))
        held('side_tally', torch.zeros(2, rows, device=device))
        held('first', torch.zeros(rows, dtype=torch.long, device=device))
        held('clock', torch.zeros((), dtype=torch.long, device=device))
        held('parent', torch.full((rows,), -1, dtype=torch.long, device=device))
        held('child', torch.full((rows, 2), -1, dtype=torch.long, device=device))
        held('uses', torch.zeros(members, dtype=torch.long, device=device))
        held('admitted', torch.zeros(members, dtype=torch.bool, device=device))

    def _generator(self, device):
        """The generator of the draws on ``device``, seeded once per stream."""
        device = torch.device(device)
        key = str(device)
        if key not in self._generators:
            generator = torch.Generator(device=device)
            trial = _trial.get()
            if trial is None:
                generator.seed()
            else:
                generator.manual_seed(trial.getrandbits(63))
            self._generators[key] = generator
        return self._generators[key]

    def _apply(self, fn, recurse=True):
        # A float32 buffer passes through ``fn`` as its bits, so ``.half()``
        # and other dtype changes leave it float32 while a device move moves it.
        def keep(t):
            if t is not None and t.dtype == torch.float32:
                return fn(t.view(torch.int32)).view(torch.float32)
            return fn(t)
        return super()._apply(keep, recurse)

    @torch.no_grad()
    def observe(self, held, unit_codes, weights, counts, *, prefetch=False):
        """Observe units in reading order, on the device, with no read to the host.

        ``held`` (units, rows) bool: the rows that hold each unit.
        ``unit_codes`` (units, width'): each unit's code, compared with
        ``weights`` (rows, width'') on their common width.
        ``counts`` (units, members): each member's count in each unit. A
        member is admitted at the first unit it occurs in.
        """
        units, rows = held.shape
        if not units or not rows:
            return
        device = self.codes.device
        held = held.to(device)
        counts = counts.to(device=device, dtype=torch.float32)
        total = counts.sum(-1, keepdim=True)
        present = counts > 0
        self.uses.add_(present.sum(0))
        # The members admitted at each unit: those admitted before, and those
        # met at this unit or an earlier one.
        met = (present.cumsum(0) > 0) | self.admitted
        self._admit_mask(met[-1])
        # One other member per member and unit, drawn by this module's
        # generator on the device among the members admitted at that unit:
        # the admitted ones come first in ``order``, and a uniform draw picks
        # one of the first ``count``. A member present is admitted, so
        # ``count`` is at least 1 where the draw is used; with one admitted
        # member the other is the member itself, and it does not move away.
        order = admission_order(met)
        count = met.sum(-1, keepdim=True)
        pick = (torch.rand(met.shape, device=device, generator=self._generator(device)) * count).long()
        others = order.gather(-1, pick.clamp_max(met.shape[-1] - 1))
        codes, mean, centroid, n = self.codes, self.mean, self.centroid, self.tally
        samples = self.samples
        unit = torch.arange(units, device=device)
        first = torch.where(held, unit[:, None], units).amin(0)
        self.first.copy_(torch.where((n == 0) & held.any(0), self.clock + first, self.first))
        self.clock.add_(units)
        # One unit at a time, in order: each moves the codes and the rows'
        # state that the next one reads.
        from BreakPacket import current
        packet = current()
        native = getattr(getattr(packet, 'mlx_page', None), 'resident', False)
        scan = member_scan if native else observe_ordered
        args = [codes, mean, centroid, n, samples, counts, total, present, held, others]
        if (prefetch and not native and device.type == 'mps'
                and os.getenv('BASICMODEL_MEMBER_PREFETCH') == '1'):
            fetch = _MPS_PING_PONG.submit(args, self.code_rate, self.keep, device, _WORKER)
            return lambda: self._publish_tile(fetch(), held, unit_codes, weights)
        self._publish_tile(scan(args, self.code_rate, self.keep), held, unit_codes, weights)

    @torch.no_grad()
    def _publish_tile(self, result, held, unit_codes, weights):
        codes, mean, centroid, n, samples, negative = result
        device = self.codes.device
        self.codes.copy_(codes)
        self.mean.copy_(mean)
        self.centroid.copy_(centroid)
        self.tally.copy_(n)
        self.samples.copy_(samples)
        # The side sums, as if the units came one at a time: a side holding
        # k units of a row in this presentation multiplies its sum by keep**k,
        # and its j-th unit enters times keep**(k - 1 - j). One matrix product
        # of those factors with the unit codes, less the factors' sum times
        # the row's weight, adds them.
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
            with torch.autocast(device.type, enabled=False):
                sums[:, :width].add_(factor.T @ unit_codes - factor.sum(0)[:, None] * weights)
            self.side_tally[s].mul_(scale).add_(factor.sum(0))

    def separation(self):
        """Per row, the centroid's squared length."""
        return self.centroid.square().sum(-1)

    def pending(self, minimum, threshold):
        """Rows not divided whose tally is at least ``minimum`` and centroid's
        squared length above ``threshold``, in the order they were first
        observed."""
        live = ((self.tally >= minimum) & (self.separation() > threshold)
                & (self.child[:, 0] < 0))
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

    @torch.no_grad()
    def admit(self, members):
        """Admit ``members`` (indices or a mask) by the owner's own rule;
        admitting a member twice changes nothing."""
        mask = torch.zeros_like(self.admitted)
        mask[torch.as_tensor(members, device=mask.device)] = True
        self._admit_mask(mask)

    def _admit_mask(self, mask):
        # Keep the observation on device. Preassigned codes from older
        # checkpoints and explicitly placed member codes retain their position.
        new = mask & ~self.admitted & ~self.codes.ne(0).any(-1)
        draws = torch.randn(self.codes.shape, device=self.codes.device, dtype=self.codes.dtype,
                            generator=self._generator(self.codes.device)) * 2. ** -4
        self.codes.copy_(torch.where(new[:, None], draws, self.codes))
        self.admitted.logical_or_(mask)

    def place(self, row):
        """Which child each member would be given by ``row``'s plane, and
        which members are placed.

        ``row`` is one row or a tensor of rows. Returns ``side`` (members,),
        or (rows, members) for a tensor of rows, int64: 1 where the member's
        code less the row's mean lies on the negative side of the plane
        through the origin normal to the row's centroid, the side its
        reflection wins, else 0; and ``placed`` (members,) bool: the members
        admitted and read in at least ``min_uses`` units since."""
        rows = torch.as_tensor(row, device=self.codes.device, dtype=torch.long)
        offset = self.codes - self.mean[rows].unsqueeze(-2)
        side = (offset * self.centroid[rows].unsqueeze(-2)).sum(-1) < 0
        return side.long(), self.admitted & (self.uses >= self.min_uses)

    def divided(self):
        """The divided rows, (k,) int64, k at most (rows - 1) // 2: each
        division takes two rows that had no parent."""
        return (self.child[:, 0] >= 0).nonzero().flatten()

    @torch.no_grad()
    def divide(self, row, a, b):
        """Record ``row`` as divided into ``a`` (its stored centroid's side)
        and ``b`` (its reflection's), and start ``a`` and ``b``: mean,
        centroid, tally, samples and side sums zero. ``row``'s state is kept
        and goes on moving."""
        self.child[row, 0], self.child[row, 1] = int(a), int(b)
        self.parent[[int(a), int(b)]] = int(row)
        for child in (int(a), int(b)):
            self.mean[child].zero_()
            self.tally[child] = 0
            self.side_sums[:, child].zero_()
            self.side_tally[:, child] = 0
            self.first[child] = 0
            self.centroid[child].zero_()
            self.samples[child] = 0
