"""Synchronous sensory records. Only a read combines the two sources."""
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F


def permeability(value):
    """Validate once at model construction. Zero is reserved for filter ablations."""
    value = float(value)
    if not 0 < value <= 1:
        raise ValueError("sensoryPermeability must be in (0, 1]")
    return value


def _rational(bottom_up, top_down, b, alpha):
    """``(b I + O I + alpha O) / (b + 1 + alpha)``, lane by lane. With no
    attachment (``alpha`` 0) it is ``I (b + O) / (b + 1)``: absent
    evidence stays exactly absent, and attention wide open on a lane
    leaves that lane exactly as it came."""
    if torch.compiler.is_compiling() and not torch.is_tensor(b):
        # Dynamo can specialize a symbolic float as finite even when a
        # later call passes infinity. Keep that decision in the graph.
        b = torch.scalar_tensor(b, device=bottom_up.device, dtype=torch.float32)
    if torch.is_tensor(b):
        # Avoid inf / inf, including in the unselected branch of where.
        infinite = b == math.inf
        finite = b.masked_fill(infinite, 0.)
        result = _finite_rational(bottom_up, top_down, finite, alpha)
        return torch.where(infinite, bottom_up, result)
    if b == math.inf:
        return bottom_up * torch.ones_like(top_down)
    return _finite_rational(bottom_up, top_down, b, alpha)


def _finite_rational(bottom_up, top_down, b, alpha):
    if alpha == 0:
        # Factor the waking gain first so an open pole is exactly neutral.
        return bottom_up * ((b + top_down) / (b + 1.))
    return ((b + top_down) * bottom_up + alpha * top_down) / (b + 1. + alpha)


def _multiplicative(bottom_up, top_down, b, alpha):
    """Each lane's evidence times its gate ``(1 - alpha) + alpha a - (1 -
    alpha) a' (1 - a)``, ``a`` its own lane of attention and ``a'`` the
    other, held in 0 to 1. Attention only gates, and an attention against
    a lane with nothing for it takes that lane away."""
    gates = (1. - alpha) + alpha * top_down - (1. - alpha) * top_down.flip(-1) * (1. - top_down)
    return bottom_up * gates.clamp(0., 1.)


def _quadratic(bottom_up, top_down, b, alpha):
    """``(1 - alpha)^2 I + 2 alpha (1 - alpha) O I + alpha^2 O``."""
    return ((1. - alpha) ** 2 * bottom_up + 2. * alpha * (1. - alpha) * top_down * bottom_up
            + alpha ** 2 * top_down)


def _linear(bottom_up, top_down, b, alpha):
    """``(1 - alpha) I + alpha O``: no term for the two arising together."""
    return (1. - alpha) * bottom_up + alpha * top_down


#: The ways top-down attention may meet bottom-up evidence, by name. A new
#: way is registered here and nowhere else.
TOP_DOWN_MODES = {'rational': _rational, 'multiplicative': _multiplicative,
                  'quadratic': _quadratic, 'linear': _linear}


def combine_top_down(bottom_up, top_down, b=1.0, alpha=0.0, mode='rational'):
    """What stands where top-down attention ``O`` (``top_down``, each lane
    0 to 1) meets bottom-up evidence ``I`` (``bottom_up``): the one place
    the two are combined, in sensory cortex and at every conceptual order.
    ``b`` is the weight of the world, ``alpha`` the attachment, the weight
    of what attention asks for by itself.

    ``'rational'`` (the default) gives ``z = (b I + O I + alpha O) / (b +
    1 + alpha)`` on each lane by itself. With ``alpha`` 0 nothing is lit
    that the evidence did not bring, unattended evidence passes at ``b /
    (b + 1)``, and attention wide open, ``O = (1, 1)``, is the identity.
    ``b`` may be infinite: the world alone.

    The other modes read ``alpha`` alone, as the share that attention
    takes: ``'multiplicative'`` (a gate, in which attention against a lane
    with nothing for it takes the lane away), ``'quadratic'`` and
    ``'linear'``."""
    if torch.is_tensor(b):
        torch._assert_async((b >= 0).all(), 'world weight must be nonnegative')
    elif not b >= 0:
        raise ValueError('blend weights must be nonnegative with finite alpha')
    if not 0 <= alpha < math.inf:
        raise ValueError('blend weights must be nonnegative with finite alpha')
    if mode != 'rational' and alpha > 1:
        raise ValueError('comparison modes require alpha in [0, 1]')
    try:
        blend = TOP_DOWN_MODES[mode]
    except KeyError:
        raise ValueError(f'unknown top-down combine mode: {mode!r}') from None
    return blend(bottom_up, top_down.to(bottom_up).clamp(0, 1), b, alpha)


def blend_errors(bottom_up, top_down, **options):
    """Experience, signed Mental Error, signed World Error (in that order)."""
    z = combine_top_down(bottom_up, top_down, **options)
    o = top_down.to(z).clamp(0, 1)
    return z, z - o, z - bottom_up


def top_down_errors(bottom_up, top_down, b=1.0, alpha=0.0, mode='rational'):
    """How far the mind and the world each stand from what the blend made
    of them: ``(z - O, z - I)``. The first is the Mental Error, the second
    the World Error. Under ``'rational'`` each is the other with ``(I, b)``
    and ``(O, alpha)`` exchanged."""
    _, mental, world = blend_errors(bottom_up, top_down, b=b, alpha=alpha, mode=mode)
    return mental, world


class TruthLaneErrors(NamedTuple):
    """Dual error on paired truth lanes ``[P+, P-]`` vs. attention ``[A+, A-]``.

    ``luminosity = min(A, P)`` preserves reality under Open Attention
    ``A = (1, 1)`` and Exact Attention ``A = P``, while limiting beliefs /
    confirmation bias (``A < P``) collapse ``P`` and incur ``luminosity_error``.
    ``reconstruction_error = (A - P)^2`` decomposes orthogonally as
    ``luminosity_error + relu(A - P)^2``.
    """
    luminosity: torch.Tensor
    luminosity_error: torch.Tensor
    reconstruction_error: torch.Tensor


def truth_lane_errors(evidence, attention) -> TruthLaneErrors:
    """Compute ``(min(A, P), (min(A, P) - P)^2, (A - P)^2)`` per truth lane."""
    a = attention.to(evidence).clamp(0., 1.)
    luminosity = torch.minimum(a, evidence)
    return TruthLaneErrors(
        luminosity=luminosity,
        luminosity_error=(luminosity - evidence).square(),
        reconstruction_error=(a - evidence).square(),
    )


def surprise_remember_gate(evidence, attention, threshold, live) -> torch.Tensor:
    """Force ``remember`` when ``mean(LuminosityError, ReconstructionError) > threshold``."""
    threshold = float(threshold)
    if threshold >= 1.0 or not evidence.numel():
        return torch.zeros_like(live, dtype=torch.bool)
    errors = truth_lane_errors(evidence, attention)
    surprise = (0.5 * (errors.luminosity_error + errors.reconstruction_error)).amax((0, 2))
    return live & (surprise > threshold)


def world_weight(beta):
    """The world's weight ``b`` at which the rational blend with no
    attachment is ``I ((1 - beta) + beta O)``: ``(1 - beta) / beta``, and
    the world alone where ``beta`` is 0."""
    return math.inf if beta == 0 else (1. - beta) / beta


def encounter(observed, expected, beta, mode='rational'):
    """Preserve the modality and raw comparison. Only activation is mixed
    (:func:`combine_top_down`, the expectation as the attention):
    ``observed ((1 - beta) + beta expected)`` under ``'rational'``, and
    ``beta`` as the share of attention under the other modes."""
    if mode == 'rational':
        return Readout(observed, expected, observed - expected,
                       combine_top_down(observed, expected, world_weight(beta)))
    if expected.shape[-1] != 2:
        # One expectation for the whole occurrence: nothing stands against.
        lanes = torch.stack(torch.broadcast_tensors(expected, torch.zeros_like(expected)), -1)
        return Readout(observed, expected, observed - expected,
                       combine_top_down(observed[..., None], lanes, alpha=beta, mode=mode)[..., 0])
    return Readout(observed, expected, observed - expected,
                   combine_top_down(observed, expected, alpha=beta, mode=mode))


class Readout(NamedTuple):
    observed: torch.Tensor
    imagined: torch.Tensor
    surprise: torch.Tensor
    experience: torch.Tensor


def _write(mean, count, value, covered):
    total = count + covered.to(count.dtype)
    next_mean = (mean * count[..., None] + value.float()) / total.clamp_min(1)[..., None]
    return torch.where(covered[..., None], next_mean, mean), total


class SensoryField(NamedTuple):
    """Source means [batch, address..., For/Against] and coverage counts."""
    obs_mean: torch.Tensor
    obs_count: torch.Tensor
    img_mean: torch.Tensor
    img_count: torch.Tensor

    @property
    def state(self):
        """OA is the observed source; FA is the separately covered top-down source."""
        from FieldLogic import node_state
        neutral = torch.stack((torch.ones_like(self.obs_mean[..., 0]),
                               torch.zeros_like(self.obs_mean[..., 0])), -1)
        attention = torch.where((self.img_count > 0)[..., None], self.img_mean, neutral)
        perception = torch.where((self.obs_count > 0)[..., None], self.obs_mean, 0.)
        return node_state(perception, attention)

    def alignment(self, speaker_attention=None):
        from FieldLogic import align, node_state
        state = self.state
        if speaker_attention is not None:
            state = node_state(state[..., :2], speaker_attention)
        return align(state)

    def logic_lanes(self, *, mode='not-both', beta=1., negate=False):
        from FieldLogic import logic_lanes
        return logic_lanes(self.state, mode=mode, beta=beta, negate=negate)

    @classmethod
    def empty(cls, shape, device=None):
        mean = torch.zeros((*shape, 2), dtype=torch.float32, device=device)
        count = torch.zeros(shape, dtype=torch.int32, device=device)
        return cls(mean, count, torch.zeros_like(mean), torch.zeros_like(count))

    def blink(self, lanes):
        def clear(t):
            mask = lanes.reshape(-1, *([1] * (t.ndim - 1)))
            return torch.where(mask, 0, t)
        return SensoryField(*(clear(t) for t in self))

    def read(self, pi=0.1, *, beta=None):
        """Signed surprise per pole before blending. Missing sources make no comparison."""
        n = self.obs_count[..., None].float()
        examined = n > 0
        pictured = self.img_count[..., None] > 0
        surprise = torch.where(examined & pictured, self.obs_mean - self.img_mean, 0.)
        if beta is not None:
            # Diagnostic only. The cognitive field consumes raw observations.
            mixed = encounter(self.obs_mean, self.img_mean, beta).experience
            return Readout(self.obs_mean, self.img_mean, surprise,
                           torch.where(examined & pictured, mixed, self.obs_mean))
        image = pi * self.img_mean
        mixed = (n * self.obs_mean + image) / (n.clamp_min(1) + pi)
        experience = torch.where(pictured, torch.where(examined, mixed, image), self.obs_mean)
        return Readout(self.obs_mean, self.img_mean, surprise, experience)


def integrate(prior, look, observed, imagine, imagined, blink):
    """Blink first. Coverage counts an examined zero and excludes padding."""
    field = prior.blink(blink)
    return SensoryField(*_write(field.obs_mean, field.obs_count, look, observed),
                        *_write(field.img_mean, field.img_count, imagine, imagined))


class Surface(NamedTuple):
    """One sentence bank. Each page has a fixed physical basic-percept axis.

    Coincident copies of (where, when) share the first matching page.
    Page zero is reserved for imagination without a located reading.
    The page map is immutable for the lifetime of the bank.
    """
    field: SensoryField
    pages: torch.Tensor
    focus: torch.Tensor

    @classmethod
    def open(cls, where, when, capacity, percepts):
        batch, width = where.shape[:2]
        if width > capacity:
            raise ValueError("sensory readings exceed occurrenceCapacity")
        device = where.device
        coordinates = F.pad(torch.cat((where, when), -1), (0, 0, 0, capacity - width), value=-1)
        same = (coordinates[:, :, None] == coordinates[:, None]).all(-1)
        slots = torch.arange(1, capacity + 1, device=device)
        first = torch.where(same, slots, capacity + 1).amin(-1)
        valid = (coordinates[..., 0] >= 0) & (coordinates[..., 1] > coordinates[..., 0])
        pages = torch.where(valid, first, 0)
        field = SensoryField.empty((batch, capacity + 1, percepts), device)
        return cls(field, pages, torch.zeros(batch, dtype=torch.long, device=device))

    def blink(self, lanes):
        return Surface(self.field.blink(lanes), self.pages, torch.where(lanes, 0, self.focus))

    def commit_image(self, projected):
        """An independent look owns the observation records and the new focus."""
        image = projected.field
        return self._replace(field=self.field._replace(img_mean=image.img_mean, img_count=image.img_count))

    def observe(self, row_ids, values, examined, selected, *, expected=None):
        """Write native [percept, batch, reading, pole] values before ranking.

        Duplicate addresses contribute one lane-wise maximum per look.
        The selected reading locates subsequent imagination. A sole examined
        page also supplies an unambiguous location at the opening.
        """
        field = self.field
        batch, pages, width = field.obs_count.shape
        addresses = self.pages[:, :values.shape[2]]
        valid = examined & (addresses > 0)
        rows = row_ids.to(device=values.device, dtype=torch.long)
        covered = valid[..., None] & (rows >= 0) & (rows < width)
        size = pages * width
        index = torch.where(covered, addresses[..., None] * width + rows, size).flatten(1)
        source = values.permute(1, 2, 0, 3).flatten(1, 2).float()
        painted = source.new_zeros(batch, size + 1, 2).scatter_reduce(
            1, index[..., None].expand_as(source), source, 'amax', include_self=False)
        mask = torch.zeros_like(painted[..., 0], dtype=torch.int32).scatter(1, index, 1)
        mean, count = _write(field.obs_mean, field.obs_count,
                             painted[:, :size].reshape_as(field.obs_mean),
                             mask[:, :size].reshape_as(field.obs_count).bool())
        available = torch.where(valid, addresses, 0)
        padded = F.pad(available, (1, 0))
        chosen = padded.gather(1, (selected + 1).clamp(0, available.shape[1])[:, None])[:, 0]
        last = padded.amax(1)
        unique = ((available == 0) | (available == last[:, None])).all(1)
        focus = torch.where(chosen > 0, chosen, torch.where(unique, last, 0))
        image, seen = field.img_mean, field.img_count
        if expected is not None:
            predicted = expected[:, :, None, :].expand_as(values).permute(1, 2, 0, 3).flatten(1, 2)
            aimed = source.new_zeros(batch, size + 1, 2).scatter_reduce(
                1, index[..., None].expand_as(source), predicted.to(source), 'amax', include_self=False)
            image, seen = _write(image, seen, aimed[:, :size].reshape_as(image),
                                 mask[:, :size].reshape_as(seen).bool())
        return Surface(SensoryField(mean, count, image, seen),
                       self.pages, torch.where(last > 0, focus, self.focus))

    def imagine(self, values, lanes, *, rows=None, valid=None):
        """Paint dense physical rows [percept, batch, pole] only at the held address."""
        field = self.field
        batch, _, width = field.img_count.shape
        if rows is not None:
            if valid is None:
                valid = (rows >= 0) & (rows < width)
            # Only touched physical cells receive a count and a new mean.
            addresses = self.focus[:, None] * width + rows.clamp(0, width - 1)[None]
            offsets = torch.arange(batch, device=rows.device)[:, None] * field.img_count.size(1) * width
            slots = (offsets + addresses).flatten()
            mean, count = field.img_mean.view(-1, 2), field.img_count.flatten()
            use = (lanes[:, None] & valid[None]).flatten()
            next_mean, _ = _write(mean[slots], count[slots], values.transpose(0, 1).reshape(-1, 2), use)
            delta = next_mean - mean[slots]
            mean = mean.index_add(0, slots, delta.to(mean))
            count = count.index_add(0, slots, use.to(count))
            return self._replace(field=field._replace(img_mean=mean.view_as(field.img_mean),
                                                       img_count=count.view_as(field.img_count)))
        n = values.shape[0]
        if n > width:
            raise ValueError("imagined rows exceed basicPerceptCapacity")
        index = self.focus[:, None, None].expand(batch, 1, width)
        poles = index[..., None].expand(batch, 1, width, 2)
        mean, count = _write(field.img_mean.gather(1, poles), field.img_count.gather(1, index),
                             F.pad(values.transpose(0, 1), (0, 0, 0, width - n))[:, None],
                             lanes[:, None, None] & (torch.arange(width, device=values.device) < n))
        return Surface(SensoryField(field.obs_mean, field.obs_count,
                                    field.img_mean.scatter(1, poles, mean),
                                    field.img_count.scatter(1, index, count)), self.pages, self.focus)
