"""Shared signed Sigma/Pi maps. Axes are [destination, source] and [source, ..., pole]."""
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

K = 8
MIN_BIAS = 1e-6


def normalized_enabled():
    from util import TheXMLConfig
    return bool(TheXMLConfig.get('architecture.NormalizePercepts', default=True))


@dataclass(frozen=True)
class DivisiveState:
    """Variable-bias normalization receipt carrying both output gain ``b/d`` and bias ``b``.

    Keeping ``bias`` alongside ``gain`` makes variable-bias reversal exact:
    ``x = y / (gain / bias) = bias * y / gain``. Implemented as a frozen
    dataclass so ``__getitem__`` slices both tensors identically to a plain
    tensor gain.
    """
    gain: torch.Tensor
    bias: torch.Tensor

    def scale(self):
        return self.gain.float() / self.bias.float().clamp_min(MIN_BIAS)

    def __getitem__(self, key):
        return DivisiveState(self.gain[key], self.bias[key])

    def clone(self):
        return DivisiveState(self.gain.clone(), self.bias.clone())

    def detach(self):
        return DivisiveState(self.gain.detach(), self.bias.detach())

    def to(self, *args, **kwargs):
        return DivisiveState(self.gain.to(*args, **kwargs), self.bias.to(*args, **kwargs))

    @property
    def shape(self):
        return self.gain.shape

    @property
    def dtype(self):
        return self.gain.dtype

    @property
    def device(self):
        return self.gain.device

    @property
    def ndim(self):
        return self.gain.ndim

    def size(self, dim=None):
        return self.gain.size() if dim is None else self.gain.size(dim)


def unused_outgoing_mass(weights):
    """Per-source fraction of outgoing weight remaining unassigned, clamped to ``[0, 1]``.

    For column-simplex Sigma layers this matches ``op.unknown``. Clamping keeps
    overlapping Pi layers (where one source may feed multiple wholes) nonnegative.
    """
    return (1. - weights.float().abs().sum(-2)).clamp(0., 1.)


def mass_at(unused_mass, columns):
    """The unused mass of the column each seat presents.

    Activations are kept in seat order, weights in column order. A seat
    without a column has assigned none of its weight.
    """
    if unused_mass is None:
        return None
    mass = unused_mass.reshape(-1)
    valid = (columns >= 0) & (columns < mass.numel())
    held = mass.index_select(0, columns.clamp(0, mass.numel() - 1).flatten()).view(columns.shape)
    return torch.where(valid, held, torch.ones_like(held))


def unassigned_budget(activations, dims=(0, -1)):
    """What a unit budget leaves over, where no reference neuron divided it."""
    return (1. - activations.float().sum(dims, keepdim=True)).clamp_min(0.)


def unexplained_bias(activations, unused_mass=None, prev_gain=None, *, dims=(0, -1), eps=MIN_BIAS):
    """Propagated bias mass ``max(eps, g_prev + sum_{j,p} a_{j,p} * u_j)`` in ``float32``.

    When the preceding layer is normalized (``sum a + g_prev = 1``) and weights
    are unassigned (``u_j = 1``), the result equals ``1.0`` identically.
    ``unused_mass`` has one entry per row of ``activations`` (and optionally
    per batch). :func:`mass_at` reads it from weight columns.
    """
    act = activations.float()
    if unused_mass is None:
        weighted = act
    else:
        u = unused_mass.float().clamp(0., 1.)
        weighted = act * u.view(*u.shape, *([1] * (act.ndim - u.ndim)))
    unexplained = weighted.sum(dims, keepdim=True)
    if prev_gain is not None:
        prev = prev_gain.gain if isinstance(prev_gain, DivisiveState) else prev_gain
        prev_f = prev.float()
        while prev_f.ndim < unexplained.ndim:
            prev_f = prev_f.unsqueeze(-2)
        if prev_f.shape[-1] == 1 and unexplained.shape[-1] == 1:
            if prev_f.size(-2) == 1 and unexplained.size(-2) > 1:
                pass
            elif unexplained.size(-2) == 1 and prev_f.size(-2) > 1:
                prev_f = prev_f[..., -1:, :]
        unexplained = unexplained + prev_f
    return unexplained.clamp_min(eps)


def variable_reference(bias, mass):
    """Return the divisor reciprocal and its reversible two-channel receipt."""
    if not torch.compiler.is_compiling() and not torch.is_grad_enabled():
        from BreakPacket import current
        page = getattr(current(), 'mlx_scan', None)
        if getattr(getattr(page, 'execute', None), 'backend', None) in ('mlx-native', 'mlx-brick'):
            from ResidentMLX import bias_pair
            inv, gain = bias_pair(bias, mass)
            return inv, DivisiveState(gain, bias)
    denominator = bias + mass
    inv = torch.ones_like(denominator) / denominator
    return inv, DivisiveState(bias * inv, bias)


class DividingNeuron(nn.Module):
    """Fixed divisive circuit, one reference neuron for each competition.

    The reference shares the denominator but casts no vote. Its response
    is an activation, never a concept address or a learned coefficient.
    """
    @staticmethod
    def reference(denominator):
        return torch.ones_like(denominator, dtype=torch.float32) / denominator.float()

    @staticmethod
    def unity(evidence, dims=(0, -1)):
        shape = list(evidence.shape)
        for dim in dims:
            shape[dim] = 1
        return evidence.new_ones((), dtype=torch.float32).expand(shape)

    def forward(self, evidence, dims=(0, -1), *, enabled=True, bias=False, incoming_bias=None):
        if not enabled:
            return evidence, self.unity(evidence, dims)
        if bias and incoming_bias is not None:
            b = incoming_bias.float().clamp_min(MIN_BIAS)
            inv, receipt = variable_reference(b, evidence.float().sum(dims, keepdim=True))
            return (evidence.float() * inv).to(evidence), receipt
        denominator = partition_divisor(evidence, dims, bias=bias)
        gain = self.reference(denominator)
        # One division per competition, shared by every connected seat.
        normalized = evidence * gain if bias else evidence / denominator
        return normalized.to(evidence), gain

    @staticmethod
    def reverse(signal, reference):
        if isinstance(reference, ProductState):
            return MultiplyingNeuron.reverse(signal, reference)
        work = torch.float64 if signal.dtype == torch.float64 else torch.float32
        if isinstance(reference, DivisiveState):
            scale = (reference.gain.to(work) / reference.bias.to(work).clamp_min(MIN_BIAS))
        else:
            scale = reference.to(work)
        return (signal.to(work) / scale).to(signal)


divider = DividingNeuron()


@dataclass(frozen=True)
class ProductState:
    """Reversible multiplicative normalization receipt for ``Pi`` outputs.

    Carries the reference multiplier ``gain`` (``g_Pi in [1, e]``), the
    incoming bias ``bias`` (``B_Pi in [1, e]``), and the boolean active
    support mask ``active`` so ``g_Pi * prod_{active} a == 1`` and reversal
    recovers ``y = a ** d_Pi`` exactly on ``active``.
    """
    gain: torch.Tensor
    bias: torch.Tensor
    active: torch.Tensor
    # log(g) rounds to one for small incoming bias. Retain the divisor.
    divisor: torch.Tensor | None = None

    def scale(self):
        if self.divisor is not None:
            return self.divisor
        log_b = self.bias.float().clamp_min(1.0 + MIN_BIAS).log()
        log_g = self.gain.float().clamp(1.0, math.e).log()
        return log_b / (1.0 - log_g).clamp_min(MIN_BIAS)

    def __getitem__(self, key):
        return ProductState(self.gain[key], self.bias[key], self.active[key], self.scale()[key])

    def clone(self):
        return ProductState(self.gain.clone(), self.bias.clone(), self.active.clone(), self.scale().clone())

    def detach(self):
        return ProductState(self.gain.detach(), self.bias.detach(), self.active.detach(), self.scale().detach())

    def to(self, *args, **kwargs):
        gain = self.gain.to(*args, **kwargs)
        return ProductState(gain, self.bias.to(*args, **kwargs),
                            self.active.to(device=gain.device), self.scale().to(device=gain.device))

    @property
    def shape(self):
        return self.gain.shape

    @property
    def dtype(self):
        return self.gain.dtype

    @property
    def device(self):
        return self.gain.device

    @property
    def ndim(self):
        return self.gain.ndim

    def size(self, dim=None):
        return self.gain.size() if dim is None else self.gain.size(dim)


def rms_support_mask(evidence, dims=(0, -1), *, k=K):
    """Parameter-free Donoho–Johnstone ``tail_rms`` support mask over ``dims``.

    Matches ``SparseGraph.narrow_pool`` so exact zeros and weak background
    noise are excluded without an arbitrary constant cutoff. When the
    competition width ``N <= k``, returns exact ``evidence > finfo.tiny``.
    """
    mag = evidence.float().clamp_min(0.)
    tiny = torch.finfo(torch.float32).tiny
    norm_dims = tuple(sorted({d % mag.ndim for d in dims}))
    other_dims = tuple(d for d in range(mag.ndim) if d not in norm_dims)
    perm = other_dims + norm_dims
    inv_perm = [0] * mag.ndim
    for i, d in enumerate(perm):
        inv_perm[d] = i
    reordered = mag.permute(perm)
    batch_shape = reordered.shape[:len(other_dims)]
    comp_shape = reordered.shape[len(other_dims):]
    flat = reordered.reshape(*batch_shape, -1)
    n = flat.shape[-1]
    width = min(int(k), n)
    if n <= width:
        floor = flat.new_zeros((*batch_shape, 1))
    else:
        # Direct summation avoids cancellation when a few strong readings
        # dominate a nonzero background.
        top = flat.topk(width, dim=-1).indices
        tail_sq = flat.scatter(-1, top, 0.).square().sum(-1, keepdim=True)
        tail_rms = (tail_sq / max(1, n - width)).sqrt()
        floor = 1.25 * math.sqrt(2. * math.log(max(2, n))) * tail_rms
    keep = (flat > floor) & (flat > tiny)
    return keep.reshape(*batch_shape, *comp_shape).permute(inv_perm)


def sigma_from_product(symbols, unused):
    """Subtract assigned log mass from unity, including the vertical reserve."""
    if unused is None:
        return torch.ones_like(symbols.float().sum((0, -1), keepdim=True))
    assigned = 1. - unused.float().clamp(0., 1.)
    log_a = torch.where(symbols > 0, symbols.float().clamp_min(torch.finfo(torch.float32).tiny).log(), 0.)
    spent = (log_a * assigned.view(-1, 1, 1, 1)).sum((0, -1), keepdim=True)
    return (1. + spent).clamp(MIN_BIAS, 1.)


def unexplained_log_bias(activations, unused_mass=None, prev_state=None, *, dims=(0, -1), active=None, eps=MIN_BIAS):
    """Propagated multiplicative log-bias ``B_next = exp(max(eps, l_prev + sum_{A} u_j * (-log a_j)))``.

    When ``prev_state`` is a ``ProductState`` and all outgoing mass is unused
    (``u_j = 1``), ``log(B_next) == 1.0`` and ``B_next == e`` identically.
    """
    act = activations.float()
    tiny = torch.finfo(torch.float32).tiny
    if active is None:
        if isinstance(prev_state, ProductState) and prev_state.active.shape == act.shape:
            active = prev_state.active
        else:
            active = act > tiny
    neg_log = torch.where(active, -act.clamp_min(tiny).log(), act.new_zeros(()))
    if unused_mass is None:
        weighted = neg_log
    else:
        u = unused_mass.float().clamp(0., 1.)
        weighted = neg_log * u.view(*u.shape, *([1] * (act.ndim - u.ndim)))
    log_b = weighted.sum(dims, keepdim=True)
    if prev_state is not None:
        if isinstance(prev_state, ProductState):
            prev_l = (1.0 - prev_state.gain.float().clamp(1.0, math.e).log()).clamp_min(0.)
        else:
            prev_g = prev_state.gain if isinstance(prev_state, DivisiveState) else prev_state
            prev_l = prev_g.float()
        while prev_l.ndim < log_b.ndim:
            prev_l = prev_l.unsqueeze(-2)
        if prev_l.shape[-1] == 1 and log_b.shape[-1] == 1:
            if prev_l.size(-2) == 1 and log_b.size(-2) > 1:
                pass
            elif log_b.size(-2) == 1 and prev_l.size(-2) > 1:
                prev_l = prev_l[..., -1:, :]
        log_b = log_b + prev_l
    return log_b.clamp(eps, 1.0).exp()


class MultiplyingNeuron(nn.Module):
    """Fixed multiplicative normalization circuit on sparse active support.

    Guarantees ``g_Pi * prod_{A} a == 1`` with ``g_Pi in [1, e]`` and exact
    reversibility ``y = a ** d_Pi`` on the active support ``A`` selected by
    ``rms_support_mask``.
    """

    def forward(self, evidence, dims=(0, -1), *, enabled=True, incoming_bias=None, k=K):
        if not enabled:
            ones = torch.ones_like(DividingNeuron.unity(evidence, dims))
            active = evidence > torch.finfo(torch.float32).tiny
            return evidence, ProductState(ones, ones, active, ones)
        work = torch.float64 if evidence.dtype == torch.float64 else torch.float32
        tiny = torch.finfo(work).tiny
        active = rms_support_mask(evidence, dims=dims, k=k)
        ev = evidence.to(work).clamp(0., 1.)
        if incoming_bias is None:
            log_b = torch.ones_like(DividingNeuron.unity(ev, dims), dtype=work)
        else:
            log_b = incoming_bias.to(work).clamp(1., math.e).log().clamp_min(MIN_BIAS)
        neg_log = torch.where(active, -ev.clamp_min(tiny).log(), ev.new_zeros(()))
        d_pi = (log_b + neg_log.sum(dims, keepdim=True)).clamp_min(MIN_BIAS)
        normalized = torch.where(active, (-neg_log / d_pi).exp(), ev.new_zeros(()))
        g_pi = (1.0 - log_b / d_pi).exp()
        return normalized, ProductState(g_pi, log_b.exp(), active, d_pi)

    @staticmethod
    def reverse(signal, state):
        if not isinstance(state, ProductState):
            return DividingNeuron.reverse(signal, state)
        work = torch.float64 if signal.dtype == torch.float64 else torch.float32
        tiny = torch.finfo(work).tiny
        d_pi = state.scale().to(work)
        restored = torch.where(state.active, signal.to(work).clamp_min(tiny).pow(d_pi), signal.to(work).new_zeros(()))
        return restored.to(signal)


multiplier = MultiplyingNeuron()


def _ordered_softmax(logits):
    """Reduce the concept poles and their reference in a fixed FP32 tree.

    A backend-specific denominator can turn an exact tie between two
    readings into a two-ULP lead. Keep the real lead, however small.
    """
    weights = (logits - logits.amax(-1, keepdim=True)).exp()
    # The scalar reference is the last column, after all For/Against pairs.
    total = weights[..., :-1:2] + weights[..., 1:-1:2]
    extra = weights[..., -1:]
    while total.size(-1) > 1:
        half = total.size(-1) // 2
        if total.size(-1) % 2:
            extra = extra + total[..., -1:]
        total = total[..., :half] + total[..., half:2 * half]
    return weights / (total + extra) if total.size(-1) else torch.ones_like(weights)


def concept_softmax(values, *, gains=None, bias=False, incoming_bias=None):
    """A softmax divides active exponentials. Silence has unit reference."""
    live = values > 0
    scores = values.float().masked_fill(~live, -torch.finfo(torch.float32).max)
    if bias:
        # One scalar reference shared by both poles (unit weight 1, or variable b).
        logits = scores.transpose(0, -2).flatten(-2)
        if incoming_bias is not None:
            b = incoming_bias.float().clamp_min(MIN_BIAS).transpose(0, -2).squeeze(-1)
            while b.ndim < logits.ndim:
                b = b.unsqueeze(-1)
            b = b.expand(*logits.shape[:-1], 1)
            ref_logit = b.log()
            probabilities = _ordered_softmax(torch.cat((logits, ref_logit), -1))
            if gains is not None:
                gain_out = probabilities[..., -1:].unsqueeze(-2).transpose(0, -2)
                bias_out = b.unsqueeze(-2).transpose(0, -2)
                gains.append(DivisiveState(gain_out, bias_out))
            return probabilities[..., :-1].reshape_as(scores.transpose(0, -2)).transpose(0, -2).to(values)
        unit = logits.new_zeros((*logits.shape[:-1], 1))
        probabilities = torch.cat((logits, unit), -1).softmax(-1)
        if gains is not None:
            gains.append(probabilities[..., -1:].unsqueeze(-2).transpose(0, -2))
        return probabilities[..., :-1].reshape_as(scores.transpose(0, -2)).transpose(0, -2).to(values)
    if gains is not None:
        # exp(0) is the unit input to the extra neuron. Keep the
        # denominator in the log chart to avoid exponentiating large sums.
        log_z = torch.logsumexp(scores, (0, -1), keepdim=True)
        gains.append(torch.where(live.any((0, -1), keepdim=True), -log_z, 0.).exp())
    return scores.transpose(0, -2).flatten(-2).softmax(-1).reshape_as(
        scores.transpose(0, -2)).transpose(0, -2).masked_fill(~live, 0.).to(values)


def restore_concepts(probabilities, gain):
    """Undo competition before leaving the exponential chart."""
    live = probabilities > 0
    eff_gain = gain.scale() if isinstance(gain, DivisiveState) else gain
    positive = torch.where(live, probabilities.float(), eff_gain)
    return divider.reverse(positive, gain).log().clamp_min(0.).to(probabilities)


def column_simplex(weights, candidates=0):
    """Allocate established edges first, then offer only the remainder
    to candidates. Missing mass is a vacuous edge, never an extra vote.
    The last two axes are destination and source, even in a batched menu.
    """
    boundary = weights.size(-2) - candidates
    fixed, pool = weights.split((boundary, candidates), -2)
    fixed = fixed / fixed.abs().sum(-2, keepdim=True).clamp_min(1.)
    room = (1. - fixed.abs().sum(-2, keepdim=True)).clamp_min(0.)
    if candidates:
        requested = pool.abs().sum(-2, keepdim=True)
        pool = pool * (room / requested.clamp_min(1.e-30)).clamp_max(1.)
        room = (room - pool.abs().sum(-2, keepdim=True)).clamp_min(0.)
        fixed = torch.cat((fixed, pool), -2)
    return fixed, room.squeeze(-2)


def partition_divisor(products, dims, *, bias=False, incoming_bias=None):
    """One common divisor per observation, including both evidence poles."""
    if bias:
        base = 1. if incoming_bias is None else incoming_bias.float().clamp_min(MIN_BIAS)
        return base + products.float().sum(dims, keepdim=True)
    mass = products.sum(dims, keepdim=True)
    # Leave enough headroom for a reduction in the caller's lane order.
    return torch.where(mass > 1., mass * (1. + 4 * torch.finfo(products.dtype).eps), 1.)


def partition(products, dims):
    """Cap total pole mass without amplifying an incomplete observation."""
    return products / partition_divisor(products, dims)


class DelayedColumns(NamedTuple):
    """The complete structural delay block supplied by Salience.past."""
    values: torch.Tensor
    ids: torch.Tensor


def orthogonalize(q):
    """Newton–Schulz retraction for a near-orthonormal frame."""
    return .5 * q @ (3 * torch.eye(q.size(1), device=q.device, dtype=q.dtype) - q.T @ q)


def _basis(w):
    """Parallel cyclic Jacobi rotations of the small row Gram matrix.

    Only used to initialize a bank or reconcile its projected support. Fixed
    sweeps avoid convergence reads and Metal linalg's CPU fallback.
    """
    n = w.size(0)
    eye = torch.eye(n, device=w.device, dtype=w.dtype)
    if n < 2:
        return eye
    width = n + n % 2
    # The final participant in an odd group is a bye.
    order = torch.arange(width, device=w.device)
    match = torch.stack([torch.cat((order[:1], order[1:].roll(t))) for t in range(width - 1)])
    partner = match.flip(1).gather(1, match.argsort(1))[:, :n]
    partner = torch.where(partner < n, partner, order[:n])
    a = w @ w.T
    q = eye
    for _ in range(7):
        for other in partner.unbind():
            diag = a.diagonal()
            b = a[order[:n], other]
            diff = diag - diag[other]
            sign = torch.where(diff == 0, torch.where(order[:n] < other, 1., -1.), diff.sign())
            tangent = 2 * b * sign / (diff.abs() + torch.hypot(diff, 2*b)).clamp_min(1e-30)
            tangent = torch.where(order[:n] == other, 0., tangent)
            c = torch.rsqrt(1 + tangent.square())
            # The block rotation has two entries per column. Apply directly
            # instead of forming three dense square matrix products.
            sn = tangent * c
            q = q * c + q.index_select(1, other) * sn
            a = a * c + a.index_select(1, other) * sn
            a = a * c[:, None] + a.index_select(0, other) * sn[:, None]
            a = .5 * (a + a.T)
    return orthogonalize(q)


def _work(t):
    """An operator works in float32 unless it is given float64."""
    return t if t.dtype == torch.float64 else t.float()


@torch.no_grad()
def factors(w):
    with torch.autocast(w.device.type, enabled=False):
        # A float64 bank keeps its precision; everything narrower works in float32.
        return _factors(_work(w))


def _factors(w):
    """Thin factors of a signed bank, including rank-deficient inputs."""
    if not w.numel():
        return w.new_empty(w.size(0), 0), w.new_empty(0), w.new_empty(w.size(1), 0)
    transposed = w.size(0) > w.size(1)
    a = w.T if transposed else w
    u = _basis(a)
    v = a.T @ u
    s = v.norm(dim=0)
    s, at = s.sort(descending=True)
    u, v = u[:, at], v[:, at]
    # Only the reciprocal is regularized. Retain small forward gains.
    cutoff = (s.amax() * torch.finfo(s.dtype).eps).clamp_min(torch.finfo(s.dtype).tiny)
    # Measure gain after projection. A null mode can have a nonzero
    # raw norm from rounding along earlier modes, and once the true
    # directions are placed a further one projects to rounding even if
    # fixed sweeps left its raw gain above the cutoff. An independent
    # direction keeps at least half its length.
    cols, gains = [], []
    for i in range(len(s)):
        vec = v[:, i]
        if i:
            prior = torch.stack(cols, 1)
            vec = vec - prior @ (prior.T @ vec)
            index = prior.square().sum(1).argmin().view(1)
            unit = torch.zeros_like(vec).scatter(0, index, 1.)
            unit = unit - prior @ prior.index_select(0, index).flatten()
        else:
            unit = torch.zeros_like(vec).index_fill(0, at.new_zeros(1), 1.)
        gain = vec.norm()
        keep = (gain > cutoff) & (gain > .5 * s[i])
        gains.append(torch.where(keep, gain, 0.))
        cols.append(F.normalize(torch.where(keep, vec, unit), dim=0, eps=torch.finfo(v.dtype).tiny))
    v = orthogonalize(torch.stack(cols, 1))
    s = torch.stack(gains)
    return (v, s, u) if transposed else (u, s, v)


FRAME_NAMES = ('_local_u', '_local_s', '_local_v')


def prepare_frame_load(layer, state, prefix):
    """Declare optional frame buffers for both checkpoint and strict torch loads."""
    keys = [prefix + name for name in FRAME_NAMES]
    if not any(k in state for k in keys):
        if hasattr(layer, '_local_s'):
            for name in FRAME_NAMES:
                delattr(layer, name)
        return
    if hasattr(layer, 'candidate_weight'):
        ref = layer.candidate_weight
        m, n = ref.shape
        extra = getattr(layer, 'rf_capacity', 0)
    else:
        ref = next(layer.parameters(recurse=False))
        m, n = ref.shape if ref.ndim == 2 else ref[0].T.shape
        extra = 0
    r = min(m, n)
    for k, size in zip(keys, ((m + extra, r), (r,), (n, r)), strict=True):
        if k not in state or state[k].shape != size:
            raise ValueError(f'incomplete or incompatible factor frame: {k}')
    for name, k in zip(FRAME_NAMES, keys, strict=True):
        if not hasattr(layer, name):
            layer.register_buffer(name, torch.empty_like(state[k], dtype=torch.float32, device=ref.device))


def frame_of(layer):
    return layer._local_u, layer._local_s, layer._local_v


@torch.no_grad()
def initialize_frame(layer, weights, reserve=0):
    """One import from a legacy dense snapshot. Subsequent writes target buffers."""
    if hasattr(layer, '_local_s'):
        return
    u, s, v = factors(weights)
    if reserve:
        u = F.pad(u, (0, 0, reserve, 0))
    for name, tensor in zip(FRAME_NAMES, (u, s, v), strict=True):
        layer.register_buffer(name, tensor.contiguous())


def stage_frame(layer, triple, updates):
    for current, proposed in zip(frame_of(layer), triple, strict=True):
        updates[current] = proposed


def row_inverse(weight):
    """Greville row extensions for transient views without a singular frame.

    A support mask or an absolute value changes the row space. Extend the
    inverse itself, never form singular vectors or an inverse Gram matrix.
    Use the shorter axis. The dependence test is local to the added row.
    """
    with torch.autocast(weight.device.type, enabled=False):
        if weight.size(0) > weight.size(1):
            return row_inverse(weight.T).T
        w = weight.float()
        inverse = w.new_empty(w.size(1), 0)
        if not w.numel():
            return inverse
        floor = (w.square().sum(1).amax() * 2.**-24).clamp_min(2.**-40)
        for i, row in enumerate(w.unbind()):
            if i:
                d = row @ inverse
                residual = row - d @ w[:i]
                # Reproject to limit cancellation for nearly dependent rows.
                correction = residual @ inverse
                residual = residual - correction @ w[:i]
                d = d + correction
                dependent = inverse @ d / (1. + d.square().sum())
            else:
                residual = row
                dependent = torch.zeros_like(row)
            gain = residual.square().sum()
            col = torch.where(gain > floor, residual / gain.clamp_min(floor), dependent)
            if i:
                inverse = inverse - col[:, None] * d
            inverse = torch.cat((inverse, col[:, None]), 1)
        return inverse


def advance_frame(triple, change):
    """Apply a local coefficient correction to a frozen thin frame.

    Diagonal correlations teach gain. The tangent components rotate the
    two bases. Bound their Frobenius norm before Newton–Schulz, including
    when a gain is zero. No division by a gap between singular values.
    """
    u, s, v = triple
    with torch.autocast(u.device.type, enabled=False):
        change = change.float()
        def move(q, drive, *, ordered=False):
            cross = q.T @ drive
            # Break the symmetry of repeated (especially zero) gains.
            # Sanger's ordered projection on one side retains off-diagonal
            # signals that symmetric projection on both sides would erase.
            normal = (cross.triu() + cross.T.triu(1) if ordered else (cross + cross.T) * .5)
            tangent = drive - q @ normal
            length = tangent.norm()
            step = tangent / torch.maximum(length * 4., s.norm().clamp_min(1.e-6))
            moved = orthogonalize(orthogonalize(orthogonalize(q + step)))
            return torch.where(length > 0, moved, q)
        left = move(u, change @ v, ordered=True)
        right = move(v, change.T @ u)
        gain = s + (left * (change @ right)).sum(0)
        return torch.where(gain < 0, -left, left), gain.abs(), right


def materialize(triple):
    u, s, v = triple
    with torch.autocast(u.device.type, enabled=False):
        return (u * s) @ v.T


def inverse_matrix(triple):
    u, s, v = triple
    if not s.numel():
        return v.new_zeros(v.size(0), u.size(0))
    cutoff = (s.amax() * 2.**-12).clamp_min(2.**-20)
    reciprocal = torch.where(s > cutoff, s.reciprocal(), 0.)
    with torch.autocast(u.device.type, enabled=False):
        return (v * reciprocal) @ u.T


@torch.library.custom_op("basicmodel::published_inverse", mutates_args=())
def _published_inverse(w: torch.Tensor) -> torch.Tensor:
    """Keep the fixed Jacobi sweeps out of Dynamo's unrolled backward graph."""
    return inverse_matrix(factors(w))


@_published_inverse.register_fake
def _inverse_shape(w):
    return w.new_empty((w.size(1), w.size(0)), dtype=torch.float64 if w.dtype == torch.float64 else torch.float32)


def paired(w, x):
    """Split signed edges, never evidence. x is [source, ..., 2]."""
    if not w.size(1):
        return x.new_zeros(len(w), *x.shape[1:])
    flat = x.flatten(1, -2) if x.ndim > 2 else x[:, None]
    work_dtype = torch.float64 if (w.dtype == torch.float64 or x.dtype == torch.float64) else torch.float32
    with torch.autocast(x.device.type, enabled=False):
        w_work = w if w.dtype == work_dtype else w.to(work_dtype)
        if flat.dtype != work_dtype:
            flat = flat.to(work_dtype)
        # Select a right derivative at zero so a silent head can learn.
        pos = torch.where(w_work >= 0, w_work, 0.)
        # Keep each source block in place. Concatenation copies both
        # full panels at every tick of the unrolled native scan.
        y = pos @ flat.flatten(1) + (-w_work).relu() @ flat.flip(-1).flatten(1)
    y = y.reshape(len(w), *x.shape[1:])
    return y if y.dtype == x.dtype else y.to(x)


def filtered_pair(w, x):
    """Two gates on one percept presence, each illuminating its own pole."""
    if not w.size(1):
        return x.new_zeros(len(w), *x.shape[1:])
    with torch.autocast(x.device.type, enabled=False):
        w = _work(w)
        pos = w.relu() @ x[..., 0].reshape(w.size(1), -1).to(w.dtype)
        neg = (-w).relu() @ x[..., 1].reshape(w.size(1), -1).to(w.dtype)
    return torch.stack((pos, neg), -1).reshape(len(w), *x.shape[1:]).to(x)


def gather_dot(indices, weights, x):
    """Each promoted row reads just K addresses, independently on both poles."""
    lanes = x[indices.clamp_min(0)]
    shape = (*weights.shape, *([1] * (x.ndim - 1)))
    w = weights.masked_fill(indices < 0, 0.).view(shape)
    return (w.relu() * lanes + (-w).relu() * lanes.flip(-1)).sum(1).to(x)


class _Inverse(torch.autograd.Function):
    """Constant-rank Moore–Penrose derivative without differentiating Jacobi."""
    @staticmethod
    def forward(ctx, w, m):
        ctx.save_for_backward(w, m)
        return m

    @staticmethod
    def backward(ctx, g):
        w, m = ctx.saved_tensors
        with torch.autocast(w.device.type, enabled=False):
            g, w = g.to(m.dtype), w.to(m.dtype)
            gm = g @ m.mT
            a = g.mT @ m
            grad_w = (-m.mT @ gm + (a - (w @ m) @ a) @ m.mT
                      + m.mT @ (gm.mT - (gm.mT @ m) @ w))
            return grad_w.to(w), None


class Operator:
    """One signed map, two execution layouts and one joint pseudoinverse."""

    def __init__(self, weights, rows=None, *, held=None, narrow=0, record=False,
                 chart='sigma', rank=None, lazy=False, frame=None, projected=False, nonneg=False, literal=False):
        self.rows, self.held, self.narrow = rows, held, narrow
        self.chart = chart
        self.nonneg = bool(nonneg)
        self.rank = min(weights.shape) if rank is None else rank
        if not 0 <= self.rank <= min(weights.shape) or chart not in ('sigma', 'pi'):
            raise ValueError('invalid operator rank or chart')
        self.samples = [] if record else None
        self.weight = _work(weights)
        self._triple = self._inverse = self._absolute_inverse = self.free_inverse = None
        self._literal_gate = None
        self._pool_sign = self._pool_mandatory = None
        self.projected = projected
        if frame is not None or projected:
            self._triple = frame
            if frame is not None:
                self.rank = len(frame[1])
            if literal:
                # A dense published Pi uses independent literals. Build its
                # support once per frame, without sparse signed pool tables.
                self._literal_gate = self._literal_support()
            else:
                self._layout()
        elif not lazy or held is not None or narrow or rank is not None:
            self.refresh(weights)

    @property
    def triple(self):
        if self._triple is None:
            # Forming the Gram matrix squares the condition number.
            # Accumulate the lazy CPU factorization in double precision,
            # then publish in the operator's working dtype. A published
            # learning frame and the Metal path never pass through this cast.
            if self.weight.device.type == 'cpu' and self.weight.dtype == torch.float32:
                self._triple = tuple(x.float() for x in factors(self.weight.double()))
            else:
                self._triple = factors(self.weight)
        return self._triple

    @property
    def U(self):
        return self.triple[0]

    @property
    def sigma(self):
        return self.triple[1]

    @property
    def V(self):
        return self.triple[2]

    @property
    def M(self):
        if self._inverse is not None:
            return self._inverse
        if torch.compiler.is_compiling():
            if self.projected:
                return row_inverse(self.weight)
            if self._triple is not None:
                return inverse_matrix(self.triple)
            return _published_inverse(self.weight.detach())
        if self.projected:
            self._inverse = row_inverse(self.weight)
        else:
            self._inverse = inverse_matrix(self.triple)
        return self._inverse

    def _map(self, conditional=False, support=None):
        w = self.weight
        free_inv = self.free_inverse
        if conditional and free_inv is None and self.projected and self.held is not None:
            free = self.weight.clone()
            free[:, self.held] = 0
            free_inv = row_inverse(free)
            if not torch.compiler.is_compiling():
                self.free_inverse = free_inv
        if conditional and free_inv is None:
            raise ValueError("no held layout published for this operator")
        if conditional and (support is not None or w.requires_grad):
            w = w.clone()
            w[:, self.held] = 0
        if support is not None:
            w = w * support.to(w)
            m = row_inverse(w) if self.projected else inverse_matrix(factors(w))
        else:
            m = free_inv if conditional else self.M
        return _Inverse.apply(w, m) if w.requires_grad and torch.is_grad_enabled() else m

    @torch.no_grad()
    def refresh(self, weights):
        self.weight = _work(weights.detach()).clone()
        u, s, v = factors(self.weight)
        r = self.rank
        self._triple = (u[:, :r], s[:r], v[:, :r])
        with torch.autocast(weights.device.type, enabled=False):
            rebuilt = (self.U * self.sigma) @ self.V.T
        # Exact zeros belong to topology. Preserve declared unit exponents
        # at the mandatory-factor boundary through fp32 retraction.
        if r < len(s):
            self.weight = rebuilt
        else:
            boundary = self.weight == 0
            if self.chart == 'pi':
                boundary = boundary | (self.weight.abs() == 1)
            self.weight = torch.where(boundary, self.weight, rebuilt)
        if self.nonneg:
            self.weight = self.weight.clamp_min(0)
        self._inverse = inverse_matrix(self.triple)
        self._absolute_inverse = None
        self.free_inverse = None
        if self.held is not None:
            free = self.weight.clone()
            free[:, self.held] = 0
            self.free_inverse = inverse_matrix(factors(free))
        self._layout()

    def _layout(self):
        self._literal_gate = None
        if self.narrow and self.weight.size(1):
            self.indices = self.weight[:self.narrow].abs().topk(min(K, self.weight.size(1)), 1).indices
            self.weights = self.weight[:self.narrow].gather(1, self.indices)
        else:
            self.indices = self.weight.new_empty((self.narrow, 0), dtype=torch.long)
            self.weights = self.weight.new_empty((self.narrow, 0))
        if self.chart == 'pi':
            connected = (self.indices >= 0) & (self.weights > 0)
            self.pi_edges = connected, connected.any(1)
            self.direct_routes = None
            pool = self.weight[self.narrow:]
            self._pool_sign = pool.sign()
            self._pool_mandatory = torch.where(pool.abs() >= 1., self._pool_sign, 0.)
        else:
            self._pool_sign = self._pool_mandatory = None

    @torch.no_grad()
    def candidate_rows(self, count):
        """One small random loading per row keeps the added Gram diagonal."""
        # Sanger updates need not leave the gains sorted. Sample only modes
        # with usable gain, including after a rank-deficient initialization.
        s = self.sigma
        cutoff = (s.amax() * 2.**-12).clamp_min(2.**-20)
        draw = torch.rand(count, self.rank, device=s.device)
        modes = draw.masked_fill(s <= cutoff, -1.).argmax(1, keepdim=True)
        amplitude = torch.rand(count, 1, device=s.device, dtype=s.dtype)
        amplitude = (amplitude + .5) * (1. / 256)
        amplitude = torch.where(torch.rand_like(amplitude) < .5, -amplitude, amplitude)
        # Exactly one mode per new row. No need to materialize a dense
        # product with the entire right frame.
        idx = modes.flatten()
        added = amplitude * s.index_select(0, idx)[:, None] * self.V.index_select(1, idx).T
        return modes, amplitude, added

    @torch.no_grad()
    def append_candidates(self, rows):
        """Grow a published output frame at consolidation, without changing rank.

        Supply seat IDs for addressed operators and a count otherwise.
        Existing edges, including structural zeroes, stay bit-identical.
        """
        if self._triple is None or not self.rank:
            raise ValueError("candidate growth requires a published, nonempty frame")
        if self.samples:
            raise ValueError("consolidate recorded samples before growing a frame")
        if self.rows is None:
            if not isinstance(rows, int) or rows < 0:
                raise ValueError("expected a nonnegative candidate count")
            count = rows
        else:
            if not isinstance(rows, torch.Tensor) or rows.ndim != 1 or rows.dtype != self.rows.dtype:
                raise ValueError("expected a vector of candidate seat IDs")
            count = len(rows)
        if not count:
            return
        with torch.autocast(self.weight.device.type, enabled=False):
            modes, amplitude, added = self.candidate_rows(count)
            loading = self.U.new_zeros(count, self.rank).scatter_(1, modes, amplitude)
            # [U; L]^T [U; L] = I + diag(sum_rows(L**2)). Absorb the
            # column norms into s so retraction cannot move old weights.
            norms = (1. + loading.square().sum(0)).sqrt()
            u = torch.cat((self.U, loading)) / norms
            triple = u, self.sigma * norms, self.V
            free = self.free_inverse
            if free is not None:
                # Each new row is in the old row space even after masking
                # held inputs. Greville's dependent-row update uses only
                # matrix products and a scalar denominator per addition.
                restricted = added.clone()
                restricted[:, self.held] = 0
                for row in restricted.unbind():
                    d = row @ free
                    col = (free @ d) / (1. + d.square().sum())
                    free = torch.cat((free - col[:, None] * d, col[:, None]), 1)
            if self.rows is not None:
                self.rows = torch.cat((self.rows, rows))
            self.weight = torch.cat((self.weight, added))
            self._literal_gate = None
            self._triple = triple
            self._inverse = inverse_matrix(triple)
            self._absolute_inverse = None
            self.free_inverse = free

    def apply(self, x):
        with torch.autocast(x.device.type, enabled=False):
            y = self.weight @ x.reshape(len(x), -1).to(self.weight.dtype)
        return y.reshape(len(self.weight), *x.shape[1:]).to(x)

    def restricted_inverse(self, y, support):
        """Reconstruct each observation on its own admissible source columns."""
        if support.ndim == 1:
            return Operator(self.weight * support, lazy=True).inverse(y)
        # Numeric percepts have a different bracket per stream and extent.
        # Factor each restricted map before projection, including empty masks.
        masks = support.expand(*y.shape[1:], self.weight.size(1)).flatten(0, -2)
        with torch.autocast(y.device.type, enabled=False):
            w = self.weight * masks[:, None, :]
            m = torch.vmap(lambda a: inverse_matrix(factors(a)))(w)
            if w.requires_grad and torch.is_grad_enabled():
                m = _Inverse.apply(w, m)
            x = torch.bmm(m, y.to(m.dtype).flatten(1).T.unsqueeze(-1))
        return x.squeeze(-1).T.reshape(self.weight.size(1), *y.shape[1:]).to(y)

    def inverse(self, y, *, conditional=False, columns=None):
        m = self._map(conditional)
        if columns is not None:
            m = m.index_select(0, columns)
        with torch.autocast(y.device.type, enabled=False):
            x = m @ y.reshape(len(y), -1).to(m.dtype)
        return x.reshape(len(m), *y.shape[1:]).to(y)

    @property
    def observing(self):
        """A prepared ring bank belongs to opening and live ascent only.

        A retained accumulator is also used by replay, decoding and commit.
        Its existence alone must never authorize another learning sample.
        """
        return self.samples is not None and (
            not getattr(self, 'pump_only', False) or self.sample_live is not None)

    def record_sample(self, x, y):
        if not getattr(self, 'bounded_samples', False):
            self.samples.append((x, y))
            return
        # Fixed schedules execute masked tail ticks. The recurrent state
        # freezes on those ticks, but Oja sums are side effects outside it.
        live = getattr(self, 'sample_live', None)
        tick = getattr(self, 'scan_events', None)
        if tick is not None:
            # This list exists only while tracing one round. Capture the
            # predicate used by the sums, not a mutable scalar clock view.
            tick.append(live if live is not None else x.new_ones((), dtype=torch.bool))
        elif live is not None:
            if self.sample_mass is None:
                self.sample_mass = x.new_full((), self.sample_count if self.samples else 0,
                                              dtype=torch.float32)
            self.sample_mass.copy_(torch.where(live, self.sample_mass + 1., self.sample_mass))
        elif getattr(self, 'sample_mass', None) is not None:
            self.sample_mass.add_(1)
        if live is not None:
            x = torch.where(live, x, 0.)
            y = torch.where(live, y, 0.)
        if self.samples:
            u, v = self.samples[0]
            self.sample_count += 1
            u.add_(x)
            v.add_(y)
        else:
            self.sample_count = 1
            dtype = self.weight.dtype
            self.samples = [(x.to(dtype).clone(), y.to(dtype).clone())]

    def extend_sample(self, x, y):
        """Additional inputs to the same encounter, with no second clock tick."""
        live = getattr(self, 'sample_live', None)
        if live is not None:
            x = torch.where(live, x, 0.)
            y = torch.where(live, y, 0.)
        u, v = self.samples[-1]
        u.add_(x)
        v.add_(y)

    def sample_matrices(self):
        if getattr(self, 'sample_mass', None) is not None:
            u, v = self.samples[0]
            inv = self.sample_mass.clamp_min(1).reciprocal()
            return u * inv, v * inv
        if getattr(self, 'bounded_samples', False) and getattr(self, 'sample_count', 0) > 1:
            u, v = self.samples[0]
            inv = 1.0 / self.sample_count
            return u * inv, v * inv
        return tuple(torch.cat(parts, 1) for parts in zip(*self.samples))

    def forward(self, x, *, filtered=False):
        if filtered:
            y = filtered_pair(self.weight, x)
        else:
            y = paired(self.weight[self.narrow:], x)
            if self.narrow:
                y = torch.cat((gather_dot(self.indices, self.weights, x), y))
        if not torch.compiler.is_compiling() and self.observing:
            # Keep a matched summary for each pole, never a full activation tape.
            self.record_sample(x.detach().reshape(len(x), -1, 2).mean(1),
                               y.detach().reshape(len(y), -1, 2).mean(1))
        return y

    def reverse_product(self, logs):
        """Diagonalize the paired log map in pole sum and difference coordinates."""
        if self._absolute_inverse is None and getattr(self, 'local_frame', False):
            self._absolute_inverse = row_inverse(self.weight.abs())
        if self._absolute_inverse is None:
            self._absolute_inverse = (_published_inverse(self.weight.detach().abs())
                                      if torch.compiler.is_compiling() else inverse_matrix(factors(self.weight.abs())))
        with torch.autocast(logs.device.type, enabled=False):
            a, b = logs.to(self.weight.dtype).reshape(len(logs), -1, 2).unbind(-1)
            total = self._absolute_inverse @ (a + b)
            net = self.M @ (a - b)
            out = torch.stack((total + net, total - net), -1) * .5
        return out.reshape(self.weight.size(1), *logs.shape[1:]).to(logs)

    def _literal_support(self):
        """One binary map and a required count per product for the published weights."""
        w = self.weight
        mandatory = w >= 1
        count = mandatory.to(w.dtype).sum(1, keepdim=True)
        required = torch.where(count > 0, mandatory, w > 0)
        return required.to(w.dtype), count.clamp_min(1)

    def literal_logs(self, logs, x):
        """Contract log magnitudes and a single literal support map.

        With mandatory factors, all of them must be live. That also proves
        presence. Otherwise any positive edge suffices. Disconnected rows
        cannot reach the minimum count of one.
        """
        with torch.autocast(x.device.type, enabled=False):
            w = self.weight
            required, count = self._literal_gate if self._literal_gate is not None else self._literal_support()
            live = (x > 0).to(w.dtype).reshape(len(x), -1)
            supported = required @ live >= count
            product = w @ logs.to(w.dtype).reshape(len(x), -1)
            result = torch.where(supported, product, -torch.inf)
            return result.reshape(len(w), *logs.shape[1:]).to(logs)

    def product(self, logs, x):
        """Exit the log chart, preserving absent inputs and mandatory zeroes."""
        if self.chart != 'pi':
            raise ValueError('expected a log chart')
        w = self.weight
        absent = (x <= 0).float()
        pool = w[self.narrow:]
        mandatory = torch.where(pool.abs() >= 1., pool.sign(), 0.)
        hard = paired(mandatory, absent)
        if self.narrow:
            hard = torch.cat((gather_dot(self.indices, self.weights.sign(), absent), hard))
        # Presence follows the same polarity routing as the exponents.
        # A live but disconnected source cannot enable an absent product.
        present = paired(pool.sign(), (x > 0).float())
        if self.narrow:
            present = torch.cat((gather_dot(self.indices, self.weights.sign(), (x > 0).float()), present))
        valid = (present > 0) & (hard == 0)
        return torch.where(valid, logs, -torch.inf).exp()

    def reverse(self, y, *, conditional=False, columns=None, known=None, support=None, filtered=False):
        if known is not None:
            supplied, held = known
            held = torch.as_tensor(held, dtype=torch.long, device=y.device)
            if supplied.ndim < y.ndim:
                supplied = torch.stack((supplied, torch.zeros_like(supplied)), -1)
            y = y - paired(self.weight.index_select(1, held), supplied)
            if not conditional:
                free = torch.ones(self.weight.size(1), device=y.device, dtype=torch.bool)
                free.scatter_(0, held, False)
                support = free if support is None else support & free
        m = self._map(conditional, support)
        read = filtered_pair if filtered else paired
        return read(m if columns is None else m.index_select(0, columns), y)

    @torch.no_grad()
    def oja_frame(self, x, y, rate):
        with torch.autocast(x.device.type, enabled=False):
            return self._oja_frame(x, y, rate)

    def _oja_frame(self, x, y, rate):
        """Matched input/output columns. Sanger updates and diagonal regression."""
        x, y = x.to(self.weight.dtype).flatten(1), y.to(self.weight.dtype).flatten(1)
        if not x.size(1) or not self.weight.numel():
            return self.triple
        scale = torch.maximum(x.norm(dim=0), y.norm(dim=0)).clamp_min(1.)
        x, y = x / scale, y / scale
        a, b = self.V.T @ x, self.U.T @ y
        def step(q, samples, projections):
            update = samples @ projections.T - q @ (projections @ projections.T).triu()
            return orthogonalize(orthogonalize(q + (rate / x.size(1)) * update))
        v, u = step(self.V, x, a), step(self.U, y, b)
        sigma = (self.sigma + rate * ((b - self.sigma[:, None]*a)*a).mean(1)).clamp_min(0)
        return u, sigma, v

    @torch.no_grad()
    def oja(self, x, y, rate, *, defer_refresh=False):
        u, sigma, v = self.oja_frame(x, y, rate)
        w = materialize((u, sigma, v))
        if self.narrow:
            old = self.weight[:self.narrow]
            w[:self.narrow] = w[:self.narrow].masked_fill(old == 0, 0.)
        if defer_refresh:
            # Apply all brick-local support changes before retracting once.
            return w
        if self.narrow:
            self.refresh(w)
        else:
            self.weight = w.clamp_min(0) if self.nonneg else w
            self._literal_gate = None
            self._triple = (u, sigma, v)
            self._inverse = inverse_matrix(self.triple)
            self._absolute_inverse = None
            if self.chart == 'pi':
                pool = self.weight[self.narrow:]
                self._pool_sign = pool.sign()
                self._pool_mandatory = torch.where(pool.abs() >= 1., self._pool_sign, 0.)
            if self.held is not None:
                free = w.clone()
                free[:, self.held] = 0
                self.free_inverse = inverse_matrix(factors(free))


class SignedSigmaMap(nn.Module):
    """Single-``W`` signed Sigma map over paired positive/negative input poles."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = True,
                 device=None, dtype=None):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        factory = {'device': device, 'dtype': dtype}
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), **factory))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, **factory))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.to(self.weight)
        lanes = torch.stack((x_in.relu(), (-x_in).relu()), -1)
        out = paired(self.weight, lanes.movedim(-2, 0)).movedim(0, -2)
        y = out[..., 0] - out[..., 1]
        if self.bias is not None:
            y = y + self.bias
        return y.to(x.dtype)


def cost_pi_product(logs, powers, *, menu=False):
    """Paired log product on a shared state or on selected per-event rows."""
    # A signed exponent swaps the input poles on a negative edge.
    pos, neg = logs.unbind(-2)
    def project(x, w):
        if menu:
            # Keep the reduction shape independent of the menu width. A
            # flattened GEMM can change tiling when an operator is dropped.
            return torch.bmm(x.expand(w.size(0), -1, -1),
                             w.transpose(1, 2)).transpose(0, 1)
        return (w * x[:, None]).sum(-1)
    mass = project(pos + neg, powers.abs())
    net = project(pos - neg, powers)
    return ((mass + net) * .5).clamp_max(0).exp(), ((mass - net) * .5).clamp_max(0).exp()


def cost_pi_inverse(powers):
    """Thin signed log-chart inverse for a batch of executed operators.

    Bound the Gram spectrum by its trace. Fixed Newton–Schulz products
    approximate the reciprocal on supported modes without a device read.
    The product with W.T annihilates exact null directions.
    """
    transpose = powers.transpose(1, 2)
    gram = powers @ transpose
    scale = powers.square().sum((1, 2), keepdim=True).clamp_min(2.**-40)
    eye = torch.eye(powers.size(1), device=powers.device, dtype=powers.dtype)
    remainder = eye - gram / scale
    inv = eye / scale
    # Phase exponents have much greater mass than individual encoder
    # coordinates. Resolve the weaker modes, then refine against the
    # original map to avoid squaring its condition number again.
    for _ in range(19):
        inv = inv @ (eye + remainder)
        remainder = remainder @ remainder
    result = transpose @ inv
    for _ in range(2):
        result = result @ (2 * eye - powers @ result)
    return result


def counted_scan(page, banks, advance, initial, count, session, *, standalone, shared_tick=False):
    """Carry logical sample counts explicitly across the native scan cut.

    The first contact has already run. Some banks saw an opening sample
    before that contact, so preserve each offset separately. Do not publish
    the rehearsal's scalar writes alongside the returned recurrent state.
    """
    banks = tuple(op for op in banks if op.sample_mass is not None)
    if not banks:
        return page.repeat(advance, initial, count, session, standalone=standalone)
    # In a pump every sampled bank observes the same encounter. Keep
    # the offsets (including located opening work) OUTSIDE the unrolled
    # program. Its only clock is elapsed live time, independent of order.
    offsets = torch.stack([op.sample_mass for op in banks]).int()
    clocks = offsets.new_zeros(1) if shared_tick else offsets

    def step(state):
        # Do not split and reassemble the recurrent clock through nine
        # floating-point views. The only recurrent update is one integer
        # vector add. Preserve banks with zero or multiple observations.
        events = [[] for _ in banks]
        for bank, row in zip(banks, events, strict=True):
            bank.scan_events = row
        try:
            updated = advance(state[:-1])
        finally:
            for bank in banks:
                bank.scan_events = None
        if shared_tick:
            if any(len(row) != 1 for row in events):
                raise RuntimeError(f'expected one pump sample per bank, got {list(map(len, events))}')
            live = events[0][0]
            if any(row[0] is not live for row in events):
                raise RuntimeError('pump banks did not share the same live predicate')
            return (*updated, state[-1] + live.reshape(1).int())

        def increment(row):
            if not row:
                return state[-1].new_zeros(())
            if len(row) == 1:
                return row[0].int()
            return torch.stack(row).sum(dtype=torch.int32)
        return (*updated, state[-1] + torch.stack([increment(row) for row in events]))

    result = page.repeat(step, (*initial, clocks), count, session, standalone=standalone)
    final = offsets + result[-1] if shared_tick else result[-1]
    for bank, mass in zip(banks, final.unbind(), strict=True):
        bank.sample_mass = mass.float()
    return result[:-1]


def product_metrics(symbols, state, dims=(0, -1)):
    """Tensor diagnostics for one Pi page, including empty competitions."""
    log_a = torch.where(state.active, symbols.float().log(), 0.)
    residual = (log_a.sum(dims, keepdim=True) + state.gain.float().log()).abs()
    return torch.stack((state.active.float().mean(), (symbols == 0).float().mean(), residual.max()))


class ProductReport:
    """Aggregate eager exam readings with a single host read per suite."""
    def __init__(self):
        self.pages = []
        self.size = 0

    def __call__(self, module, inputs, result):
        symbols, state = result
        if symbols.numel():
            with torch.no_grad():
                active, zero, residual = product_metrics(symbols, state).unbind()
                count = symbols.numel()
                positive = (inputs[0] > 0).float().sum()
                self.pages.append(torch.stack((active * count, zero * count, positive, residual)))
                self.size += count

    def summary(self):
        if not self.size:
            return dict(pages=0)
        stats = torch.stack(self.pages)
        a, z, p, residual = torch.cat((stats[:, :3].sum(0) / self.size, stats[:, 3].amax().view(1))).tolist()
        return dict(pages=len(self.pages), entries=self.size, positive_in=p,
                    active_fraction=a, zero_rate=z, max_log_residual=residual)
