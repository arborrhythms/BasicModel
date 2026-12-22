"""Paired evidence layers and compatibility primitives for older model families.

Graph and dense layers share SigmaPiOperator. The older iterative helpers
remain available to non-Sigma/Pi callers (e.g. masked verb actions).
"""
from __future__ import annotations

import math

from SigmaPiOperator import Operator, factors, frame_of, materialize, row_inverse

from RoundTensors import index_range, as_index
import torch
from torch import nn
from torch.nn import functional as F

from Layers import (
    EPS_LOG,
    Layer,
    SelectedSigma,
    SparsePiLDU,
    bounded_atanh,
    clamp_activation,
    first_held,
    membership_log,
    meronomy_d_max_stable,
    signed_lanes,
    unit_apply,
)


# ---------------------------------------------------------------------------
# Solve-free sparse / iterative primitives
# ---------------------------------------------------------------------------

@torch.no_grad()
def _build_svd_cache(n_dim: int, matvec, live_mask_1d: torch.Tensor,
                     max_svd_rank: int, rcond: float, device, dtype):
    """Build compact exact SVD factors ``(U, s_inv, Vh)`` for an ``n_dim x n_dim`` operator."""
    if n_dim <= 0 or n_dim > int(max_svd_rank):
        return None
    u, s, v = factors(matvec(torch.eye(n_dim, device=device, dtype=dtype)))
    cutoff = (s.amax() * rcond).clamp_min(2. ** -20)
    return u, torch.where(s > cutoff, s.reciprocal(), 0.), v.T


def _occupied_inverse(matvec, rhs, live):
    """Compatibility view for slot-addressed inputs outside a prepared bank."""
    if not rhs.numel():
        return torch.zeros_like(rhs)
    eye = torch.eye(len(rhs), device=rhs.device, dtype=rhs.dtype)
    weight = matvec(eye.reshape(len(rhs), *([1] * (rhs.ndim-2)), len(rhs))).reshape_as(eye)
    return Operator(weight, lazy=True).inverse(rhs).masked_fill(~live, 0.)


def _cached_inverse(u, reciprocal, vt, rhs, live, matvec):
    """Reuse published factors and differentiate the map at constant rank."""
    from SigmaPiOperator import _Inverse
    n = len(reciprocal)
    with torch.autocast(rhs.device.type, enabled=False):
        m = (vt.T * reciprocal) @ u.T
        if torch.is_grad_enabled():
            eye = torch.eye(len(rhs), n, device=rhs.device, dtype=rhs.dtype)
            w = matvec(eye.reshape(len(rhs), *([1] * (rhs.ndim - 2)), n)).reshape_as(eye)[:n]
            m = _Inverse.apply(w.float(), m)
        out = (m @ rhs[:n].float().reshape(n, -1)).reshape_as(rhs[:n]).to(rhs)
    return torch.cat((out, torch.zeros_like(rhs[n:]))).masked_fill(~live, 0.)


def unit_apply_t(y: torch.Tensor, source: torch.Tensor,
                 target: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Exact adjoint of :func:`Layers.unit_apply`: ``y @ (I + N)^T`` on dim 0."""
    shape = (-1,) + (1,) * (y.ndim - 1)
    return y.index_add(0, source, y.index_select(0, target) * value.reshape(shape))


def cgls_solve_free(matvec, rmatvec, b: torch.Tensor, *,
                    steps: int = 16, damping: float = 0.0,
                    sum_dim: int = -1, x_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Matrix-free Conjugate Gradient Least Squares for ``x @ A = b``.

    Solves the Tikhonov-regularized normal equations
    ``(A A^T + damping I) x^T = A b^T`` (equivalently ``x A A^T + damping x = b A^T``
    in row-vector notation) using ONLY forward (``matvec``) and adjoint
    (``rmatvec``) applies over a static iteration count (fullgraph-compilable,
    zero host reads, zero ``torch.linalg`` solves).

    ``sum_dim`` sets the contraction axis for inner products (``-1`` for dense
    trailing feature vectors ``[..., F]``, ``0`` for sparse ``[slots, ...]``
    columns solved independently along axis 0).
    """
    if b.shape[sum_dim] == 0:
        out = rmatvec(b)
        if x_mask is not None:
            out = torch.where(x_mask, out, torch.zeros_like(out))
        return out
    eps = 1e-24 if b.dtype == torch.float64 else 1e-10
    damp = float(damping)
    s0 = rmatvec(b)
    if x_mask is not None:
        s0 = torch.where(x_mask, s0, torch.zeros_like(s0))
    s_norm = (s0.detach() * s0.detach()).sum(dim=sum_dim, keepdim=True).sqrt()
    has_rhs = s_norm > (1e-30 if b.dtype == torch.float64 else 1e-20)
    safe_scale = torch.where(has_rhs, s_norm, torch.ones_like(s_norm))
    r = torch.where(has_rhs, b / safe_scale, torch.zeros_like(b))
    s = torch.where(has_rhs, s0 / safe_scale, torch.zeros_like(s0))
    x = torch.zeros_like(s)
    p = s
    gamma = (s * s).sum(dim=sum_dim, keepdim=True)
    active = has_rhs
    n_steps = int(steps)
    for step in range(n_steps):
        q = matvec(p)
        denom = (q * q).sum(dim=sum_dim, keepdim=True)
        if damp > 0.0:
            denom = denom + damp * (p * p).sum(dim=sum_dim, keepdim=True)
        live_d = active & (denom > eps) & (gamma > eps)
        safe_denom = torch.where(live_d, denom, torch.ones_like(denom))
        alpha = torch.where(live_d, gamma / safe_denom, torch.zeros_like(gamma))
        x = x + alpha * p
        if step + 1 < n_steps:
            r = r - alpha * q
            s_new = rmatvec(r) - damp * x if damp > 0.0 else rmatvec(r)
            if x_mask is not None:
                s_new = torch.where(x_mask, s_new, torch.zeros_like(s_new))
            gamma_new = (s_new * s_new).sum(dim=sum_dim, keepdim=True)
            live_g = live_d & (gamma_new > eps)
            safe_gamma = torch.where(live_g, gamma, torch.ones_like(gamma))
            beta = torch.where(live_g, gamma_new / safe_gamma, torch.zeros_like(gamma))
            p = torch.where(live_g, s_new + beta * p, torch.zeros_like(p))
            gamma = torch.where(live_g, gamma_new, torch.zeros_like(gamma))
            active = live_g
    x = x * safe_scale
    if x_mask is not None:
        x = torch.where(x_mask, x, torch.zeros_like(x))
    return x


def _safe_l2_scale(v: torch.Tensor, threshold: float):
    """Return ``(has_nonzero, safe_scale)`` for L2 normalization without squaring overflow."""
    v_max = v.abs().amax(dim=-1, keepdim=True)
    has_v = v_max > threshold
    safe_m = torch.where(has_v, v_max, torch.ones_like(v_max))
    v_unit = torch.where(has_v, v / safe_m, torch.zeros_like(v))
    v_norm = safe_m * (v_unit * v_unit).sum(dim=-1, keepdim=True).sqrt()
    return has_v, torch.where(has_v, v_norm, torch.ones_like(v_norm))


def _cgls_linear_no_grad(W: torch.Tensor, b: torch.Tensor, *,
                         steps: int, damping: float, x_mask=None) -> torch.Tensor:
    """Solve ``(W^T W + damping I) x = W^T b`` in forward without autograd tracking."""
    eps = 1e-24 if b.dtype == torch.float64 else 1e-12
    rhs_eps = 1e-30 if b.dtype == torch.float64 else 1e-15
    s0 = F.linear(b, W.T)
    if x_mask is not None:
        s0 = torch.where(x_mask, s0, torch.zeros_like(s0))
    has_rhs, safe_scale = _safe_l2_scale(s0, rhs_eps)
    r = torch.where(has_rhs, b / safe_scale, torch.zeros_like(b))
    s = torch.where(has_rhs, s0 / safe_scale, torch.zeros_like(s0))
    x = torch.zeros_like(s)
    p = s
    gamma = (s * s).sum(dim=-1, keepdim=True)
    active = has_rhs
    damp = float(damping)
    n_steps = int(steps)
    for step in range(n_steps):
        q = F.linear(p, W)
        denom = (q * q).sum(dim=-1, keepdim=True)
        if damp > 0.0:
            denom = denom + damp * (p * p).sum(dim=-1, keepdim=True)
        live = active & (denom > eps) & (gamma > eps)
        safe_d = torch.where(live, denom, torch.ones_like(denom))
        alpha = torch.where(live, gamma / safe_d, torch.zeros_like(gamma))
        x = x + alpha * p
        if step + 1 < n_steps:
            r = r - alpha * q
            s_new = F.linear(r, W.T) - damp * x if damp > 0.0 else F.linear(r, W.T)
            if x_mask is not None:
                s_new = torch.where(x_mask, s_new, torch.zeros_like(s_new))
            gamma_new = (s_new * s_new).sum(dim=-1, keepdim=True)
            live_g = live & (gamma_new > eps)
            safe_g = torch.where(live_g, gamma, torch.ones_like(gamma))
            beta = torch.where(live_g, gamma_new / safe_g, torch.zeros_like(gamma))
            p = torch.where(live_g, s_new + beta * p, torch.zeros_like(p))
            gamma = torch.where(live_g, gamma_new, torch.zeros_like(gamma))
            active = live_g
    x = x * safe_scale
    if x_mask is not None:
        x = torch.where(x_mask, x, torch.zeros_like(x))
    return x


def _cg_spd_linear_no_grad(W: torch.Tensor, g: torch.Tensor, *,
                           steps: int, damping: float, x_mask=None) -> torch.Tensor:
    """Solve ``(W^T W + damping I) v = g`` in backward without autograd tracking."""
    eps = 1e-24 if g.dtype == torch.float64 else 1e-12
    rhs_eps = 1e-30 if g.dtype == torch.float64 else 1e-15
    if x_mask is not None:
        g = torch.where(x_mask, g, torch.zeros_like(g))
    has_g, safe_scale = _safe_l2_scale(g, rhs_eps)
    r = torch.where(has_g, g / safe_scale, torch.zeros_like(g))
    v = torch.zeros_like(r)
    p = r
    gamma = (r * r).sum(dim=-1, keepdim=True)
    active = has_g
    damp = float(damping)
    n_steps = int(steps)
    for step in range(n_steps):
        Wp = F.linear(p, W)
        Mp = F.linear(Wp, W.T)
        if damp > 0.0:
            Mp = Mp + damp * p
        if x_mask is not None:
            Mp = torch.where(x_mask, Mp, torch.zeros_like(Mp))
        denom = (p * Mp).sum(dim=-1, keepdim=True)
        live = active & (denom > eps) & (gamma > eps)
        safe_d = torch.where(live, denom, torch.ones_like(denom))
        alpha = torch.where(live, gamma / safe_d, torch.zeros_like(gamma))
        v = v + alpha * p
        if step + 1 < n_steps:
            r = r - alpha * Mp
            gamma_new = (r * r).sum(dim=-1, keepdim=True)
            live_g = live & (gamma_new > eps)
            safe_g = torch.where(live_g, gamma, torch.ones_like(gamma))
            beta = torch.where(live_g, gamma_new / safe_g, torch.zeros_like(gamma))
            p = torch.where(live_g, r + beta * p, torch.zeros_like(p))
            gamma = torch.where(live_g, gamma_new, torch.zeros_like(gamma))
            active = live_g
    v = v * safe_scale
    if x_mask is not None:
        v = torch.where(x_mask, v, torch.zeros_like(v))
    return v


class _LinearCGLS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, W, b, x_mask, steps, damping):
        x = _cgls_linear_no_grad(W, b, steps=steps, damping=damping, x_mask=x_mask)
        ctx.save_for_backward(W, b, x, x_mask)
        ctx.steps = int(steps)
        ctx.damping = float(damping)
        return x

    @staticmethod
    def backward(ctx, grad_x):
        W, b, x, x_mask = ctx.saved_tensors
        bwd_steps = max(ctx.steps, min(2 * min(int(W.shape[0]), int(W.shape[1])), 32))
        v = _cg_spd_linear_no_grad(W, grad_x, steps=bwd_steps, damping=ctx.damping, x_mask=x_mask)
        Av = F.linear(v, W)
        grad_b = Av if ctx.needs_input_grad[1] else None
        grad_W = None
        if ctx.needs_input_grad[0]:
            r = b - F.linear(x, W)
            M, N = int(W.shape[0]), int(W.shape[1])
            grad_W = r.reshape(-1, M).T @ v.reshape(-1, N) - Av.reshape(-1, M).T @ x.reshape(-1, N)
        return grad_W, grad_b, None, None, None


def linear_cgls_solve_free(W: torch.Tensor, b: torch.Tensor, *,
                           steps: int = 8, damping: float = 0.0, x_mask=None) -> torch.Tensor:
    """Solve ``(W^T W + damping I) x = W^T b`` with implicit CG differentiation."""
    if W.shape[0] == 0 or W.shape[1] == 0 or b.numel() == 0:
        out = F.linear(b, W.T)
        if x_mask is not None:
            out = torch.where(x_mask, out, torch.zeros_like(out))
        return out
    return _LinearCGLS.apply(W, b, x_mask, int(steps), float(damping))


def householder_masked_pcg(apply_basis, w: torch.Tensor, chart: torch.Tensor,
                           present: torch.Tensor, *, steps: int = 10) -> torch.Tensor:
    """Solve-free Householder-preconditioned CG for coordinate-masked SPD actions.

    Solves ``A_M x = chart`` where ``A_M(x) = Q diag(exp(w)) Q^T x`` on
    ``present`` coordinates and identity on ``~present`` coordinates, using
    preconditioner ``P^{-1}(r) = where(present, Q diag(exp(-w)) Q^T r_p, r)``
    with only Householder reflector applications (no ``[size, size]`` matrix
    materialization and no ``torch.linalg.solve_ex``).
    A step is taken only while it lowers the preconditioned residual
    ``r . P^{-1} r``. With ``k`` absent coordinates the iteration is exact
    after ``k + 1`` steps; past that the residual is rounding noise, which
    the preconditioner would amplify by ``exp(|w|)`` into the answer. A row
    that stops improving keeps its answer for the remaining steps.
    """
    tiny = torch.finfo(chart.dtype).tiny
    exp_pos = w.exp()[..., None, :]
    exp_neg = (-w).exp()[..., None, :]

    def apply_A(v: torch.Tensor) -> torch.Tensor:
        vp = torch.where(present, v, torch.zeros_like(v))
        hv = apply_basis(vp, transpose=True)
        out = apply_basis(hv * exp_pos, transpose=False)
        return torch.where(present, out, v)

    def apply_precond(r: torch.Tensor) -> torch.Tensor:
        rp = torch.where(present, r, torch.zeros_like(r))
        hr = apply_basis(rp, transpose=True)
        out = apply_basis(hr * exp_neg, transpose=False)
        return torch.where(present, out, r)

    # Exact in 0 steps when all coordinates are present or w == 0.
    x = apply_precond(chart)
    r = chart - apply_A(x)
    z = apply_precond(r)
    p = z
    rz = (r * z).sum(dim=-1, keepdim=True)
    live = torch.ones_like(rz, dtype=torch.bool)
    for _ in range(int(steps)):
        Ap = apply_A(p)
        pAp = (p * Ap).sum(dim=-1, keepdim=True)
        ok = live & (pAp > tiny) & (rz > tiny)
        alpha = torch.where(ok, rz / torch.where(ok, pAp, 1.0), 0.0)
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        z_new = apply_precond(r_new)
        rz_new = (r_new * z_new).sum(dim=-1, keepdim=True)
        live = ok & (rz_new < rz)
        beta = torch.where(live, rz_new / torch.where(live, rz, 1.0), 0.0)
        x = torch.where(live, x_new, x)
        r = torch.where(live, r_new, r)
        p = torch.where(live, z_new + beta * p, p)
        rz = torch.where(live, rz_new, rz)
    return x


# ---------------------------------------------------------------------------
# Dense / rectangular 4-value Pi4 and Sigma4 (noise helper kept on SigmaPi4)
# ---------------------------------------------------------------------------


class WeightNoise(nn.Module):
    """A parameter draw held fixed until the next optimizer boundary.

    Count informative updates per output channel, not calls to forward.
    The sampling state is local to a training run, outside model weights.
    """
    def __init__(self, weight, scale, *, certainty, channel=-1):
        super().__init__()
        self.scale = scale
        self.channel = channel % weight.ndim
        self.certainty = certainty
        shape = [1] * weight.ndim
        shape[self.channel] = weight.size(self.channel)
        self.register_buffer('observations', weight.new_zeros(shape), persistent=False)
        self.register_buffer('draw', torch.randn_like(weight), persistent=False)
        self.register_buffer('offset', torch.empty_like(weight), persistent=False)
        self.set_sigma(.5)

    @torch.no_grad()
    def set_sigma(self, sigma):
        self.sigma = float(sigma)
        self.offset.copy_(self.draw * (self.scale * self.sigma) * (1 + self.observations).rsqrt())

    @torch.no_grad()
    def update(self, weight):
        if not self.training or self.sigma == 0:
            return
        if self.certainty and weight.grad is not None:
            grad = weight.grad.detach()
            seen = (grad.isfinite() & grad.abs().gt(1e-8)).movedim(self.channel, 0)
            self.observations.add_(seen.reshape(seen.size(0), -1).any(1).reshape_as(self.observations))
        self.draw.normal_()
        self.set_sigma(self.sigma)

    def forward(self, weight):
        return weight + self.offset if self.training else weight


# ---------------------------------------------------------------------------
# Dense / rectangular 4-value Pi4 and Sigma4
# ---------------------------------------------------------------------------

def _published(layer, parameter, chart):
    """Publish one operator per weight version. Never retain a differentiable graph."""
    if getattr(layer, '_factor_learning', False) and hasattr(layer, '_local_s'):
        frame = frame_of(layer)
        def published():
            w = materialize(frame)
            noise = getattr(layer, 'noise', None)
            if noise is not None and layer.training:
                w = w + (noise.offset[0].T if chart == 'pi' else noise.offset)
            nonneg = getattr(layer, 'nonneg', False)
            if chart == 'pi' and nonneg and getattr(layer, 'free', False):
                w = exponent_budget(w.abs())
            op = Operator(w.abs() if nonneg else w, chart=chart, nonneg=True, frame=frame,
                          literal=chart == 'pi', projected=nonneg or (noise is not None and layer.training))
            op.local_frame = True
            return op
        if torch.compiler.is_compiling():
            return published()
        noise = getattr(layer, 'noise', None)
        key = (tuple((id(p), p._version, p.device) for p in frame),
               layer.training, None if noise is None else noise.offset._version)
        cached = layer.__dict__.get('_published')
        if cached is None or cached[0] != key:
            layer._published = key, published()
        return layer._published[1]

    def build():
        return Operator(layer.coefficients(), chart=chart, lazy=True, nonneg=True)
    if (torch.compiler.is_compiling() or parameter.is_inference()
            or (torch.is_grad_enabled() and parameter.requires_grad)):
        return build()
    noise = getattr(layer, "noise", None)
    key = (id(parameter), parameter._version, parameter.device, parameter.dtype, layer.training,
           torch.is_inference_mode_enabled(), None if noise is None else noise.offset._version)
    previous = layer.__dict__.get("_published")
    if previous is None or previous[0] != key:
        previous = key, Operator(layer.coefficients().detach().clone(), chart=chart, lazy=True, nonneg=True)
        layer._published = previous
    return previous[1]


def _magnitude(b):
    """``|b|`` with a slope at zero, so that an offset can leave its start."""
    return torch.where(b < 0, -b, b)


def exponent_budget(w):
    """Each product's exponents, held to an L1 mass of at most one.

    A row within the budget is returned as it is. A row beyond it keeps
    its proportions. Zero stays zero: a disconnected exponent."""
    return w / w.sum(-1, keepdim=True).clamp_min(1.)


def magnitude_step(b, change):
    """The step of ``b`` that moves ``|b|`` by ``change``. A magnitude at
    zero cannot be lowered."""
    return torch.where(b < 0, -change, torch.where(b > 0, change, change.clamp_min(0.)))


class Pi4(Layer):
    """Independent products over interleaved evidence literals."""

    def __init__(self, nInput: int, nOutput: int, *, out_lanes=2, lanes: int = 2,
                 lane_dim: int = -2, free: bool = False, contractive: bool = True,
                 hasBias: bool = True, cross_lanes: bool = False,
                 cgls_steps: int = 12, d_max: float | None = None,
                 scale: float | None = None, stable: bool = True, naive: bool = False):
        super().__init__(int(nInput), int(nOutput))
        from SigmaPiOperator import normalized_enabled
        self.normalized = normalized_enabled()
        if lanes != 2 or lane_dim not in (-1, -2):
            raise ValueError("Pi4 requires a pair of evidence lanes")
        self.lanes, self.lane_dim = lanes, lane_dim
        if out_lanes not in (1, 2):
            raise ValueError("invalid product lanes")
        self.out_lanes, self.nonneg = out_lanes, True
        nInput, nOutput = 2*nInput, out_lanes*nOutput
        self.free, self.contractive = free, contractive
        self.d_max = float(meronomy_d_max_stable() if d_max is None else d_max)
        if free:
            # The singleton leading axis preserves the existing feature/seat axes.
            magnitude = torch.rand(1, nInput, nOutput)
            mass = .5 if scale is None else float(scale) * nInput / 2
            self.raw = nn.Parameter(F.normalize(magnitude, p=1, dim=1) * mass)
        else:
            # Independent off-diagonal exponents start silent.
            self.d = nn.Parameter(torch.eye(nOutput, nInput) * -5.)
        if hasBias:
            self.biasWeight = nn.Parameter(torch.full((nOutput,), 0. if free or self.normalized else -5.))
        else:
            self.register_parameter("biasWeight", None)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if not self.free and prefix + "d" in state_dict and state_dict[prefix + "d"].shape != self.d.shape:
            raise RuntimeError(f"{prefix}legacy Pi4 diagonal requires independent-lane migration")
        saved = state_dict.get(prefix + "raw")
        if saved is not None and (not self.free or saved.shape != self.raw.shape):
            raise RuntimeError(f"{prefix}legacy Pi4 requires independent-lane migration")
        if any(prefix + key in state_dict for key in ("raw_L", "svd.raw_sigma", "raw_U")):
            raise RuntimeError(f"{prefix}legacy Pi4 requires explicit signed-operator migration")
        if self.free and self.biasWeight is not None and prefix + 'raw' in state_dict:
            # A free Pi saved without its offset had none.
            state_dict.setdefault(prefix + 'biasWeight', torch.zeros_like(self.biasWeight))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @property
    def capped(self):
        """Whether the products share one divisor once their sum passes one."""
        return self.normalized and not self.free

    def coefficients(self):
        if self.free:
            raw = self.noise(self.raw) if hasattr(self, 'noise') else self.raw
            return exponent_budget(_magnitude(raw[0].T))
        diagonal = self.d.diagonal()
        scale = diagonal.clamp_min(0.) if self.normalized else F.softplus(diagonal)
        if self.contractive:
            scale = (1. + scale).clamp_max(self.d_max)
        return torch.diagonal_scatter(_magnitude(self.d), scale)

    def weights(self):
        return self.coefficients()

    def offset(self, logs):
        """The log offset of each product, shaped for ``logs`` ``[out, ...]``."""
        b = self.biasWeight
        b = (-_magnitude(b) if self.free or self.normalized else
             -F.softplus(b) if self.contractive else b)
        return b.to(logs).view(-1, *([1] * (logs.ndim - 1)))

    def operator(self):
        return _published(self, self.raw if self.free else self.d, 'pi')

    def _to_lane_second_last(self, t: torch.Tensor) -> torch.Tensor:
        if self.lane_dim == -1:
            return t.transpose(-1, -2)
        return t

    def _from_lane_second_last(self, t: torch.Tensor) -> torch.Tensor:
        if self.lane_dim == -1:
            return t.transpose(-1, -2)
        return t

    def literals(self, x):
        return self._to_lane_second_last(x).transpose(-1, -2).flatten(-2)

    def restore(self, x):
        return self._from_lane_second_last(x.unflatten(-1, (-1, 2)).transpose(-1, -2))

    def forward(self, m, *, return_gain=False):
        x = self.literals(m).movedim(-1, 0)
        op = self.operator()
        # The explicit interior mask in membership_log controls only
        # the derivative at the floor. Local rounds need the values alone.
        logs = membership_log(x) if torch.is_grad_enabled() else x.clamp(EPS_LOG, 1.).log()
        logs = op.literal_logs(logs, x)
        if self.biasWeight is not None:
            logs = logs + self.offset(logs)
        out = logs.clamp_max(0).exp()
        from SigmaPiOperator import divider
        # A free Pi's products are bounded one by one, by their exponent
        # budget: their sum is not capped (Alec, 2026-12-22). The gain it
        # returns is then one.
        out, gain = divider(out, (0,), enabled=self.capped)
        out = out.movedim(0, -1)
        result = out if self.out_lanes == 1 else self.restore(out)
        return (result, gain) if return_gain else result

    def reverse(self, z, *, gain=None):
        observed = (z if self.out_lanes == 1 else self.literals(z)).movedim(-1, 0)
        if gain is not None:
            from SigmaPiOperator import divider
            observed = divider.reverse(observed, gain)
        logs = membership_log(observed) if torch.is_grad_enabled() else observed.clamp(EPS_LOG, 1.).log()
        if self.biasWeight is not None:
            logs = logs - self.offset(logs)
        op = self.operator()
        chart = op.inverse(logs).clamp_max(0)
        live = op.M.gt(0).float() @ observed.gt(0).float().reshape(len(observed), -1)
        x = torch.where(live.reshape_as(chart) > 0, chart.exp(), 0.)
        return self.restore(x.movedim(0, -1))


class Sigma4(Layer):
    """A paired linear map, its offset (``bias``, a value to each lane) and an
    optional output chart. Where the columns are normalized the offset is
    one more column of the same simplex: no lane of it is negative, all of
    it together is at most one, and the output's mass is capped at one."""

    def __init__(self, nInput: int, nOutput: int, *, in_lanes=2, nonlinear: bool = True,
                 hasBias: bool = False, lane_dim: int = -1, mode: str = "auto",
                 nonneg: bool = False, cgls_steps: int = 12,
                 n_reflections: int = 16, n_sweeps: int = 1,
                 s_max: float | None = None,
                 zero: bool = False, naive: bool = False, scale: float | None = None):
        super().__init__(int(nInput), int(nOutput))
        from SigmaPiOperator import normalized_enabled
        self.normalized = normalized_enabled()
        self.nonlinear = False
        self.hasBias = bool(hasBias)
        self.lane_dim = int(lane_dim)
        self.mode = str(mode)
        self.nonneg = True
        if in_lanes not in (1, 2):
            raise ValueError("invalid source lanes")
        self.in_lanes = in_lanes
        self.cgls_steps = int(cgls_steps)
        self.zero = bool(zero)
        self.naive = bool(naive)

        self._in2, self._out2 = in_lanes * nInput, 2 * nOutput
        self.s_max = s_max
        self.weight = nn.Parameter(torch.zeros(self._out2, self._in2) if zero else torch.eye(self._out2, self._in2))
        self.bias = nn.Parameter(torch.zeros(self._out2)) if hasBias else None

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        saved = state_dict.get(prefix + "weight")
        if saved is not None and saved.shape != self.weight.shape:
            raise RuntimeError(f"{prefix}legacy Sigma4 requires independent-lane migration")
        if any(prefix + key in state_dict for key in ("raw_L", "svd.raw_sigma", "raw_U")):
            raise RuntimeError(f"{prefix}legacy Sigma4 requires explicit signed-operator migration")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def coefficients(self):
        w = self.noise(self.weight) if hasattr(self, 'noise') else self.weight
        w = _magnitude(w)
        if self.normalized:
            from SigmaPiOperator import column_simplex
            return column_simplex(w)[0]
        return w

    def operator(self):
        return _published(self, self.weight, 'sigma')

    def _flatten_lanes(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
        if self.lane_dim == -2:
            if x.shape[-2:] != (2, self.nInput):
                raise ValueError(f"Expected trailing shape (2, {self.nInput}), got {tuple(x.shape[-2:])}")
            lead = x.shape[:-2]
            return x.transpose(-1, -2).reshape(*lead, self._in2), lead
        if x.shape[-2:] != (self.nInput, 2):
            raise ValueError(f"Expected trailing shape ({self.nInput}, 2), got {tuple(x.shape[-2:])}")
        lead = x.shape[:-2]
        return x.reshape(*lead, self._in2), lead

    def _unflatten_lanes(self, z: torch.Tensor, lead: tuple[int, ...], width: int) -> torch.Tensor:
        out = z.reshape(*lead, width, 2)
        return out.transpose(-1, -2) if self.lane_dim == -2 else out

    def _source(self, x):
        return (x.transpose(-1, -2) if self.lane_dim == -2 else x).movedim(-2, 0)

    def _restore(self, y):
        y = y.movedim(0, -2)
        return y.transpose(-1, -2) if self.lane_dim == -2 else y

    def offset(self, out):
        """One offset per independent output literal."""
        b = self.bias
        if self.normalized:
            b = _magnitude(b)
            b = b / b.sum().clamp_min(1.)
        return b.to(out)

    def forward(self, x):
        flat = x if self.in_lanes == 1 else self._flatten_lanes(x)[0]
        return self.readout(self.operator().apply(flat.movedim(-1, 0)).movedim(0, -1))

    def readout(self, out):
        """One denominator for all output literals, including both poles."""
        if self.bias is not None:
            out = out + self.offset(out)
        if self.normalized:
            out = out / (1 + out.sum(-1, keepdim=True))
        return self._unflatten_lanes(out, out.shape[:-1], self.nOutput)

    def reverse(self, y):
        flat = self._source(y).movedim(0, -2).flatten(-2)
        if self.normalized:
            flat = flat / (1 - flat.sum(-1, keepdim=True)).clamp_min(EPS_LOG)
        if self.bias is not None:
            flat = flat - self.offset(flat)
        x = self.operator().inverse(flat.movedim(-1, 0)).movedim(0, -1)
        return x if self.in_lanes == 1 else self._unflatten_lanes(x, x.shape[:-1], self.nInput)

    @staticmethod
    def negate(pair: torch.Tensor, lane_dim: int = -1) -> torch.Tensor:
        """Logical Negate(): exchange ``for`` and ``against`` evidence lanes."""
        return pair.flip(int(lane_dim))

    @staticmethod
    def measure(pair: torch.Tensor, lane_dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
        """Logical Measure(): collapse ``(f, a)`` via ``(f - a) / (1 - f*a)`` split by sign.

        After ``measure``, one lane is always zero (``out[..., 0] * out[..., 1] == 0``).
        """
        pair_n = pair.transpose(-1, -2) if int(lane_dim) == -2 else pair
        f = pair_n[..., 0]
        a = pair_n[..., 1]
        denom = (1.0 - f * a).clamp_min(float(eps))
        v = ((f - a) / denom).clamp(-1.0, 1.0)
        collapsed = torch.stack((v.clamp_min(0.0), (-v).clamp_min(0.0)), dim=-1)
        return collapsed.transpose(-1, -2) if int(lane_dim) == -2 else collapsed


class SigmaPi4Layer(Layer):
    """Fused 4-value :class:`Pi4` + :class:`Sigma4` stage with solve-free reverse."""

    def __init__(self, nInput: int, nHidden: int, nOutput: int, *,
                 zero: bool = False, mode: str = "auto", nonneg_sigma: bool = False,
                 n_reflections: int = 4, reduce_output: bool = False, naive: bool = False,
                 s_max: float | None = None,
                 ergodic=None, certainty=None):
        super().__init__(int(nInput), int(nOutput))
        self.nHidden = int(nHidden)
        self.reduce_output = bool(reduce_output)
        self.pi = Pi4(nInput, nHidden, out_lanes=1, hasBias=False, lane_dim=-2, free=True, naive=naive)
        self.sigma = Sigma4(
            nHidden, nOutput, in_lanes=1, lane_dim=-2, mode=mode,
            n_reflections=n_reflections,
            nonneg=nonneg_sigma, s_max=s_max, zero=zero, naive=naive)
        # An isolated expanding stage starts with independently recoverable
        # coordinates. Predictor stacks initialize their mixed features below.
        if nHidden >= 2*nInput and not zero:
            with torch.no_grad():
                self.pi.raw.copy_(torch.eye(2*nInput, nHidden)[None] * .5)
        self.layers.extend((self.pi, self.sigma))
        from util import TheXMLConfig
        self.ergodic = TheXMLConfig.get('architecture.ergodic', default=False) if ergodic is None else ergodic
        if self.ergodic:
            if certainty is None:
                certainty = TheXMLConfig.get('architecture.training.certainty', default=False)
            self.enable_exploration(certainty)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A stage saved before its Pi had an offset read no offset of a
        # normalized Sigma either, though it kept one.
        bias = state_dict.get(prefix + 'sigma.bias')
        if bias is None and self.sigma.bias is not None and prefix + 'sigma.weight' in state_dict:
            state_dict[prefix + 'sigma.bias'] = torch.zeros_like(self.sigma.bias)
        elif bias is not None and self.sigma.normalized and prefix + 'pi.biasWeight' not in state_dict:
            state_dict[prefix + 'sigma.bias'] = torch.zeros_like(bias)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def enable_exploration(self, certainty):
        self.ergodic = True
        self.pi.noise = WeightNoise(self.pi.raw, 1 / max(1, self.pi.nInput), certainty=certainty)
        owner, weight = self._diagonal()
        owner.noise = WeightNoise(weight, 1 / math.sqrt(max(1, weight.numel())), certainty=certainty)

    def _diagonal(self):
        return self.sigma, self.sigma.weight

    def set_sigma(self, sigma):
        if self.ergodic:
            self.pi.noise.set_sigma(sigma)
            self._diagonal()[0].noise.set_sigma(sigma)

    def paramUpdate(self):
        if self.ergodic:
            self.pi.noise.update(self.pi.raw)
            owner, weight = self._diagonal()
            owner.noise.update(weight)

    def forward(self, lanes: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled() and hasattr(self, '_inverse_receipt'):
            from InverseLearning import _LocalBridge
            return _LocalBridge.apply(lanes, self._inverse_receipt, self)
        return self._direct(lanes)

    def _direct(self, lanes):
        rows = self.pi(lanes)
        out = self.sigma(rows)
        if self.reduce_output:
            return clamp_activation(out[..., 0, :] - out[..., 1, :], -1.0, 1.0)
        return out

    def reverse(self, y: torch.Tensor) -> torch.Tensor:
        lanes = signed_lanes(y, dim=-2) if self.reduce_output else y
        return self.pi.reverse(self.sigma.reverse(lanes))

    def reverse_change(self, lanes: torch.Tensor, y: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
        """The input change whose output is ``y`` less ``change``, taken at
        the state ``lanes`` that gave ``y``. Both ways back start from the
        forward's own rows: the Sigma from its two output lanes (a reduced
        output's change split evenly between them), the Pi from its output
        ``pi(lanes)``. A Sigma with fewer outputs than hidden rows has no
        unique way back. Inverting ``y`` alone gives a least-norm preimage
        that can leave the Pi's ``(0, 1]``, where the Pi's way back
        saturates and the change vanishes, and a reduced ``y`` alone does
        not say which lane pair the Sigma read."""
        hidden = self.pi(lanes)
        out = self.sigma(hidden)
        if self.reduce_output:
            half = change.unsqueeze(-2) * change.new_tensor([.5, -.5])[:, None]
            moved = self.sigma.reverse(out) - self.sigma.reverse(out - half.to(out))
        else:
            moved = self.sigma.reverse(out) - self.sigma.reverse(out - change.to(out))
        return self.pi.reverse(hidden) - self.pi.reverse(hidden - moved)


def batched_marker_stacks(stacks, value):
    """Each marker uses its own versioned literal operator and learning receipt."""
    return torch.stack([stack(value[i]) for i, stack in enumerate(stacks)])


def smooth_lanes(x: torch.Tensor) -> torch.Tensor:
    """Map arbitrary signed features [..., D] to smooth unsigned [0, 1] two-lane Pi memberships [..., 2, D]."""
    return torch.stack((x, -x), dim=-2).sigmoid()


class SigmaPi4Stack(nn.Module):
    """Multi-stage :class:`SigmaPi4Layer` stack carrying unsigned pairs throughout.

    Intermediate stages
    carry ``[..., 2, width]`` unsigned evidence pairs without premature subtraction
    (no early ``Measure()`` between stages). Only the final stage applies
    ``reduce_output`` when ``reduce_output=True``.
    """

    def __init__(self, inputs: int, outputs: int, *, hidden: int = 64,
                 pairs: int = 1, seed: int = 0, few: int | None = None,
                 mode: str = "auto", nonneg_sigma: bool = False,
                 n_reflections: int = 4, reduce_output: bool = True, naive: bool = False,
                 s_max: float | None = None):
        super().__init__()
        if any(type(v) is not int or v <= 0 for v in (inputs, outputs, hidden, pairs)):
            raise ValueError("stack inputs, outputs, hidden width and pair count must be positive integers")
        self.inputs = inputs
        self.outputs = outputs
        self.hidden = hidden
        self.pairs = pairs
        self.reduce_output = bool(reduce_output)
        widths = [inputs, *([hidden] * (2 * pairs - 1)), outputs]
        self.stages = nn.ModuleList()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for index in range(pairs):
                source, middle, target = widths[2 * index:2 * index + 3]
                is_last = index == pairs - 1
                self.stages.append(
                    SigmaPi4Layer(
                        source, middle, target,
                        zero=is_last, ergodic=False,
                        mode=mode,
                        n_reflections=n_reflections,
                        nonneg_sigma=nonneg_sigma,
                        s_max=s_max,
                        reduce_output=(is_last and self.reduce_output),
                        naive=naive,
                    )
                )
            with torch.no_grad():
                for level, stage in enumerate(self.stages):
                    raw = stage.pi.raw
                    stage.pi.biasWeight = nn.Parameter(raw.new_zeros(middle))
                    stage.sigma.bias = nn.Parameter(raw.new_zeros(stage.sigma._out2))
                    if level:
                        # Start subsequent products as unit-mass pass-throughs.
                        # A second dense random mixture washes out contrast.
                        raw.zero_()
                        nn.init.eye_(raw[0, ::2])
                    elif inputs < hidden.bit_length():
                        # Cover the full Boolean cube when it fits. Each product
                        # selects one literal per input, independent of labels.
                        index = torch.arange(hidden, device=raw.device)
                        axis = torch.arange(inputs, device=raw.device)[:, None]
                        literal = 2 * axis + ((index >> axis) & 1)
                        raw[0].zero_().scatter_(0, literal, 1. / inputs)
                    else:
                        raw.uniform_(0., 1.)
                        raw.copy_(F.normalize(raw, p=1, dim=1) * .5)
                    if not stage.sigma.zero:
                        stage.sigma.weight.zero_()
                        nn.init.eye_(stage.sigma.weight[::2])
                        continue
                    if stage.reduce_output:
                        # The readout already clips the measured difference.
                        stage.sigma.nonlinear = False
            if few is not None:
                raw = self.stages[0].pi.raw
                with torch.no_grad():
                    count = min(int(few), inputs)
                    keep = torch.rand(raw.shape[0], hidden, 2*inputs).argsort(-1)[..., :count]
                    start = torch.zeros_like(raw).transpose(-1, -2)
                    start.scatter_(-1, keep, torch.rand(raw.shape[0], hidden, count) / count)
                    raw.copy_(start.transpose(-1, -2))
        # Draw outside the stack's deterministic structural initializer.
        from util import TheXMLConfig
        if TheXMLConfig.get('architecture.ergodic', default=False):
            for stage in self.stages:
                stage.enable_exploration(TheXMLConfig.get('architecture.training.certainty', default=False))

    def set_sigma(self, sigma):
        for stage in self.stages:
            stage.set_sigma(sigma)

    def paramUpdate(self):
        for stage in self.stages:
            stage.paramUpdate()

    def forward(self, lanes: torch.Tensor) -> torch.Tensor:
        if lanes.shape[-2:] != (2, self.inputs):
            raise ValueError("stack input differs from its constructed width")
        value = lanes
        for stage in self.stages:
            value = stage(value)
        return value

    def reverse(self, y: torch.Tensor) -> torch.Tensor:
        value = y
        for stage in reversed(self.stages):
            value = stage.reverse(value)
        return value


# ---------------------------------------------------------------------------
# Sparse solve-free drop-ins (SparsePi4 & SparseSigma4)
# ---------------------------------------------------------------------------

def _demotion_rows(rows, size, device):
    ids = torch.arange(size, device=device)
    if rows is None:
        return torch.ones_like(ids, dtype=torch.bool)
    chosen = rows if torch.is_tensor(rows) else list(rows)
    indices = torch.as_tensor(chosen, device=device, dtype=torch.long).flatten()
    # One sink absorbs invalid addresses. Duplicates are idempotent.
    indices = torch.where((indices >= 0) & (indices < size), indices, size)
    return torch.zeros(size + 1, device=device, dtype=torch.bool).scatter_(0, indices, True)[:size]


def dormant_reads(owners, weights, selected, threshold):
    """As in remove(row, input), drop every place reading a dormant owner."""
    dormant = (owners >= 0) & (weights.abs() < threshold) & selected[:, None]
    # Group equal input owners within each row using linear scratch space.
    keys, order = owners.sort(dim=1)
    groups = (keys != keys.roll(1, 1)).long()
    groups[:, 0] = 0
    groups = groups.cumsum(1)
    hits = torch.zeros_like(groups).scatter_add(1, groups, dormant.gather(1, order).long())
    return torch.zeros_like(dormant).scatter(1, order, hits.gather(1, groups) > 0)


class SparsePi4(SparsePiLDU):
    """Solve-free 4-value drop-in replacement for :class:`Layers.SparsePiLDU`.

    The legacy slot layout is decoded into a shared signed map.
    Uses coarse power-of-two active slot/entry buckets (``_bucket_slots``,
    ``_bucket_n``) during compilation so Inductor allocates O(active) buffers
    instead of full capacity (``2 * entries``).
    """

    def __init__(self, nInput: int, nOutput: int, entries: int, *,
                 cgls_steps: int = 12, naive: bool = False, n_candidates: int = 0):
        self.cgls_steps = int(cgls_steps)
        self.naive = bool(naive)
        self._bucket_n = 256
        self._bucket_slots = 256
        super().__init__(nInput, nOutput, entries)
        self._svd_factors = None
        self._sync_buckets()
        if int(n_candidates) > 0:
            self.enable_candidates(int(n_candidates), device=self.value.device, dtype=self.value.dtype)

    @torch.no_grad()
    def demote_rows(self, rows=None, *, min_abs_weight: float = 1e-3) -> int:
        """Remove dormant sparse entries whose effective weight fell below ``min_abs_weight``."""
        n = int(self._n)
        if not n:
            return 0
        selected = _demotion_rows(rows, self.nOutput, self.entry_row.device)
        dormant = (self.w()[:n].abs() < min_abs_weight) & selected[self.entry_row[:n]]
        # Packed LDU storage still needs the deletion list for reindexing.
        drop = dormant.nonzero().flatten().tolist()
        if drop:
            self.remove_entries(drop)
            self._sync_buckets()
        return len(drop)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self._sidecar_owned:
            self.save_candidate_rows(destination, prefix, keep_vars)
        else:
            super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self._sidecar_owned:
            self.load_candidate_rows(state_dict, prefix)
            return
        state_dict = self._ensure_candidate_state_dict(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    @staticmethod
    def _pow2_bucket(count: int, limit: int, floor: int = 256) -> int:
        if limit <= floor:
            return max(1, limit)
        target = max(floor, int(count))
        cap = 1 << (target - 1).bit_length()
        return min(int(limit), cap)

    def _sync_buckets(self) -> None:
        self._bucket_n = self._pow2_bucket(getattr(self, "_n", 0), self.value.numel())
        self._bucket_slots = self._pow2_bucket(getattr(self, "_slots", 0), self.slot_diagonal.numel())

    def _index_entries(self):
        res = super()._index_entries()
        self._sync_buckets()
        return res

    def _write_slots(self):
        super()._write_slots()
        self._sync_buckets()

    def _reset_slots(self):
        super()._reset_slots()
        if "value" in self.__dict__.get("_parameters", {}) or hasattr(self, "value"):
            if "slot_diagonal" in self.__dict__.get("_buffers", {}) or hasattr(self, "slot_diagonal"):
                self._sync_buckets()

    def _remove_entry(self, entry):
        super()._remove_entry(entry)
        self._sync_buckets()

    @torch.no_grad()
    def add(self, row, input, weight=1.0, *, negated=False):
        entry = super().add(row, input, weight=weight, negated=negated)
        self._sync_buckets()
        return entry

    def _slots_of(self, inputs, device):
        if not torch.compiler.is_compiling():
            return super()._slots_of(inputs, device)
        S = min(self.slot_diagonal.numel(), self._bucket_slots)
        ordered, by = torch.sort(inputs, stable=True)
        first = torch.ones_like(ordered, dtype=torch.bool)
        first[1:] = ordered[1:] != ordered[:-1]
        slot = self.input_slot.to(device).index_select(0, ordered.clamp(0, self.nInput - 1))
        held = first & (ordered >= 0) & (ordered < self.nInput) & (slot >= 0)
        return torch.where(held, slot, S), by

    def _slot_d(self, value=None):
        value = self.value if value is None else value
        S = (min(self.slot_diagonal.numel(), self._bucket_slots)
             if torch.compiler.is_compiling() else self._slots)
        diagonal = self.slot_diagonal[:S].to(value.device)
        return torch.where(diagonal >= 0, value.index_select(0, diagonal.clamp_min(0)), value.new_ones(()))

    def _factors(self, dtype, device):
        n = (min(self.value.numel(), self._bucket_n)
             if torch.compiler.is_compiling() else self._n)
        value = self.value[:n].to(device=device, dtype=dtype)
        kind = self.entry_kind[:n].to(device)
        upper = torch.where(kind == self.UPPER, value, value.new_zeros(()))
        lower = torch.where(kind == self.LOWER, value, value.new_zeros(()))
        source = self.entry_source[:n].clamp_min(0).to(device)
        target = self.entry_target[:n].clamp_min(0).to(device)
        diagonal = self._slot_d(self.value.to(device=device, dtype=dtype))
        lanes = self.lane_sources[:n].to(device)
        sources = (2 * source[:, None] + lanes).flatten()
        targets = (2 * target[:, None] + index_range(2, device=device)).flatten()
        return (sources, targets, lower.repeat_interleave(2), upper.repeat_interleave(2),
                diagonal.repeat_interleave(2))

    def forward(self, memberships, inputs, rows, *, include_candidates=False):
        if include_candidates and self.n_candidates:
            dense = self.candidate_rows(memberships, inputs)
            if not len(rows):
                return dense
            return torch.cat((self._sparse_forward(memberships, inputs, rows), dense))
        if getattr(self, '_inverse_local', False) and self.training and torch.is_grad_enabled():
            from InverseLearning import _SparseBridge
            ids = torch.as_tensor(inputs, device=memberships.device, dtype=torch.long)
            seats = torch.as_tensor(rows, device=memberships.device, dtype=torch.long)
            return _SparseBridge.apply(memberships, ids, seats, self, None)
        return self._sparse_forward(memberships, inputs, rows)

    def _sparse_forward(self, memberships: torch.Tensor, inputs, rows) -> torch.Tensor:
        """Forward product over ``memberships`` using bucketed slot capacity when compiling."""
        compiling = torch.compiler.is_compiling()
        if not compiling:
            return super().forward(memberships, inputs, rows)
        device = memberships.device
        inputs = torch.as_tensor(inputs, dtype=torch.long, device=device).reshape(-1)
        rows = torch.as_tensor(rows, dtype=torch.long, device=device).reshape(-1)
        S = min(self.slot_diagonal.numel(), self._bucket_slots)
        trailing = memberships.shape[1:]
        at, by = self._slots_of(inputs, device)
        logs = membership_log(memberships).index_select(0, by)
        present = (memberships.index_select(0, by) > EPS_LOG).to(memberships.dtype)
        x = memberships.new_zeros(S + 1, *trailing).index_add(0, at, logs)[:S]
        given = memberships.new_zeros(S + 1, *trailing).index_add(0, at, present)[:S]
        holds = (self.slot_input[:S].to(device) >= 0).to(memberships.dtype)
        holds = holds.reshape(-1, *([1] * len(trailing))).expand(S, *trailing)
        with torch.no_grad():
            reached = self.up(holds - given.clamp(0, 1)) > 0
            has = self.up(holds.contiguous()) > 0
        y = self.up(x)
        z = torch.where(reached | ~has, torch.zeros_like(y), torch.exp(y))
        z = torch.cat((z, z.new_zeros(1, *trailing)))
        slot = self.output_slot.to(device).index_select(0, rows.clamp(0, self.nOutput - 1))
        read = (rows >= 0) & (rows < self.nOutput) & (slot >= 0)
        return z.index_select(0, torch.where(read, slot, S))

    def back_logs(self, y, inputs):
        compiling = torch.compiler.is_compiling()
        if not compiling:
            return super().back_logs(y, inputs)
        inputs = torch.as_tensor(inputs, dtype=torch.long).reshape(-1)
        S = min(self.slot_diagonal.numel(), self._bucket_slots)
        at = self.output_slot.to(y.device)
        x = y.new_zeros(S + 1, *y.shape[1:]).index_add(0, torch.where(at >= 0, at, S), y)[:S]
        back = self.back(x)
        back = torch.cat((back, back.new_zeros(1, *back.shape[1:])))
        slot = self.input_slot.to(y.device).index_select(0, inputs.clamp(0, self.nInput - 1).to(y.device))
        held = (inputs.to(y.device) >= 0) & (slot >= 0)
        return back.index_select(0, torch.where(held, slot, S))

    def back_logs_at(self, out_rows, y_sub, *, transpose=False):
        compiling = torch.compiler.is_compiling()
        if not compiling:
            return super().back_logs_at(out_rows, y_sub, transpose=transpose)
        device = y_sub.device
        out_rows = torch.as_tensor(out_rows, dtype=torch.long, device=device).reshape(-1)
        S = min(self.slot_diagonal.numel(), self._bucket_slots)
        if not S or not out_rows.shape[0]:
            return torch.zeros(0, dtype=torch.long, device=device), y_sub.new_zeros(0, *y_sub.shape[1:])
        at = self.output_slot.to(device).index_select(0, out_rows.clamp(0, max(0, self.nOutput - 1)))
        live_out = (out_rows >= 0) & (out_rows < self.nOutput) & (at >= 0)
        x = y_sub.new_zeros(S + 1, *y_sub.shape[1:]).index_add(0, torch.where(live_out, at, S), y_sub)[:S]
        back = self.transpose_logs(x) if transpose else self.back(x)
        slots_in = self.slot_input[:S].to(device)
        live_in = slots_in >= 0
        return slots_in, torch.where(live_in.reshape(-1, *([1] * (back.ndim - 1))), back, 0.)

    def _ldu_operators(self, dtype, device, ndim: int = 2):
        source, target, lower, upper, d = self._factors(dtype, device)
        shape = (-1,) + (1,) * (ndim - 1)
        d_col = d.reshape(shape)
        live_mask = d_col != 0
        has_lower = torch.compiler.is_compiling() or bool(self.lower_entries)

        def matvec(v: torch.Tensor) -> torch.Tensor:
            v_masked = torch.where(live_mask, v, torch.zeros_like(v))
            z = unit_apply(v_masked, source, target, lower) if has_lower else v_masked
            return unit_apply(z * d_col, source, target, upper)

        def rmatvec(u: torch.Tensor) -> torch.Tensor:
            z = unit_apply_t(u, source, target, upper) * d_col
            out = unit_apply_t(z, source, target, lower) if has_lower else z
            return torch.where(live_mask, out, torch.zeros_like(out))

        return matvec, rmatvec, live_mask

    @torch.no_grad()
    def consolidate_svd(self, *, max_svd_rank: int = 512, rcond: float = 2.0 ** -12) -> bool:
        """Compute and cache compact exact SVD factors for occupied slots."""
        S = int(self._slots)
        n = int(self._n)
        stamp = (self._topology, S, n, int(max_svd_rank), float(rcond),
                 self.value.device, self.value.dtype, getattr(self.value, '_version', None))
        if self.__dict__.get('_svd_consolidate_stamp') == stamp:
            return self._svd_factors is not None
        if S == 0 or n == 0 or 2 * S > int(max_svd_rank):
            self._svd_factors = None
            self._svd_consolidate_stamp = stamp
            return False
        matvec, _, live_mask = self._ldu_operators(self.value.dtype, self.value.device, ndim=2)
        built = _build_svd_cache(2 * S, matvec, live_mask, max_svd_rank, rcond, self.value.device, self.value.dtype)
        if built is None:
            self._svd_factors = None
            self._svd_consolidate_stamp = stamp
            return False
        self._svd_factors = (self._topology, S, *built)
        self._svd_consolidate_stamp = stamp
        return True

    def back(self, y: torch.Tensor) -> torch.Tensor:
        """Invert ``[slots, ..., 2]`` via the published or current device factors."""
        if not torch.compiler.is_compiling() and not self._n:
            return torch.zeros_like(y)
        flat = y.movedim(-1, 1).flatten(0, 1)
        matvec, rmatvec, live_mask = self._ldu_operators(flat.dtype, flat.device, ndim=flat.ndim)
        live_full = live_mask.expand_as(flat)
        svd = self._svd_factors
        if svd is not None and svd[0] == self._topology and svd[1] <= y.shape[0]:
            _, occ_slots, U, s_inv, Vh = svd
            solved = _cached_inverse(U, s_inv, Vh, flat, live_full, matvec)
        else:
            solved = _occupied_inverse(matvec, flat, live_full)
        return solved.unflatten(0, (y.shape[0], 2)).movedim(1, -1)

    @torch.no_grad()
    def forget_zeroed(self, *, min_weight: float = 2.0 ** -10) -> int:
        """Remove off-diagonal entries whose effective weight fell below ``min_weight``."""
        if not self._n:
            return 0
        w = self.w(occupied_only=True).detach().cpu().tolist()
        to_remove = [
            (row, inp)
            for (row, inp), entry in self._entry_of.items()
            if row != inp and abs(w[entry]) < float(min_weight)
        ]
        if not to_remove:
            return 0
        for row, inp in to_remove:
            self.remove(row, inp)
        self._sync_buckets()
        self._svd_factors = None
        self._svd_consolidate_stamp = None
        return len(to_remove)


class SparseSigma4(SelectedSigma):
    """Solve-free 4-value drop-in replacement for :class:`Layers.SelectedSigma`.

    The slot compatibility adapter uses a factored inverse so
    disputed/both pairs ``(for, against)`` can round-trip without premature
    subtraction.
    """

    def __init__(self, nInput: int, nOutput: int, inputs: int, *,
                 nonlinear: bool = True, symbols: int | None = None,
                 cgls_steps: int = 12, naive: bool = False,
                 n_candidates: int = 0):
        from SigmaPiOperator import normalized_enabled
        self.normalized = normalized_enabled()
        super().__init__(nInput, nOutput, min(8, inputs), nonlinear=nonlinear and not self.normalized, symbols=symbols)
        self.negation.column_normalized = self.normalized
        self.cgls_steps = int(cgls_steps)
        self.naive = bool(naive)
        self._svd_full = None
        self._svd_compact = None
        if int(n_candidates) > 0:
            self.enable_candidates(int(n_candidates), device=self.value.device, dtype=self.value.dtype)

    def _candidate_init_scale(self) -> float:
        """Scale nonnegative (w⁺, w⁻) candidates so initial L1 mass stays inside
        the unit ball (E[|N(0,1)|] * 0.5 ≈ 0.40 per channel) instead of saturating tanh."""
        return 0.5 / max(1, int(self.nInput))

    def _init_candidate_lanes(self):
        """Enable non-negative two-channel ``(w⁺, w⁻)`` dense candidate rows."""
        from Layers import bound_weights
        with torch.no_grad():
            self.candidate_weight.abs_()
        w_neg = torch.randn(self.candidate_weight.shape, device=self.candidate_weight.device,
                            dtype=self.candidate_weight.dtype).abs() * self._candidate_init_scale()
        self.candidate_against = nn.Parameter(w_neg)
        bound_weights(self.candidate_weight, 0.)
        bound_weights(self.candidate_against, 0.)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if (getattr(self, 'candidate_against', None) is not None
                and prefix + 'candidate_weight' in state_dict
                and prefix + 'candidate_against' not in state_dict):
            legacy = state_dict[prefix + 'candidate_weight']
            state_dict[prefix + 'candidate_weight'] = legacy.relu()
            state_dict[prefix + 'candidate_against'] = (-legacy).relu()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    @torch.no_grad()
    def bound_motor_gradients(self, scale, normalized=()):
        """Limit each candidate derivative in its own initialization units.

        ``normalized`` holds the ids of the parameters Adam steps. Its step
        does not grow with the gradient, and clamping one there only turns
        the descent into steps of one size, which never settle."""
        limit = self._candidate_init_scale() * scale
        for name in ('candidate_weight', 'candidate_against'):
            parameter = getattr(self, name, None)
            grad = getattr(parameter, 'grad', None)
            if grad is not None and id(parameter) not in normalized:
                # Preserve nonfinite entries for the optimizer guard.
                grad.copy_(torch.where(grad.isfinite(), grad.clamp(-limit, limit), grad))

    def _lane_mass(self, *lanes):
        """Each row's weight on both poles over its legal columns."""
        from Layers import weight_read
        total = sum(weight_read(lane, 0.).clamp_min(0.) for lane in lanes)
        if hasattr(self, 'source_range'):
            lo, hi = self.source_range
            cols = index_range(self.nInput, total.device)
            total = total * (((cols >= lo) & (cols < hi)) | (cols >= self._bias_column))
        return total

    def _full_weights_lanes(self, inputs):
        """Non-negative two-channel ``(w⁺, w⁻)`` full candidate weights on legal inputs."""
        from Layers import weight_read
        ids = as_index(inputs, self.candidate_weight.device)
        neg_param = getattr(self, 'candidate_against', None)
        gate = None
        reuse = False
        if hasattr(self, 'full_start'):
            # The norm belongs to the whole legal row, never the current
            # selection. Both poles share support without signed cancellation.
            held = (self.candidate_weight,) if neg_param is None else (self.candidate_weight, neg_param)
            gate = self._kept_gate('_lane_mass', *held, key=(tuple(self.source_range), self._bias_column)
                                   if hasattr(self, 'source_range') else ())
            # The versioned gate already identifies both parameters,
            # their layout and the source range. Cache only a frozen
            # whole-inventory read, never an autograd or inference tensor.
            reuse = (not torch.compiler.is_compiling() and not torch.is_inference_mode_enabled()
                     and not any(p.requires_grad for p in held)
                     and ids.numel() == self.nInput and ids is index_range(self.nInput, ids.device))
            if reuse:
                previous = self.__dict__.get('_inventory_routes')
                if previous is not None and previous[0] is gate:
                    return previous[1]
        clamped = ids.clamp(0, self.nInput - 1)
        valid = (ids >= 0) & (ids < self.nInput)
        if hasattr(self, 'source_range'):
            # Same-tick symbols come from the preceding order. The bias
            # and the store's unit-delay columns are outside that block.
            lo, hi = self.source_range
            valid = valid & (((ids >= lo) & (ids < hi)) | (ids >= self._bias_column))
        w_pos = weight_read(self.candidate_weight, 0.).clamp_min(0.)
        w_neg = torch.zeros_like(w_pos) if neg_param is None else weight_read(neg_param, 0.).clamp_min(0.)
        if gate is not None:
            w_pos, w_neg = w_pos * gate, w_neg * gate
        if reuse:
            routes = w_pos * valid, w_neg * valid
            self.__dict__['_inventory_routes'] = (gate, routes)
            return routes
        return w_pos.index_select(1, clamped) * valid, w_neg.index_select(1, clamped) * valid

    def _full_weights(self, inputs):
        w_pos, w_neg = self._full_weights_lanes(inputs)
        return w_pos - w_neg

    def _direct_lanes(self, lanes, inputs, rows, **options):
        return super().read_lanes(lanes, inputs, rows, **options)

    def read_lanes(self, lanes, inputs, rows, **options):
        if (getattr(self, '_inverse_local', False) and self.training and torch.is_grad_enabled()
                and not options.get('presence') and not options.get('filtered_presence')):
            from InverseLearning import _SparseBridge
            ids = torch.as_tensor(inputs, device=lanes.device, dtype=torch.long)
            seats = torch.as_tensor(rows, device=lanes.device, dtype=torch.long)
            return _SparseBridge.apply(lanes, ids, seats, self, options)
        return self._direct_lanes(lanes, inputs, rows, **options)

    def sums_with_routes(self, values, inputs, rows):
        """Return raw sums and the same gated weights for the return trip."""
        routes = None if hasattr(self, '_graph_matrix') else self._full_weights_lanes(inputs)
        return self._sums(values, inputs, rows, False, piles=True, full_routes=routes), routes

    def _sums(self, values, inputs, rows, stream_rows, *, piles=False,
              reduce_lanes=False, signed_input=False, filtered_presence=False, full_routes=None):
        matrix = getattr(self, '_graph_matrix', None)
        if matrix is not None and piles:
            return matrix.forward(values, inputs, rows, stream_rows, filtered=filtered_presence)
        # A full bank with no indexed routes has zero contribution
        # outside its candidate seats. Avoid constructing an empty LDU.
        sparse = None
        if not hasattr(self, 'full_start') or self.floating or self.live_places.numel():
            sparse = super()._sums(values, inputs, rows, stream_rows, piles=piles,
                                  reduce_lanes=reduce_lanes, signed_input=signed_input,
                                  filtered_presence=filtered_presence)
        if not hasattr(self, 'full_start'):
            return sparse
        # Both layouts contribute pre-chart sums to SelectedSigma.read_lanes.
        def project(x, weights):
            return F.linear(x.movedim(0, -1), weights).movedim(-1, 0)
        if piles:
            w_pos, w_neg = self._full_weights_lanes(inputs) if full_routes is None else full_routes
            w_pos, w_neg = w_pos.to(values), w_neg.to(values)
            if filtered_presence:
                dense = torch.stack((project(values[..., 0], w_pos),
                                     project(values[..., 1], w_neg)), dim=-1)
            else:
                dense = project(values, w_pos) + project(values.flip(-1), w_neg)
        else:
            w = self._full_weights(inputs).to(values)
            x = values[..., 0] - values[..., 1] if reduce_lanes else values
            dense = project(x, w)
        local = as_index(rows, values.device) - self.full_start
        take = local.clamp(0, self.n_candidates - 1)
        if stream_rows:
            dense = dense[take, index_range(values.shape[1], device=values.device)[None]]
        else:
            dense = dense.index_select(0, take.reshape(-1))
        valid = (local >= 0) & (local < self.n_candidates)
        valid = valid.reshape(*valid.shape, *([1] * (dense.ndim - valid.ndim)))
        # Autocast can narrow the linear projection. An empty indexed
        # sum still participates in dtype promotion before the chart.
        if sparse is None:
            sparse = values.new_zeros((1,)) if len(inputs) and len(rows) else torch.zeros_like(dense)
        return torch.where(valid, dense, sparse)

    def back_rows(self, a, inputs, known=None, *, checkpointed=False, support=None):
        matrix = getattr(self, '_graph_matrix', None)
        if matrix is not None and (support is None or support.ndim == 1):
            ids = as_index(inputs, matrix.op.weight.device)
            both = matrix.reverse(signed_lanes(a, dim=-1), index_range(self.nOutput, ids.device), ids, known, support)
            return both[..., 0] - both[..., 1]
        sparse = super().back_rows(a, inputs, known, checkpointed=checkpointed)
        return self._complete_inverse(sparse, a, inputs, known, support)

    def _presence_routes(self):
        # A published graph (SparseGraph.Sigma) runs each route as its
        # symmetric signed weight, so presence p reads (relu(w) p, relu(-w) p).
        # The transpose must divide by the routes the forward used.
        if getattr(self, '_graph_matrix', None) is None:
            return super()._presence_routes()
        route = self._pile_routes()
        sign = .5 * (route[:, 0, 0] + route[:, 1, 1] - route[:, 0, 1] - route[:, 1, 0])
        return torch.stack((sign.relu(), (-sign).relu()), -1)

    def back_presence(self, sums, inputs, known=None, *, measured=False, checkpointed=False, support=None):
        # Presence has a single unknown per percept. Established routes
        # determine their own inputs before wide candidates see the residual.
        sparse = super().back_presence(sums, inputs, known, measured=measured, checkpointed=checkpointed)
        if measured:
            return sparse
        if not self.negation.scale:
            return self._complete_inverse(sparse, sums, inputs, known, support, nonneg_both_lanes=True)
        return self._complete_inverse(sparse, sums[..., 0] - sums[..., 1], inputs, known, support)

    def back_rows_lanes(self, sums, inputs, known=None, *, gate=False):
        """Two-channel non-negative inverse ``[R, ..., 2]`` preserving ``(sought, avoided)``
        without subtracting ``for - against``: ``w⁺ᵀ`` maps sought→sought and avoided→avoided,
        while ``w⁻ᵀ`` maps sought→avoided and avoided→sought. For a percept
        gate transpose filtered presence instead of a concept's two lanes."""
        ids = torch.as_tensor(inputs, device=sums.device, dtype=torch.long)
        if not len(ids):
            return sums.new_zeros(0, *sums.shape[1:])
        matrix = getattr(self, '_graph_matrix', None)
        if matrix is not None:
            return matrix.reverse(sums, index_range(self.nOutput, sums.device), ids, known, filtered=gate)
        # 1. Sparse indexed entries via SelectedSigma's two-lane normalized transpose.
        active = torch.arange(self.nOutput, device=sums.device)
        if self.four_routes is not None or not self.negation.scale:
            cols, sparse_out = super().back_lanes(sums, active, known, gate=gate)
            # Gather requested input rows cleanly from sparse_out.
            pos = torch.searchsorted(cols, ids.clamp(0, self.nInput - 1))
            in_bounds = (pos < len(cols)) & (ids >= 0) & (ids < self.nInput)
            matched = in_bounds & (cols[pos.clamp_max(max(0, len(cols) - 1))] == ids) if len(cols) else torch.zeros_like(in_bounds)
            out = sums.new_zeros(len(ids), *sums.shape[1:])
            if len(cols):
                gathered = sparse_out.index_select(0, pos.clamp_max(len(cols) - 1))
                out = torch.where(matched.reshape(-1, *([1] * (out.ndim - 1))), gathered.to(out), out)
        else:
            silent = None if known is None else (torch.zeros_like(known[0]), known[1])
            sought = super().back_rows(sums[..., 0], ids, known)
            avoided = super().back_rows(sums[..., 1], ids, silent)
            out = torch.stack((sought.abs(), avoided.abs()), -1)
        # 2. Full candidate rows via non-negative two-channel lane-swap transpose.
        if hasattr(self, 'full_start'):
            w_pos, w_neg = self._full_weights_lanes(ids)
            w_pos, w_neg = w_pos.to(sums), w_neg.to(sums)
            rows = torch.arange(self.full_start, self.full_start + self.n_candidates, device=sums.device)
            dense = sums.index_select(0, rows)
            if known is not None:
                supplied, held = known
                held_t = torch.as_tensor(held, device=sums.device)
                mask = ~torch.isin(ids, held_t)
                w_pos, w_neg = w_pos * mask, w_neg * mask
                # Subtract known contributions from the dense targets.
                kp, kn = self._full_weights_lanes(held_t)
                kp, kn = kp.to(sums), kn.to(sums)
                sup_lanes = supplied if supplied.ndim == sums.ndim else torch.stack((supplied, torch.zeros_like(supplied)), -1)
                contrib = (F.linear(sup_lanes.movedim(0, -1), kp)
                           + F.linear(sup_lanes.flip(-1).movedim(0, -1), kn)).movedim(-1, 0)
                dense = (dense - contrib).clamp_min(0.)
            if gate:
                projected = torch.stack((F.linear(dense[..., 0].movedim(0, -1), w_pos.T),
                                         F.linear(dense[..., 1].movedim(0, -1), w_neg.T)), -1).movedim(-2, 0)
            else:
                projected = (F.linear(dense.movedim(0, -1), w_pos.T)
                             + F.linear(dense.flip(-1).movedim(0, -1), w_neg.T)).movedim(-1, 0)
            norm_floor = 2.0 ** -44 if projected.dtype != torch.float16 else 2.0 ** -6
            # Only routes that carry this lane can dilute its openness.
            # A wide request must open both filters even at a mixed column.
            mass = (torch.stack((w_pos.sum(0), w_neg.sum(0)), -1) if gate else
                    (w_pos.sum(0) + w_neg.sum(0))[:, None])
            norm = torch.where(mass > norm_floor, mass, 1.)
            projected = projected / norm.reshape(len(ids), *([1] * (projected.ndim - 2)), mass.shape[-1])
            out = out + projected.to(out)
        return out

    def back_columns(self, device):
        """A full bank's way back answers for every input."""
        if getattr(self, '_graph_matrix', None) is not None or hasattr(self, 'source_range'):
            return index_range(self.nInput, device)
        return super().back_columns(device)

    def back_lanes(self, sums, active_rows, known=None, *, full_routes=None, products=None):
        matrix = getattr(self, '_graph_matrix', None)
        if matrix is not None:
            ids = index_range(self.nInput, sums.device) if products is None else products
            return ids, matrix.reverse(sums, active_rows, ids, known)
        cols, result = super().back_lanes(sums, active_rows, known)
        if not hasattr(self, 'source_range'):
            return cols, result
        # The same squared-row-normalized transpose as SelectedSigma using
        # strictly non-negative (w⁺, w⁻) with lane-swap symmetry.
        lo, hi = self.source_range
        if products is None:
            ids = torch.cat((index_range(hi, sums.device, lo),
                             index_range(self.nInput, sums.device, self._bias_column + 1)))
        else:
            # Candidate-only transpose: the caller consumes only columns
            # attached to a Pi output. Missing slots are masked by Pi.
            if len(cols) or known is not None:
                raise ValueError('indexed and supplied columns require the complete transpose')
            ids = products.clamp_min(0)
        if full_routes is None:
            w_pos, w_neg = self._full_weights_lanes(ids)
        else:
            w_pos, w_neg = (w.index_select(1, ids) for w in full_routes)
        w_pos, w_neg = w_pos.to(sums), w_neg.to(sums)
        if known is not None:
            supplied, held = known
            held = torch.as_tensor(held, device=sums.device)
            keep = ~torch.isin(ids, held)
            w_pos, w_neg = w_pos * keep, w_neg * keep
            sums = sums - self.sums(supplied, held, active_rows, piles=True)
        rows = self.candidate_indices() + self.full_start
        packed = sums.new_zeros(self.nOutput, *sums.shape[1:]).index_copy(0, active_rows, sums)
        dense = packed.index_select(0, rows)
        projected = F.linear(dense.movedim(0, -1), w_pos.T)
        projected = projected + F.linear(dense.flip(-1).movedim(0, -1), w_neg.T)
        col_norm = (w_pos.sum(0) + w_neg.sum(0)).clamp_min(1.0)
        projected = projected / col_norm.reshape(*([1] * (projected.ndim - 1)), -1)
        if products is not None:
            return products, projected.movedim(-1, 0).to(sums)
        out = sums.new_zeros(self.nInput, *sums.shape[1:]).index_add(0, cols, result.to(sums))
        return index_range(self.nInput, device=sums.device), out.index_add(0, ids, projected.movedim(-1, 0).to(sums))

    def _complete_inverse(self, sparse, a, inputs, known, support, *, nonneg_both_lanes=False):
        """Restricted candidate inverse when indexed inputs have already been recovered."""
        if not hasattr(self, 'full_start') or not len(inputs):
            return sparse
        ids = as_index(inputs, a.device)
        occupied = torch.zeros(self.nInput + 1, device=a.device, dtype=torch.bool)
        owners = self.owner_table().flatten()
        occupied.scatter_(0, torch.where(owners >= 0, owners, self.nInput), True)
        if known is not None:
            given, held = known
            held = as_index(held, a.device)
            occupied.scatter_(0, held, True)
        free = (ids >= 0) & ~occupied.index_select(0, ids.clamp(0, self.nInput))
        if support is not None:
            free = free & support

        def complete(base, rows, signed, allowed, *, candidate=False):
            # The two poles are separate observations of the SAME scalar
            # presence. Form their equations from a single signed weight.
            target = rows.float()
            def equations(cols):
                if candidate:
                    graph = getattr(self, '_graph_matrix', None)
                    if graph is None and nonneg_both_lanes:
                        # Ordinary full rows can carry both poles on one
                        # edge. Subtracting them before the inverse destroys
                        # the common observation and invents absent percepts.
                        pos, neg = self._full_weights_lanes(cols)
                        return torch.cat((pos.float(), neg.float()))
                    if graph is not None:
                        selected = graph.op.weight[-self.n_candidates:].index_select(
                            1, cols.clamp(0, self.nInput - 1))
                        w = selected.float() * ((cols >= 0) & (cols < self.nInput))
                    else:
                        w = signed(cols).float()
                else:
                    w = signed(cols).float()
                return torch.cat((w.relu(), (-w).relu())) if nonneg_both_lanes else w
            if nonneg_both_lanes:
                target = torch.cat((target[..., 0], target[..., 1]))
            if known is not None and len(held):
                target = target - F.linear(given.float().movedim(0, -1), equations(held)).movedim(-1, 0)
            w = equations(ids)
            # A negative indexed residual is evidence against presence,
            # never a negative sensory input for the candidate equations.
            observed = base.clamp(0., 1.) if nonneg_both_lanes else base
            residual = target - F.linear(observed.float().movedim(0, -1), w).movedim(-1, 0)
            # Equilibrate the columns first: the inverse drops singular
            # values below s_max * 2**-12, and a column read at a small
            # weight (an intensity beside XOR's places) would be cut away.
            # Powers of two: the scaling itself rounds nothing.
            norm = w.detach().norm(dim=0)
            scale = torch.where(norm > 0, torch.exp2(torch.log2(norm.clamp_min(2. ** -126)).round()), 1.)
            # A float32 sum errs in proportion to its row's weights, so the
            # rows are put on one scale too. Otherwise a heavy row's rounding
            # outvotes the light row that alone weighs a faint column well.
            reach = w.detach().norm(dim=1)
            level = torch.where(reach > 0, torch.exp2(torch.log2(reach.clamp_min(2. ** -126)).round()), 1.)
            matrix = w / scale / level[:, None]
            scaled_residual = residual / level.reshape(-1, *([1] * (residual.ndim - 1)))
            if getattr(self, '_factor_learning', False):
                if allowed.ndim == 1:
                    # A target of one sample has no batch axis to flatten.
                    delta = row_inverse(matrix * allowed) @ scaled_residual.reshape(len(scaled_residual), -1)
                else:
                    masks = allowed.expand(*scaled_residual.shape[1:], matrix.size(1)).flatten(0, -2)
                    inv = torch.vmap(row_inverse)(matrix * masks[:, None])
                    delta = (inv @ scaled_residual.flatten(1).T.unsqueeze(-1)).squeeze(-1).T
                delta = delta.reshape_as(base)
            else:
                delta = Operator(matrix, lazy=True).restricted_inverse(scaled_residual, allowed)
            delta = delta / scale.reshape(-1, *([1] * (delta.ndim - 1)))
            if nonneg_both_lanes:
                # A sensory presence cannot exceed the evidence available
                # on its strongest edge. The unconstrained inverse otherwise
                # cancels large positive and negative free columns against
                # one another to fit tiny residuals.
                # where, not clamp: clamp has no gradient at its bound, and
                # a free candidate resting at exactly zero must be raisable.
                weight, row = w.max(0)
                limit = residual.index_select(0, row)
                limit = torch.where(limit < 0., 0., limit)
                limit = limit / weight.clamp_min(1.e-30).reshape(-1, *([1] * (limit.ndim - 1)))
                delta = torch.where(delta < 0., 0., torch.where(delta > 1., 1., delta))
                delta = torch.where(delta <= limit, delta, limit)
            return base + delta.to(base)

        with torch.autocast(a.device.type, enabled=False):
            if getattr(self, 'rf_capacity', 0):
                # Adopted rows no longer belong to the candidate pool.
                # Recover their live support first and protect it from reuse.
                rf = a.new_zeros(self.rf_capacity, self.nInput, dtype=torch.float32)
                rf.scatter_add_(1, self.rf_indices.clamp_min(0),
                                self.rf_weights.float().masked_fill(
                                    (self.rf_indices < 0) | ~self.rf_live[:, None], 0.))
                def promoted(cols):
                    return rf.index_select(1, cols.clamp(0, self.nInput - 1))
                sparse = complete(sparse, a.narrow(0, self.rf_start, self.rf_capacity), promoted, free)
                free = free & ~promoted(ids).ne(0).any(0)
            return complete(sparse, a.narrow(0, self.full_start, self.n_candidates),
                            self._full_weights, free, candidate=True)

    def forward(self, values, inputs, rows, *, include_candidates=False,
                candidate_inputs=None, **options):
        if hasattr(self, 'full_start'):
            return super().forward(values, inputs, rows, **options)
        if not self.n_candidates or (not include_candidates and candidate_inputs is None):
            return super().forward(values, inputs, rows, **options)
        source, columns = (values, inputs) if candidate_inputs is None else candidate_inputs
        dense = self.candidate_rows(source, columns)
        # A sparse reader has fixed addresses. Project the temporary
        # rows back through the same weights, preserving zero evidence.
        feedback = self.candidate_feedback(dense, inputs)
        sparse = super().forward(values * (1 + (feedback if self.normalized else feedback.tanh())), inputs, rows, **options)
        return torch.cat((sparse, dense)) if include_candidates else sparse

    @torch.no_grad()
    def demote_rows(self, rows=None, *, min_abs_weight: float = 1e-3) -> int:
        """Remove dormant sparse reads whose effective weight fell below ``min_abs_weight``."""
        selected = _demotion_rows(rows, self.nOutput, self.table.device)
        drop = dormant_reads(self.owner_table(), self.weights(), selected, min_abs_weight)
        # Publish one topology revision for all affected places.
        self.table.masked_fill_(drop, -1)
        self.value.view(self.nOutput, self.K).masked_fill_(drop, 0.)
        self.held.masked_fill_(drop[:, 0], -1)
        self._place()
        return int(drop.sum())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        state_dict = self._ensure_candidate_state_dict(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _full_ldu_operators(self, dtype, device):
        nS = self.nSymbols
        source, target = self.place_source.to(device), self.place_target.to(device)
        upper = self.upper_between.to(device)
        u_src = source.index_select(0, upper) - nS
        u_tgt = target.index_select(0, upper) - nS
        has_upper = u_src.shape[0] > 0

        def factors_at(pos):
            return self._factors_at(pos, dtype=dtype)

        u_val = factors_at(upper) if has_upper else None
        d = self._concept_d(torch.arange(self.nOutput, device=device), factors_at)[:, None]
        live_mask = d != 0
        has_lower = bool(self.depth_lower)
        if has_lower:
            lower = self.lower_places.to(device)
            l_src = source.index_select(0, lower) - nS
            l_tgt = target.index_select(0, lower) - nS
            l_val = factors_at(lower)

        def matvec(x: torch.Tensor) -> torch.Tensor:
            h = torch.where(live_mask, x, torch.zeros_like(x))
            if has_lower:
                h = unit_apply(h, l_src, l_tgt, l_val)
            h = h * d
            if has_upper:
                h = unit_apply(h, u_src, u_tgt, u_val)
            return h

        def rmatvec(u: torch.Tensor) -> torch.Tensor:
            h = unit_apply_t(u, u_src, u_tgt, u_val) if has_upper else u
            h = h * d
            if has_lower:
                h = unit_apply_t(h, l_src, l_tgt, l_val)
            return torch.where(live_mask, h, torch.zeros_like(h))

        return matvec, rmatvec, live_mask

    def _compact_ldu_operators(self, layout: dict, dtype):
        v = self._factors_act(layout).to(dtype)
        d = self._compact_slot_d(v, layout)[:, None]
        concept_mask = (layout["active_slots"] >= self.nSymbols)[:, None] & (d != 0)
        lower_pos = layout["lower_pos"]
        upper_pos = layout["upper_pos"]
        has_lower = bool(self.depth_lower and lower_pos.shape[0])
        has_upper = bool(self.depth_upper and upper_pos.shape[0])
        if has_lower:
            l_src, l_tgt, l_val = layout["lower_src"], layout["lower_tgt"], v.index_select(0, lower_pos)
        if has_upper:
            u_src, u_tgt, u_val = layout["upper_src"], layout["upper_tgt"], v.index_select(0, upper_pos)

        def matvec(x: torch.Tensor) -> torch.Tensor:
            h = torch.where(concept_mask, x, torch.zeros_like(x))
            if has_lower:
                h = unit_apply(h, l_src, l_tgt, l_val)
            h = h * d
            if has_upper:
                h = unit_apply(h, u_src, u_tgt, u_val)
            return torch.where(concept_mask, h, torch.zeros_like(h))

        def rmatvec(u: torch.Tensor) -> torch.Tensor:
            h = torch.where(concept_mask, u, torch.zeros_like(u))
            if has_upper:
                h = unit_apply_t(h, u_src, u_tgt, u_val)
            h = h * d
            if has_lower:
                h = unit_apply_t(h, l_src, l_tgt, l_val)
            return torch.where(concept_mask, h, torch.zeros_like(h))

        return matvec, rmatvec, concept_mask

    @torch.no_grad()
    def consolidate_svd(self, *, max_svd_rank: int = 512, rcond: float = 2.0 ** -12) -> bool:
        """Compute and cache compact exact SVD factors for full and compact LDU paths."""
        nnz = self.nnz
        device, dtype = self.value.device, self.value.dtype
        neg_scale = getattr(self.negation, 'scale', None)
        neg_ver = (getattr(neg_scale, '_version', None) if torch.is_tensor(neg_scale) else neg_scale)
        stamp = (self._topology, nnz, int(max_svd_rank), float(rcond), device, dtype,
                 getattr(self.value, '_version', None), neg_ver)
        if self.__dict__.get('_svd_consolidate_stamp') == stamp:
            return self._svd_compact is not None or self._svd_full is not None
        if not nnz:
            self._svd_full = None
            self._svd_compact = None
            self._svd_consolidate_stamp = stamp
            return False
        layout = self._compact_layout(device)
        n_slots = int(layout["active_slots"].shape[0])
        if 0 < n_slots <= int(max_svd_rank):
            c_matvec, _, c_live = self._compact_ldu_operators(layout, dtype)
            c_built = _build_svd_cache(n_slots, c_matvec, c_live, max_svd_rank, rcond, device, dtype)
            self._svd_compact = (self._topology, n_slots, *c_built) if c_built is not None else None
        else:
            self._svd_compact = None
        if 0 < self.nOutput <= int(max_svd_rank):
            f_matvec, _, f_live = self._full_ldu_operators(dtype, device)
            f_built = _build_svd_cache(self.nOutput, f_matvec, f_live, max_svd_rank, rcond, device, dtype)
            self._svd_full = (self._topology, self.nOutput, *f_built) if f_built is not None else None
        else:
            self._svd_full = None
        self._svd_consolidate_stamp = stamp
        return self._svd_compact is not None or self._svd_full is not None

    def back(self, a: torch.Tensor) -> torch.Tensor:
        """Way back over concepts' slots ``[nOutput, F]`` via device factors."""
        matvec, rmatvec, live_mask = self._full_ldu_operators(a.dtype, a.device)
        live_full = live_mask.expand_as(a)
        svd = self._svd_full
        if svd is not None and svd[0] == self._topology and svd[1] == self.nOutput:
            return _cached_inverse(*svd[2:], a, live_full, matvec)
        return _occupied_inverse(matvec, a, live_full)

    def _compact_back(self, a_act: torch.Tensor, layout: dict) -> torch.Tensor:
        """Compact way back over active concept slots via device factors."""
        n_slots = layout["active_slots"].shape[0]
        y = a_act.new_zeros(n_slots, a_act.shape[1])
        if layout["out_slot_idx"].shape[0]:
            y = y.index_add(0, layout["out_slot_idx"], a_act)
        matvec, rmatvec, concept_mask = self._compact_ldu_operators(layout, a_act.dtype)
        live_full = concept_mask.expand_as(y)
        svd = self._svd_compact
        if svd is not None and svd[0] == self._topology and svd[1] == n_slots:
            z = _cached_inverse(*svd[2:], y, live_full, matvec)
        else:
            z = _occupied_inverse(matvec, y, live_full)
        return z.index_select(0, layout["held_sym_slot_idx"])

    def back_lanes_4(self, piles: torch.Tensor, inputs: torch.Tensor,
                     *, charted: bool = True, known=None) -> torch.Tensor:
        """4-value way back on unsigned ``[nOutput, ..., 2]`` pairs preserving BOTH."""
        a = bounded_atanh(piles, EPS_LOG) if (charted and self.nonlinear) else piles
        # Run back_rows independently on both lanes without subtracting (for - against).
        return self.back_rows(a, inputs, known=known)

    @torch.no_grad()
    def zeroed_mask(self, min_weight):
        places = self.occupied_places()
        return ((places % self.K != 0)
                & (self.place_kind.index_select(0, places) != self.DIAGONAL)
                & (self.w(occupied_only=True).abs() < min_weight))

    @torch.no_grad()
    def forget_zeroed(self, *, min_weight: float = 2.0 ** -10) -> int:
        """Remove off-diagonal entries whose effective weight fell below ``min_weight``."""
        zero_t = self.occupied_places()[self.zeroed_mask(min_weight)]
        if not zero_t.numel():
            return 0
        flat_dev = self.table.view(-1)
        flat_dev[zero_t] = -1
        self.value.data[zero_t.to(self.value.device)] = 0.
        self._place()
        self._svd_full = None
        self._svd_compact = None
        self._svd_consolidate_stamp = None
        return zero_t.numel()


__all__ = [
    "Pi4",
    "Sigma4",
    "SigmaPi4Layer",
    "SigmaPi4Stack",
    "SparsePi4",
    "SparseSigma4",
    "cgls_solve_free",
    "householder_masked_pcg",
    "smooth_lanes",
    "unit_apply_t",
]
