"""Solve-free 4-value (unsigned evidence-pair) Sigma4 and Pi4 layers.

Every live non-``naive`` forward, reverse, and backward path avoids
``torch.linalg`` solves (``solve``, ``solve_ex``, ``solve_triangular``,
``pinv``, ``lstsq``) and iterative ``unit_solve`` chains:

* Signed / unconstrained linear transforms use orthogonal SVD factors
  (:class:`SequentialHouseholder` for ``max(in, out) <= 512``,
  :class:`GivensButterflyOrthogonal` for ``max(in, out) > 512``) so the
  Moore-Penrose pseudoinverse is a single solve-free transpose pass
  ``Q_out^T -> Sigma^+ -> Q_in``.
* Unsigned non-negative dense and sparse LDU operators (:class:`Pi4`,
  :class:`Sigma4` with ``nonneg=True``, :class:`SparsePi4`,
  :class:`SparseSigma4`) use static-step factor-only Conjugate Gradient
  Least Squares (:func:`cgls_solve_free`) over factor matmuls and
  transposes (zero triangular solves, 100% Dynamo fullgraph-compilable).
* Coordinate-masked SPD verb actions (:func:`householder_masked_pcg`) solve
  ``Q diag(exp(w)) Q^T`` restricted to ``present`` coordinates via static
  Householder-preconditioned CG without building ``[size, size]`` matrices.

Setting ``naive=True`` (or ``<naive>true</naive>`` in XML) retains the exact
``torch.linalg`` / ``unit_solve`` reference paths for debugging only.
"""
from __future__ import annotations

import math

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
    unit_triangular_inverse,
)


# ---------------------------------------------------------------------------
# Solve-free sparse / iterative primitives
# ---------------------------------------------------------------------------

@torch.no_grad()
def _build_svd_cache(n_dim: int, matvec, live_mask_1d: torch.Tensor,
                     max_svd_rank: int, rcond: float, device, dtype):
    """Build compact exact SVD factors ``(U, s_inv, Vh)`` for an ``n_dim x n_dim`` operator."""
    if n_dim <= 0 or n_dim > int(max_svd_rank) or not bool(live_mask_1d.any()):
        return None
    eye = torch.eye(n_dim, device=device, dtype=dtype)
    mat = matvec(eye)
    dev = torch.device(device)
    if dev.type == 'mps' and mat.numel() * mat.element_size() > 32768:
        U_cpu, s_cpu, Vh_cpu = torch.linalg.svd(mat.detach().to('cpu'), full_matrices=False)
        cutoff = max(float(s_cpu[0]) * float(rcond), 2.0 ** -20) if s_cpu.numel() else (2.0 ** -20)
        s_inv_cpu = torch.where(s_cpu > cutoff, 1.0 / s_cpu.clamp_min(2.0 ** -20), torch.zeros_like(s_cpu))
        return (U_cpu.to(dev).detach(), s_inv_cpu.to(dev).detach(), Vh_cpu.to(dev).detach())
    U, s, Vh = torch.linalg.svd(mat, full_matrices=False)
    cutoff = max(float(s[0]) * float(rcond), 2.0 ** -20) if s.numel() else (2.0 ** -20)
    s_inv = torch.where(s > cutoff, 1.0 / s.clamp_min(2.0 ** -20), torch.zeros_like(s))
    return (U.detach(), s_inv.detach(), Vh.detach())


def _svd_cauchy_solve(U: torch.Tensor, s_inv: torch.Tensor, Vh: torch.Tensor,
                      rhs: torch.Tensor, live_mask: torch.Tensor,
                      matvec, rmatvec, occ_rows: int | None = None) -> torch.Tensor:
    """Solve via cached SVD factors plus one differentiable Cauchy ``A^T`` refinement step."""
    U_t = U.to(device=rhs.device, dtype=rhs.dtype)
    s_inv_t = s_inv.to(device=rhs.device, dtype=rhs.dtype)
    Vh_t = Vh.to(device=rhs.device, dtype=rhs.dtype)
    n_occ = U_t.shape[0] if occ_rows is None else int(occ_rows)
    rhs_flat = rhs[:n_occ].reshape(n_occ, -1)
    x0_flat = Vh_t.mT @ ((U_t.mT @ rhs_flat) * s_inv_t[:, None])
    x0_occ = x0_flat.reshape(n_occ, *rhs.shape[1:])
    if n_occ < rhs.shape[0]:
        pad = rhs.new_zeros(rhs.shape[0] - n_occ, *rhs.shape[1:])
        x0 = torch.cat((x0_occ, pad), dim=0)
    else:
        x0 = x0_occ
    x0 = torch.where(live_mask, x0, torch.zeros_like(x0))
    r = rhs - matvec(x0)
    g = rmatvec(r)
    Ag = matvec(g)
    num = (g * g).sum(dim=0, keepdim=True)
    den = (Ag * Ag).sum(dim=0, keepdim=True)
    eps = 2.0 ** -24 if rhs.dtype == torch.float32 else 2.0 ** -40
    alpha = torch.where(den > eps, num / den.clamp_min(eps), torch.zeros_like(num))
    return torch.where(live_mask, x0 + alpha * g, torch.zeros_like(x0))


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
    """
    eps = 1e-24 if chart.dtype == torch.float64 else 1e-12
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
    for _ in range(int(steps)):
        Ap = apply_A(p)
        pAp = (p * Ap).sum(dim=-1, keepdim=True)
        alpha = torch.where(pAp.abs() > eps, rz / torch.where(pAp.abs() > eps, pAp, 1.0), 0.0)
        x = x + alpha * p
        r = r - alpha * Ap
        z_new = apply_precond(r)
        rz_new = (r * z_new).sum(dim=-1, keepdim=True)
        beta = torch.where(rz.abs() > eps, rz_new / torch.where(rz.abs() > eps, rz, 1.0), 0.0)
        p = z_new + beta * p
        z = z_new
        rz = rz_new
    return x


# ---------------------------------------------------------------------------
# Solve-free orthogonal factors (Householder + Givens Butterfly)
# ---------------------------------------------------------------------------

class SequentialHouseholder(nn.Module):
    """Orthogonal map ``Q = H_0 ... H_{k-1}`` using sequential rank-1 reflectors.

    Best for small/medium subspaces (``dim <= 512``) on CPU and MPS Inductor
    (avoids the Inductor kernel blowup of blocked WY matrices while staying
    orthogonal to ~4e-7 in fp32).
    """

    def __init__(self, dim: int, n_reflections: int = 32):
        super().__init__()
        self.dim = int(dim)
        self.k = min(int(n_reflections), self.dim) if self.dim > 0 else 0
        if self.k > 0:
            v = F.normalize(torch.randn(self.k, self.dim), dim=-1)
        else:
            v = torch.empty(0, self.dim)
        self.vs = nn.Parameter(v)

    def _coeffs(self, mask: torch.Tensor | None = None):
        v = self.vs
        if mask is not None:
            v = v * mask.to(dtype=v.dtype, device=v.device)
        norms2 = (v * v).sum(dim=-1)
        coeffs = torch.where(norms2 > 1e-12, 2.0 / norms2.clamp_min(1e-12), torch.zeros_like(norms2))
        return v, coeffs

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply ``x @ Q`` along the last axis."""
        if self.k == 0:
            return x
        v, coeffs = self._coeffs(mask)
        y = x
        for i in range(self.k):
            vi = v[i]
            proj = (y @ vi).unsqueeze(-1)
            y = y - (coeffs[i] * proj) * vi
        return y

    def reverse(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply ``y @ Q^T`` along the last axis."""
        if self.k == 0:
            return y
        v, coeffs = self._coeffs(mask)
        x = y
        for i in range(self.k - 1, -1, -1):
            vi = v[i]
            proj = (x @ vi).unsqueeze(-1)
            x = x - (coeffs[i] * proj) * vi
        return x


class GivensButterflyOrthogonal(nn.Module):
    """``O(N log N)`` Givens butterfly orthogonal factor with pad-lane identity guard.

    Best for high dimensions (``dim > 512``) and structured wiring: pads
    non-power-of-two widths to ``M = 2^ceil(log2(dim))`` while holding any pair
    touching a pad slot at ``theta = 0`` so the real restriction is strictly
    orthogonal with exact transpose inverse.
    """

    def __init__(self, dim: int, n_sweeps: int = 1, init_scale: float = 0.25):
        super().__init__()
        self.dim = int(dim)
        M = 1
        while M < max(1, self.dim):
            M *= 2
        self.M = M
        self.n_levels = max(1, int(math.log2(M))) if M > 1 else 0
        self.n_sweeps = int(n_sweeps)
        self.pair_count = M // 2
        if self.n_levels > 0 and self.pair_count > 0:
            self.theta = nn.Parameter(
                torch.randn(self.n_sweeps, self.n_levels, self.pair_count) * float(init_scale))
            perms = torch.empty((self.n_levels, M), dtype=torch.long)
            inv_perms = torch.empty((self.n_levels, M), dtype=torch.long)
            valid_pairs = torch.ones((self.n_levels, self.pair_count), dtype=torch.bool)
            base = torch.arange(M, dtype=torch.long)
            for k in range(self.n_levels):
                stride = 1 << k
                block = stride << 1
                p = base.reshape(M // block, 2, stride).transpose(1, 2).reshape(M)
                inv = torch.empty_like(p)
                inv[p] = base
                perms[k] = p
                inv_perms[k] = inv
                valid_pairs[k] = (p[0::2] < self.dim) & (p[1::2] < self.dim)
            self.register_buffer("perms", perms)
            self.register_buffer("inv_perms", inv_perms)
            self.register_buffer("valid_pairs", valid_pairs)
        else:
            self.theta = nn.Parameter(torch.zeros(0))

    def _run_butterfly(self, x: torch.Tensor, reverse: bool = False,
                       mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.n_levels == 0 or self.pair_count == 0:
            return x
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        if self.M > self.dim:
            x_flat = F.pad(x_flat, (0, self.M - self.dim))
        if mask is not None:
            m_full = mask.to(dtype=torch.bool, device=x.device)
            if self.M > self.dim:
                m_full = F.pad(m_full, (0, self.M - self.dim), value=False)
        else:
            m_full = None

        sweeps = range(self.n_sweeps - 1, -1, -1) if reverse else range(self.n_sweeps)
        levels = range(self.n_levels - 1, -1, -1) if reverse else range(self.n_levels)

        y = x_flat
        for sw in sweeps:
            c_all = torch.cos(self.theta[sw])
            s_all = torch.sin(self.theta[sw])
            for k in levels:
                p = self.perms[k]
                inv_p = self.inv_perms[k]
                vp = self.valid_pairs[k]
                cr = torch.where(vp, c_all[k], torch.ones_like(c_all[k]))
                sr = torch.where(vp, s_all[k], torch.zeros_like(s_all[k]))
                if m_full is not None:
                    mp = m_full.index_select(0, p).reshape(self.pair_count, 2)
                    both_active = mp[:, 0] & mp[:, 1]
                    cr = torch.where(both_active, cr, torch.ones_like(cr))
                    sr = torch.where(both_active, sr, torch.zeros_like(sr))
                pairs = y.index_select(1, p).reshape(y.shape[0], self.pair_count, 2)
                x0, x1 = pairs[..., 0], pairs[..., 1]
                if reverse:
                    n0 = cr * x0 + sr * x1
                    n1 = -sr * x0 + cr * x1
                else:
                    n0 = cr * x0 - sr * x1
                    n1 = sr * x0 + cr * x1
                out_pairs = torch.stack((n0, n1), dim=-1).reshape(y.shape[0], self.M)
                y = out_pairs.index_select(1, inv_p)
        if self.M > self.dim:
            y = y[:, :self.dim]
        return y.reshape(*orig_shape[:-1], self.dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._run_butterfly(x, reverse=False, mask=mask)

    def reverse(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._run_butterfly(y, reverse=True, mask=mask)


def _make_orthogonal(dim: int, mode: str, n_reflections: int, n_sweeps: int) -> nn.Module:
    key = str(mode).strip().lower()
    if key == "auto":
        key = "givens" if dim > 512 else "householder"
    if key == "householder":
        return SequentialHouseholder(dim, n_reflections=n_reflections)
    if key in ("givens", "butterfly"):
        return GivensButterflyOrthogonal(dim, n_sweeps=n_sweeps)
    raise ValueError(f"Unknown orthogonal mode {mode!r}; expected auto|householder|givens|butterfly")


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

    def magnitude(self, weight):
        # Preserve the clean magnitude of signed checkpoint parameters.
        # A draw can close the gate but cannot reverse its derivative.
        # At exactly zero use the positive branch for an opening draw.
        if not self.training:
            return weight.abs()
        magnitude = torch.where(weight < 0, -weight, weight)
        return F.relu(magnitude + self.offset)


class OrthogonalSVDLinear(nn.Module):
    """Rectangular SVD linear operator ``W = Q_in @ Sigma @ Q_out^T``.

    Forward computes ``x @ Q_in @ Sigma_embed @ Q_out^T`` with zero dense matrix
    materialization; non-naive reverse computes the exact Moore-Penrose
    pseudoinverse ``y @ Q_out @ Sigma^+ @ Q_in^T`` in one solve-free pass.
    Setting ``zero=True`` starts singular values at zero (for untaught residual
    stacks) while leaving orthogonal factors active so gradients flow immediately.
    """

    def __init__(self, n_in: int, n_out: int, *, mode: str = "auto",
                 n_reflections: int = 16, n_sweeps: int = 1,
                 s_min: float = 1e-2, s_max: float | None = None,
                 zero: bool = False, damp: float = 1e-6, naive: bool = False):
        super().__init__()
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.rank = min(self.n_in, self.n_out)
        self.mode = str(mode)
        self.s_min = float(s_min)
        self.s_max = None if s_max is None else float(s_max)
        self.zero = bool(zero)
        self.damp = float(damp)
        self.naive = bool(naive)

        resolved_mode = self.mode
        if resolved_mode.strip().lower() == "auto":
            resolved_mode = (
                "givens"
                if (min(self.n_in, self.n_out) > 256 and max(self.n_in, self.n_out) > 512)
                else "householder"
            )
        self.q_in = _make_orthogonal(self.n_in, resolved_mode, n_reflections, n_sweeps)
        self.q_out = _make_orthogonal(self.n_out, resolved_mode, n_reflections, n_sweeps)
        if self.zero:
            self.raw_sigma = nn.Parameter(torch.zeros(self.rank))
        else:
            # Initialize softplus(raw) + s_min near 1.0.
            target = max(1e-3, 1.0 - self.s_min)
            init_val = math.log(math.expm1(target)) if target < 20.0 else target
            self.raw_sigma = nn.Parameter(torch.full((self.rank,), init_val))

    def singular_values(self) -> torch.Tensor:
        raw = self.noise(self.raw_sigma) if hasattr(self, 'noise') else self.raw_sigma
        if self.zero:
            s = raw.clamp(-self.s_max, self.s_max) if self.s_max is not None else raw
        else:
            s = self.s_min + F.softplus(raw)
            if self.s_max is not None:
                s = s.clamp_max(self.s_max)
        return s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.q_in.forward(x)
        sigma = self.singular_values()
        if self.n_in <= self.n_out:
            s = h * sigma
            if self.n_out > self.n_in:
                s = F.pad(s, (0, self.n_out - self.n_in))
        else:
            s = h[..., :self.rank] * sigma
        return self.q_out.reverse(s)

    def dense_weight(self) -> torch.Tensor:
        eye = torch.eye(self.n_in, dtype=self.raw_sigma.dtype, device=self.raw_sigma.device)
        return self.forward(eye)

    def reverse(self, y: torch.Tensor) -> torch.Tensor:
        if self.naive:
            return y @ torch.linalg.pinv(self.dense_weight())
        h = self.q_out.forward(y)
        sigma = self.singular_values()
        nonzero = sigma.abs() > 1e-6
        sigma_inv = torch.where(nonzero, sigma / (sigma * sigma + self.damp * self.damp), torch.zeros_like(sigma))
        if self.n_in <= self.n_out:
            s = h[..., :self.rank] * sigma_inv
        else:
            s = F.pad(h * sigma_inv, (0, self.n_in - self.rank))
        return self.q_in.reverse(s)


# ---------------------------------------------------------------------------
# Dense / rectangular 4-value Pi4 and Sigma4
# ---------------------------------------------------------------------------

class Pi4(Layer):
    """4-value unsigned evidence-pair log-domain product layer (solve-free).

    Processes unsigned pairs ``(for, against)`` in ``[0, 1]^2`` on ``lane_dim``
    (default ``-2``, ``[..., 2, N]`` matching :class:`Layers.PiLayer3`; ``-1``
    matches ``[..., N, 2]`` field tensors). Never subtracts or negates lanes.

    * ``free=True``: rectangular non-negative weight parameter ``raw``
      (``W = raw.abs()``, no bias) matching :class:`PiLayer3(free=True)` with
      CGLS reverse (or ``torch.linalg.pinv`` under ``naive=True``).
    * ``free=False``: non-negative factored LDU ``W = L D U`` per lane (or joint
      over all ``2 * nInput -> 2 * nOutput`` lanes when ``cross_lanes=True``),
      supporting BOTH square and rectangular dimensions. When ``contractive=True``,
      ``D >= 1`` and ``bias <= 0`` enforce ``pi4(m) <= m`` (identities at ``1``,
      absorbers at ``0``). For square LDU factors, ``reverse`` computes the
      exact 1-pass solve-free inverse via :func:`Layers.unit_triangular_inverse`;
      for rectangular or ``free=True`` factors it runs factor-only
      :func:`cgls_solve_free` with zero triangular solves (retaining
      ``solve_triangular`` / ``pinv`` strictly under ``naive=True``).
    """

    def __init__(self, nInput: int, nOutput: int, *, lanes: int = 2,
                 lane_dim: int = -2, free: bool = False, contractive: bool = True,
                 hasBias: bool = True, cross_lanes: bool = False,
                 cgls_steps: int = 12, d_max: float | None = None,
                 scale: float | None = None, stable: bool = True, naive: bool = False):
        super().__init__(int(nInput), int(nOutput))
        self.lanes = int(lanes)
        self.lane_dim = int(lane_dim)
        self.free = bool(free)
        self.contractive = bool(contractive)
        self.hasBias = bool(hasBias)
        self.cross_lanes = bool(cross_lanes) and (not self.free)
        self.cgls_steps = int(cgls_steps)
        self.stable = bool(stable)
        self.naive = bool(naive)
        self.d_max = float(meronomy_d_max_stable() if d_max is None else d_max)

        if self.free:
            init_scale = 1.0 / max(1, self.nInput) if scale is None else float(scale)
            self.raw = nn.Parameter(torch.rand(self.lanes, self.nInput, self.nOutput) * init_scale)
        else:
            groups = 1 if self.cross_lanes else self.lanes
            m_in = self.lanes * self.nInput if self.cross_lanes else self.nInput
            m_out = self.lanes * self.nOutput if self.cross_lanes else self.nOutput
            rank = min(m_in, m_out)
            self._m_in, self._m_out, self._rank = m_in, m_out, rank
            self.raw_L = nn.Parameter(torch.full((groups, m_in, m_in), -5.0))
            self.raw_U = nn.Parameter(torch.full((groups, m_out, m_out), -5.0))
            if self.contractive:
                self.d = nn.Parameter(torch.full((groups, rank), -5.0))
            else:
                self.d = nn.Parameter(torch.full((groups, rank), math.log(math.e - 1.0)))
            if self.hasBias:
                self.biasWeight = nn.Parameter(torch.full((groups, m_out), -5.0))
            else:
                self.register_parameter("biasWeight", None)

    def _factors(self):
        dev, dt = self.d.device, self.d.dtype
        groups = self.d.shape[0]
        eye_in = torch.eye(self._m_in, device=dev, dtype=dt).unsqueeze(0).expand(groups, -1, -1)
        eye_out = torch.eye(self._m_out, device=dev, dtype=dt).unsqueeze(0).expand(groups, -1, -1)
        L = torch.tril(F.softplus(self.raw_L), diagonal=-1) + eye_in
        U = torch.triu(F.softplus(self.raw_U), diagonal=1) + eye_out
        if self.contractive:
            d = 1.0 + F.softplus(self.d)
            if self.stable:
                d = d.clamp_max(self.d_max)
        else:
            d = F.softplus(self.d).clamp_min(1e-4)
        b = None
        if self.biasWeight is not None:
            b = -F.softplus(self.biasWeight) if self.contractive else self.biasWeight
        return L, d, U, b

    def weights(self) -> torch.Tensor:
        """Effective non-negative exponent matrices."""
        if self.free:
            return self.noise.magnitude(self.raw) if hasattr(self, 'noise') else self.raw.abs()
        L, d, U, _ = self._factors()
        D_embed = torch.zeros(L.shape[0], self._m_in, self._m_out, device=d.device, dtype=d.dtype)
        idx = torch.arange(self._rank, device=d.device)
        D_embed[:, idx, idx] = d
        return L @ D_embed @ U

    def _to_lane_second_last(self, t: torch.Tensor) -> torch.Tensor:
        if self.lane_dim == -1:
            return t.transpose(-1, -2)
        return t

    def _from_lane_second_last(self, t: torch.Tensor) -> torch.Tensor:
        if self.lane_dim == -1:
            return t.transpose(-1, -2)
        return t

    def _apply_ldu_group(self, x: torch.Tensor, L: torch.Tensor,
                         d: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        # x: [batch, groups, m_in] -> [batch, groups, m_out]
        h = torch.einsum("bgi,gio->bgo", x, L)
        if self._m_in <= self._m_out:
            s = F.pad(h * d.unsqueeze(0), (0, self._m_out - self._m_in))
        else:
            s = h[..., :self._rank] * d.unsqueeze(0)
        return torch.einsum("bgi,gio->bgo", s, U)

    def _adjoint_ldu_group(self, u: torch.Tensor, L: torch.Tensor,
                           d: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        # Adjoint of v @ L @ D @ U is u @ U^T @ D @ L^T: [batch, groups, m_out] -> [batch, groups, m_in]
        h = torch.einsum("bgo,gio->bgi", u, U)
        if self._m_in <= self._m_out:
            s = h[..., :self._rank] * d.unsqueeze(0)
        else:
            s = F.pad(h * d.unsqueeze(0), (0, self._m_in - self._rank))
        return torch.einsum("bgo,gio->bgi", s, L)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """Product over unsigned evidence pairs ``m`` in ``[0, 1]``."""
        m_kn = self._to_lane_second_last(m)
        logs = membership_log(m_kn)
        if self.free:
            out = torch.exp(torch.einsum("...ki,kio->...ko", logs, self.weights()))
            return self._from_lane_second_last(out)
        L, d, U, b = self._factors()
        lead = logs.shape[:-2]
        if self.cross_lanes:
            flat = logs.reshape(-1, 1, self._m_in)
            y = self._apply_ldu_group(flat, L, d, U)
            if b is not None:
                y = y + b.unsqueeze(0)
            out = torch.exp(y.reshape(*lead, self.lanes, self.nOutput))
        else:
            flat = logs.reshape(-1, self.lanes, self.nInput)
            y = self._apply_ldu_group(flat, L, d, U)
            if b is not None:
                y = y + b.unsqueeze(0)
            out = torch.exp(y.reshape(*lead, self.lanes, self.nOutput))
        return self._from_lane_second_last(out)

    def reverse(self, z: torch.Tensor) -> torch.Tensor:
        """Log-domain inverse / pseudoinverse returning unsigned pairs in ``[0, 1]``."""
        z_kn = self._to_lane_second_last(z)
        tiny = torch.finfo(z_kn.dtype).tiny
        logs = torch.log(z_kn.clamp(tiny, 1.0))
        lead = logs.shape[:-2]
        if self.free:
            W = self.weights()  # [K, I, O]
            flat = logs.reshape(-1, self.lanes, self.nOutput)
            if self.naive:
                x_flat = torch.stack(
                    [flat[:, k, :] @ torch.linalg.pinv(W[k]) for k in range(self.lanes)],
                    dim=1,
                )
            else:
                x_flat = cgls_solve_free(
                    lambda v: torch.einsum("bki,kio->bko", v, W),
                    lambda u: torch.einsum("bko,kio->bki", u, W),
                    flat,
                    steps=self.cgls_steps,
                )
            out = torch.exp(x_flat.reshape(*lead, self.lanes, self.nInput)).clamp(0.0, 1.0)
            return self._from_lane_second_last(out)

        L, d, U, b = self._factors()
        if self.cross_lanes:
            rhs = logs.reshape(-1, 1, self._m_out)
            if b is not None:
                rhs = rhs - b.unsqueeze(0)
        else:
            rhs = logs.reshape(-1, self.lanes, self.nOutput)
            if b is not None:
                rhs = rhs - b.unsqueeze(0)

        if self.naive:
            W = self.weights()  # [G, m_in, m_out]
            if self._m_in == self._m_out:
                x_flat = torch.stack([
                    torch.linalg.solve_triangular(
                        L[g].T,
                        (torch.linalg.solve_triangular(U[g].T, rhs[:, g, :].T, upper=False, unitriangular=True).T
                         / d[g]).T,
                        upper=True,
                        unitriangular=True,
                    ).T
                    for g in range(rhs.shape[1])
                ], dim=1)
            else:
                x_flat = torch.stack(
                    [rhs[:, g, :] @ torch.linalg.pinv(W[g]) for g in range(rhs.shape[1])],
                    dim=1,
                )
        else:
            if self._m_in == self._m_out:
                U_inv = unit_triangular_inverse(U, upper=True)
                L_inv = unit_triangular_inverse(L, upper=False)
                z_u = torch.einsum("bgi,gio->bgo", rhs, U_inv) / d.unsqueeze(0)
                x_flat = torch.einsum("bgi,gio->bgo", z_u, L_inv)
            else:
                x_flat = cgls_solve_free(
                    lambda v: self._apply_ldu_group(v, L, d, U),
                    lambda u: self._adjoint_ldu_group(u, L, d, U),
                    rhs,
                    steps=self.cgls_steps,
                )
        out = torch.exp(x_flat.reshape(*lead, self.lanes, self.nInput)).clamp(0.0, 1.0)
        return self._from_lane_second_last(out)

    @staticmethod
    def symbols(rows: torch.Tensor, lane_dim: int = -2) -> torch.Tensor:
        """Collapse an unsigned pair to one signed value ``for - against``."""
        t = rows.transpose(-1, -2) if lane_dim == -1 else rows
        return t[..., 0, :] - t[..., 1, :]


class Sigma4(Layer):
    """4-value unsigned evidence-pair sum/chart layer (solve-free).

    Operates on unsigned evidence pairs ``(for, against)`` across both lanes
    with NO premature subtraction or negation inside the layer (so DISPUTED/BOTH
    ``(0.2, 0.2)`` is preserved through both ``forward`` and ``reverse``).

    * ``nonneg=False`` (default): wraps :class:`OrthogonalSVDLinear` over the
      ``2 * nInput -> 2 * nOutput`` paired space (choosing
      :class:`SequentialHouseholder` for ``<= 512`` or
      :class:`GivensButterflyOrthogonal` for ``> 512`` under ``mode='auto'``).
      Exact 1-pass solve-free pseudoinverse in ``reverse``.
    * ``nonneg=True``: factored non-negative LDU over ``2 * nInput -> 2 * nOutput``
      holding all four unsigned routes ``(w_ff, w_fa, w_af, w_aa) >= 0``,
      inverted in 1 pass via :func:`Layers.unit_triangular_inverse` when square
      and non-singular (or factor-only :func:`cgls_solve_free` otherwise).
    """

    def __init__(self, nInput: int, nOutput: int, *, nonlinear: bool = True,
                 hasBias: bool = False, lane_dim: int = -1, mode: str = "auto",
                 nonneg: bool = False, cgls_steps: int = 12,
                 n_reflections: int = 16, n_sweeps: int = 1,
                 s_max: float | None = None,
                 zero: bool = False, naive: bool = False, scale: float | None = None):
        super().__init__(int(nInput), int(nOutput))
        self.nonlinear = bool(nonlinear)
        self.hasBias = bool(hasBias)
        self.lane_dim = int(lane_dim)
        self.mode = str(mode)
        self.nonneg = bool(nonneg)
        self.cgls_steps = int(cgls_steps)
        self.zero = bool(zero)
        self.naive = bool(naive)

        in2, out2 = 2 * self.nInput, 2 * self.nOutput
        self._in2, self._out2 = in2, out2
        self._rank = min(in2, out2)

        if self.nonneg:
            init_scale = 0.0 if self.zero else (0.25 / max(1.0, math.sqrt(in2)) if scale is None else float(scale))
            if self.zero:
                self.raw_L = nn.Parameter(torch.full((in2, in2), -20.0))
                self.raw_U = nn.Parameter(torch.full((out2, out2), -20.0))
                self.d = nn.Parameter(torch.zeros(self._rank))
            else:
                self.raw_L = nn.Parameter(torch.full((in2, in2), -5.0))
                self.raw_U = nn.Parameter(torch.full((out2, out2), -5.0))
                target = max(1e-3, init_scale * math.sqrt(in2))
                self.d = nn.Parameter(torch.full((self._rank,), math.log(math.expm1(target))))
            self.svd = None
        else:
            self.svd = OrthogonalSVDLinear(
                in2, out2, mode=self.mode, n_reflections=n_reflections,
                n_sweeps=n_sweeps, s_max=s_max, zero=self.zero, naive=self.naive)

        if self.hasBias:
            self.bias = nn.Parameter(torch.zeros(out2))
        else:
            self.register_parameter("bias", None)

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

    def _nonneg_factors(self):
        dev, dt = self.d.device, self.d.dtype
        eye_in = torch.eye(self._in2, device=dev, dtype=dt)
        eye_out = torch.eye(self._out2, device=dev, dtype=dt)
        L = torch.tril(F.softplus(self.raw_L), diagonal=-1) + eye_in
        U = torch.triu(F.softplus(self.raw_U), diagonal=1) + eye_out
        if self.zero:
            d = self.noise.magnitude(self.d) if hasattr(self, 'noise') else self.d.abs()
        else:
            raw = self.noise(self.d) if hasattr(self, 'noise') else self.d
            d = F.softplus(raw).clamp_min(1e-4)
        return L, d, U

    def _nonneg_forward_linear(self, flat: torch.Tensor, L: torch.Tensor,
                               d: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        h = flat @ L
        if self._in2 <= self._out2:
            s = F.pad(h * d, (0, self._out2 - self._in2))
        else:
            s = h[..., :self._rank] * d
        return s @ U

    def _nonneg_adjoint_linear(self, u: torch.Tensor, L: torch.Tensor,
                               d: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        h = u @ U.T
        if self._in2 <= self._out2:
            s = h[..., :self._rank] * d
        else:
            s = F.pad(h * d, (0, self._in2 - self._rank))
        return s @ L.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map unsigned evidence pairs ``(for, against)`` forward."""
        flat, lead = self._flatten_lanes(x)
        if self.nonneg:
            L, d, U = self._nonneg_factors()
            out_flat = self._nonneg_forward_linear(flat, L, d, U)
        else:
            out_flat = self.svd.forward(flat)
        if self.bias is not None:
            out_flat = out_flat + self.bias
        if self.nonlinear:
            out_flat = torch.tanh(out_flat)
        return self._unflatten_lanes(out_flat, lead, self.nOutput)

    def reverse(self, y: torch.Tensor) -> torch.Tensor:
        """Invert / pseudoinvert unsigned evidence pairs back to input lanes."""
        if self.lane_dim == -2:
            if y.shape[-2:] != (2, self.nOutput):
                raise ValueError(f"Expected trailing shape (2, {self.nOutput}), got {tuple(y.shape[-2:])}")
            lead = y.shape[:-2]
            flat_y = y.transpose(-1, -2).reshape(*lead, self._out2)
        else:
            if y.shape[-2:] != (self.nOutput, 2):
                raise ValueError(f"Expected trailing shape ({self.nOutput}, 2), got {tuple(y.shape[-2:])}")
            lead = y.shape[:-2]
            flat_y = y.reshape(*lead, self._out2)

        a = bounded_atanh(flat_y, EPS_LOG) if self.nonlinear else flat_y
        if self.bias is not None:
            a = a - self.bias
        if self.nonneg:
            L, d, U = self._nonneg_factors()
            if self.naive:
                eye = torch.eye(self._in2, device=a.device, dtype=a.dtype)
                W = self._nonneg_forward_linear(eye, L, d, U)
                in_flat = a @ torch.linalg.pinv(W)
            elif self._in2 == self._out2 and not self.zero:
                U_inv = unit_triangular_inverse(U, upper=True)
                L_inv = unit_triangular_inverse(L, upper=False)
                in_flat = ((a @ U_inv) / d) @ L_inv
            else:
                in_flat = cgls_solve_free(
                    lambda v: self._nonneg_forward_linear(v, L, d, U),
                    lambda u: self._nonneg_adjoint_linear(u, L, d, U),
                    a,
                    steps=self.cgls_steps,
                )
        else:
            in_flat = self.svd.reverse(a)
        return self._unflatten_lanes(in_flat, lead, self.nInput)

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
        self.pi = Pi4(nInput, nHidden, lane_dim=-2, free=True, naive=naive)
        self.sigma = Sigma4(
            nHidden, nOutput, lane_dim=-2, mode=mode,
            n_reflections=n_reflections,
            nonneg=nonneg_sigma, s_max=s_max, zero=zero, naive=naive)
        self.layers.extend((self.pi, self.sigma))
        from util import TheXMLConfig
        self.ergodic = TheXMLConfig.get('architecture.ergodic', default=False) if ergodic is None else ergodic
        if self.ergodic:
            if certainty is None:
                certainty = TheXMLConfig.get('architecture.training.certainty', default=False)
            self.enable_exploration(certainty)

    def enable_exploration(self, certainty):
        self.ergodic = True
        self.pi.noise = WeightNoise(self.pi.raw, 1 / max(1, self.pi.nInput), certainty=certainty)
        owner, weight = self._diagonal()
        owner.noise = WeightNoise(weight, 1 / math.sqrt(max(1, weight.numel())), certainty=certainty)

    def _diagonal(self):
        if self.sigma.nonneg:
            return self.sigma, self.sigma.d
        return self.sigma.svd, self.sigma.svd.raw_sigma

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
            cut = bool(getattr(self, '_cut_upstream', False))
            # Cut the edge at construction. Returning None for dx alone
            # leaves the upstream graph reachable to both gradient writers.
            return _LocalBridge.apply(lanes.detach() if cut else lanes, self._inverse_receipt, self, cut)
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
    """Leading axis indexes independent free-Pi / Householder stacks."""
    if hasattr(stacks[0].stages[0], '_inverse_receipt'):
        return torch.stack([stack(value[i]) for i, stack in enumerate(stacks)])

    def reflect(x, maps, reverse):
        vectors = torch.stack([q.vs for q in maps])
        norm = vectors.square().sum(-1, keepdim=True)
        scale = torch.where(norm > 1e-12, 2 / norm.clamp_min(1e-12), 0.)
        steps = range(maps[0].k)
        for i in reversed(steps) if reverse else steps:
            v = vectors[:, i, None]
            # CPU bmm changes the reduction order of the original mv
            # (and autocast can lower its precision). Keep each CPU dot
            # in that order while batching the other stack contractions.
            if x.device.type == 'cpu':
                dot = torch.stack([x[j] @ vectors[j, i] for j in range(len(maps))])[..., None]
            else:
                dot = torch.einsum('rnd,rd->rn', x, vectors[:, i])[..., None]
            x = x - (scale[:, i, None] * dot) * v
        return x

    for i in range(len(stacks[0].stages)):
        stages = [stack.stages[i] for stack in stacks]
        weights = torch.stack([stage.pi.weights() for stage in stages])
        pi = torch.exp(torch.einsum('r...ki,rkio->r...ko', membership_log(value), weights))
        x = pi.transpose(-1, -2).flatten(-2).flatten(1, -2)
        maps = [stage.sigma.svd for stage in stages]
        x = reflect(x, [m.q_in for m in maps], False)
        diagonal = torch.stack([m.singular_values() for m in maps])
        x = x[..., :maps[0].rank] * diagonal[:, None]
        if maps[0].n_out > maps[0].rank:
            x = F.pad(x, (0, maps[0].n_out - maps[0].rank))
        x = reflect(x, [m.q_out for m in maps], True)
        if stages[0].sigma.bias is not None:
            x = x + torch.stack([stage.sigma.bias for stage in stages])[:, None]
        if stages[0].sigma.nonlinear:
            x = torch.tanh(x)
        value = x.reshape(*pi.shape[:-2], -1, 2).transpose(-1, -2)
        if stages[0].reduce_output:
            value = clamp_activation(value[..., 0, :] - value[..., 1, :], -1., 1.)
    return value


def smooth_lanes(x: torch.Tensor) -> torch.Tensor:
    """Map arbitrary signed features [..., D] to smooth unsigned [0, 1] two-lane Pi memberships [..., 2, D]."""
    return torch.stack((x, -x), dim=-2).sigmoid()


class SigmaPi4Stack(nn.Module):
    """Multi-stage :class:`SigmaPi4Layer` stack carrying unsigned pairs throughout.

    Drop-in replacement for :class:`SigmaPiStack.SigmaPiStack`: intermediate stages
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
            if few is not None:
                raw = self.stages[0].pi.raw
                with torch.no_grad():
                    count = min(int(few), inputs)
                    keep = torch.rand(raw.shape[0], hidden, inputs).argsort(-1)[..., :count]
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

    Replaces ``unit_solve`` triangular substitution loops in ``back`` with
    static-step factor-only :func:`cgls_solve_free` over ``unit_apply`` /
    :func:`unit_apply_t`, keeping exact ``unit_solve`` available under ``naive=True``.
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
        """Invert ``[slots, ..., 2]`` via cached SVD + Cauchy step or CGLS fallback."""
        if self.naive:
            return super().back(y)
        if not torch.compiler.is_compiling() and not self._n:
            return torch.zeros_like(y)
        flat = y.movedim(-1, 1).flatten(0, 1)
        matvec, rmatvec, live_mask = self._ldu_operators(flat.dtype, flat.device, ndim=flat.ndim)
        live_full = live_mask.expand_as(flat)
        svd = self._svd_factors
        if svd is not None and svd[0] == self._topology and svd[1] <= y.shape[0]:
            _, occ_slots, U, s_inv, Vh = svd
            solved = _svd_cauchy_solve(U, s_inv, Vh, flat, live_full, matvec, rmatvec, occ_rows=2 * occ_slots)
        else:
            solved = cgls_solve_free(matvec, rmatvec, flat, steps=self.cgls_steps, sum_dim=0, x_mask=live_full)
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

    Replaces ``unit_solve`` loops in :meth:`back` and :meth:`_compact_back` with
    static-step factor-only :func:`cgls_solve_free`, retaining ``unit_solve``
    strictly under ``naive=True``. Also provides :meth:`back_lanes_4` so
    disputed/both pairs ``(for, against)`` can round-trip without premature
    subtraction.
    """

    def __init__(self, nInput: int, nOutput: int, inputs: int, *,
                 nonlinear: bool = True, symbols: int | None = None,
                 cgls_steps: int = 12, naive: bool = False,
                 n_candidates: int = 0):
        super().__init__(nInput, nOutput, inputs, nonlinear=nonlinear, symbols=symbols)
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
    def bound_motor_gradients(self, scale):
        """Limit each candidate derivative in its own initialization units."""
        limit = self._candidate_init_scale() * scale
        for name in ('candidate_weight', 'candidate_against'):
            grad = getattr(getattr(self, name, None), 'grad', None)
            if grad is not None:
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
        if matrix is not None and piles and not filtered_presence:
            return matrix.forward(values, inputs, rows, stream_rows)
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
        sparse = super().back_rows(a, inputs, known, checkpointed=checkpointed)
        return self._complete_inverse(sparse, a, inputs, known, support)

    def back_presence(self, sums, inputs, known=None, *, measured=False, checkpointed=False, support=None):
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
        if matrix is not None and not gate and (known is None or matrix.op.free_inverse is not None):
            return matrix.reverse(sums, index_range(self.nOutput, sums.device), ids, known)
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

    def back_lanes(self, sums, active_rows, known=None, *, full_routes=None, products=None):
        matrix = getattr(self, '_graph_matrix', None)
        if matrix is not None and known is None:
            ids = index_range(self.nInput, sums.device) if products is None else products
            return ids, matrix.reverse(sums, active_rows, ids)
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
        """Solve the residual on columns still free after the indexed solve."""
        if not hasattr(self, 'full_start') or not len(inputs):
            return sparse
        # Exit bf16/fp16 autocast so CGLS + Ruiz equilibration run in fp32 without rounding blowup.
        with torch.amp.autocast(device_type=a.device.type, enabled=False):
            ids = as_index(inputs, a.device)
            owners = self.owner_table().flatten()
            occupied = torch.zeros(self.nInput + 1, device=a.device, dtype=torch.bool)
            occupied.scatter_(0, torch.where(owners >= 0, owners, self.nInput), True)
            free = ~occupied.index_select(0, ids.clamp(0, self.nInput))
            if support is not None:
                free = free & support
            solve_dtype = torch.float32 if a.dtype in (torch.float16, torch.bfloat16) else a.dtype
            if nonneg_both_lanes:
                w_fn = lambda cols: torch.cat(self._full_weights_lanes(cols), dim=0)
                t0 = a[..., 0].narrow(0, self.full_start, self.n_candidates).movedim(0, -1)
                t1 = a[..., 1].narrow(0, self.full_start, self.n_candidates).movedim(0, -1)
                target = torch.cat((t0, t1), dim=-1).to(solve_dtype)
                determined = support is not None or ids.numel() <= 2 * self.n_candidates
                # With more columns than equations, occupancy (including
                # repeated IDs) decides which solve applies on device.
                ambiguous = not determined
            else:
                w_fn = self._full_weights
                target = a.narrow(0, self.full_start, self.n_candidates).movedim(0, -1).to(solve_dtype)
                determined = False
            if known is not None:
                values, known_ids = known
                target = target - F.linear(values.movedim(0, -1).to(solve_dtype), w_fn(known_ids).to(solve_dtype))
            weights = w_fn(inputs).to(solve_dtype)
            residual = target - F.linear(sparse.movedim(0, -1).to(solve_dtype), weights)
            eps = torch.finfo(solve_dtype).eps
            if nonneg_both_lanes and (determined or ambiguous):
                # Two Ruiz equilibration passes on stacked (w⁺, w⁻) equations keep
                # over/well-determined candidate solves exact with minimal stabilization.
                wn = weights
                res_r = residual
                total_col_scale = weights.new_ones(weights.shape[1])
                for _ in range(2):
                    row_norm = wn.detach().pow(2).sum(-1, keepdim=True).sqrt()
                    row_live = row_norm > 0
                    wn = torch.where(row_live, wn / row_norm.clamp_min(eps), 0.)
                    res_r = torch.where(row_live.squeeze(-1), res_r / row_norm.squeeze(-1).clamp_min(eps), 0.)
                    col_norm = wn.detach().pow(2).sum(0).sqrt()
                    col_live = col_norm > 0
                    wn = torch.where(col_live, wn / col_norm.clamp_min(eps), 0.)
                    total_col_scale = torch.where(col_live, total_col_scale * col_norm.clamp_min(eps), total_col_scale)
                delta = linear_cgls_solve_free(
                    wn, res_r,
                    steps=max(self.cgls_steps, min(2 * weights.shape[0], 32)),
                    damping=1e-7,
                    x_mask=free,
                )
                final_col_live = weights.detach().pow(2).sum(0) > 0
                delta = torch.where(final_col_live, delta / total_col_scale.clamp_min(eps), 0.)
                if determined:
                    return sparse + delta.movedim(-1, 0).to(sparse)
                exact = delta
            # Normalize weights to max-abs <= 1 so damping=1e-3 acts relative to active weights.
            scale = weights.detach().abs().amax().clamp(min=eps, max=1.)
            weights = weights / scale
            residual = residual / scale
            delta = linear_cgls_solve_free(
                weights, residual,
                steps=min(self.cgls_steps, 2 * self.n_candidates if nonneg_both_lanes else self.n_candidates),
                damping=1e-3 if nonneg_both_lanes else 0.0,
                x_mask=free,
            )
            if nonneg_both_lanes and ambiguous:
                delta = torch.where(free.sum(-1).amax() <= 2 * self.n_candidates, exact, delta)
            return sparse + delta.movedim(-1, 0).to(sparse)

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
        sparse = super().forward(values * (1 + feedback.tanh()), inputs, rows, **options)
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
        """Way back over concepts' slots ``[nOutput, F]`` via cached SVD + Cauchy or CGLS."""
        if self.naive:
            return super().back(a)
        matvec, rmatvec, live_mask = self._full_ldu_operators(a.dtype, a.device)
        live_full = live_mask.expand_as(a)
        svd = self._svd_full
        if svd is not None and svd[0] == self._topology and svd[1] == self.nOutput:
            return _svd_cauchy_solve(*svd[2:], a, live_full, matvec, rmatvec)
        return cgls_solve_free(matvec, rmatvec, a, steps=self.cgls_steps, sum_dim=0, x_mask=live_full)

    def _compact_back(self, a_act: torch.Tensor, layout: dict) -> torch.Tensor:
        """Compact way back over active concept slots via cached SVD + Cauchy or CGLS."""
        if self.naive:
            return super()._compact_back(a_act, layout)
        n_slots = layout["active_slots"].shape[0]
        y = a_act.new_zeros(n_slots, a_act.shape[1])
        if layout["out_slot_idx"].shape[0]:
            y = y.index_add(0, layout["out_slot_idx"], a_act)
        matvec, rmatvec, concept_mask = self._compact_ldu_operators(layout, a_act.dtype)
        live_full = concept_mask.expand_as(y)
        svd = self._svd_compact
        if svd is not None and svd[0] == self._topology and svd[1] == n_slots:
            z = _svd_cauchy_solve(*svd[2:], y, live_full, matvec, rmatvec)
        else:
            z = cgls_solve_free(matvec, rmatvec, y, steps=self.cgls_steps, sum_dim=0, x_mask=live_full)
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
    "GivensButterflyOrthogonal",
    "OrthogonalSVDLinear",
    "Pi4",
    "SequentialHouseholder",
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
