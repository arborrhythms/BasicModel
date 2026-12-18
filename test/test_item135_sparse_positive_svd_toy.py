"""Item 1.35 toy: comparing sparse positive matrix forms with orthogonal SVD factors and candidate pools.

Design space evaluated before changing SigmaPi4 / Layers / Spaces:
  Form A: MaskedOrthogonalSVD
      Dense OrthogonalSVDLinear parameterized directly as Q_in @ Sigma @ Q_out^T,
      with forward masked onto active sparse support and trained against off-support/negativity.
  Form B: SparsePositiveWithFactorizedSVD
      Exact sparse positive storage [M, K] (K=8, zero common, zero pivots, exact 0 off-support)
      plus a factorized OrthogonalSVDLinear fitted to W at consolidation via probe MSE.
  Form C: SparsePositiveWithCachedBlockSVD (with optional 1-step Cauchy W^T residual refinement)
      Exact sparse positive storage [M, K] plus per-component exact SVD buffers (U, s, Vh)
      refreshed only at consolidation; sentence reverse is a single transposed pass
      ((y @ U) * s^+) @ Vh plus optional 1-step differentiable residual refinement.
  Form D: SparsePositiveWithCGLS
      Exact sparse positive storage [M, K] with static 16-step matrix-free CGLS reverse.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(ROOT / "bin"))

from SigmaPi4 import cgls_solve_free
from Legacy import OrthogonalSVDLinear


EPS = 2.0 ** -20
DAMP = 2.0 ** -20
RCOND = 2.0 ** -12
MAX_MEMBERS = 8
CANDIDATE_POOL = 8


# ---------------------------------------------------------------------------
# Sparse Positive Matrix Core (shared by Forms B, C, D)
# ---------------------------------------------------------------------------

class SparsePositiveCore(nn.Module):
    """Exact sparse non-negative [n_out, n_in] storage capped at K=8 entries per row.

    No `common`, no pivots, exact zero off-support. Forward runs in O(n_out * K).
    Full rows allocate a tied extension row rather than evicting live entries.
    A candidate pool of C=8 dense rows competes winner-take-step and promotes
    concentrated positive weights into sparse entries; forgetting removes zeroed entries.
    """

    def __init__(self, n_in: int, n_out: int, *, max_k: int = MAX_MEMBERS,
                 n_candidates: int = CANDIDATE_POOL):
        super().__init__()
        self.n_in = int(n_in)
        self.max_out = int(n_out) * 2  # reserve headroom for tied extensions without realloc
        self.active_out = int(n_out)
        self.max_k = int(max_k)
        self.n_candidates = int(n_candidates)

        self.register_buffer("indices", torch.full((self.max_out, self.max_k), -1, dtype=torch.long))
        self.register_buffer("mask", torch.zeros((self.max_out, self.max_k), dtype=torch.bool))
        self.register_buffer("tied_next", torch.full((self.max_out,), -1, dtype=torch.long))
        self.raw_values = nn.Parameter(torch.zeros((self.max_out, self.max_k), dtype=torch.float32))

        scale = (2.0 ** -2) / ((max(1, self.n_in)) ** 0.5)
        self.candidate_weight = nn.Parameter(
            torch.randn((self.n_candidates, self.n_in), dtype=torch.float32) * scale
        )
        self.register_buffer("_candidate_activity", torch.zeros(self.n_candidates, dtype=torch.float32))

    def weights(self) -> torch.Tensor:
        """Strictly non-negative masked weights [max_out, K] using straight-through clamp at 0."""
        w = self.raw_values
        nonneg = w + (w.clamp_min(0.0) - w).detach()
        return torch.where(self.mask, nonneg.clamp_min(0.0), 0.0)

    def _safe_idx(self) -> torch.Tensor:
        return self.indices.clamp(0, max(0, self.n_in - 1))

    def forward_linear(self, x: torch.Tensor) -> torch.Tensor:
        """O(M * K) Sigma forward: y = x @ W^T, output shape [..., max_out]."""
        w = self.weights()
        gathered = x[..., self._safe_idx()]  # [..., max_out, K]
        return (gathered * w).sum(dim=-1)

    def adjoint_linear(self, y: torch.Tensor) -> torch.Tensor:
        """O(M * K) Sigma adjoint: x_bar = y @ W, output shape [..., n_in]."""
        w = self.weights()
        contrib = y.unsqueeze(-1) * w  # [..., max_out, K]
        lead = y.shape[:-1]
        out = y.new_zeros(*lead, self.n_in)
        flat_idx = self._safe_idx().reshape(1, -1).expand(*([1] * len(lead)), -1)
        flat_idx = flat_idx.expand(*lead, -1).reshape(-1, self.max_out * self.max_k)
        flat_val = contrib.reshape(-1, self.max_out * self.max_k)
        return out.reshape(-1, self.n_in).scatter_add(1, flat_idx, flat_val).reshape(*lead, self.n_in)

    def forward_pi(self, memberships: torch.Tensor) -> torch.Tensor:
        """Log-domain Pi forward: exp(log(m) @ W^T) on active rows, monotone and non-negative."""
        w = self.weights()
        safe_m = memberships.clamp_min(EPS)
        logs = torch.log(safe_m)
        gathered = logs[..., self._safe_idx()]  # [..., max_out, K]
        weighted = (gathered * w).sum(dim=-1)
        has_entry = self.mask.any(dim=-1)
        zero_hit = (self.mask & (memberships[..., self._safe_idx()] <= EPS)).any(dim=-1)
        out = torch.where(has_entry & ~zero_hit, torch.exp(weighted.clamp_max(0.0)), 0.0)
        return out

    def forward_candidates(self, x: torch.Tensor, *, competitive: bool = True) -> torch.Tensor:
        """Competitive candidate pool forward: winner-takes-step per sample when competitive=True."""
        raw = F.linear(x, self.candidate_weight.to(x))
        if not competitive:
            return raw
        winner = raw.argmax(dim=-1, keepdim=True)
        win_mask = torch.zeros_like(raw).scatter_(-1, winner, 1.0)
        out = raw * win_mask
        with torch.no_grad():
            reduce_dims = tuple(range(out.ndim - 1))
            act = out.detach().abs().mean(dim=reduce_dims) if reduce_dims else out.detach().abs()
            self._candidate_activity.mul_(1.0 - 2.0 ** -3).add_((2.0 ** -3) * act.to(self._candidate_activity))
        return out

    def dense_weight(self, rows: int | None = None) -> torch.Tensor:
        """Materialize dense [rows, n_in] for tests / offline reference / block SVD."""
        r = self.max_out if rows is None else int(rows)
        eye = torch.eye(self.n_in, dtype=self.raw_values.dtype, device=self.raw_values.device)
        return self.forward_linear(eye)[:, :r].T.contiguous()

    @torch.no_grad()
    def admit(self, row: int, inp: int, weight: float) -> tuple[int, int]:
        """Insert/update positive entry into `row`, or allocate a tied extension if full."""
        row = int(row)
        inp = int(inp)
        val = max(0.0, float(weight))
        cur = row
        while True:
            row_mask = self.mask[cur]
            row_idx = self.indices[cur]
            existing = (row_mask & (row_idx == inp)).nonzero(as_tuple=False).flatten()
            if len(existing):
                slot = int(existing[0])
                self.raw_values.data[cur, slot] = val
                return cur, slot
            free = (~row_mask).nonzero(as_tuple=False).flatten()
            if len(free):
                slot = int(free[0])
                self.indices[cur, slot] = inp
                self.mask[cur, slot] = True
                self.raw_values.data[cur, slot] = val
                return cur, slot
            nxt = int(self.tied_next[cur])
            if nxt >= 0:
                cur = nxt
                continue
            if self.active_out >= self.max_out:
                raise RuntimeError("SparsePositiveCore tied extension capacity exhausted")
            ext = self.active_out
            self.active_out += 1
            self.tied_next[cur] = ext
            self.indices[ext, 0] = inp
            self.mask[ext, 0] = True
            self.raw_values.data[ext, 0] = val
            return ext, 0

    @torch.no_grad()
    def forget_zeroed(self, *, min_weight: float = 2.0 ** -10) -> int:
        """Remove entries whose magnitude dropped below `min_weight` and compact row slots."""
        removed = 0
        w = self.weights().detach()
        for r in range(self.active_out):
            keep_slots = []
            for k in range(self.max_k):
                if self.mask[r, k]:
                    if float(w[r, k]) < min_weight:
                        removed += 1
                    else:
                        keep_slots.append((int(self.indices[r, k]), float(self.raw_values.data[r, k])))
            self.mask[r].zero_()
            self.indices[r].fill_(-1)
            self.raw_values.data[r].zero_()
            for k, (inp, val) in enumerate(keep_slots):
                self.indices[r, k] = inp
                self.mask[r, k] = True
                self.raw_values.data[r, k] = val
        return removed

    @torch.no_grad()
    def promote_candidates(self, target_rows, *, optimizer=None, top_k: int = 4,
                           min_concentration: float = 0.5, min_weight: float = 2.0 ** -3):
        """Promote positive concentrated candidate weights into sparse entries.

        Resets Adam state ONLY for the promoted candidate slot while preserving
        optimizer state for existing sparse parameters.
        """
        targets = iter(target_rows)
        promoted = []
        scale = (2.0 ** -2) / ((max(1, self.n_in)) ** 0.5)
        k = min(int(top_k), self.n_in)
        for c in range(self.n_candidates):
            w = self.candidate_weight.detach()[c]
            pos = w.clamp_min(0.0)
            total = float(w.abs().sum())
            if total <= 0.0:
                continue
            top_vals, top_idx = torch.topk(pos, k)
            if float(top_vals[0]) < min_weight:
                continue
            if float(top_vals.sum()) / max(total, EPS) < min_concentration:
                continue
            try:
                row = int(next(targets))
            except StopIteration:
                break
            added = []
            for inp, mag in zip(top_idx.tolist(), top_vals.tolist()):
                if mag < min_weight:
                    continue
                val = float(w[inp])
                if val < min_weight:
                    continue
                dest_row, slot = self.admit(row, inp, val)
                added.append((dest_row, slot, inp, val))
            if added:
                promoted.append((c, row, added))
                fresh = torch.randn(self.n_in, device=w.device, dtype=w.dtype) * scale
                self.candidate_weight.data[c].copy_(fresh)
                self._candidate_activity[c] = 0.0
                if optimizer is not None and self.candidate_weight in optimizer.state:
                    st = optimizer.state[self.candidate_weight]
                    for buf_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
                        if buf_key in st and torch.is_tensor(st[buf_key]):
                            st[buf_key][c].zero_()
        return promoted


# ---------------------------------------------------------------------------
# Four Candidate Forms
# ---------------------------------------------------------------------------

class MaskedOrthogonalSVD(nn.Module):
    """Form A: Parameterize W directly in orthogonal SVD factors Q_in @ Sigma @ Q_out^T."""

    def __init__(self, core: SparsePositiveCore, *, mode: str = "householder", n_reflections: int = 16):
        super().__init__()
        self.register_buffer("mask_dense", (core.dense_weight(core.active_out) > 0).clone())
        self.svd = OrthogonalSVDLinear(core.n_in, core.active_out, mode=mode,
                                       n_reflections=n_reflections, s_min=0.0, damp=DAMP)
        self.n_out = core.active_out

    def fit_to_target(self, target_w: torch.Tensor, *, steps: int = 128) -> dict:
        opt = torch.optim.Adam(self.svd.parameters(), lr=2.0 ** -4)
        for _ in range(steps):
            w_dense = self.svd.dense_weight().T  # [M, N]
            loss_on = (torch.where(self.mask_dense, w_dense - target_w, 0.0)).square().mean()
            loss_off = (torch.where(~self.mask_dense, w_dense, 0.0)).square().mean()
            loss_neg = torch.where(self.mask_dense, w_dense.clamp_max(0.0), 0.0).square().mean()
            loss = loss_on + loss_off + loss_neg
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            w_dense = self.svd.dense_weight().T
            leak = float(torch.where(~self.mask_dense, w_dense.abs(), 0.0).max())
            neg = float(w_dense.min())
        return {"off_support_max": leak, "min_entry": neg}

    def forward_linear(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.where(self.mask_dense, self.svd.dense_weight().T.clamp_min(0.0), 0.0)
        return x @ w.T

    def reverse_linear(self, y: torch.Tensor) -> torch.Tensor:
        return self.svd.reverse(y)


class SparsePositiveWithFactorizedSVD(nn.Module):
    """Form B: Exact sparse positive forward + factorized OrthogonalSVDLinear synced at consolidation."""

    def __init__(self, core: SparsePositiveCore, *, refine_step: bool = True, n_reflections: int = 16):
        super().__init__()
        self.core = core
        self.refine_step = bool(refine_step)
        mode = "givens" if max(core.n_in, core.max_out) > 256 else "householder"
        self.svd = OrthogonalSVDLinear(core.n_in, core.max_out, mode=mode,
                                       n_reflections=min(n_reflections, max(core.n_in, core.max_out)),
                                       s_min=0.0, damp=DAMP)

    def consolidate(self, *, steps: int = 128, batch: int = 64) -> None:
        opt = torch.optim.Adam(self.svd.parameters(), lr=2.0 ** -4)
        n_in = self.core.n_in
        dev = self.core.raw_values.device
        for _ in range(steps):
            probes = torch.randn(batch, n_in, device=dev)
            with torch.no_grad():
                target = self.core.forward_linear(probes)
            pred = self.svd.forward(probes)
            loss = (pred - target).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def forward_linear(self, x: torch.Tensor) -> torch.Tensor:
        return self.core.forward_linear(x)

    def reverse_linear(self, y: torch.Tensor) -> torch.Tensor:
        x0 = self.svd.reverse(y)
        if not self.refine_step:
            return x0
        res = y - self.core.forward_linear(x0)
        g = self.core.adjoint_linear(res)
        wg = self.core.forward_linear(g)
        denom = (wg * wg).sum(dim=-1, keepdim=True)
        num = (g * g).sum(dim=-1, keepdim=True)
        alpha = torch.where(denom > EPS, num / denom.clamp_min(EPS), 0.0)
        return x0 + alpha * g


class SparsePositiveWithCachedBlockSVD(nn.Module):
    """Form C: Exact sparse positive forward + cached consolidation SVD reverse + 1-step Cauchy W^T."""

    def __init__(self, core: SparsePositiveCore, *, refine_step: bool = True):
        super().__init__()
        self.core = core
        self.refine_step = bool(refine_step)
        rank = min(core.n_in, core.max_out)
        self.register_buffer("svd_u", torch.zeros((core.max_out, rank), dtype=torch.float32))
        self.register_buffer("svd_s_inv", torch.zeros((rank,), dtype=torch.float32))
        self.register_buffer("svd_vh", torch.zeros((rank, core.n_in), dtype=torch.float32))

    @torch.no_grad()
    def consolidate(self) -> None:
        w = self.core.dense_weight(self.core.max_out)  # [M, N]
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        cutoff = RCOND * s[:1].clamp_min(1.0)
        s_inv = torch.where(s > cutoff, s / (s * s + DAMP * DAMP), 0.0)
        self.svd_u.copy_(u)
        self.svd_s_inv.copy_(s_inv)
        self.svd_vh.copy_(vh)

    def forward_linear(self, x: torch.Tensor) -> torch.Tensor:
        return self.core.forward_linear(x)

    def reverse_linear(self, y: torch.Tensor) -> torch.Tensor:
        x0 = ((y @ self.svd_u) * self.svd_s_inv) @ self.svd_vh
        if not self.refine_step:
            return x0
        res = y - self.core.forward_linear(x0)
        g = self.core.adjoint_linear(res)
        wg = self.core.forward_linear(g)
        denom = (wg * wg).sum(dim=-1, keepdim=True)
        num = (g * g).sum(dim=-1, keepdim=True)
        alpha = torch.where(denom > EPS, num / denom.clamp_min(EPS), 0.0)
        return x0 + alpha * g


class SparsePositiveWithCGLS(nn.Module):
    """Form D baseline: Exact sparse positive forward + 16-step matrix-free CGLS reverse."""

    def __init__(self, core: SparsePositiveCore, *, steps: int = 16):
        super().__init__()
        self.core = core
        self.steps = int(steps)

    def consolidate(self) -> None:
        pass

    def forward_linear(self, x: torch.Tensor) -> torch.Tensor:
        return self.core.forward_linear(x)

    def reverse_linear(self, y: torch.Tensor) -> torch.Tensor:
        return cgls_solve_free(
            self.core.forward_linear,
            self.core.adjoint_linear,
            y,
            steps=self.steps,
            damping=DAMP,
            sum_dim=-1,
        )


# ---------------------------------------------------------------------------
# Topology builders for evaluation
# ---------------------------------------------------------------------------

def _build_disjoint(n_out: int = 8, n_in: int = 16) -> SparsePositiveCore:
    core = SparsePositiveCore(n_in, n_out)
    step = max(1, n_in // n_out)
    for r in range(n_out):
        for offset in range(min(step, MAX_MEMBERS)):
            inp = (r * step + offset) % n_in
            core.admit(r, inp, 0.5 + 0.25 * ((r + offset) % 2))
    return core


def _build_overlapping(n_out: int = 16, n_in: int = 16) -> SparsePositiveCore:
    core = SparsePositiveCore(n_in, n_out)
    # Explicit mereological overlap: k1={a1,a2}, k2={a2,a3}, plus chained overlaps.
    for r in range(n_out):
        for offset in range(4):
            core.admit(r, (r + offset) % n_in, 0.5 if offset % 2 == 0 else 0.25)
    return core


def _build_rank_deficient(n_out: int = 16, n_in: int = 16) -> SparsePositiveCore:
    core = SparsePositiveCore(n_in, n_out)
    for r in range(n_out // 2):
        for offset in range(4):
            inp = (2 * r + offset) % n_in
            w = 0.5 + 0.25 * (offset % 2)
            core.admit(2 * r, inp, w)
            core.admit(2 * r + 1, inp, w)  # duplicate tied row -> exact rank deficiency
    return core


def _build_random_sparse(n_out: int, n_in: int, k: int = MAX_MEMBERS) -> SparsePositiveCore:
    core = SparsePositiveCore(n_in, n_out)
    for r in range(n_out):
        chosen = torch.randperm(n_in)[:k].tolist()
        weights = (0.25 + 0.75 * torch.rand(k)).tolist()
        for inp, val in zip(chosen, weights):
            core.admit(r, inp, val)
    return core


def _measure_form(label: str, topo: str, form, w_true: torch.Tensor, *, n_in: int, n_out: int) -> dict:
    with torch.no_grad():
        x_true = torch.rand(32, n_in).clamp_min(2.0 ** -4)
        y = x_true @ w_true.T
        pinv_ref = y @ torch.linalg.pinv(w_true, rcond=RCOND).T
        if y.shape[-1] < (2 * n_out if hasattr(form, "core") else n_out):
            # Pad y to form's output capacity when core reserves tied-extension headroom.
            y_in = F.pad(y, (0, (2 * n_out) - y.shape[-1]))
        else:
            y_in = y

        def _fwd():
            return form.forward_linear(x_true)

        def _rev():
            return form.reverse_linear(y_in)

        fwd_out = _fwd()[:, :n_out]
        rev_out = _rev()

        pinv_err = float((rev_out - pinv_ref).norm() / pinv_ref.norm().clamp_min(EPS))
        res_err = float(((rev_out @ w_true.T) - y).norm() / y.norm().clamp_min(EPS))
        if hasattr(form, "core"):
            w_mat = form.core.dense_weight(n_out)
            off_mask = ~form.core.mask[:n_out]
            leak = 0.0
            min_entry = float(form.core.weights()[:n_out].min())
            _ = off_mask
        else:
            w_raw = torch.where(form.mask_dense, form.svd.dense_weight().T.clamp_min(0.0), 0.0)
            leak = float(torch.where(~form.mask_dense, form.svd.dense_weight().T.abs(), 0.0).max())
            min_entry = float(w_raw.min())

        # Warmup + time 32 calls on CPU
        for _ in range(4):
            _fwd()
            _rev()
        t0 = time.perf_counter()
        for _ in range(32):
            _fwd()
        fwd_ms = (time.perf_counter() - t0) * 1000.0 / 32.0
        t1 = time.perf_counter()
        for _ in range(32):
            _rev()
        rev_ms = (time.perf_counter() - t1) * 1000.0 / 32.0

        fwd_match = float((fwd_out - y).abs().max())
        return {
            "form": label,
            "topo": topo,
            "pinv_err": pinv_err,
            "res_err": res_err,
            "fwd_max_diff": fwd_match,
            "off_leak": leak,
            "min_w": min_entry,
            "fwd_ms": fwd_ms,
            "rev_ms": rev_ms,
        }


# ---------------------------------------------------------------------------
# Pytest Suite + Quantitative Comparison Table
# ---------------------------------------------------------------------------

def test_toy_pseudoinverse_and_latency_comparison():
    cases = [
        ("disjoint(8x16)", 8, 16, _build_disjoint(8, 16)),
        ("overlap(16x16)", 16, 16, _build_overlapping(16, 16)),
        ("rank_def(16x16)", 16, 16, _build_rank_deficient(16, 16)),
        ("sparse(16x16)", 16, 16, _build_random_sparse(16, 16)),
        ("sparse(64x64)", 64, 64, _build_random_sparse(64, 64)),
        ("sparse(128x128)", 128, 128, _build_random_sparse(128, 128)),
        ("sparse(256x256)", 256, 256, _build_random_sparse(256, 256)),
    ]
    rows = []
    print("\n--- Item 1.35 Toy: Sparse Positive Matrix + Orthogonal SVD Comparison ---")
    print(f"{'Form':<28} {'Topology':<18} {'PinvErr':>9} {'ResErr':>9} {'OffLeak':>9} {'Fwd(ms)':>8} {'Rev(ms)':>8}")

    for topo, n_out, n_in, core in cases:
        w_true = core.dense_weight(n_out).detach()

        # Form A (only practical on small dimensions: fit dense Householder SVD)
        if n_in <= 16:
            form_a = MaskedOrthogonalSVD(core)
            info_a = form_a.fit_to_target(w_true, steps=256)
            m_a = _measure_form("A:MaskedOrthogonalSVD", topo, form_a, w_true, n_in=n_in, n_out=n_out)
            m_a["off_leak"] = info_a["off_support_max"]
            rows.append(m_a)

        # Form B (fit factorized SVD probes at small/medium sizes)
        if n_in <= 64:
            form_b = SparsePositiveWithFactorizedSVD(core, refine_step=True, n_reflections=min(32, n_in))
            form_b.consolidate(steps=128, batch=64)
            rows.append(_measure_form("B:Sparse+FitSVD+Ref", topo, form_b, w_true, n_in=n_in, n_out=n_out))

        # Form C (cached per-consolidation exact SVD + 1-step Cauchy W^T)
        form_c_pure = SparsePositiveWithCachedBlockSVD(core, refine_step=False)
        form_c_pure.consolidate()
        m_c0 = _measure_form("C0:Sparse+CachedSVD", topo, form_c_pure, w_true, n_in=n_in, n_out=n_out)
        rows.append(m_c0)

        form_c = SparsePositiveWithCachedBlockSVD(core, refine_step=True)
        form_c.consolidate()
        m_c1 = _measure_form("C1:Sparse+CachedSVD+Ref", topo, form_c, w_true, n_in=n_in, n_out=n_out)
        rows.append(m_c1)

        # Form D (16-step matrix-free CGLS over W and W^T)
        form_d = SparsePositiveWithCGLS(core, steps=16)
        m_d = _measure_form("D:Sparse+CGLS16", topo, form_d, w_true, n_in=n_in, n_out=n_out)
        rows.append(m_d)

    for m in rows:
        print(
            f"{m['form']:<28} {m['topo']:<18} {m['pinv_err']:9.2e} {m['res_err']:9.2e} "
            f"{m['off_leak']:9.2e} {m['fwd_ms']:8.3f} {m['rev_ms']:8.3f}"
        )

    # Core invariants on exact sparse forms (C & D)
    for m in rows:
        if m["form"].startswith(("C1:", "D:")):
            assert m["off_leak"] == 0.0 and m["min_w"] >= 0.0 and m["fwd_max_diff"] < 2.0 ** -18, m
        if m["form"].startswith("C1:"):
            assert m["pinv_err"] < 2.0 ** -6 and m["res_err"] < 2.0 ** -6, m
        if m["form"].startswith("D:"):
            assert m["res_err"] < 2.0 ** -2, m


def test_toy_sigma_and_pi_monotonicity_and_passthrough():
    # Two concepts + one pass-through symbol-style concept over 4 inputs; exact monotonicity & zeros.
    core = SparsePositiveCore(8, 4)
    core.admit(0, 0, 0.5)
    core.admit(0, 1, 0.5)
    core.admit(1, 2, 1.0)  # pass-through unit weight
    core.admit(2, 3, 0.25)
    core.admit(2, 4, 0.5)

    # Monotonicity in Sigma (linear) and Pi (log-domain product)
    low = torch.tensor([[0.25, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5, 0.5]])
    high = torch.tensor([[0.5, 0.5, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5]])
    sig_low = core.forward_linear(low)[:, :3]
    sig_high = core.forward_linear(high)[:, :3]
    assert (sig_high >= sig_low).all()
    assert (sig_low >= 0.0).all()

    with torch.no_grad():
        pi_low = core.forward_pi(low)[:, :4]
        pi_high = core.forward_pi(high)[:, :4]
        assert (pi_high[:, :3] >= pi_low[:, :3]).all()
        assert float(pi_low[0, 1]) == pytest.approx(0.5, abs=2.0 ** -16)  # pass-through at weight 1
        assert float(pi_low[0, 3]) == 0.0  # empty row stays 0

    # Zero absorber in Pi
    with torch.no_grad():
        zeroed = low.clone()
        zeroed[0, 1] = 0.0
        assert float(core.forward_pi(zeroed)[0, 0]) == 0.0
        assert float(core.forward_pi(zeroed)[0, 1]) == pytest.approx(0.5, abs=2.0 ** -16)

    # Log-domain reverse recovery using cached SVD form
    form_c = SparsePositiveWithCachedBlockSVD(core, refine_step=True)
    form_c.consolidate()
    with torch.no_grad():
        y_pi = core.forward_pi(high)
        log_y = torch.where(y_pi > EPS, torch.log(y_pi.clamp_min(EPS)), 0.0)
        rec_x = torch.exp(form_c.reverse_linear(log_y))
        # Active inputs 0..4 lie inside support; pass-through input 2 recovers identically.
        assert float(rec_x[0, 2]) == pytest.approx(float(high[0, 2]), rel=2.0 ** -8, abs=2.0 ** -8)
        # Row 0 & Row 2 outputs match when re-evaluated forward through Pi.
        re_pi = core.forward_pi(rec_x.clamp(0.0, 1.0))[:, :3]
        torch.testing.assert_close(re_pi, y_pi[:, :3], rtol=2.0 ** -8, atol=2.0 ** -8)


def test_toy_candidate_pool_admission_forgetting_and_tied_extension():
    core = SparsePositiveCore(16, 8)
    # Seed an existing sparse entry so we can check optimizer state preservation across promotions.
    core.admit(0, 0, 0.5)
    opt = torch.optim.Adam([core.raw_values, core.candidate_weight], lr=2.0 ** -4)
    x_seed = torch.eye(16)[:1]
    loss0 = (core.forward_linear(x_seed)[0, 0] - 0.75).square()
    opt.zero_grad()
    loss0.backward()
    opt.step()
    sparse_state_before = opt.state[core.raw_values]["exp_avg"].clone()

    # Negative candidate weights are never promoted; only concentrated positive entries enter.
    with torch.no_grad():
        core.candidate_weight.zero_()
        core.candidate_weight[0, 1] = -0.875
        assert core.promote_candidates([1], optimizer=opt) == []
        assert not bool(core.mask[1].any())

        # Competing candidate step + concentration onto {2, 3} -> promote cleanly with Adam state reset.
        core.candidate_weight[2, 2] = 0.75
        core.candidate_weight[2, 3] = 0.5

    # Step optimizer on candidate_weight across two orthogonal patterns so different winners specialize.
    p1 = torch.zeros(1, 16)
    p1[0, 2] = 1.0
    p1[0, 3] = 1.0
    p2 = torch.zeros(1, 16)
    p2[0, 10] = 1.0
    p2[0, 11] = 1.0
    w1 = int(core.forward_candidates(p1, competitive=True).detach().argmax())
    with torch.no_grad():
        # Ensure second pattern selects a distinct winner if equal by chance.
        core.candidate_weight[w1, 10] -= 0.25
        w2 = int(core.forward_candidates(p2, competitive=True).detach().argmax())
    assert w1 != w2
    for step_idx in range(8):
        pat = p1 if step_idx % 2 == 0 else p2
        c_out = core.forward_candidates(pat, competitive=True)
        (c_out.sum() - 1.0).square().backward()
        opt.step()
        opt.zero_grad()
    assert float(opt.state[core.candidate_weight]["exp_avg"][w1].abs().max()) > 0.0
    assert float(opt.state[core.candidate_weight]["exp_avg"][w2].abs().max()) > 0.0

    # Concentrated positive weights promote cleanly with Adam state reset on that candidate only.
    with torch.no_grad():
        core.candidate_weight[2].zero_()
        core.candidate_weight[2, 2] = 2.0
        core.candidate_weight[2, 3] = 0.5
    probe = torch.zeros(1, 16)
    probe[0, 2] = 1.0
    cand_out = core.forward_candidates(probe, competitive=True)
    cand_out.sum().backward()
    opt.step()
    opt.zero_grad()
    assert float(opt.state[core.candidate_weight]["exp_avg"][2].abs().max()) > 0.0

    with torch.no_grad():
        core.candidate_weight[2].zero_()
        core.candidate_weight[2, 2] = 0.75
        core.candidate_weight[2, 3] = 0.5
    sparse_state_before = opt.state[core.raw_values]["exp_avg"].clone()
    promoted = core.promote_candidates([1], optimizer=opt)
    assert len(promoted) == 1
    cand_idx, dest, entries = promoted[0]
    assert cand_idx == 2 and dest == 1 and {inp for _, _, inp, _ in entries} == {2, 3}
    assert float(opt.state[core.candidate_weight]["exp_avg"][2].abs().max()) == 0.0
    assert float(opt.state[core.candidate_weight]["exp_avg_sq"][2].abs().max()) == 0.0
    torch.testing.assert_close(opt.state[core.raw_values]["exp_avg"], sparse_state_before)

    # Full 8-entry row admits 9th entry onto a tied extension without overwriting the first 8.
    for i in range(8):
        core.admit(3, i, 0.25 + 0.0625 * i)
    first_eight_w = core.raw_values[3].detach().clone()
    first_eight_idx = core.indices[3].clone()
    ext_row, ext_slot = core.admit(3, 9, 0.5)
    assert ext_row != 3 and int(core.tied_next[3]) == ext_row
    assert int(core.indices[ext_row, ext_slot]) == 9 and float(core.weights().detach()[ext_row, ext_slot]) == 0.5
    torch.testing.assert_close(core.raw_values[3], first_eight_w)
    assert torch.equal(core.indices[3], first_eight_idx)

    # Forgetting removes zeroed entries cleanly and leaves non-zero entries untouched.
    with torch.no_grad():
        core.raw_values[3, 4] = 0.0
    removed = core.forget_zeroed()
    assert removed == 1
    remaining_3 = sorted(int(core.indices[3, k]) for k in range(MAX_MEMBERS) if core.mask[3, k])
    assert remaining_3 == [0, 1, 2, 3, 5, 6, 7]


def test_toy_drift_after_gradient_steps_and_grad_flow():
    core = _build_overlapping(16, 16)
    form_c_pure = SparsePositiveWithCachedBlockSVD(core, refine_step=False)
    form_c_ref = SparsePositiveWithCachedBlockSVD(core, refine_step=True)
    form_b_ref = SparsePositiveWithFactorizedSVD(core, refine_step=True)
    form_d = SparsePositiveWithCGLS(core, steps=16)
    form_c_pure.consolidate()
    form_c_ref.consolidate()
    form_b_ref.consolidate(steps=128)

    # Take 16 Adam steps directly on sparse weights without re-running consolidate().
    opt = torch.optim.Adam([core.raw_values], lr=2.0 ** -5)
    x_probe = torch.rand(16, 16).clamp_min(2.0 ** -4)
    for _ in range(16):
        y_hat = form_c_ref.forward_linear(x_probe)
        rec = form_c_ref.reverse_linear(y_hat)
        # Differentiable reconstruction loss through BOTH forward and 1-step refined reverse.
        loss = (rec - x_probe).square().mean() + (y_hat[:, :16] - 0.5).square().mean()
        opt.zero_grad()
        loss.backward()
        assert core.raw_values.grad is not None and float(core.raw_values.grad.abs().sum()) > 0.0
        opt.step()

    with torch.no_grad():
        w_after = core.dense_weight(16)
        x_eval = torch.rand(16, 16).clamp_min(2.0 ** -4)
        y_eval = F.pad(x_eval @ w_after.T, (0, 16))
        res_pure = float(((form_c_pure.reverse_linear(y_eval) @ w_after.T) - y_eval[:, :16]).norm() / y_eval[:, :16].norm())
        res_ref = float(((form_c_ref.reverse_linear(y_eval) @ w_after.T) - y_eval[:, :16]).norm() / y_eval[:, :16].norm())
        res_cgls = float(((form_d.reverse_linear(y_eval) @ w_after.T) - y_eval[:, :16]).norm() / y_eval[:, :16].norm())
        print(f"\n--- Drift after 16 Adam updates without re-consolidating ---")
        print(f"C0(pure cached SVD) res_err={res_pure:.3e} | C1(cached SVD + 1-step W^T) res_err={res_ref:.3e} | D(CGLS16) res_err={res_cgls:.3e}")
        # After weights drift without re-consolidation, pure cached SVD degrades while 1-step W^T refines toward W.
        assert res_ref <= res_pure + 2.0 ** -10
        assert res_cgls < 2.0 ** -2


def test_toy_fullgraph_compile():
    core = _build_overlapping(16, 16)
    x = torch.randn(4, 16)
    y = core.forward_linear(x).detach()

    form_b = SparsePositiveWithFactorizedSVD(core, refine_step=True, n_reflections=16)
    form_b.consolidate(steps=32)
    form_c = SparsePositiveWithCachedBlockSVD(core, refine_step=True)
    form_c.consolidate()
    form_d = SparsePositiveWithCGLS(core, steps=16)

    for name, fn, inp in (
        ("core.forward_linear", core.forward_linear, x),
        ("core.forward_candidates", core.forward_candidates, x),
        ("B.reverse_linear", form_b.reverse_linear, y),
        ("C1.reverse_linear", form_c.reverse_linear, y),
        ("D.reverse_linear", form_d.reverse_linear, y),
    ):
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        c_out = compiled(inp)
        e_out = fn(inp)
        breaks = dict(torch._dynamo.utils.counters.get("graph_break", {}))
        stats = dict(torch._dynamo.utils.counters.get("stats", {}))
        assert not breaks, f"graph breaks in {name}: {breaks}"
        assert stats.get("unique_graphs", 0) == 1, f"expected 1 graph in {name}: {stats}"
        torch.testing.assert_close(c_out, e_out, rtol=2.0 ** -16, atol=2.0 ** -16, msg=name)
