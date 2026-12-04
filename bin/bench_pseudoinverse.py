#!/usr/bin/env python3
"""Benchmark & gradient-amenability comparison for rectangular Sigma/Pi pseudoinverses.

Compares three solve-free families (NO torch.linalg.solve / solve_ex / solve_triangular /
pinv / lstsq in any candidate forward or reverse path; offline pinv/svd is used ONLY
as ground-truth reference):

  1. Modified LDU Transposes:
     - LDU-transpose          (x @ L D U, reverse y @ U.T D+ L.T)
     - LDU-scaled-T           (column-norm / row-norm scaled transpose)
     - LDU-landweber-k        (k solve-free Cauchy-step Landweber matmul refinements)
     - LDU-untied             (separate learned W_rev via reconstruction loss)
     - Non-negative LDU/T     (W >= 0 for positive-orthant Sigma4 & log-domain Pi)
  2. Householder SVD (W = Q_in @ Sigma @ Q_out^T):
     - Householder-seq        (sequential reflectors, unconstrained & unit-norm)
     - Householder-WY         (blocked compact WY Q = I - U^T T U GEMM apply, solve-free T)
     - Householder-block      (block-diagonal Householder, scales O(N * B))
     - Householder-masked     (active-coordinate masked reflectors before normalize)
  3. Givens SVD (adapted from b4dd34e9d3~1 InvertibleRotationLayer):
     - Givens-roundrobin      (batched round-robin disjoint plane pairs)
     - Givens-butterfly       (O(N log N) butterfly Givens cascade + singular values)
     - Givens-masked          (masked butterfly/round-robin on active coordinates)

Run on ArborStudio.local (MPS):
  BASICMODEL_DEVICE=mps .venv/bin/python bin/bench_pseudoinverse.py \
      --device mps --output output/item1-2/pseudoinverse
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def configure_mps_inductor() -> None:
    """Apply BasicModel's Metal 31-buffer fusion caps before Inductor compilation."""
    os.environ.setdefault("BASICMODEL_MPS_IOBUF", "16")
    os.environ.setdefault("BASICMODEL_MPS_FUSE", "64")
    os.environ.setdefault("BASICMODEL_MPS_REALIZE", "8")
    bin_dir = str(Path(__file__).resolve().parent)
    if bin_dir not in sys.path:
        sys.path.insert(0, bin_dir)
    import util
    import torch._inductor.config as inductor_config
    util.configure_metal_fusion(inductor_config, lambda *_a: None)


# ---------------------------------------------------------------------------
# Solve-free orthogonal building blocks
# ---------------------------------------------------------------------------

class SequentialHouseholder(nn.Module):
    """Orthogonal map Q = H_0 H_1 ... H_{k-1} parameterized by k reflectors."""

    def __init__(self, dim: int, k: int | None = None, normalize_params: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.k = self.dim if k is None else min(int(k), self.dim)
        self.normalize_params = bool(normalize_params)
        # Initialize orthogonal-ish well-conditioned reflectors with stable norms.
        v = torch.randn(self.k, self.dim)
        v = F.normalize(v, dim=-1)
        self.vs = nn.Parameter(v)

    def _vectors(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        v = self.vs
        if mask is not None:
            v = v * mask.to(dtype=v.dtype, device=v.device)
        if self.normalize_params:
            norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
            v = torch.where(norm > 1e-12, v / norm.clamp_min(1e-12), torch.zeros_like(v))
        return v

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply x @ Q (rows transformed right-to-left by H_0 ... H_{k-1})."""
        v = self._vectors(mask)
        norms2 = (v * v).sum(dim=-1)  # [k]
        coeffs = torch.where(norms2 > 1e-12, 2.0 / norms2.clamp_min(1e-12), torch.zeros_like(norms2))
        y = x
        for i in range(self.k):
            vi = v[i]
            tau = coeffs[i]
            proj = (y @ vi).unsqueeze(-1)
            y = y - (tau * proj) * vi
        return y

    def reverse(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply y @ Q^T (reverse reflector order H_{k-1} ... H_0)."""
        v = self._vectors(mask)
        norms2 = (v * v).sum(dim=-1)
        coeffs = torch.where(norms2 > 1e-12, 2.0 / norms2.clamp_min(1e-12), torch.zeros_like(norms2))
        x = y
        for i in range(self.k - 1, -1, -1):
            vi = v[i]
            tau = coeffs[i]
            proj = (x @ vi).unsqueeze(-1)
            x = x - (tau * proj) * vi
        return x

    def matrix(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        eye = torch.eye(self.dim, device=self.vs.device, dtype=self.vs.dtype)
        return self.forward(eye, mask=mask)


class WYHouseholder(nn.Module):
    """Blocked compact WY Householder orthogonal map Q = prod_b (I - U_b^T T_b U_b).

    Computes small block triangular factor T_b solve-free via sequential updates on
    block size B (default 16), then applies Q and Q^T as two BLAS GEMMs per block.
    """

    def __init__(self, dim: int, k: int | None = None, block_size: int = 16):
        super().__init__()
        self.dim = int(dim)
        self.k = self.dim if k is None else min(int(k), self.dim)
        self.block_size = int(block_size)
        v = F.normalize(torch.randn(self.k, self.dim), dim=-1)
        self.vs = nn.Parameter(v)

    def _unit_vectors(self, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.vs
        if mask is not None:
            v = v * mask.to(dtype=v.dtype, device=v.device)
        norms2 = (v * v).sum(dim=-1)
        active = norms2 > 1e-12
        norm = torch.sqrt(norms2.clamp_min(1e-12))
        u = torch.where(active[:, None], v / norm[:, None], torch.zeros_like(v))
        tau = torch.where(active, torch.full_like(norms2, 2.0), torch.zeros_like(norms2))
        return u, tau

    @staticmethod
    def _block_T(U: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Build upper triangular T [b, b] for prod_{i=0..b-1} (I - tau_i u_i^T u_i) = I - U^T T U.

        Pure forward recurrence, zero torch.linalg solves.
        """
        b = U.shape[0]
        G = U @ U.T  # [b, b]
        # Maintain explicit columns without in-place mutation so autograd/Inductor stay clean.
        rows = []
        for j in range(b):
            tau_j = tau[j]
            if j == 0:
                row_j = tau_j.reshape(1)
                rows.append(F.pad(row_j, (0, b - 1)))
            else:
                T_prev = torch.stack(rows, dim=0)[:, :j]  # [j, j]
                col = -tau_j * (T_prev @ G[:j, j])        # [j]
                full_col = torch.cat([col, tau_j.reshape(1)])
                rows_next = [torch.cat([rows[r][:j], col[r:r + 1], rows[r][j + 1:]]) for r in range(j)]
                rows_next.append(F.pad(tau_j.reshape(1), (j, b - j - 1)))
                rows = rows_next
        return torch.stack(rows, dim=0)

    def _factors(self, mask: torch.Tensor | None = None):
        u, tau = self._unit_vectors(mask)
        blocks = []
        for start in range(0, self.k, self.block_size):
            end = min(self.k, start + self.block_size)
            Ub = u[start:end]
            Tb = self._block_T(Ub, tau[start:end])
            blocks.append((Ub, Tb))
        return blocks

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        y = x
        for Ub, Tb in self._factors(mask):
            # y = y @ (I - Ub^T @ Tb @ Ub) = y - ((y @ Ub^T) @ Tb) @ Ub
            y = y - ((y @ Ub.T) @ Tb) @ Ub
        return y

    def reverse(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = y
        for Ub, Tb in reversed(self._factors(mask)):
            # y @ (I - Ub^T @ Tb^T @ Ub)
            x = x - ((x @ Ub.T) @ Tb.T) @ Ub
        return x

    def matrix(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        eye = torch.eye(self.dim, device=self.vs.device, dtype=self.vs.dtype)
        return self.forward(eye, mask=mask)


class BlockHouseholder(nn.Module):
    """Block-diagonal Householder orthogonal map for O(N * B) high-dim scaling."""

    def __init__(self, dim: int, block_dim: int = 32, num_stages: int = 2):
        super().__init__()
        self.dim = int(dim)
        req_block = min(int(block_dim), self.dim)
        self.block_dim = next(b for b in range(req_block, 0, -1) if self.dim % b == 0)
        self.num_stages = int(num_stages)
        self.n_blocks = self.dim // self.block_dim
        self.n_ref = self.block_dim
        v = F.normalize(torch.randn(self.num_stages, self.n_blocks, self.n_ref, self.block_dim), dim=-1)
        self.vs = nn.Parameter(v)
        # Fixed cyclic permutation between stages to couple blocks without dense ops.
        shift = max(1, self.block_dim // 2)
        perm = (torch.arange(self.dim) + shift) % self.dim
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(self.dim)
        self.register_buffer("perm", perm)
        self.register_buffer("inv_perm", inv_perm)

    def _apply_stage(self, x: torch.Tensor, s: int, reverse: bool = False) -> torch.Tensor:
        orig_shape = x.shape
        v = self.vs[s]  # [n_blocks, n_ref, block_dim]
        norms2 = (v * v).sum(dim=-1)
        coeffs = torch.where(norms2 > 1e-12, 2.0 / norms2.clamp_min(1e-12), torch.zeros_like(norms2))
        xb = x.reshape(-1, self.n_blocks, self.block_dim)
        idx_iter = range(self.n_ref - 1, -1, -1) if reverse else range(self.n_ref)
        for i in idx_iter:
            vi = v[:, i, :]       # [n_blocks, block_dim]
            tau = coeffs[:, i]    # [n_blocks]
            proj = (xb * vi).sum(dim=-1, keepdim=True)
            xb = xb - (tau[:, None] * proj) * vi
        return xb.reshape(orig_shape)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        y = x
        for s in range(self.num_stages):
            y = self._apply_stage(y, s, reverse=False)
            if s + 1 < self.num_stages:
                y = y.index_select(-1, self.perm)
        return y

    def reverse(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = y
        for s in range(self.num_stages - 1, -1, -1):
            if s + 1 < self.num_stages:
                x = x.index_select(-1, self.inv_perm)
            x = self._apply_stage(x, s, reverse=True)
        return x


class GivensRoundRobinOrthogonal(nn.Module):
    """Batched round-robin Givens rotation (adapted from b4dd34e9d3~1, out-of-place for compile)."""

    @staticmethod
    def _round_robin(n: int):
        if n < 2:
            return []
        is_odd = n % 2 == 1
        m = n + 1 if is_odd else n
        players = list(range(m))
        fixed = players[-1]
        rotating = players[:-1]
        rounds = []
        for _ in range(m - 1):
            rp = []
            a, b = fixed, rotating[0]
            if a < n and b < n:
                rp.append((min(a, b), max(a, b)))
            half = len(rotating) // 2
            for i in range(1, half + 1):
                a, b = rotating[i], rotating[-i]
                if a < n and b < n:
                    rp.append((min(a, b), max(a, b)))
            rounds.append(rp)
            rotating = [rotating[-1]] + rotating[:-1]
        return rounds

    def __init__(self, dim: int, max_rounds: int | None = None):
        super().__init__()
        self.dim = int(dim)
        schedule = self._round_robin(self.dim)
        if max_rounds is not None:
            schedule = schedule[:int(max_rounds)]
        # Pad each round to equal pair count so we can evaluate vectorized without ragged slices.
        pairs = []
        round_t_idx = []
        round_i = []
        round_j = []
        pair_idx = 0
        for rp in schedule:
            t_list, i_list, j_list = [], [], []
            for i, j in rp:
                pairs.append((i, j))
                t_list.append(pair_idx)
                i_list.append(i)
                j_list.append(j)
                pair_idx += 1
            round_t_idx.append(t_list)
            round_i.append(i_list)
            round_j.append(j_list)
        self.n_rounds = len(schedule)
        self.theta = nn.Parameter(torch.randn(max(1, pair_idx)) * 0.25)
        # Precompute an inverse scatter order for each round for clean out-of-place gather.
        self._round_meta = []
        for r in range(self.n_rounds):
            ii = round_i[r]
            jj = round_j[r]
            used = set(ii) | set(jj)
            pass_through = [idx for idx in range(self.dim) if idx not in used]
            # Order indices so that out-of-place assembly has zero scatter conflicts:
            # assemble [ii..., jj..., pass...] -> permute back via inv_perm.
            fwd_gather = ii + jj + pass_through
            inv_scatter = [0] * self.dim
            for pos, orig in enumerate(fwd_gather):
                inv_scatter[orig] = pos
            self.register_buffer(f"_t_{r}", torch.tensor(round_t_idx[r], dtype=torch.long))
            self.register_buffer(f"_i_{r}", torch.tensor(ii, dtype=torch.long))
            self.register_buffer(f"_j_{r}", torch.tensor(jj, dtype=torch.long))
            self.register_buffer(f"_pass_{r}", torch.tensor(pass_through, dtype=torch.long))
            self.register_buffer(f"_inv_{r}", torch.tensor(inv_scatter, dtype=torch.long))

    def _apply_rounds(self, x: torch.Tensor, reverse: bool = False,
                      mask: torch.Tensor | None = None) -> torch.Tensor:
        c = torch.cos(self.theta)
        s = torch.sin(self.theta)
        y = x
        order = range(self.n_rounds - 1, -1, -1) if reverse else range(self.n_rounds)
        for r in order:
            t_idx = getattr(self, f"_t_{r}")
            ii = getattr(self, f"_i_{r}")
            jj = getattr(self, f"_j_{r}")
            pas = getattr(self, f"_pass_{r}")
            inv = getattr(self, f"_inv_{r}")
            xi = y.index_select(-1, ii)
            xj = y.index_select(-1, jj)
            cr = c.index_select(0, t_idx)
            sr = s.index_select(0, t_idx)
            if mask is not None:
                m_vec = mask.to(dtype=torch.bool, device=y.device)
                active_pair = m_vec.index_select(0, ii) & m_vec.index_select(0, jj)
                cr = torch.where(active_pair, cr, torch.ones_like(cr))
                sr = torch.where(active_pair, sr, torch.zeros_like(sr))
            if reverse:
                new_i = cr * xi + sr * xj
                new_j = -sr * xi + cr * xj
            else:
                new_i = cr * xi - sr * xj
                new_j = sr * xi + cr * xj
            if pas.numel() > 0:
                xp = y.index_select(-1, pas)
                cat = torch.cat([new_i, new_j, xp], dim=-1)
            else:
                cat = torch.cat([new_i, new_j], dim=-1)
            y = cat.index_select(-1, inv)
        return y

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._apply_rounds(x, reverse=False, mask=mask)

    def reverse(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._apply_rounds(y, reverse=True, mask=mask)

    def matrix(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        eye = torch.eye(self.dim, device=self.theta.device, dtype=self.theta.dtype)
        return self.forward(eye, mask=mask)


class GivensButterflyOrthogonal(nn.Module):
    """O(N log N) butterfly Givens orthogonal factor (no padding if dim is power of two)."""

    def __init__(self, dim: int, num_sweeps: int = 1):
        super().__init__()
        self.dim = int(dim)
        M = 1
        while M < self.dim:
            M *= 2
        self.M = M
        self.n_levels = max(1, int(math.log2(M)))
        self.num_sweeps = int(num_sweeps)
        self.pair_count = M // 2
        self.theta = nn.Parameter(torch.randn(self.num_sweeps, self.n_levels, self.pair_count) * 0.25)

        perms = torch.empty((self.n_levels, M), dtype=torch.long)
        inv_perms = torch.empty((self.n_levels, M), dtype=torch.long)
        # Disallow pairs touching padding slots >= dim.
        valid_pairs = torch.ones((self.n_levels, self.pair_count), dtype=torch.bool)
        for k in range(self.n_levels):
            stride = 1 << k
            block = stride << 1
            order = []
            for start in range(0, M, block):
                for offset in range(stride):
                    order.append(start + offset)
                    order.append(start + offset + stride)
            p = torch.tensor(order, dtype=torch.long)
            inv = torch.empty_like(p)
            inv[p] = torch.arange(M, dtype=torch.long)
            perms[k] = p
            inv_perms[k] = inv
            pair_a = p[0::2]
            pair_b = p[1::2]
            valid_pairs[k] = (pair_a < self.dim) & (pair_b < self.dim)
        self.register_buffer("perms", perms)
        self.register_buffer("inv_perms", inv_perms)
        self.register_buffer("valid_pairs", valid_pairs)

    def _run_butterfly(self, x: torch.Tensor, reverse: bool = False,
                       mask: torch.Tensor | None = None) -> torch.Tensor:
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

        sweeps = range(self.num_sweeps - 1, -1, -1) if reverse else range(self.num_sweeps)
        levels = range(self.n_levels - 1, -1, -1) if reverse else range(self.n_levels)

        y = x_flat
        for sw in sweeps:
            thetas = self.theta[sw]
            c_all = torch.cos(thetas)
            s_all = torch.sin(thetas)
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
                x0 = pairs[..., 0]
                x1 = pairs[..., 1]
                if reverse:
                    n0 = cr * x0 + sr * x1
                    n1 = -sr * x0 + cr * x1
                else:
                    n0 = cr * x0 - sr * x1
                    n1 = sr * x0 + cr * x1
                out_pairs = torch.stack([n0, n1], dim=-1).reshape(y.shape[0], self.M)
                y = out_pairs.index_select(1, inv_p)
        if self.M > self.dim:
            y = y[:, :self.dim]
        return y.reshape(*orig_shape[:-1], self.dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._run_butterfly(x, reverse=False, mask=mask)

    def reverse(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._run_butterfly(y, reverse=True, mask=mask)

    def matrix(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        eye = torch.eye(self.dim, device=self.theta.device, dtype=self.theta.dtype)
        return self.forward(eye, mask=mask)


# ---------------------------------------------------------------------------
# Candidate Rectangular Linear Operators (forward + solve-free pseudoinverse)
# ---------------------------------------------------------------------------

class OrthogonalSVDOperator(nn.Module):
    """Rectangular SVD map W = Q_in @ Sigma @ Q_out^T, W+ = Q_out @ Sigma+ @ Q_in^T.

    tie_mode:
      - 'tied'      : shared Q_in, Q_out and Sigma+ = Sigma^-1
      - 'semi_tied' : shared Q_in, Q_out, independent learnable reverse diagonal rev_gains
      - 'untied'    : separate learnable reverse Q_out_rev, rev_gains, Q_in_rev
    """

    def __init__(self, n_in: int, n_out: int, make_ortho_in: Callable[[int], nn.Module],
                 make_ortho_out: Callable[[int], nn.Module], min_gain: float = 0.0,
                 damp: float = 1e-4, nonnegative: bool = False, tie_mode: str = "tied"):
        super().__init__()
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.rank = min(self.n_in, self.n_out)
        self.tie_mode = str(tie_mode)
        self.q_in = make_ortho_in(self.n_in)
        self.q_out = make_ortho_out(self.n_out)
        self.gains = nn.Parameter(torch.ones(self.rank))
        if self.tie_mode in ("semi_tied", "untied"):
            self.rev_gains = nn.Parameter(torch.ones(self.rank))
        if self.tie_mode == "untied":
            self.q_in_rev = make_ortho_in(self.n_in)
            self.q_out_rev = make_ortho_out(self.n_out)
        self.min_gain = float(min_gain)
        self.damp = float(damp)
        self.nonnegative = bool(nonnegative)

    def _sigma(self, gain_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.gains
        if self.nonnegative or self.min_gain > 0:
            g = F.softplus(g).clamp_min(self.min_gain)
        if gain_mask is not None:
            g = torch.where(gain_mask.to(device=g.device, dtype=torch.bool), g, torch.zeros_like(g))
        if self.tie_mode in ("semi_tied", "untied"):
            g_inv = self.rev_gains
        else:
            # Damped / smooth Moore-Penrose reciprocal: exact 1/g away from zero, 0 at 0.
            nonzero = g.abs() > 1e-6
            g_inv = torch.where(nonzero, g / (g * g + self.damp * self.damp), torch.zeros_like(g))
        return g, g_inv

    def forward(self, x: torch.Tensor, mask_in: torch.Tensor | None = None,
                mask_out: torch.Tensor | None = None) -> torch.Tensor:
        if mask_in is not None:
            x = torch.where(mask_in.to(device=x.device, dtype=torch.bool), x, torch.zeros_like(x))
        h = self.q_in.forward(x, mask=mask_in)
        g, _ = self._sigma(None)
        if self.n_in <= self.n_out:
            s = h * g
            if self.n_out > self.n_in:
                s = F.pad(s, (0, self.n_out - self.n_in))
        else:
            s = h[..., :self.rank] * g
        y = self.q_out.reverse(s, mask=mask_out)  # Q_out^T in row-vector: apply reverse(Q_out)
        if mask_out is not None:
            y = torch.where(mask_out.to(device=y.device, dtype=torch.bool), y, torch.zeros_like(y))
        return y

    def reverse(self, y: torch.Tensor, mask_in: torch.Tensor | None = None,
                mask_out: torch.Tensor | None = None) -> torch.Tensor:
        if mask_out is not None:
            y = torch.where(mask_out.to(device=y.device, dtype=torch.bool), y, torch.zeros_like(y))
        q_out = self.q_out_rev if self.tie_mode == "untied" else self.q_out
        q_in = self.q_in_rev if self.tie_mode == "untied" else self.q_in
        h = q_out.forward(y, mask=mask_out)
        _, g_inv = self._sigma(None)
        if self.n_in <= self.n_out:
            s = h[..., :self.rank] * g_inv
        else:
            s = F.pad(h * g_inv, (0, self.n_in - self.rank))
        x = q_in.reverse(s, mask=mask_in)
        if mask_in is not None:
            x = torch.where(mask_in.to(device=x.device, dtype=torch.bool), x, torch.zeros_like(x))
        return x

    def dense_matrix(self, mask_in: torch.Tensor | None = None,
                     mask_out: torch.Tensor | None = None) -> torch.Tensor:
        eye = torch.eye(self.n_in, device=self.gains.device, dtype=self.gains.dtype)
        return self.forward(eye, mask_in=mask_in, mask_out=mask_out)

    def reverse_matrix(self, mask_in: torch.Tensor | None = None,
                       mask_out: torch.Tensor | None = None) -> torch.Tensor:
        eye = torch.eye(self.n_out, device=self.gains.device, dtype=self.gains.dtype)
        return self.reverse(eye, mask_in=mask_in, mask_out=mask_out)


class ModifiedLDUOperator(nn.Module):
    """Rectangular LDU W = L D U with solve-free reverse variants."""

    def __init__(self, n_in: int, n_out: int, reverse_mode: str = "transpose",
                 nonnegative: bool = False, sparsity_k: int | None = None,
                 landweber_steps: int = 4):
        super().__init__()
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.rank = min(self.n_in, self.n_out)
        self.reverse_mode = str(reverse_mode)
        self.nonnegative = bool(nonnegative)
        self.landweber_steps = int(landweber_steps)

        scale = 0.25 / max(1.0, math.sqrt(self.n_in))
        self.raw_L = nn.Parameter(torch.randn(self.n_in, self.n_in) * scale)
        self.d = nn.Parameter(torch.ones(self.rank))
        self.raw_U = nn.Parameter(torch.randn(self.n_out, self.n_out) * scale)
        if self.reverse_mode == "untied":
            self.W_rev = nn.Parameter(torch.zeros(self.n_out, self.n_in))
        if sparsity_k is not None and sparsity_k < self.n_in:
            # Sparse lower/upper support simulating selected Sigma/Pi (~k active inputs per col).
            mask_L = torch.zeros(self.n_in, self.n_in)
            mask_U = torch.zeros(self.n_out, self.n_out)
            kL = min(int(sparsity_k), self.n_in)
            kU = min(int(sparsity_k), self.n_out)
            for c in range(self.n_in):
                idx = torch.randperm(self.n_in)[:kL]
                mask_L[idx, c] = 1.0
            for c in range(self.n_out):
                idx = torch.randperm(self.n_out)[:kU]
                mask_U[idx, c] = 1.0
            self.register_buffer("support_L", mask_L)
            self.register_buffer("support_U", mask_U)
        else:
            self.support_L = None
            self.support_U = None

    def _factors(self):
        dev, dt = self.d.device, self.d.dtype
        eye_in = torch.eye(self.n_in, device=dev, dtype=dt)
        eye_out = torch.eye(self.n_out, device=dev, dtype=dt)
        rawL = self.raw_L.abs() if self.nonnegative else self.raw_L
        rawU = self.raw_U.abs() if self.nonnegative else self.raw_U
        if self.support_L is not None:
            rawL = rawL * self.support_L
        if self.support_U is not None:
            rawU = rawU * self.support_U
        L = torch.tril(rawL, -1) + eye_in
        U = torch.triu(rawU, 1) + eye_out
        d = self.d.abs().clamp_min(1e-3) if self.nonnegative else torch.where(
            self.d >= 0, self.d.clamp_min(1e-3), -self.d.abs().clamp_min(1e-3))
        return L, d, U

    def _apply_forward_factors(self, x: torch.Tensor, L: torch.Tensor,
                               d: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        h = x @ L
        if self.n_in <= self.n_out:
            s = F.pad(h * d, (0, self.n_out - self.n_in))
        else:
            s = h[..., :self.rank] * d
        return s @ U

    def dense_matrix(self, mask_in: torch.Tensor | None = None,
                     mask_out: torch.Tensor | None = None) -> torch.Tensor:
        L, d, U = self._factors()
        eye = torch.eye(self.n_in, device=d.device, dtype=d.dtype)
        W = self._apply_forward_factors(eye, L, d, U)
        if mask_in is not None:
            W = torch.where(mask_in.to(device=W.device, dtype=torch.bool)[:, None], W, torch.zeros_like(W))
        if mask_out is not None:
            W = torch.where(mask_out.to(device=W.device, dtype=torch.bool)[None, :], W, torch.zeros_like(W))
        return W

    def forward(self, x: torch.Tensor, mask_in: torch.Tensor | None = None,
                mask_out: torch.Tensor | None = None) -> torch.Tensor:
        if mask_in is not None:
            x = torch.where(mask_in.to(device=x.device, dtype=torch.bool), x, torch.zeros_like(x))
        L, d, U = self._factors()
        y = self._apply_forward_factors(x, L, d, U)
        if mask_out is not None:
            y = torch.where(mask_out.to(device=y.device, dtype=torch.bool), y, torch.zeros_like(y))
        return y

    def reverse(self, y: torch.Tensor, mask_in: torch.Tensor | None = None,
                mask_out: torch.Tensor | None = None) -> torch.Tensor:
        if mask_out is not None:
            y = torch.where(mask_out.to(device=y.device, dtype=torch.bool), y, torch.zeros_like(y))
        if self.reverse_mode == "untied":
            W_rev = self.W_rev.abs() if self.nonnegative else self.W_rev
            x = y @ W_rev
            if mask_in is not None:
                x = torch.where(mask_in.to(device=x.device, dtype=torch.bool), x, torch.zeros_like(x))
            return x

        L, d, U = self._factors()
        if self.reverse_mode == "transpose":
            # U^T -> D+ -> L^T (or scaled matrix transpose)
            h = y @ U.T
            if self.n_in <= self.n_out:
                s = h[..., :self.rank] / d
            else:
                s = F.pad(h / d, (0, self.n_in - self.rank))
            x = s @ L.T
        elif self.reverse_mode == "col_scaled_T":
            # W^T scaled by column squared norm of W (exact when columns are orthogonal)
            W = self.dense_matrix(mask_in=mask_in, mask_out=mask_out)
            col_norm2 = (W * W).sum(dim=0).clamp_min(1e-6)
            x = (y / col_norm2) @ W.T
        elif self.reverse_mode == "row_scaled_T":
            W = self.dense_matrix(mask_in=mask_in, mask_out=mask_out)
            row_norm2 = (W * W).sum(dim=1).clamp_min(1e-6)
            x = (y @ W.T) / row_norm2
        elif self.reverse_mode == "landweber":
            # Solve-free exact-line-search Landweber (Steepest Descent on ||y - x W||^2):
            # Strictly matmuls only, zero linalg solves, converges toward x W+!
            W = self.dense_matrix(mask_in=mask_in, mask_out=mask_out)
            x = torch.zeros(*y.shape[:-1], self.n_in, device=y.device, dtype=y.dtype)
            for _ in range(self.landweber_steps):
                res = y - x @ W
                grad = res @ W.T
                gW = grad @ W
                denom = (gW * gW).sum(dim=-1, keepdim=True).clamp_min(1e-12)
                numer = (grad * grad).sum(dim=-1, keepdim=True)
                alpha = numer / denom
                x = x + alpha * grad
        elif self.reverse_mode == "cgls":
            # Solve-free Conjugate Gradient on Normal Equations (CGLS, factor-only matmuls):
            # Converges to the exact minimum-norm pseudoinverse x = y @ W+ using L, D, U
            # forward & transpose applies only (zero dense W, zero linalg solves).
            def fwd_factors(v: torch.Tensor) -> torch.Tensor:
                out = self._apply_forward_factors(v, L, d, U)
                if mask_out is not None:
                    out = torch.where(mask_out.to(device=out.device, dtype=torch.bool), out, torch.zeros_like(out))
                return out

            def trans_factors(v: torch.Tensor) -> torch.Tensor:
                h = v @ U.T
                if self.n_in <= self.n_out:
                    s = h[..., :self.rank] * d
                else:
                    s = F.pad(h * d, (0, self.n_in - self.rank))
                out = s @ L.T
                if mask_in is not None:
                    out = torch.where(mask_in.to(device=out.device, dtype=torch.bool), out, torch.zeros_like(out))
                return out

            x = torch.zeros(*y.shape[:-1], self.n_in, device=y.device, dtype=y.dtype)
            r = y
            s = trans_factors(r)
            p = s
            gamma = (s * s).sum(dim=-1, keepdim=True)
            for _ in range(self.landweber_steps):
                q = fwd_factors(p)
                denom = (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
                alpha = gamma / denom
                x = x + alpha * p
                r = r - alpha * q
                s_new = trans_factors(r)
                gamma_new = (s_new * s_new).sum(dim=-1, keepdim=True)
                beta = gamma_new / gamma.clamp_min(1e-12)
                p = s_new + beta * p
                gamma = gamma_new
        else:
            raise ValueError(f"unknown reverse_mode={self.reverse_mode!r}")

        if mask_in is not None:
            x = torch.where(mask_in.to(device=x.device, dtype=torch.bool), x, torch.zeros_like(x))
        return x


# ---------------------------------------------------------------------------
# Experiment Helpers
# ---------------------------------------------------------------------------

def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _mem_mb(device: torch.device) -> tuple[float, float]:
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / (1024 ** 2), torch.mps.driver_allocated_memory() / (1024 ** 2)
    return 0.0, 0.0


def build_candidate(name: str, n_in: int, n_out: int, device: torch.device) -> nn.Module:
    if name == "ldu_transpose":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="transpose", nonnegative=False).to(device)
    if name == "ldu_col_scaled_T":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="col_scaled_T", nonnegative=False).to(device)
    if name == "ldu_landweber_4":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="landweber", landweber_steps=4).to(device)
    if name == "ldu_landweber_16":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="landweber", landweber_steps=16).to(device)
    if name == "ldu_cgls_4":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="cgls", landweber_steps=4).to(device)
    if name == "ldu_cgls_8":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="cgls", landweber_steps=8).to(device)
    if name == "ldu_cgls_16":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="cgls", landweber_steps=16).to(device)
    if name == "ldu_nonneg_cgls_8":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="cgls", nonnegative=True, sparsity_k=8, landweber_steps=8).to(device)
    if name == "householder_semi_tied":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: WYHouseholder(d, k=min(32, d), block_size=16),
            lambda d: WYHouseholder(d, k=min(32, d), block_size=16),
            tie_mode="semi_tied",
        ).to(device)
    if name == "householder_untied":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: WYHouseholder(d, k=min(32, d), block_size=16),
            lambda d: WYHouseholder(d, k=min(32, d), block_size=16),
            tie_mode="untied",
        ).to(device)
    if name == "ldu_nonneg_T":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="col_scaled_T", nonnegative=True, sparsity_k=8).to(device)
    if name == "ldu_nonneg_landweber":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="landweber", nonnegative=True, sparsity_k=8, landweber_steps=8).to(device)
    if name == "ldu_untied":
        return ModifiedLDUOperator(n_in, n_out, reverse_mode="untied", nonnegative=False).to(device)
    if name == "householder_seq_full":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: SequentialHouseholder(d, k=d, normalize_params=False),
            lambda d: SequentialHouseholder(d, k=d, normalize_params=False),
        ).to(device)
    if name == "householder_seq_32":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: SequentialHouseholder(d, k=min(32, d), normalize_params=True),
            lambda d: SequentialHouseholder(d, k=min(32, d), normalize_params=True),
        ).to(device)
    if name == "householder_wy_full":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: WYHouseholder(d, k=d, block_size=16),
            lambda d: WYHouseholder(d, k=d, block_size=16),
        ).to(device)
    if name == "householder_wy_32":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: WYHouseholder(d, k=min(32, d), block_size=16),
            lambda d: WYHouseholder(d, k=min(32, d), block_size=16),
        ).to(device)
    if name == "householder_block":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: BlockHouseholder(d, block_dim=min(32, d), num_stages=2),
            lambda d: BlockHouseholder(d, block_dim=min(32, d), num_stages=2),
        ).to(device)
    if name == "givens_roundrobin_full":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: GivensRoundRobinOrthogonal(d),
            lambda d: GivensRoundRobinOrthogonal(d),
        ).to(device)
    if name == "givens_roundrobin_32":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: GivensRoundRobinOrthogonal(d, max_rounds=32),
            lambda d: GivensRoundRobinOrthogonal(d, max_rounds=32),
        ).to(device)
    if name == "givens_butterfly_1":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: GivensButterflyOrthogonal(d, num_sweeps=1),
            lambda d: GivensButterflyOrthogonal(d, num_sweeps=1),
        ).to(device)
    if name == "givens_butterfly_2":
        return OrthogonalSVDOperator(
            n_in, n_out,
            lambda d: GivensButterflyOrthogonal(d, num_sweeps=2),
            lambda d: GivensButterflyOrthogonal(d, num_sweeps=2),
        ).to(device)
    raise ValueError(f"unknown candidate {name!r}")


@torch.no_grad()
def run_exactness_suite(device: torch.device) -> list[dict]:
    """Experiment 1: Untaught Moore-Penrose & roundtrip accuracy across rectangular shapes."""
    results = []
    shapes = [(64, 128), (128, 64), (128, 256), (256, 128)]
    candidates = [
        "ldu_transpose",
        "ldu_col_scaled_T",
        "ldu_landweber_4",
        "ldu_landweber_16",
        "ldu_cgls_4",
        "ldu_cgls_8",
        "ldu_cgls_16",
        "ldu_nonneg_T",
        "ldu_nonneg_landweber",
        "ldu_nonneg_cgls_8",
        "householder_seq_32",
        "householder_wy_full",
        "householder_block",
        "givens_roundrobin_32",
        "givens_butterfly_1",
        "givens_butterfly_2",
    ]
    for n_in, n_out in shapes:
        torch.manual_seed(0)
        x = torch.randn(32, n_in, device=device)
        m_in = torch.arange(n_in, device=device) < (n_in // 2)
        m_out = torch.arange(n_out, device=device) < (n_out // 2)
        for name in candidates:
            torch.manual_seed(42)
            op = build_candidate(name, n_in, n_out, device)
            # Offline ground-truth pinv (CPU for SVD stability, never used in candidate op)
            eye_in = torch.eye(n_in, device=device)
            eye_out = torch.eye(n_out, device=device)
            W = op.forward(eye_in)
            W_back = op.reverse(eye_out)
            W_cpu = W.detach().cpu()
            W_pinv_cpu = torch.linalg.pinv(W_cpu)
            W_back_cpu = W_back.detach().cpu()

            mp1 = float((W_cpu @ W_back_cpu @ W_cpu - W_cpu).norm() / W_cpu.norm().clamp_min(1e-12))
            pinv_rel = float((W_back_cpu - W_pinv_cpu).norm() / W_pinv_cpu.norm().clamp_min(1e-12))

            # Roundtrip y = x W -> x_hat = reverse(y), compared against best possible x @ W @ W+
            y = op.forward(x)
            x_hat = op.reverse(y)
            x_best = (y.cpu() @ W_pinv_cpu).to(device)
            rt_vs_pinv = float((x_hat - x_best).norm() / x_best.norm().clamp_min(1e-12))

            # Masked subset exactness check for orthogonal SVD ops
            masked_mp1 = None
            if isinstance(op, OrthogonalSVDOperator) and name != "householder_block":
                W_m = op.forward(eye_in, mask_in=m_in, mask_out=m_out).cpu()
                Wb_m = op.reverse(eye_out, mask_in=m_in, mask_out=m_out).cpu()
                masked_mp1 = float((W_m @ Wb_m @ W_m - W_m).norm() / W_m.norm().clamp_min(1e-12))

            # Log-domain non-negative Pi roundtrip check (W >= 0 -> exp(log(m) @ W))
            pi_rt = None
            if "nonneg" in name or name in ("givens_butterfly_2", "householder_wy_full"):
                # Positive memberships in (0.1, 1.0) pushed through linear W (or exp(log(m) @ W))
                m_val = torch.rand(16, n_in, device=device) * 0.8 + 0.1
                log_m = torch.log(m_val)
                z_hat = torch.exp(op.forward(log_m).clamp(-10, 10))
                m_rec = torch.exp(op.reverse(torch.log(z_hat.clamp_min(1e-12))).clamp(-10, 10))
                m_best = torch.exp((torch.log(z_hat.clamp_min(1e-12)).cpu() @ W_pinv_cpu).clamp(-10, 10)).to(device)
                pi_rt = float((m_rec - m_best).norm() / m_best.norm().clamp_min(1e-12))

            results.append({
                "shape": f"{n_in}x{n_out}",
                "candidate": name,
                "mp_axiom1_rel": mp1,
                "pinv_rel_err": pinv_rel,
                "roundtrip_vs_pinv": rt_vs_pinv,
                "masked_mp1_rel": masked_mp1,
                "pi_log_roundtrip_vs_pinv": pi_rt,
            })
    return results


def run_gradient_amenability_suite(device: torch.device) -> list[dict]:
    """Experiment 2a & 2b: Gradient norm distribution + learning convergence across depths."""
    results = []
    # 2a: Parameter gradient-norm ratio (early vs late stage/reflector) across depth
    for dim in (32, 64, 128):
        for ortho_kind in ("householder_seq", "householder_wy", "givens_roundrobin", "givens_butterfly"):
            torch.manual_seed(7)
            if ortho_kind == "householder_seq":
                mod = OrthogonalSVDOperator(
                    dim, dim,
                    lambda d: SequentialHouseholder(d, k=d),
                    lambda d: SequentialHouseholder(d, k=d),
                ).to(device)
                param = mod.q_in.vs
            elif ortho_kind == "householder_wy":
                mod = OrthogonalSVDOperator(
                    dim, dim,
                    lambda d: WYHouseholder(d, k=d, block_size=16),
                    lambda d: WYHouseholder(d, k=d, block_size=16),
                ).to(device)
                param = mod.q_in.vs
            elif ortho_kind == "givens_roundrobin":
                mod = OrthogonalSVDOperator(
                    dim, dim,
                    lambda d: GivensRoundRobinOrthogonal(d),
                    lambda d: GivensRoundRobinOrthogonal(d),
                ).to(device)
                param = mod.q_in.theta
            else:
                mod = OrthogonalSVDOperator(
                    dim, dim,
                    lambda d: GivensButterflyOrthogonal(d, num_sweeps=2),
                    lambda d: GivensButterflyOrthogonal(d, num_sweeps=2),
                ).to(device)
                param = mod.q_in.theta

            x = torch.randn(32, dim, device=device)
            target = torch.randn(32, dim, device=device)
            y = mod.forward(x)
            x_rec = mod.reverse(y)
            loss = F.mse_loss(y, target) + 0.1 * F.mse_loss(x_rec, x)
            loss.backward()
            g = param.grad.detach()
            g_flat = g.reshape(g.shape[0], -1).norm(dim=-1) if g.ndim >= 2 else g.abs()
            q = max(1, len(g_flat) // 4)
            early = float(g_flat[:q].mean())
            late = float(g_flat[-q:].mean())
            results.append({
                "test": "grad_ratio",
                "dim": dim,
                "candidate": ortho_kind,
                "early_grad_mean": early,
                "late_grad_mean": late,
                "early_over_late": early / max(late, 1e-12),
                "grad_max": float(g.abs().max()),
                "finite": bool(torch.isfinite(g).all()),
            })

    # 2b: 300-step learning convergence on rectangular supervised + inverse consistency
    # Teacher map: full-rank or low-rank smooth rectangular transform 64 -> 128
    torch.manual_seed(123)
    n_in, n_out = 64, 128
    T_true = torch.randn(n_in, n_out, device=device) / math.sqrt(n_in)
    # 512 train pairs (64->128) + masked verb inverse test (32 active coords)
    x_train = torch.randn(256, n_in, device=device)
    y_train = x_train @ T_true
    x_val = torch.randn(128, n_in, device=device)
    y_val = x_val @ T_true

    for name in ("ldu_transpose", "ldu_col_scaled_T", "ldu_landweber_4", "ldu_cgls_4", "ldu_cgls_8",
                 "ldu_untied",
                 "householder_seq_32", "householder_wy_full", "householder_semi_tied", "householder_untied",
                 "householder_block",
                 "givens_roundrobin_32", "givens_butterfly_1", "givens_butterfly_2"):
        torch.manual_seed(42)
        op = build_candidate(name, n_in, n_out, device)
        opt = torch.optim.Adam(op.parameters(), lr=1e-2)
        _sync(device)
        t0 = time.perf_counter()
        final_fwd = final_rec = 0.0
        steps = 200
        for step in range(steps):
            opt.zero_grad()
            y_pred = op.forward(x_train)
            x_rec = op.reverse(y_pred)
            fwd_loss = F.mse_loss(y_pred, y_train)
            rec_loss = F.mse_loss(x_rec, x_train)
            # Also check pulling true y_train back to x_train:
            inv_sup_loss = F.mse_loss(op.reverse(y_train), x_train)
            loss = fwd_loss + 0.5 * rec_loss + 0.5 * inv_sup_loss
            loss.backward()
            opt.step()
            if step == steps - 1:
                final_fwd = float(fwd_loss.detach())
                final_rec = float(rec_loss.detach())
        _sync(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        with torch.no_grad():
            yv = op.forward(x_val)
            val_fwd = float(F.mse_loss(yv, y_val))
            val_inv = float(F.mse_loss(op.reverse(y_val), x_val))
        print(f"  [train 64x128] {name}: val_fwd={val_fwd:.4e} val_inv={val_inv:.4e} ({wall_ms:.0f}ms)", flush=True)
        results.append({
            "test": "train_rect_64x128",
            "candidate": name,
            "train_fwd_mse": final_fwd,
            "train_rec_mse": final_rec,
            "val_fwd_mse": val_fwd,
            "val_inv_mse": val_inv,
            "train_wall_ms": wall_ms,
        })
    return results


def run_speed_scaling_suite(device: torch.device, skip_compile: bool = False) -> list[dict]:
    """Experiment 3: MPS eager & torch.compile(inductor, fullgraph=True) throughput & memory."""
    results = []
    # Shape regime 1: moderate rectangular (400 x 600, matching sigma4 prototype size)
    # Shape regime 2: larger (1024 x 2048 & 4096 x 4096) for butterfly / block / scaled-LDU
    benchmarks = [
        ((400, 600), [
            "ldu_transpose", "ldu_col_scaled_T", "ldu_landweber_4", "ldu_cgls_4", "ldu_cgls_8",
            "householder_seq_32", "householder_wy_32", "householder_block",
            "givens_roundrobin_32", "givens_butterfly_2",
        ]),
        ((1024, 2048), [
            "ldu_transpose", "ldu_col_scaled_T", "ldu_landweber_4", "ldu_cgls_8",
            "householder_wy_32", "householder_block", "givens_butterfly_2",
        ]),
        ((4096, 4096), [
            "householder_block", "givens_butterfly_1", "givens_butterfly_2",
        ]),
    ]

    batch = 32
    for (n_in, n_out), names in benchmarks:
        for name in names:
            for backend in (("eager",) if skip_compile else ("eager", "inductor")):
                gc.collect()
                if device.type == "mps":
                    torch.mps.empty_cache()
                torch.manual_seed(0)
                op = build_candidate(name, n_in, n_out, device)
                x = torch.randn(batch, n_in, device=device)

                def step_fn(inp: torch.Tensor) -> torch.Tensor:
                    y = op.forward(inp)
                    x_rec = op.reverse(y)
                    return F.mse_loss(x_rec, inp) + 0.1 * y.square().mean()

                compile_s = 0.0
                status = "ok"
                run_fn = step_fn
                if backend == "inductor":
                    torch.compiler.reset()
                    configure_mps_inductor() if device.type == "mps" else None
                    t_c0 = time.perf_counter()
                    try:
                        run_fn = torch.compile(step_fn, backend="inductor", fullgraph=True)
                        # Trigger compilation on first call
                        loss0 = run_fn(x)
                        loss0.backward()
                        _sync(device)
                        compile_s = time.perf_counter() - t_c0
                    except Exception as exc:
                        status = f"compile_err: {type(exc).__name__}: {str(exc)[:120]}"
                        results.append({
                            "shape": f"{n_in}x{n_out}",
                            "candidate": name,
                            "backend": backend,
                            "status": status,
                        })
                        continue
                else:
                    # Eager warmup
                    loss0 = run_fn(x)
                    loss0.backward()
                    _sync(device)

                for p in op.parameters():
                    p.grad = None

                iters = 5
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    for p in op.parameters():
                        p.grad = None
                    l = run_fn(x)
                    l.backward()
                _sync(device)
                ms_per_step = ((time.perf_counter() - t0) * 1000.0) / iters
                alloc_mb, drv_mb = _mem_mb(device)
                print(f"  [speed {n_in}x{n_out} {backend}] {name}: {ms_per_step:.2f}ms/step compile={compile_s:.2f}s", flush=True)
                results.append({
                    "shape": f"{n_in}x{n_out}",
                    "candidate": name,
                    "backend": backend,
                    "status": status,
                    "ms_per_step": ms_per_step,
                    "compile_s": compile_s,
                    "mps_alloc_mb": alloc_mb,
                    "mps_driver_mb": drv_mb,
                })
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark Sigma/Pi pseudoinverse candidates")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("output/item1-2/pseudoinverse"))
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "mps":
        configure_mps_inductor()
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Running pseudoinverse benchmark on device={device} ...", flush=True)

    exact = run_exactness_suite(device)
    print(f"[exactness] completed {len(exact)} checks", flush=True)
    grad = run_gradient_amenability_suite(device)
    print(f"[gradient/train] completed {len(grad)} checks", flush=True)
    speed = run_speed_scaling_suite(device, skip_compile=args.skip_compile)
    print(f"[speed] completed {len(speed)} checks", flush=True)

    payload = {"device": str(device), "exactness": exact, "gradient": grad, "speed": speed}
    out_json = args.output / "results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
