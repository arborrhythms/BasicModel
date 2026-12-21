"""Retired / parked compatibility code, kept for easy revival.

The live reading does not import this module.
``DecisionBoundaryLayer`` and the retired ``QKVAttentionLayer``, along with
the documented-dormant grammar operators ``true`` / ``false`` / ``swap`` /
``copy`` / ``area`` / ``luminosity`` / ``isaPart``, were moved out of
``bin/Layers.py`` in the 2026-07-17 legacy-code cleanup.

Revive by moving a class back into ``bin/Layers.py`` (and, for the grammar
operators, re-registering it in ``GRAMMAR_LAYER_CLASSES`` in
``bin/Language.py``). Tests exercise these here so revival stays cheap.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import util
from util import TheXMLConfig, TheDevice

from Layers import (
    ContractiveInvertibleLinearLayer,
    EPS_LOG,
    GrammarLayer,
    Layer,
    LinearLayer,
    Ops,
    area_op,
    isa_part_op,
    luminosity_op,
    membership_log,
    signed_lanes,
)


class TrueLayer(GrammarLayer):
    """``S -> true(S)`` -- keep only the pos pole of the bivector
    activation; zero the neg pole.

    The dispatcher hands TrueLayer the muxed event tensor
    (``reads_activation=False``); the bivector ``[pos, neg]`` lives
    at ``[..., :2]`` (same convention as ``NotLayer`` / ``NonLayer``).
    Returns the same shape with ``neg`` replaced by zero -- the
    bivector now affirms only what was on the positive pole, with
    no negative evidence. nWhere / nWhen channels at ``[..., 2:]``
    pass through unchanged.

    Lossy: the neg pole is destroyed; reverse is a passthrough.
    """
    rule_name        = "true"
    arity            = 1
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = False

    def __init__(self):
        """Initialize TrueLayer; allocate state for the class contract.
        
        See class docstring for invariants.
        """
        super().__init__(0, 0)

    def forward(self, x):
        """Forward pass.
        
        See class docstring for the operation this layer applies.
        """
        self._check_bivector_shape(x)
        pos    = x[..., 0:1]
        zeros  = torch.zeros_like(pos)
        rest   = x[..., 2:]
        bivec  = torch.cat([pos, zeros], dim=-1)
        if rest.shape[-1] == 0:
            return bivec
        return torch.cat([bivec, rest], dim=-1)

    def reverse(self, y):
        """Reverse pass; inverse of ``forward``.
        
        See class docstring for the inversion contract.
        """
        return y


class FalseLayer(GrammarLayer):
    """``S -> false(S)`` -- keep only the neg pole of the bivector
    activation; zero the pos pole.

    Mirror of ``TrueLayer``: dispatcher hands the muxed event tensor
    (``reads_activation=False``); bivector ``[pos, neg]`` at
    ``[..., :2]`` becomes ``[0, neg]``. nWhere / nWhen channels at
    ``[..., 2:]`` pass through unchanged.

    Lossy: the pos pole is destroyed; reverse is a passthrough.
    """
    rule_name        = "false"
    arity            = 1
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = False

    def __init__(self):
        """Initialize FalseLayer; allocate state for the class contract.
        
        See class docstring for invariants.
        """
        super().__init__(0, 0)

    def forward(self, x):
        """Forward pass.
        
        See class docstring for the operation this layer applies.
        """
        self._check_bivector_shape(x)
        neg    = x[..., 1:2]
        zeros  = torch.zeros_like(neg)
        rest   = x[..., 2:]
        bivec  = torch.cat([zeros, neg], dim=-1)
        if rest.shape[-1] == 0:
            return bivec
        return torch.cat([bivec, rest], dim=-1)

    def reverse(self, y):
        """Reverse pass; inverse of ``forward``.
        
        See class docstring for the inversion contract.
        """
        return y


class SwapLayer(GrammarLayer):
    """``S -> swap(S, S)`` -- swap the left and right arguments.

    Forward returns ``right`` -- the right operand takes the
    canonical (parent) slot, simulating a left/right argument
    swap for downstream rules. Lossy (the original left is
    discarded); reverse is the symmetric ``(parent, parent)``
    pseudo-inverse.

    Parameter-free; no Sinkhorn / marker machinery (those were
    retired with the 2026-05-04 operator overhaul -- soft
    permutation belongs in the chart's CKY pair-selection logic,
    not in a per-cell GrammarLayer).
    """
    rule_name        = "swap"
    arity            = 2
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = False

    def __init__(self):
        """Initialize SwapLayer; allocate state for the class contract.
        
        See class docstring for invariants.
        """
        super().__init__(0, 0)

    def forward(self, left, right):
        """Forward pass.
        
        See class docstring for the operation this layer applies.
        """
        return right

    def reverse(self, parent):
        """Reverse pass; inverse of ``forward``.
        
        See class docstring for the inversion contract.
        """
        return parent, parent

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        return self.forward(left, right)

    def generate(self, parent):
        """Drive the reverse / generation pass."""
        return self.reverse(parent)


class CopyLayer(GrammarLayer):
    """``S -> copy(S, S)`` -- copy the left argument to the parent slot.

    Phase 1b dual of `SwapLayer`: forward returns ``left`` -- the
    left operand takes the canonical (parent) slot, discarding the
    right operand.  Lossy (the original right is unrecoverable);
    reverse is the symmetric ``(parent, parent)`` pseudo-inverse
    shared with `SwapLayer`.

    Parameter-free.  Like `swap`, the gradient signal that trains
    `copy` flows through ``Grammar.rule_probability('copy')`` and
    the chart's CKY pair-selection state — the standard mechanism
    already differentiable under the prediction loss.

    Naming and arity dual to `swap`:
        swap.forward(a, b) -> b      copy.forward(a, b) -> a
        swap.reverse(p)    -> (p, p) copy.reverse(p)    -> (p, p)
    """
    rule_name        = "copy"
    arity            = 2
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = False

    def __init__(self):
        """Initialize CopyLayer; allocate state for the class contract.
        
        See class docstring for invariants.
        """
        super().__init__(0, 0)

    def forward(self, left, right):
        """Forward pass.
        
        See class docstring for the operation this layer applies.
        """
        return left

    def reverse(self, parent):
        """Reverse pass; inverse of ``forward``.
        
        See class docstring for the inversion contract.
        """
        return parent, parent

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        return self.forward(left, right)

    def generate(self, parent):
        """Drive the reverse / generation pass."""
        return self.reverse(parent)


class AreaLayer(GrammarLayer):
    """``S -> area(S)`` -- introspective scalar in [0, 1]."""
    rule_name        = "area"
    arity            = 1
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = False

    def __init__(self):
        super().__init__(0, 0)

    def forward(self, x):
        return area_op(x)

    def reverse(self, parent):
        return parent

    def compose(self, x):
        return self.forward(x)

    def generate(self, parent):
        return self.reverse(parent)


class LuminosityLayer(GrammarLayer):
    """``S -> luminosity(S, S)`` -- introspective scalar in [-1, 1]."""
    rule_name        = "luminosity"
    arity            = 2
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = False

    def __init__(self):
        super().__init__(0, 0)

    def forward(self, left, right):
        return luminosity_op(left, right)

    def reverse(self, parent):
        return parent, parent

    def compose(self, left, right):
        return self.forward(left, right)

    def generate(self, parent):
        return self.reverse(parent)


class IsaPartLayer(GrammarLayer):
    """``S -> isaPart(S, S)`` -- one-step kernel overlap ∈ (0, 1]."""
    rule_name        = "isaPart"
    arity            = 2
    invertible       = False
    lossy            = True
    space_role             = 'SS'
    reads_activation = False

    def __init__(self):
        super().__init__(0, 0)

    def forward(self, child, parent):
        return isa_part_op(child, parent)

    def reverse(self, parent):
        return parent, parent

    def compose(self, left, right):
        return self.forward(left, right)

    def generate(self, parent):
        return self.reverse(parent)


class DecisionBoundaryLayer(Layer):
    """Learns a hyperplane normal vector via online updates (not backprop).

    forward() returns +1/-1 on each side of the boundary.
    update() nudges the weight toward or away from an observation depending
    on which side it falls.
    """
    def __init__(self, nInput, nOutput, learning_rate=None):
        """Initialize DecisionBoundaryLayer; allocate state for the class contract.
        
        See class docstring for invariants.
        """
        super(DecisionBoundaryLayer, self).__init__(nInput, nOutput)
        self.learning_rate = (float(TheXMLConfig.training("decisionBoundaryLearningRate"))
                              if learning_rate is None else learning_rate)
        self.weight        = nn.Parameter(torch.zeros(nInput, nOutput))
        self.register_buffer('noise', torch.randn(nInput, nOutput))

    def forward(self, x, t=0):
        """Forward pass.
        
        See class docstring for the operation this layer applies.
        """
        if t != 0:
            self.noise = torch.randn(
                self.weight.shape,
                device=TheDevice.get(),
                dtype=self.weight.dtype,
            )

        W = self.weight + t*self.noise
        dot_product = torch.matmul(x, W)
        decision = torch.where(dot_product >= 0, torch.tensor(1.0, device=x.device),
                               torch.tensor(-1.0, device=x.device))
        return decision

    def update(self, x, t=0):
        """Update.
        
        See class docstring for the operation contract.
        """
        d1 = torch.norm(x - self.weight) ** 2
        d2 = torch.norm(x + self.weight) ** 2
        if d1 < d2:
            self.weight.data += self.learning_rate * (x.unsqueeze(1) - self.weight.data)
        else:
            self.weight.data -= self.learning_rate * (x.unsqueeze(1) + self.weight.data)

    @staticmethod
    def test():
        """Self-test; verifies the round-trip / invariant."""
        import matplotlib.pyplot as plt
        n_points = 100
        data = torch.randn(n_points, 2, device=TheDevice.get())
        data[:, 0] *= 1.5

        layer = DecisionBoundaryLayer(nInput=2, nOutput=1)
        for _ in range(1000):
            idx = torch.randint(0, n_points, (1,))
            x = data[idx].squeeze()
            layer.update(x)

        w = layer.weight.detach().cpu().numpy()
        w_neg = -w

        data_np = data.cpu().numpy()
        plt.figure(figsize=(8, 6))
        plt.scatter(data_np[:, 0], data_np[:, 1], label="Data", alpha=0.6)

        plt.quiver(0, 0, w[0], w[1], angles='xy', scale_units='xy', scale=1, color='r', linestyle='-',label='w')
        plt.quiver(0, 0, w_neg[0], w_neg[1], angles='xy', scale_units='xy', scale=1, color='b', linestyle='-',label='-w')

        a, b = w
        x_vals = np.linspace(np.min(data_np[:, 0]) - 1, np.max(data_np[:, 0]) + 1, 100)
        if np.abs(b) > 1e-5:
            y_vals = - (a / b) * x_vals
            plt.plot(x_vals, y_vals, color='g', linestyle='dashed', label='Hyperplane')
        else:
            plt.axvline(0, color='g', linestyle='dashed', label='Hyperplane')

        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Decision Boundary Learning')
        plt.legend()
        plt.grid(True)
        plt.xlim(np.min(data_np[:, 0]) - 2, np.max(data_np[:, 0]) + 2)
        plt.ylim(np.min(data_np[:, 1]) - 2, np.max(data_np[:, 1]) + 2)
        warnings.filterwarnings('ignore', message='.*line style')
        plt.show(block=False)


class QKVAttentionLayer(Layer):
    """Unified attention layer with three modes. Retired from enlistment
    (plan 2026-06-06-symbolic-heat-retrieval); kept for back-compat.

    type="symmetric"   -- Hopfield-like: scores = A^T @ A (positive semi-definite).
                         Attends across feature channels.
    type="asymmetric"  -- Channel attention: scores = Q^T @ K.
                         Attends across feature channels.
    type="transformer" -- Standard multi-head attention over the object/token axis.
                         Q K^T / sqrt(d) with multi-head splitting.

    All modes require 3D input [batch, nIdeas, dim].
    """
    def __init__(self, nInput, nOutput, nHidden=None, type="asymmetric", nHeads=1):
        """Initialize QKVAttentionLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super(QKVAttentionLayer, self).__init__(nInput, nOutput)
        self.nHidden = nOutput if not nHidden else nHidden
        self.type = type
        self.mask = None
        self.beta = 10
        self.reversible = False
        self.nHeads = nHeads

        if self.type == "symmetric":
            self.A = LinearLayer(self.nInput, self.nHidden)
            self.V = LinearLayer(self.nInput, self.nHidden)
        else:
            self.Q = LinearLayer(self.nInput, self.nHidden)
            self.K = LinearLayer(self.nInput, self.nHidden)
            self.V = LinearLayer(self.nInput, self.nHidden)
        self.Out = LinearLayer(self.nHidden, self.nOutput)

        # Transformer-specific: multi-head geometry
        if self.type == "transformer":
            if nHeads < 1:
                raise ValueError(f"nHeads must be >= 1, got {nHeads}")
            if self.nHidden % self.nHeads != 0:
                raise ValueError(
                    f"nHidden ({self.nHidden}) must be divisible by nHeads ({self.nHeads})")
            self.headDim = self.nHidden // self.nHeads
            self.scale = self.headDim ** -0.5

    # --- Transformer helpers (multi-head) ---

    def _reshape_heads(self, x):
        batch, n_obj, _ = x.shape
        x = x.view(batch, n_obj, self.nHeads, self.headDim)
        return x.transpose(1, 2)

    def _normalize_mask(self, mask, batch, n_obj):
        """Normalize mask.
        
        See class docstring for the operation contract.
        """
        if mask is None:
            return None
        if mask.dtype != torch.bool:
            mask = mask.to(dtype=torch.bool)
        if mask.dim() == 2:
            if list(mask.shape) != [batch, n_obj]:
                raise ValueError(
                    f"2D mask must have shape {[batch, n_obj]}, got {list(mask.shape)}")
            mask = mask[:, None, None, :].expand(-1, self.nHeads, n_obj, -1)
        elif mask.dim() == 3:
            if list(mask.shape) != [batch, n_obj, n_obj]:
                raise ValueError(
                    f"3D mask must have shape {[batch, n_obj, n_obj]}, got {list(mask.shape)}")
            mask = mask[:, None, :, :].expand(-1, self.nHeads, -1, -1)
        elif mask.dim() == 4:
            if mask.shape[0] != batch or mask.shape[-2:] != (n_obj, n_obj):
                raise ValueError(
                    f"4D mask must end with {[n_obj, n_obj]} and batch {batch}, "
                    f"got {list(mask.shape)}")
            if mask.shape[1] == 1:
                mask = mask.expand(-1, self.nHeads, -1, -1)
            elif mask.shape[1] != self.nHeads:
                raise ValueError(
                    f"4D mask head dimension must be 1 or nHeads ({self.nHeads}), "
                    f"got {mask.shape[1]}")
        else:
            raise ValueError(f"Unsupported mask rank {mask.dim()}; expected 2, 3, or 4")
        return mask

    # --- Forward dispatch ---

    def forward(self, x):
        """Forward pass.
        
        See class docstring for the operation this layer applies.
        """
        assert x.ndim == 3, f"QKVAttentionLayer expects 3D input [B, N, D], got {list(x.shape)}"
        if self.type == "transformer":
            return self._forward_transformer(x)
        elif self.type == "symmetric":
            return self._forward_symmetric(x)
        else:
            return self._forward_asymmetric(x)

    def _forward_symmetric(self, x):
        """Forward symmetric.
        
        See class docstring for the operation contract.
        """
        a2     = self.A(x)
        value  = x if self.nHidden == self.nInput else self.V(x)
        scores = torch.matmul(a2.transpose(-2, -1), a2) / (self.nInput ** 0.5)
        if self.mask is not None:
            scores = scores.masked_fill(self.mask == 0, float('-inf'))
        attn = F.softmax(self.beta * scores, dim=-1) if not self.reversible else scores
        output = value @ attn
        if self.nHidden != self.nOutput:
            output = self.Out(output)
        return output

    def _forward_asymmetric(self, x):
        """Forward asymmetric.
        
        See class docstring for the operation contract.
        """
        query  = self.Q(x)
        key    = self.K(x)
        value  = x if self.nHidden == self.nInput else self.V(x)
        scores = torch.matmul(query.transpose(-2, -1), key) / (self.nInput ** 0.5)
        if self.mask is not None:
            scores = scores.masked_fill(self.mask == 0, float('-inf'))
        attn = F.softmax(self.beta * scores, dim=-1) if not self.reversible else scores
        output = value @ attn
        if self.nHidden != self.nOutput:
            output = self.Out(output)
        return output

    def _forward_transformer(self, x):
        """Forward transformer.
        
        See class docstring for the operation contract.
        """
        batch, n_obj, _ = x.shape
        query = self._reshape_heads(self.Q(x))
        key   = self._reshape_heads(self.K(x))
        value = self._reshape_heads(self.V(x))
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        mask = self._normalize_mask(self.mask, batch, n_obj)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        # Cached for diagnostic readers (e.g. SymbolExpectation uses
        # the last-position entropy as a confidence signal).  Detached
        # so holding it doesn't pin the graph.
        self.last_attn = attn.detach()
        output = torch.matmul(attn, value)
        output = output.transpose(1, 2).contiguous().view(batch, n_obj, self.nHidden)
        output = self.Out(output)
        return output

    def reverse(self, y, bias=None, temp=None):
        """Attention is not analytically invertible; keep reverse as identity."""
        return super().reverse(y, bias=bias, temp=temp)

    @staticmethod
    def test():
        # Test all three types with 3D input
        """Self-test; verifies the round-trip / invariant."""
        for atype in ["symmetric", "asymmetric", "transformer"]:
            kwargs = {"nInput": 8, "nOutput": 8, "type": atype}
            if atype == "transformer":
                kwargs["nHeads"] = 2
            layer = QKVAttentionLayer(**kwargs)
            x = torch.randn(4, 5, 8, device=TheDevice.get())
            y = layer(x)
            assert list(y.shape) == [4, 5, 8], f"type={atype}: expected [4,5,8], got {list(y.shape)}"
        # Test nInput != nOutput
        layer = QKVAttentionLayer(nInput=6, nOutput=3, nHidden=7, type="asymmetric")
        x = torch.randn(4, 5, 6, device=TheDevice.get())
        y = layer(x)
        assert list(y.shape) == [4, 5, 3], f"asymmetric nIn!=nOut: expected [4,5,3], got {list(y.shape)}"


# Surface elision policy for the parked binary ops (T5 BINARY_ELISION):
# copy keeps the survivor (order id), swap keeps the survivor with order
# swapped. Assigned here (rather than via Language's
# _OPERATOR_SURFACE_SCHEMAS loop) now that these classes are parked out of
# the live GRAMMAR_LAYER_CLASSES registry.
from Layers import T5_BINARY_ELISION  # noqa: E402
CopyLayer.surface_schema = T5_BINARY_ELISION
SwapLayer.surface_schema = T5_BINARY_ELISION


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


class PiLayer2(Layer):
    r"""Deprecated 2026-12-21, to be removed: the version before ``architecture.sigmaPiVersion`` 4.
    Use :class:`SigmaPi4.Pi4`.

    Membership-domain analysis fold (MeronomySpec §4; MeronomyPlan
    Stage 2): the part-maker / intersection.

    A NEW class beside the legacy :class:`PiLayer`, which stays untouched
    for non-meronymic consumers. Runs on MEMBERSHIPS ``m in [0, 1]^D``
    (the meronomy chart) -- ground content natively; epistemic scalars
    enter only through the evaluation chart ``Ops.eval_chart`` (§3).
    NO odds transforms anywhere in this class: the legacy odds embedding
    ``(1+x)/(1-x)`` -- the ``p+n=1`` zero-ignorance slice, Bayesian
    sharpening rather than contraction -- is retired from the meronymic
    path.

        forward:  z = exp(W · log(clamp(m, EPS_LOG, 1)) + b)
        reverse:  m = exp(W^-1 · (log z − b))           (exact LDU solve)

    The inner :class:`ContractiveInvertibleLinearLayer` enforces
    ``diag(W) >= 1`` (per operand block for binary folds),
    ``offdiag(W) >= 0``, ``b <= 0`` by construction, so CONTRACTION IS A
    THEOREM: ``pi(m) <= m`` for all m, and for the binary ``2D -> D``
    form (``blocks=2``) the acceptance bound ``pi <= min(operands)``
    holds elementwise -- operand mixing is safe because off-diagonal
    terms add negative log-mass (they can only deepen the part).

    Identities / absorbers (§4): ``1`` is the pi-identity (intersecting
    with everything is a no-op -- exact at near-identity init, to eps in
    general) and ``0`` is the pi-absorber (a single zero witness
    annihilates; exclusion propagates -- a THEOREM for all admissible
    weights, since ``diag >= 1`` forces ``z <= EPS_LOG`` there).

    The forward floors m at ``EPS_LOG`` (the §4 eps-floor near m = 0)
    and ceils at 1 (log m <= 0 is what makes the contraction theorem
    bite); NaN/Inf inputs propagate through the clamp and fail loud.
    The binary reverse stays recommender-shaped as today
    (``Ops.intersectionReverse`` -- codebook search; the layer's own
    ``reverse`` is the exact unary inverse / canonical binary preimage).
    """

    def __init__(self, nInput, nOutput, naive=False, ergodic=False,
                 hasBias=True, stable=True, blocks=1, d_max=None):
        """Initialize PiLayer2; see class docstring for the kernel law.

        ``stable=True`` (default) bounds the diagonal in
        ``[1, d_max]`` -- bounded amplification of negative log-mass.
        ``blocks=2`` declares the binary ``2D -> D`` fold form.
        """
        super().__init__(nInput, nOutput)
        self.blocks = int(blocks)
        self.layer = ContractiveInvertibleLinearLayer(
            nInput, nOutput, naive=naive, ergodic=ergodic,
            hasBias=hasBias, stable=stable, blocks=blocks, d_max=d_max)
        self.layers.append(self.layer)

    @staticmethod
    def _clamp_membership(m):
        """Membership-chart domain guard: floor EPS_LOG, ceil 1.

        The floor keeps ``log`` finite at the ``m -> 0`` corner (and is
        what the corner round-trips recover); the ceil keeps
        ``log m <= 0`` so the §4 contraction theorem holds. NaN/Inf
        propagate (the clamp rescues finite out-of-domain values only).
        """
        return m.clamp(EPS_LOG, 1.0)

    def forward(self, m, gate=None):
        """pi(m) = exp(W · log(clamp(m, EPS_LOG, 1)) + b).

        Memberships in, memberships out (``z in (0, 1]`` is automatic:
        every log-domain term is <= 0 under the weight law).
        ``gate`` flows to the inner LDU diagonal as in the legacy folds.
        """
        m = m.to(self.layer.d.device)
        l = torch.log(self._clamp_membership(m))
        wl = (self.layer.forward(l, gate=gate) if gate is not None
              else self.layer.forward(l))
        return torch.exp(wl)

    def reverse(self, z, gate=None):
        """m = exp(W^-1 · (log z − b)) -- the exact §4 inverse.

        ``z`` is floored at the dtype's tiny (NOT at EPS_LOG: a fold of
        EPS_LOG-floored operands lands far below EPS_LOG, and the corner
        round-trip must recover the floor exactly) and ceiled at 1.
        Output is clamped back to the membership chart ``[0, 1]``.
        """
        z = z.to(self.layer.d.device)
        z = z.clamp(torch.finfo(z.dtype).tiny, 1.0)
        lz = torch.log(z)
        lx = (self.layer.reverse(lz, gate=gate) if gate is not None
              else self.layer.reverse(lz))
        return torch.exp(lx).clamp(0.0, 1.0)

    def compose(self, left, right, gate=None):
        """Binary AND fold on memberships: requires ``blocks == 2``.

        Concatenates the operands along the feature axis and runs the
        2D -> D forward; ``pi(left, right) <= min(left, right)``
        elementwise is the §10.1 acceptance bound.
        """
        if self.blocks != 2:
            raise RuntimeError(
                "PiLayer2.compose requires the binary form "
                f"(blocks=2); this layer has blocks={self.blocks}")
        return self.forward(torch.cat([left, right], dim=-1), gate=gate)


class SigmaLayer2(Layer):
    r"""Deprecated 2026-12-21, to be removed: the version before ``architecture.sigmaPiVersion`` 4.
    Use :class:`SigmaPi4.Sigma4`.

    Membership-domain synthesis fold (MeronomySpec §4; MeronomyPlan
    Stage 2): the whole-maker / union, as the De Morgan wrap of a pi
    kernel:

        sigma(m) = 1 − pi_kernel(1 − m)        (probabilistic-sum family)

    ONE FOLD KERNEL PLUS ONE INVOLUTION implements both operators: this
    class owns no weights of its own -- ``self.kernel`` is a
    :class:`PiLayer2` (constructed here, or passed in to share an
    existing kernel object), and extension ``sigma(m) >= m`` (binary:
    ``sigma >= max(operands)``, §10.1) is the mirrored theorem under the
    same weight law. No separate sigma constraint surface exists.

    Identities / absorbers mirror pi's: ``0`` is the sigma-identity and
    ``1`` the sigma-absorber (everything absorbs -- a theorem for all
    admissible weights). Single-lump doctrine (§4): no adjacency exists
    over witness dims, so every sigma extent is a single lump; no
    abstraction classifier is implemented here or anywhere.

    Legacy :class:`SigmaLayer` (tanh/atanh additive fold) stays untouched
    for non-meronymic consumers.
    """

    def __init__(self, nInput=None, nOutput=None, kernel=None, **kw):
        """Initialize SigmaLayer2 around a pi kernel.

        Either pass ``nInput`` / ``nOutput`` (+ PiLayer2 kwargs) to
        construct a fresh kernel, or pass ``kernel=`` an existing
        :class:`PiLayer2` to share its object (the §10.4 De Morgan
        exactness setup: one shared kernel, two operators).
        """
        if kernel is None:
            if nInput is None or nOutput is None:
                raise ValueError(
                    "SigmaLayer2: pass nInput/nOutput or kernel=")
            kernel = PiLayer2(nInput, nOutput, **kw)
        elif kw:
            raise ValueError(
                "SigmaLayer2: kernel= and PiLayer2 kwargs are exclusive")
        super().__init__(kernel.nInput, kernel.nOutput)
        self.kernel = kernel
        self.layers.append(kernel)
        self.blocks = kernel.blocks

    def forward(self, m, gate=None):
        """sigma(m) = 1 − pi(1 − m); memberships in, memberships out."""
        return 1.0 - self.kernel.forward(1.0 - m, gate=gate)

    def reverse(self, z, gate=None):
        """Exact inverse through the involution: 1 − pi.reverse(1 − z)."""
        return 1.0 - self.kernel.reverse(1.0 - z, gate=gate)

    def compose(self, left, right, gate=None):
        """Binary OR fold on memberships: requires ``blocks == 2``.

        ``sigma(left, right) >= max(left, right)`` elementwise is the
        mirrored §10.1 bound. The binary reverse stays recommender-shaped
        (``Ops.unionReverse``) as today.
        """
        return 1.0 - self.kernel.compose(1.0 - left, 1.0 - right, gate=gate)


class PiLayer3(Layer):
    r"""Deprecated 2026-12-21, to be removed: the version before ``architecture.sigmaPiVersion`` 4.
    Use :class:`SigmaPi4.Pi4`.

    A Pi of unsigned rows on two lanes.

    The input and the output hold the lanes on the second last axis,
    ``[..., lane, i]``: lane 0 is for, lane 1 against. A row of a lane has
    weight only on the rows of its own lane:

        z_k = exp(W_k · log(clamp(m_k, EPS_LOG, 1)) + b_k)

    Square (the default): each ``W_k`` is :class:`PiLayer2`'s contractive
    LDU (diagonal at one or more, the rest at zero or more, bias at zero or
    less), so a row requires the members it has weight on, never exceeds
    its own reading, and ``reverse`` is the exact LDU solve. On
    :class:`PiLayer2`'s domain each lane gives :class:`PiLayer2`'s values
    for the same weights; the derivative passes wherever the membership
    lies above the floor and at most one, one included.

    ``free=True``: each ``W_k`` is any non-negative ``nInput x nOutput``
    matrix, the magnitude of its raw parameter, with no diagonal law and no
    bias; ``reverse`` solves the log-domain least-squares preimage via
    solve-free :func:`SigmaPi4.cgls_solve_free` (retaining ``pinv`` strictly
    under ``naive=True``). Square mode uses :class:`ContractiveInvertibleLinearLayer`
    with solve-free :func:`unit_triangular_inverse`. A row with no weight reads
    one, the empty product.
    """

    def __init__(self, nInput, nOutput, *, lanes=2, free=False, scale=None,
                 naive=False, stable=True, d_max=None):
        super().__init__(nInput, nOutput)
        self.lanes, self.free, self.naive = int(lanes), bool(free), bool(naive)
        if self.free:
            scale = 1.0 / nInput if scale is None else float(scale)
            self.raw = nn.Parameter(
                torch.rand(self.lanes, nInput, nOutput) * scale)
            self.lane_layers = nn.ModuleList()
        else:
            if nInput != nOutput:
                raise ValueError('PiLayer3 is square unless it is free')
            self.lane_layers = nn.ModuleList(
                ContractiveInvertibleLinearLayer(
                    nInput, nOutput, naive=naive, hasBias=True,
                    stable=stable, d_max=d_max)
                for _ in range(self.lanes))
            self.layers.extend(self.lane_layers)

    def weights(self):
        """The effective weights, ``[lane, nInput, nOutput]``."""
        if self.free:
            return self.raw.abs()
        return torch.stack([layer.compute_W() for layer in self.lane_layers])

    def forward(self, m):
        """Each lane's rows over that lane's memberships."""
        logs = membership_log(m)
        if self.free:
            return torch.exp(torch.einsum('...ki,kio->...ko', logs,
                                          self.weights()))
        return torch.exp(torch.stack(
            [layer.forward(logs[..., k, :])
             for k, layer in enumerate(self.lane_layers)], -2))

    @staticmethod
    def symbols(rows):
        """Each row pair as one signed input, for less against."""
        return rows[..., 0, :] - rows[..., 1, :]

    def reverse(self, z):
        """Log-domain inverse / pseudoinverse of each lane without ``torch.linalg`` solves."""
        z = z.clamp(torch.finfo(z.dtype).tiny, 1.0)
        logs = torch.log(z)
        if self.free:
            W = self.raw.abs()
            if getattr(self, 'naive', False):
                x_lanes = torch.stack(
                    [logs[..., k, :] @ torch.linalg.pinv(W[k]) for k in range(self.lanes)],
                    dim=-2,
                )
            else:
                from SigmaPi4 import cgls_solve_free
                x_lanes = cgls_solve_free(
                    lambda v: torch.einsum('...ki,kio->...ko', v, W),
                    lambda u: torch.einsum('...ko,kio->...ki', u, W),
                    logs,
                    steps=min(128, max(32, 2 * min(self.nInput, self.nOutput))),
                )
            return torch.exp(x_lanes).clamp(0.0, 1.0)
        return torch.stack(
            [torch.exp(layer.reverse(logs[..., k, :])).clamp(0.0, 1.0)
             for k, layer in enumerate(self.lane_layers)], -2)


class SigmaLayer3(Layer):
    r"""Deprecated 2026-12-21, to be removed: the version before ``architecture.sigmaPiVersion`` 4.
    Use :class:`SigmaPi4.Sigma4`.

    A Sigma of signed concepts: ``y = tanh(x U)``, one number in
    ``[-1, 1]`` for each concept.

    Each input has one signed weight. Its positive part is the input's for
    entry and its negative part its Not entry, so an entry is never both.
    The weights start at zero or above (``scale`` 0 starts them at zero),
    so there is no Not entry until teaching makes one. There is no bias.
    A concept's value is held as two unsigned lanes (:func:`signed_lanes`).
    """

    def __init__(self, nInput, nOutput, *, scale=None):
        super().__init__(nInput, nOutput)
        scale = 2.0 / nInput if scale is None else float(scale)
        self.weight = nn.Parameter(torch.rand(nInput, nOutput) * scale)

    def for_entries(self):
        return self.weight.clamp(min=0)

    def not_entries(self):
        return (-self.weight).clamp(min=0)

    def forward(self, x):
        """The concepts of a signed input."""
        return torch.tanh(x @ self.weight)

    @staticmethod
    def lanes(y):
        """A reading's two lanes, ``[..., lane, concept]``."""
        return signed_lanes(y, dim=-2)

    def reverse(self, y):
        """The input by least squares, as its two lanes ``[..., lane, i]``.

        Only where there are enough concepts (``nOutput >= nInput``); the
        signed input is split into its unsigned parts before it is returned.
        """
        if self.nOutput < self.nInput:
            raise ValueError('too few concepts to return the input')
        bound = 1.0 - EPS_LOG
        a = torch.atanh(y.clamp(-bound, bound))
        if getattr(self, 'naive', False):
            return signed_lanes(a @ torch.linalg.pinv(self.weight), dim=-2)
        from SigmaPi4 import cgls_solve_free
        W = self.weight
        WT = W.T
        x = cgls_solve_free(
            lambda v: v @ W,
            lambda r: r @ WT,
            a,
            steps=min(128, max(32, 2 * self.nInput)),
        )
        return signed_lanes(x, dim=-2)


class SigmaPiLayer(Layer):
    r"""Deprecated 2026-12-21, to be removed: the version before ``architecture.sigmaPiVersion`` 4.
    Use :class:`SigmaPi4.SigmaPi4Layer`.

    A Pi and then a Sigma, fused, with no way back.

    The input is lanes, ``[..., lane, i]``; a signed input ``x`` is read as
    ``torch.stack((x, -x), -2)``, whose floor at zero gives its two unsigned
    parts. The Pi is a free :class:`PiLayer3`: for each symbol a for row
    over the input's for lanes and an against row over its against lanes,
    weights at zero or more, no diagonal law and no bias.
    Each symbol's pair, for less against, is read by a
    :class:`SigmaLayer3`, whose entries are for or Not:

        y = tanh((exp(log f · P_for) − exp(log g · P_against)) · U)

    One expression, with no copy of the activation and no choice on a
    tensor, so a row of these is captured as one graph. ``zero=True``
    starts the Sigma at zero.

    To be removed (Alec, 2026-12-07): members are to be admitted by a
    trust-weighted consolidation pass over LTM after the sentence, with no
    wiring space (``doc/Architecture.md``, "Decided in direction: members
    are admitted by consolidation").
    """

    def __init__(self, nInput, nHidden, nOutput, *, zero=False):
        super().__init__(nInput, nOutput)
        self.nHidden = nHidden
        self.pi = PiLayer3(nInput, nHidden, free=True)
        self.sigma = SigmaLayer3(nHidden, nOutput,
                                 scale=0.0 if zero else None)
        self.layers.extend((self.pi, self.sigma))

    def forward(self, lanes):
        """One signed number for each concept, from the input's lanes."""
        rows = torch.exp(torch.einsum('...ki,kio->...ko', membership_log(lanes),
                                      self.pi.raw.abs()))
        return torch.tanh((rows[..., 0, :] - rows[..., 1, :]) @ self.sigma.weight)

    def reverse(self, y):
        raise RuntimeError('a SigmaPiLayer has no way back')


if __name__ == "__main__":
    import unittest
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    from Language import GRAMMAR_LAYER_CLASSES
    util.init_device("cpu")

    class TestQKVAttentionLayer(unittest.TestCase):
        def test_asymmetric_forward_shape(self):
            layer = QKVAttentionLayer(nInput=8, nOutput=4, type="asymmetric")
            x = torch.randn(2, 5, 8).to(TheDevice.get())
            y = layer(x)
            self.assertEqual(y.shape, (2, 5, 4))

        def test_symmetric_forward_shape(self):
            layer = QKVAttentionLayer(nInput=8, nOutput=4, type="symmetric")
            x = torch.randn(2, 5, 8).to(TheDevice.get())
            y = layer(x)
            self.assertEqual(y.shape, (2, 5, 4))

        def test_transformer_forward_shape(self):
            layer = QKVAttentionLayer(nInput=8, nOutput=4, nHeads=2, type="transformer")
            x = torch.randn(2, 5, 8).to(TheDevice.get())
            y = layer(x)
            self.assertEqual(y.shape, (2, 5, 4))

        def test_transformer_single_object(self):
            """Single-object 3D input [B, 1, D] -> [B, 1, nOut]."""
            layer = QKVAttentionLayer(nInput=8, nOutput=4, nHeads=2, type="transformer")
            x = torch.randn(2, 1, 8).to(TheDevice.get())
            y = layer(x)
            self.assertEqual(y.shape, (2, 1, 4))

        def test_inline(self):
            QKVAttentionLayer.test()


    class TestIntrospectionLayers(unittest.TestCase):
        """Layer-wrapper classes plug into the chart via GRAMMAR_LAYER_CLASSES."""

        def test_layer_classes_parked_in_legacy(self):
            # These ops were parked in bin/Legacy.py (2026-07-17): documented-
            # dormant, dispatched by no live grammar. They must NOT be in the
            # live registry; revival re-registers them in GRAMMAR_LAYER_CLASSES.
            for name in ('area', 'luminosity', 'isaPart'):
                self.assertNotIn(name, GRAMMAR_LAYER_CLASSES,
                                 f"{name!r} should be parked in Legacy, not live")

        def test_arity_metadata(self):
            self.assertEqual(AreaLayer.arity, 1)
            self.assertEqual(LuminosityLayer.arity, 2)
            self.assertEqual(IsaPartLayer.arity, 2)

        def test_layers_lossy(self):
            # Introspective ops produce scalars from vectors; reverse is
            # by definition lossy.
            for cls in (AreaLayer, LuminosityLayer, IsaPartLayer):
                self.assertTrue(cls.lossy, f"{cls.__name__} should be lossy")
                self.assertFalse(cls.invertible,
                                 f"{cls.__name__} should be non-invertible")

        def test_forward_shapes(self):
            x = torch.randn(2, 3, 4)
            y = torch.randn(2, 3, 4)
            self.assertEqual(AreaLayer().forward(x).dim(), 0)
            self.assertEqual(LuminosityLayer().forward(x, y).dim(), 0)
            self.assertEqual(IsaPartLayer().forward(x, y).dim(), 0)


    class TestCopyLayer(unittest.TestCase):
        def test_copy_layer_forward_returns_left(self):
            layer = CopyLayer()
            a = torch.tensor([[1.0, 2.0]])
            b = torch.tensor([[3.0, 4.0]])
            self.assertTrue(torch.equal(layer.forward(a, b), a))

        def test_copy_layer_reverse_pseudo_inverse(self):
            layer = CopyLayer()
            parent = torch.tensor([[1.0, 2.0]])
            left, right = layer.reverse(parent)
            self.assertTrue(torch.equal(left, parent))
            self.assertTrue(torch.equal(right, parent))

        def test_copy_layer_parked_in_legacy(self):
            # 'copy' was parked in bin/Legacy.py (2026-07-17): a retained
            # utility, but dispatched by no live grammar, so it is no longer
            # in the live registry.
            self.assertNotIn('copy', GRAMMAR_LAYER_CLASSES)

        def test_swap_and_copy_dual(self):
            a = torch.tensor([[1.0, 2.0]])
            b = torch.tensor([[3.0, 4.0]])
            self.assertTrue(torch.equal(SwapLayer().forward(a, b), b))
            self.assertTrue(torch.equal(CopyLayer().forward(a, b), a))

        def test_introspection_layers_parked_in_legacy(self):
            # ``area`` / ``luminosity`` / ``isaPart`` were parked in
            # bin/Legacy.py (2026-07-17): documented-dormant, no live grammar
            # dispatches them. The measures still live on the Mereology mixin;
            # the wrapper layers are revivable from
            for name in ('area', 'luminosity', 'isaPart'):
                self.assertNotIn(name, GRAMMAR_LAYER_CLASSES)


    class TestParkedSurfaceSchema(unittest.TestCase):
        def test_copy_swap_use_elision_template(self):
            """copy / swap are the T5 BINARY_ELISION surface policies. They were
            parked in bin/Legacy.py (2026-07-17) — retired from the live symbolic
            grammar, kept as the absorb/emit elision primitives — so the schema is
            now asserted on the Legacy classes, not the live registry."""
            assert CopyLayer.surface_schema.template_id == "T5"
            assert SwapLayer.surface_schema.template_id == "T5"


    class TestParkedLayerSelfTests(unittest.TestCase):
        def test_qkv(self):
            QKVAttentionLayer.test()

        def test_decision_boundary(self):
            DecisionBoundaryLayer.test()

    unittest.main()
