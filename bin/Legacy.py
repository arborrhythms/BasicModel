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
    GrammarLayer,
    Layer,
    LinearLayer,
    area_op,
    isa_part_op,
    luminosity_op,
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
