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
        return self.q_in.reverse(s)


# ---------------------------------------------------------------------------
# Moved 2026-12-21 (Alec): items nothing on the live path calls.
# ---------------------------------------------------------------------------
from Layers import NonNegativeInvertibleLinearLayer, meronomy_d_max_stable  # noqa: E402


class ContractiveInvertibleLinearLayer(NonNegativeInvertibleLinearLayer):
    r"""Legacy (moved from Layers 2026-12-21; nothing on the live path calls it).

    Non-negative LDU layer under the meronymic weight law
    (MeronomySpec §4; MeronomyPlan Stage 1).

    A NEW class beside :class:`NonNegativeInvertibleLinearLayer`, not a
    modification of it -- legacy layers and checkpoints are untouched.
    All constraints hold BY CONSTRUCTION (softplus reparametrization),
    at init and after arbitrary optimizer steps (spec §10.10):

        diag(W)    >= 1   d = 1 + softplus(raw); init raw = -5 => d ~ 1
        offdiag(W) >= 0   softplus-LDU as in the parent
        b          <= 0   b = -softplus(raw); init raw = -5 => b ~ 0

    Applied to log-memberships (log m <= 0), contraction is a
    theorem of the parametrization: the diagonal amplifies negative
    log-mass, off-diagonal mixing only deepens the part, and the bias
    can only deepen it further -- pi(m) <= m for all m. This is the
    load-bearing member of the meronomy design: a minted whole
    geometrically dominates its parts at mint, not after training.

    ``stable=True`` clamps d to ``[1.0, d_max]`` -- the OPPOSITE regime
    of the parent's ``(eps, 1.0]`` clamp: in log-membership space
    "stable" means bounded amplification of negative log-mass, not
    non-expansion of |x| (the odds chart's concern). ``d_max`` defaults
    to ``meronomy_d_max_stable()`` (config-overridable D_MAX_STABLE).

    ``blocks=k`` declares the k-operand fold form (binary folds use
    ``blocks=2`` with ``nInput == 2 * nOutput``): the effective weight
    is the stack of operand blocks ``W = [W_1; ...; W_k]`` and the law
    holds PER BLOCK -- every block diagonal ``diag(W_b) >= 1`` per row
    (spec §4: this yields the acceptance bound pi <= min(operands)).
    Realized inside the LDU by lifting the block-diagonal entries of L
    (rows ``b * nOutput + i``, col ``i``, ``b >= 1``; strict lower
    triangle, so unit-triangularity and the exact triangular-solve
    inverse are untouched) to the same ``1 + softplus`` law as d:
    ``W[b*D + i, i] >= L[b*D + i, i] * d_i >= 1``.
    """

    def __init__(self, nInput, nOutput, naive=False, ergodic=False,
                 hasBias=True, stable=False, blocks=1, d_max=None):
        """Initialize ContractiveInvertibleLinearLayer; see class docstring.

        ``blocks > 1`` requires ``nInput == blocks * nOutput`` (operand
        blocks stack along the input axis). ``d_max=None`` resolves via
        ``meronomy_d_max_stable()`` at construction time.
        """
        if int(blocks) < 1:
            raise ValueError(
                f"ContractiveInvertibleLinearLayer: blocks must be >= 1; "
                f"got {blocks}")
        if int(blocks) > 1 and nInput != int(blocks) * nOutput:
            raise ValueError(
                f"ContractiveInvertibleLinearLayer: blocks={blocks} "
                f"requires nInput == blocks * nOutput; got "
                f"nInput={nInput}, nOutput={nOutput}")
        super().__init__(nInput, nOutput, naive=naive, ergodic=ergodic,
                         hasBias=hasBias, stable=stable)
        self.blocks = int(blocks)
        self.d_max = float(d_max) if d_max is not None \
            else float(meronomy_d_max_stable())
        with torch.no_grad():
            # Parent fills d at softplus_inverse(1.0) for softplus(d) ~ 1;
            # the contractive law is d = 1 + softplus(raw), so re-init the
            # raw at -5 => d ~ 1.0067 ~ 1 (near-identity, just above it).
            self.d.fill_(-5.0)
            if hasBias:
                # b = -softplus(raw); raw = -5 => b ~ -0.0067 ~ 0. The
                # parent leaves biasWeight at zeros, which here would be
                # b = -log(2) -- too deep for a near-identity init.
                self.biasWeight.fill_(-5.0)
        # +1.0 lift at the block-diagonal entries of L (see class
        # docstring). None when blocks == 1 (unary form: no lift).
        if self.blocks > 1:
            lift = torch.zeros(nInput, nInput)
            for b in range(1, self.blocks):
                for i in range(nOutput):
                    lift[b * nOutput + i, i] = 1.0
            self.register_buffer('_block_diag_lift', lift)
        else:
            self.register_buffer('_block_diag_lift', None)
        # Cached identity matrices for the unit-triangular factors.
        # The parent materializes ``torch.eye`` on every call; under
        # torch.export → executorch edge dialect, eye decomposes to an
        # ``aten.arange`` whose dtype (uint16 for small ranges) the
        # edge verifier rejects. Constant buffers trace as lifted
        # constants instead, and skip the per-call build (non-persistent:
        # derived data, not state).
        self.register_buffer('_eye_in', torch.eye(nInput), persistent=False)
        self.register_buffer('_eye_out', torch.eye(nOutput),
                             persistent=False)

    # --- Contractive factor helpers ---
    def _L(self):
        """Unit-lower-triangular, non-negative off-diagonals; block
        diagonals (blocks > 1) carry the 1 + softplus(raw) >= 1 law."""
        off = torch.tril(nn.functional.softplus(self.raw_L), diagonal=-1)
        if self._block_diag_lift is not None:
            off = off + self._block_diag_lift
        return off + self._eye_in

    def _U(self):
        """Unit-upper-triangular with non-negative off-diagonals
        (cached-identity variant of the parent's; export-safe)."""
        off = torch.triu(nn.functional.softplus(self.raw_U), diagonal=1)
        return off + self._eye_out

    def _d_effective(self):
        """Diagonal d = 1 + softplus(raw) >= 1; stable=True clamps to
        [1.0, d_max] (bounded amplification of negative log-mass)."""
        d = 1.0 + nn.functional.softplus(self.d)
        gate = getattr(self, '_current_gate', None)
        if gate is not None:
            d = d * gate
        if self.stable:
            d = d.clamp(1.0, self.d_max)
        return d

    def _d_effective_for_gate(self, gate):
        d = 1.0 + nn.functional.softplus(self.d)
        if gate is not None:
            d = d * gate
        if self.stable:
            d = d.clamp(1.0, self.d_max)
        return d

    # --- Ergodic overrides (noise enters raw domain; law preserved) ---
    def _L_eff(self):
        """Ergodic _L: perturb raw, then reapply the per-entry law."""
        raw = self.raw_L + self.var * self.noise_raw_L
        off = torch.tril(nn.functional.softplus(raw), diagonal=-1)
        if self._block_diag_lift is not None:
            off = off + self._block_diag_lift
        return off + self._eye_in

    def _U_eff(self):
        """Ergodic _U (cached-identity variant; export-safe)."""
        raw = self.raw_U + self.var * self.noise_raw_U
        off = torch.triu(nn.functional.softplus(raw), diagonal=1)
        return off + self._eye_out

    def _d_eff(self):
        """Ergodic d: noise (and the anneal bias) enter the RAW domain
        and the ``1 + softplus`` law is applied ONCE — the ``_L_eff``
        convention. ``bias = 1, var = 0`` therefore reproduces the
        clean ``_d_effective`` exactly (init ~1.0067, near-identity).

        Review fix 2026-06-11: the previous form softplused ``self.d``
        before the ergodic mix and then re-softplused, inflating the
        init diagonal to ~1.697 — ergodic meronymy folds started far
        more contractive than the documented near-identity point.
        """
        raw = self.bias * self.d + self.var * self.noise_d
        d = 1.0 + nn.functional.softplus(raw)
        gate = getattr(self, '_current_gate', None)
        if gate is not None:
            d = d * gate
        if self.stable:
            d = d.clamp(1.0, self.d_max)
        return d

    def _d_eff_for_gate(self, gate):
        raw = self.bias * self.d + self.var * self.noise_d
        d = 1.0 + nn.functional.softplus(raw)
        if gate is not None:
            d = d * gate
        if self.stable:
            d = d.clamp(1.0, self.d_max)
        return d

    # --- Non-positive bias (b <= 0 by construction) ---
    # The legacy positive path (NonNegativeLinearLayer._effective_bias,
    # b = +softplus) and the unconstrained invertible path (raw
    # biasWeight) are both untouched; this class owns the third regime.
    def _effective_bias(self):
        """Bias b = -softplus(raw) <= 0; ergodic noise enters the raw."""
        if not self.hasBias:
            return 0
        if self.ergodic:
            raw = self.bias * self.biasWeight + self.var * self.biasNoise
            return -nn.functional.softplus(raw)
        return -nn.functional.softplus(self.biasWeight)

    def forwardBias(self, x):
        """Add the constrained (non-positive) bias."""
        if self.hasBias:
            x = x + self._effective_bias()
        return x

    def reverseBias(self, y):
        """Subtract the constrained (non-positive) bias."""
        if self.hasBias:
            y = y - self._effective_bias()
        return y


def registration_loss(pi_fold, sigma_fold, codes):
    """Legacy (moved from Spaces 2026-12-21; nothing on the live path calls it).

    The drift-keeper: ``σπσ = σ`` on stored symbols (MeronomySpec §5;
    MeronomyPlan Stage 8).

    Extent and intent are anti-monotone adjoints; the round-trips are
    closure operators and well-formed concepts are their fixed points.
    This differentiable consistency objective pulls the two towers (the
    PS and WS codebooks, rev 2026-06-11) into mutual registration; it
    sits beside CWCE as the meronymic analogue of reconstruction error.
    Its second, load-bearing duty is MAINTENANCE: the asserted order and
    the geometric order agree at mint by the §4 theorems, and training
    drift is the only thing that can un-register them — this loss is the
    mechanism that maintains the agreement (§8).

    ``codes``: ``[N, D]`` memberships (stored symbol extents).
    ``sigma_fold`` / ``pi_fold``: same-width membership folds.
    """
    s = sigma_fold.forward(codes)
    sps = sigma_fold.forward(pi_fold.forward(s))
    return ((sps - s) ** 2).mean()


def attends_act(self, inputs, acting, painted, *, pool_tail=None, encoded=None, cur_live=None, propose=False):
    """Legacy (moved from SentenceAttends.Attends._act 2026-12-21; nothing on the live path calls it).

    ``act()``: its own network (:class:`MotorCortex.MotorNetwork`)
    maps live ``CognitiveState`` (both base symbols and reserved
    ``bind``/``dequeue`` tail seats), the round's shared ``encoded``
    (:class:`LookNetwork.Encoded`) into one motor brush stroke, and
    accumulates it onto the ``MotorCortex`` canvas ``painted``. Never
    pops or requires STM entries, so details understood in live
    cognition are spoken even when omitted from STM / saved WFFs. The
    place of its own last stroke reaches it on proprioception's rows of
    ``encoded``, and the places of what was read through the STM
    nodes."""
    from CognitiveState import CognitiveState
    from MotorCortex import paint_canvas

    s = self._walk_state
    owner = s.owner
    if isinstance(inputs, CognitiveState):
        cog = inputs
    else:
        tail_active = pool_tail is not None and s.bind_slots > 0
        cog = inputs.cognitive_state(
            tail_seats=pool_tail if tail_active else None,
            bind_slots=s.bind_slots if tail_active else 0,
        )
        opening_before = inputs.opening_before
        if opening_before is not None:
            prev_sent = opening_before.to(cog.symbols)
            tail_cols = int(cog.previous.shape[1]) - int(prev_sent.shape[1])
            if tail_cols > 0:
                prev_sent = F.pad(prev_sent, (0, 0, 0, tail_cols))
            cog = cog._replace(previous=prev_sent[:, :cog.previous.shape[1]])

    # The motor network reads exactly the live state and the shared
    # encoding. Only the canvas placement uses the cursor and grid.
    articulation = self._articulation(inputs, cur_live)
    if propose:
        field, place, pressure = motor_propose(
            s.motor_network, owner, cog, encoded=encoded,
            count=painted[3],
            capacity=painted[0].size(1),
            text_grid=s.motor_text_grid, active=acting > 0)
        return field, (place, pressure), articulation
    stroke_kw = {'articulation': articulation} if articulation is not None else {}
    stroke = motor_stroke(
        s.motor_network, owner, cog, encoded=encoded, count=painted[3],
        capacity=painted[0].shape[1],
        acting=acting, text_grid=s.motor_text_grid,
        **stroke_kw,
    )
    return paint_canvas(painted, stroke)


def motor_project_concepts(self, cognitive_state, *, encoded, count=None, capacity=1, text_grid=None,
                           native_unit=None, return_pressure=False):
    """Legacy (moved from MotorCortex.MotorNetwork.project_concepts 2026-12-21; nothing on the live path calls it).

    Map live symbols into weighted concept activations ``[B, V, 2]``
    and ``.where``. ``encoded``: the round's shared encoding
    (:class:`LookNetwork.Encoded`), of which the fields' summaries, the
    binding seats, proprioception's rows and the tree readout are
    read. ``cognitive_state`` gives the symbols the stroke weighs.
    With ``native_unit``, express proposed order-zero presence in the
    learned Sigma coordinates, and emit novel upper proposals separately."""
    from LookNetwork import _CodebookNormalizedLinear, _normalized_linear
    from MotorCortex import _combine_evidence
    if torch.is_tensor(cognitive_state):
        symbols = cognitive_state
        base = int(symbols.shape[1])
    else:
        symbols = cognitive_state.symbols
        base = cognitive_state.effective_base

    dev, net_dtype = self.select_bias.device, self.select_bias.dtype
    sym_base = symbols[:, :base].to(self.select_bias)
    B = int(sym_base.shape[0])
    q, displacement = self._query(encoded)
    grid = text_grid.to(dev) if text_grid is not None and text_grid.shape[0] else None

    if self.concept_dim > 0:
        W, inv_norm = self._codebook_weights_and_inv_norm(dev, net_dtype)
        V = min(int(sym_base.shape[1]), int(W.shape[0]))
        if not torch.compiler.is_compiling() and W.numel() > 4_000_000:
            cb = self._codebook_ref()
            logits = _CodebookNormalizedLinear.apply(q, cb, V, inv_norm[:V])
        else:
            logits = _normalized_linear(q, W[:V], inv_norm[:V])
    else:
        V = min(int(sym_base.shape[1]), max(1, self.rows))
        logits = q[:, :V]

    select_w = torch.sigmoid(logits + self.select_bias.to(logits))
    emit_w = torch.sigmoid(logits + self.emit_bias.to(logits))
    evidence = sym_base[:, :V].to(logits)
    previous = getattr(cognitive_state, 'previous', None)
    drive = F.normalize(q, dim=-1) * math.sqrt(self.query_width)
    has_prior = None
    profile = None
    if previous is not None:
        prior = previous[:, :V].to(logits)
        has_prior = prior.ne(0).any(-1).any(-1, keepdim=True)
        contrast_width = min(V, len(native_unit)) if (native_unit is not None and len(native_unit) > 0) else V
        opened = getattr(cognitive_state, 'opened', None)
        if opened is not None:
            opened_c = opened[:, :contrast_width].to(logits)
            has_opened = opened_c.ne(0).any(-1, keepdim=True).any(-2, keepdim=True)
            now_c = torch.where(has_opened, opened_c, sym_base[:, :contrast_width].to(logits))
        else:
            now_c = sym_base[:, :contrast_width].to(logits)
        prev_c = previous[:, :contrast_width].to(logits)
        denom = torch.maximum(
            now_c.flatten(1).norm(dim=-1, keepdim=True),
            prev_c.flatten(1).norm(dim=-1, keepdim=True),
        ).clamp_min(1e-8)
        change = (now_c - prev_c).flatten(1).norm(dim=-1, keepdim=True) / denom
        n_bands = 32 if self.use_sigma_pi else self.pressure.shape[0]
        bands = torch.arange(n_bands, device=q.device, dtype=q.dtype)
        location = (change * (0.5 * (len(bands) - 1))).clamp_max(len(bands) - 1)
        profile = (1 - (location - bands).abs()).clamp_min(0)
    if self.use_sigma_pi:
        from LookNetwork import sigma_pi_read
        prev_out = sigma_pi_read(self.previous_band_sp, drive).to(logits) * 4.0
        prev_logit = prev_out[:, :1]
        if profile is not None:
            prev_logit = prev_logit + (profile * prev_out[:, 1:]).sum(-1, keepdim=True)
    else:
        prev_logit = F.linear(drive, self.previous_gain[None])
        if profile is not None:
            prev_logit = prev_logit + (profile * F.linear(drive, self.previous_band)).sum(-1, keepdim=True)
    strength = torch.tanh(prev_logit).to(logits)
    previous_gain = torch.where(strength >= 0, strength, -strength)
    if previous is not None:
        # A vivid current observation can obscure a faint retained one.
        # The same cognitive state controls the two sources independently.
        # A source gain measures strength, never a sign change of a
        # two-lane symbol. Combine clamped sources smoothly via probabilistic
        # union so a large current signal does not hit a hard clamp wall.
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            cur_out = sigma_pi_read(self.current_band_sp, drive).to(logits) * 4.0
            cur_logit = cur_out[:, :1] + (profile * cur_out[:, 1:]).sum(-1, keepdim=True)
        else:
            cur_logit = (F.linear(drive, self.current_gain[None])
                         + (profile * F.linear(drive, self.current_band)).sum(-1, keepdim=True))
        shift = torch.tanh(cur_logit).to(logits)
        current_gain = 1 + shift * has_prior
        cur_ev = (current_gain[..., None] * evidence.clamp(0.0, 1.0)).clamp_max(1.0)
        prev_ev = (previous_gain[..., None] * prior.clamp(0.0, 1.0)).clamp_max(1.0)
        # Counting the same percept twice amplifies shared parts and
        # can make a letter win over its whole. The existing first
        # contrast band measures overlap. Other bands retain union.
        repeat = profile[:, 0, None, None] * has_prior[..., None]
        evidence = _combine_evidence(cur_ev, prev_ev, repeat)
    sym_for, sym_against = evidence.clamp(0.0, 1.0).unbind(-1)
    selected = torch.stack((sym_for * select_w, sym_against * select_w), dim=-1)
    proposed = torch.stack((emit_w, torch.zeros_like(emit_w)), dim=-1)
    if native_unit is None:
        motor_concepts = (selected + proposed).clamp(0., 1.)
    else:
        # A unit of proposed percept presence is the Sigma's learned
        # response to that presence. Treating a probability as a raw
        # conceptual amplitude can invert a half-present word to hundreds.
        K = min(V, len(native_unit))
        proposed = torch.cat((native_unit[None, :K].to(selected) * emit_w[:, :K, None],
                              proposed[:, K:]), 1)
        # Selection and emission at an observed concept are drives to
        # the same reading. A newly proposed upper concept needs its own
        # reading: its inverse constraint would otherwise retract lower
        # evidence that it did not select.
        upper = torch.arange(V, device=selected.device) >= K
        new_upper = upper[None] & ~selected.ne(0).any(-1)
        current = (selected + proposed.masked_fill(new_upper[..., None], 0.)).clamp(0., 1.)
        novel = proposed.masked_fill(~new_upper[..., None], 0.)
        motor_concepts = torch.stack((current, novel), dim=2)

    stroke_where = self._cursor(displacement, grid, count, capacity)
    pressure = q.new_ones(B, 1)
    if profile is not None:
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            pres_out = sigma_pi_read(self.pressure_sp, drive).to(q) * 4.0
            adjustment = 1.5 * torch.tanh((profile * pres_out).sum(-1, keepdim=True))
        else:
            adjustment = 1.5 * torch.tanh((profile * F.linear(drive, self.pressure)).sum(-1, keepdim=True))
        raw_pressure = 1 + adjustment
        # Keep a tiny 1e-4 floor during training so spelling_scores preserves the
        # stroke's word direction (avoiding the uniform-1/P sign-flip trap at exact 0),
        # while emitting exact 0.0 silence at eval when raw_pressure <= 0.
        floor = 1e-4 if self.training else 0.0
        clamped = raw_pressure.clamp_min(floor)
        leaky = clamped + 0.05 * ((raw_pressure - clamped) - (raw_pressure - clamped).detach())
        pressure = torch.where(has_prior, leaky, pressure)
    if return_pressure:
        return motor_concepts, stroke_where, pressure
    return motor_concepts, stroke_where


def motor_propose(self, owner, cognitive_state, *, encoded, count, capacity, text_grid, active=None):
    """Legacy (moved from MotorCortex.MotorNetwork.propose 2026-12-21; nothing on the live path calls it)."""
    rows = range(len(owner.basic_percepts.index))
    native_unit = self._native_unit(owner, rows)
    selected = None
    from HostReads import free
    if active is not None and free(active):
        selected = active.nonzero().flatten()
        if count is not None:
            count = count.index_select(0, selected)
        def take(x):
            return None if x is None else x.index_select(0, selected)
        cognitive_state = cognitive_state._replace(
            symbols=take(cognitive_state.symbols), previous=take(cognitive_state.previous),
            opened=take(cognitive_state.opened))
        encoded = encoded._replace(fields=take(encoded.fields), proprio=take(encoded.proprio))
    motor_concepts, stroke_where, pressure = motor_project_concepts(
        self, cognitive_state,
        encoded=encoded,
        count=count,
        capacity=capacity,
        text_grid=text_grid,
        native_unit=native_unit, return_pressure=True,
    )
    n_vectors = int(owner.nVectors)
    V = int(motor_concepts.shape[1])
    if V < n_vectors:
        motor_concepts = F.pad(motor_concepts, (0, 0, 0, 0, 0, n_vectors - V))
    elif V > n_vectors:
        motor_concepts = motor_concepts[:, :n_vectors]
    if self.sparse is not None:
        # One reading per lane on the synchronous field.
        motor_concepts = motor_concepts.sum(2, keepdim=True).clamp(0, 1)
    if selected is not None:
        def expand(x):
            return x.new_zeros(len(active), *x.shape[1:]).index_copy(0, selected, x)
        motor_concepts, stroke_where, pressure = map(expand, (motor_concepts, stroke_where, pressure))
    return motor_concepts.transpose(0, 1), stroke_where, pressure


def motor_stroke(self, owner, cognitive_state, *, encoded, count=None, capacity=1, acting=None,
                 text_grid=None, articulation=None):
    """Legacy (moved from MotorCortex.MotorNetwork.stroke 2026-12-21; nothing on the live path calls it).

    Render one motor brush stroke ``(percepts [B,1,A], activity
    [B,1,A], where [B,1,W])``, for the rows ``acting`` and for no
    other."""
    proposal = motor_propose(self, owner, cognitive_state, encoded=encoded, count=count,
                             capacity=capacity, text_grid=text_grid)
    from Salience import imagine
    down, = imagine(owner, (proposal[0],), present_only=(True,))
    return self.express(owner, down, proposal[1:], acting=acting, articulation=articulation)


def motor_layers():
    """Legacy (moved from MotorCortex.MotorNetwork.__init__ 2026-12-21; nothing on the live path calls it).

    The retired ``architecture.motorLayers`` setting: one or two dense
    Sigma-Pi stages in the motor network. ``MotorNetwork`` always builds
    :class:`MotorCortex.SparseMotor` and no dense stage, so the depth
    selected nothing."""
    depth = TheXMLConfig.get('architecture.motorLayers', default=1)
    if str(depth) not in ('1', '2'):
        raise ValueError('architecture.motorLayers must be 1 or 2')
    return int(depth)


def motor_dense_query(self, encoded):
    """Legacy (moved from MotorCortex.MotorNetwork._query 2026-12-21; nothing on the live path calls it).

    The dense reader's query and displacement, over ``self.stages`` (the
    stages ``motorLayers`` counted; the live list is empty). Reads the
    ``tail_scale`` / ``proprio_scale`` / ``stm_scale`` parameters, which
    stay registered on ``MotorNetwork`` for its checkpoint keys."""
    from BasicPercepts import WHERE_WIRES
    if self._cut_observation:
        encoded = encoded._replace(fields=encoded.fields.detach(), tail=encoded.tail.detach(),
                                   proprio=encoded.proprio.detach(), stm=encoded.stm.detach())
    stm = encoded.stm if self.shared_gradient else encoded.stm.detach()
    features = torch.cat((encoded.fields.to(self.select_bias),
                          encoded.tail.to(self.tail_scale) * self.tail_scale,
                          encoded.proprio.to(self.proprio_scale) * self.proprio_scale,
                          stm.to(self.stm_scale) * self.stm_scale), dim=-1)
    # The signed summaries include log masses and unbounded STM
    # projections. Map both polarities into the Pi membership domain.
    lanes = torch.stack((features, -features), dim=-2).sigmoid()
    for i, stage in enumerate(self.stages):
        value = stage(lanes)
        if i + 1 < len(self.stages):
            lanes = value.clamp(0., 1.)
    return value.split((self.query_width, WHERE_WIRES), dim=-1)
