"""Core layer primitives used by BasicModel.

This module mixes conventional neural-network utilities with a set of
custom reversible, ergodic, and memory-style layers.  Most higher-level
model construction happens in ``BasicModel.py``; this file provides the
building blocks and the update rules they share.
"""
from __future__ import annotations  # allow X | Y union syntax on Python 3.9

import os
import warnings
import collections
import numpy as np
import torch
import math
import random
import uuid
import weakref
import hashlib
import json
import copy
import functools
import torch.nn as nn
import torch.nn.functional as F
from itertools import chain
import torch.optim as optim
import time
from typing import Dict, List, NamedTuple, Optional, Tuple
from collections import namedtuple
from dataclasses import dataclass, replace
from contextlib import contextmanager
from Meaning import ConceptualMeaning, canonical_role_payload
from Thoughts import LevelledThoughtHistory, ThoughtProgress, ThoughtRecord
from Expectation import ExpectationBase

epsilon = 1e-7  # to avoid log(0)


# Slope cap of every atanh chart's GRADIENT (straight-through).  The exact
# chart ``atanh(x)`` has derivative ``1/(1-x^2)``: 5e6 at the 1e-7 clamp.
# Operands at +-1 are ordinary (a max-law unit code, a saturated fold), and a
# nested derivation over a long packed row compounded the derivative through
# the grammar's lift/lower folds into NaN parameters (2026-09-12, FineWeb
# packed rows, anomaly trace at ``SigmaLayer.compose``).  Beyond ``|x| =
# ATANH_SLOPE_CAP_AT`` the backward uses the tangent slope there (5.3 at
# 0.9); the forward value is unchanged (the clamp stays).
ATANH_SLOPE_CAP_AT = 0.9


class _BoundedAtanh(torch.autograd.Function):
    """Exact ``atanh(clamp(x))`` forward; backward slope capped at the
    tangent at ``ATANH_SLOPE_CAP_AT``.  A custom Function saves only ``x``
    (the straight-through form saved the surrogate's intermediates too:
    +17% peak memory on the production brick)."""

    @staticmethod
    def forward(ctx, x, eps, scale):
        ctx.save_for_backward(x)
        ctx.scale = float(scale)
        return torch.atanh(x.clamp(-1 + eps, 1 - eps)) * ctx.scale

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        x0 = ATANH_SLOPE_CAP_AT
        cap = 1.0 / (1.0 - x0 * x0)
        slope = (1.0 / (1.0 - x * x).clamp_min(1e-30)).clamp(max=cap)
        return grad * (slope * ctx.scale), None, None


class _BoundedLogMult(torch.autograd.Function):
    """Exact ``log((1+c)/(1-c))`` with ``c = clamp(x)`` forward (the pi
    chart, ``2*atanh``); backward slope capped at the tangent at ``x0``."""

    @staticmethod
    def forward(ctx, x, eps, x0):
        ctx.save_for_backward(x)
        ctx.x0 = float(x0)
        c = x.clamp(-1 + eps, 1 - eps)
        return torch.log((1 + c) / (1 - c))

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        cap = 2.0 / (1.0 - ctx.x0 * ctx.x0)
        slope = (2.0 / (1.0 - x * x).clamp_min(1e-30)).clamp(max=cap)
        return grad * slope, None, None


#: How a bound is kept, for the whole model (``architecture.clampWeights``,
#: ``architecture.clampActivations``), set once at its construction
#: (:func:`set_clamps`).
CLAMPS = {'weights': 'project', 'activations': 'inward'}
#: The bounded weights a step puts back in range under ``project``:
#: ``id(parameter) -> (weakref, lo, hi)``.
_BOUNDED = {}
_PROJECTION_HOOK = []


def set_clamps(weights, activations):
    """Set how weights (``forward`` | ``project``) and activations (``hard``
    | ``inward``) are kept within their bounds."""
    if weights not in ('forward', 'project') or activations not in ('hard', 'inward'):
        raise ValueError(f'clampWeights {weights!r} / clampActivations {activations!r}: '
                         'forward|project and hard|inward')
    CLAMPS.update(weights=weights, activations=activations)
    if weights == 'project' and not _PROJECTION_HOOK:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        _PROJECTION_HOOK.append(register_optimizer_step_post_hook(_project_bounded))


def bound_weights(parameter, lo=None, hi=None):
    """Declare ``parameter``'s range, ``lo`` to ``hi`` (None: unbounded; a
    callable: the bound as a tensor of the parameter's shape, read at each
    step); under ``project`` every step puts it back inside
    (:func:`_project_bounded`)."""
    import weakref
    _BOUNDED[id(parameter)] = (weakref.ref(parameter), lo, hi)
    if CLAMPS['weights'] == 'project' and not _PROJECTION_HOOK:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        _PROJECTION_HOOK.append(register_optimizer_step_post_hook(_project_bounded))


@torch.no_grad()
def _project_bounded(optimizer, args, kwargs):
    """After a step under ``project``: each bounded weight the optimizer moved
    is put back inside its range."""
    if CLAMPS['weights'] != 'project':
        return
    for group in optimizer.param_groups:
        for parameter in group['params']:
            held = _BOUNDED.get(id(parameter))
            if held is not None and held[0]() is parameter:
                lo, hi = (bound() if callable(bound) else bound for bound in held[1:])
                parameter.clamp_(lo, hi)


def weight_read(w, lo=None, hi=None):
    """A bounded weight as it is read. ``forward``: clamped here, the
    derivative passing at a bound and not beyond it. ``project``: as stored,
    the step keeping it in range (:func:`bound_weights`)."""
    if CLAMPS['weights'] == 'project':
        return w
    if lo is not None:
        w = torch.where(w >= lo, w, lo)
    if hi is not None:
        w = torch.where(w <= hi, w, hi)
    return w


class _InwardClamp(torch.autograd.Function):
    """``x.clamp(lo, hi)``; going back, a value inside passes its gradient
    and one at or beyond a bound passes it only where a descent step along
    it moves the value inward."""

    @staticmethod
    def forward(ctx, x, lo, hi):
        ctx.save_for_backward(x)
        ctx.lo, ctx.hi = lo, hi
        return x.clamp(lo, hi)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        lo = -math.inf if ctx.lo is None else ctx.lo
        hi = math.inf if ctx.hi is None else ctx.hi
        passes = ((x > lo) & (x < hi)) | ((x >= hi) & (grad > 0)) | ((x <= lo) & (grad < 0))
        return grad * passes, None, None


def clamp_activation(x, lo=None, hi=None):
    """An activation kept within ``lo`` to ``hi``: ``hard``, the clamp;
    ``inward``, the same value and the gradient of :class:`_InwardClamp`."""
    if CLAMPS['activations'] == 'inward' and torch.is_grad_enabled() and x.requires_grad:
        return _InwardClamp.apply(x, lo, hi)
    return x.clamp(lo, hi)


def bounded_atanh(x, eps=None, bounded=True):
    """``atanh(x.clamp(-1+eps, 1-eps))`` forward; backward with the slope
    capped at ``ATANH_SLOPE_CAP_AT`` when ``bounded`` (see the note above),
    the exact derivative otherwise.  The grammar's fold layers (the nested
    reduce ops) bound their backward; space-level and readout layers keep
    the exact chart (the cap under-converged the crisp XOR fits)."""
    eps = epsilon if eps is None else eps
    if not bounded:
        return torch.atanh(clamp_activation(x, -1 + eps, 1 - eps))
    return _BoundedAtanh.apply(x, float(eps), 1.0)


def assert_cube(value):
    """Identity maps consume finite membership coordinates, including rails."""
    torch._assert_async(
        (torch.isfinite(value) & (value >= 0) & (value <= 1)).all(),
        'identity map requires finite coordinates in [0, 1]')
    return value


def cube_chart(value, *, bounded=True):
    """The unit cube's centered atanh chart, with finite numerical rails.

    The existing atanh rail convention applies at entry only. No map result
    is clipped into the cube: cube_unchart maps its entire real domain there.
    Low precision inputs are charted in float32 so rails remain finite.
    """
    assert_cube(value)
    work = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    return bounded_atanh(2 * work - 1, bounded=bounded)


def cube_unchart(value):
    """Map chart coordinates into the cube by construction."""
    return assert_cube((torch.tanh(value) + 1) * .5)

def cube_translate(value, delta):
    """Translate a cube value through its chart, with exact zero-init identity.

    At numerical rails the finite chart moves to its interior. A zero
    translation returns the source exactly while retaining the chart's
    gradient for the initially neutral learned map.
    """
    delta = torch.as_tensor(delta, device=value.device, dtype=value.dtype)
    mapped = cube_unchart(cube_chart(value) + delta)
    neutral = value.detach() + (mapped - mapped.detach())
    return torch.where(delta == 0, neutral, mapped)


# Device used by all layers.
import util
from util import TheXMLConfig, TheDevice
from util import TheMessage
from What import LTMSlot, WhatQuestion, WhatSlotOperation


def _active_codebook_prototypes(codebook):
    """Return a Codebook's logically selectable prefix.

    Raw tensors and ordinary bases retain their full-table semantics.  The
    duck-typed call avoids a ``Spaces`` import cycle while letting fixed-shape
    Codebooks hide their inactive physical reserve from direct searches.
    """
    if codebook is None:
        return None
    active = getattr(codebook, "active_prototypes", None)
    if callable(active):
        return active()
    get_w = getattr(codebook, "getW", None)
    if callable(get_w):
        return get_w()
    return codebook if torch.is_tensor(codebook) else None


# ---------------------------------------------------------------------------
# Meronomy constants (MeronomySpec §3-§4; MeronomyPlan Stage 0).
#
# EPS_LOG is the log-floor near m = 0 for the membership folds: PiLayer2 /
# SigmaLayer2 run on memberships m in [0, 1] through log/exp, and m = 0
# (the bottom element, "nothing") is floored to EPS_LOG before the log so
# the fold stays finite while remaining within tolerance of the absorber
# laws. Distinct from the global ``epsilon`` (1e-7), which guards the
# legacy odds/atanh charts.
EPS_LOG = 1e-6

# Default upper clamp for the contractive diagonal (d >= 1) when
# ``stable=True`` on ContractiveInvertibleLinearLayer: in log-membership
# space "stable" means BOUNDED AMPLIFICATION of negative log-mass --
# the opposite regime of the legacy (eps, 1.0] clamp, which wanted
# non-expansion of |x| in the odds chart. Config-overridable; see
# ``meronomy_d_max_stable()``.
D_MAX_STABLE = 4.0


def meronomy_enabled():
    """Resolve the ``<architecture><meronomy>`` mode knob (off | on).

    The single meronomy option (MeronomyPlan §0): ``on`` binds the
    meronymic slots to the membership kernels and enables the interface
    factoring and the reference table. Default ``off`` — stages land
    dark; existing model XMLs are untouched until cutover. Accepts the
    bare element text (``<meronomy>on</meronomy>``) or the attributed
    form (text under ``"_"`` when attributes like ``dMaxStable`` are
    present).
    """
    try:
        raw = TheXMLConfig.get("architecture.meronomy", default=None)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    if isinstance(raw, dict):
        raw = raw.get("_", None)
    if raw is None:
        return False
    return str(raw).strip().lower() in ("on", "true", "1", "yes")


def meronomy_d_max_stable():
    """Resolve the stable-clamp upper bound for contractive diagonals.

    Reads ``<architecture><meronomy dMaxStable="...">`` from the XML
    config; falls back to the module default ``D_MAX_STABLE`` when the
    key is absent, unparsable, or no config is loaded.
    """
    try:
        raw = TheXMLConfig.get("architecture.meronomy.dMaxStable",
                               default=None)
    except (KeyError, TypeError, ValueError, AttributeError):
        return D_MAX_STABLE
    if raw is None:
        return D_MAX_STABLE
    try:
        return float(raw)
    except (TypeError, ValueError):
        return D_MAX_STABLE


class Lexicon(nn.Embedding):
    """Embedding table with projective unit-ball lookup.

    Default rows are clipped to ``||w|| <= 1`` and scored by the
    projective matmul form; ``ball=False`` keeps the legacy torus path.
    Geometry details live in ``doc/Lexicon.md`` and ``doc/Spaces.md``.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int,
                 *, ball: bool = True,
                 init: str = "uniform_ball",
                 padding_idx=None, **kwargs):
        """Initialize Lexicon; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(num_embeddings, embedding_dim,
                         padding_idx=padding_idx, **kwargs)
        # ``ball=True`` (default) selects the projective unit-ball
        # geometry. ``ball=False`` selects the LEGACY flat-torus
        # geometry. Callers select it explicitly with ``ball=False``.
        self.ball = bool(ball)
        if not self.ball:
            # LEGACY (torus): uniform draw on ``T^D = [-1, 1)^D``.
            with torch.no_grad():
                self.weight.copy_(
                    Lexicon.random(self.weight.shape,
                                   device=self.weight.device,
                                   dtype=self.weight.dtype))
        else:
            self.reset_unit_ball_parameters(init=init)

    # -- Unit-ball geometry --------------------------------------------------

    @torch.no_grad()
    def reset_unit_ball_parameters(self, init: str = "uniform_ball") -> None:
        """Initialize weights on the unit ball.

        ``init="uniform_ball"`` (default) draws directions uniformly on
        the sphere and radii with the volume-correct ``r ~ U(0,1)^(1/D)``
        so the resulting distribution is uniform on the closed unit ball.
        ``init="small_normal"`` uses a small-stddev Gaussian projected
        into the ball -- useful when downstream layers expect tight
        clusters near the origin at the start of training.
        """
        V, D = self.weight.shape
        if init == "uniform_ball":
            W = torch.randn_like(self.weight)
            W = W / W.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            radius = torch.rand(
                V, 1,
                device=self.weight.device,
                dtype=self.weight.dtype,
            ).pow(1.0 / max(D, 1))
            self.weight.copy_(radius * W)
        elif init == "small_normal":
            self.weight.normal_(mean=0.0, std=0.02)
            self.project_unit_ball_()
        else:
            raise ValueError(f"unknown init: {init}")

    @staticmethod
    def project_unit_ball(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        """Return ``x`` projected rowwise into the closed unit ball.

        Rows with ``||x|| <= 1`` are unchanged; rows outside are scaled
        to lie on the unit sphere.
        """
        norm = x.norm(dim=-1, keepdim=True).clamp_min(eps)
        scale = torch.clamp(1.0 / norm, max=1.0)
        return x * scale

    @torch.no_grad()
    def project_unit_ball_(self, eps: float = 1e-12) -> None:
        """In-place rowwise projection of the embedding matrix into the
        unit ball. Call after ``optimizer.step()``.
        """
        norm = self.weight.norm(dim=-1, keepdim=True).clamp_min(eps)
        scale = torch.clamp(1.0 / norm, max=1.0)
        self.weight.mul_(scale)

    @torch.no_grad()
    def lookup_index(self):
        """Return ``(W_index, W_norm2)`` for unit-ball matmul lookup.

        ``W_norm2`` should be refreshed after every optimizer step that
        changes the lexicon. The lookup is

            score = x @ W_index.T - 0.5 * W_norm2

        See ``l2_scores`` and ``topk_l2``.
        """
        W_index = self.weight.contiguous()
        W_norm2 = W_index.square().sum(dim=-1).contiguous()
        return W_index, W_norm2

    @staticmethod
    def l2_scores(x: torch.Tensor, W_index: torch.Tensor,
                  W_norm2: torch.Tensor) -> torch.Tensor:
        """Compute L2-equivalent lookup scores ``x @ W.T - 0.5 * ||W||^2``.

        Args:
            x: ``[..., D]`` query.
            W_index: ``[V, D]`` lexicon matrix.
            W_norm2: ``[V]`` precomputed squared row norms of ``W_index``.

        Returns:
            ``[..., V]`` similarity scores; larger is closer under L2.
        """
        if x.shape[-1] != W_index.shape[-1]:
            raise ValueError(
                f"x last dim {x.shape[-1]} must equal "
                f"W_index dim {W_index.shape[-1]}")
        return x @ W_index.T - 0.5 * W_norm2

    @staticmethod
    def topk_l2(x: torch.Tensor, W_index: torch.Tensor,
                W_norm2: torch.Tensor, k: int):
        """Exact top-k nearest rows under Euclidean L2 in the unit ball.

        Plain L2 (non-projective): ``w_i`` and ``-w_i`` are treated as
        distinct points. Use ``topk_rp`` for the projective form where
        antipodes are identified.

        Returns ``(indices, dist_sq, scores)`` each shape ``(..., k)``.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        V, D = W_index.shape
        k = min(k, V)
        original_shape = x.shape[:-1]
        x_flat = x.reshape(-1, D)

        x_norm2 = x_flat.square().sum(dim=-1, keepdim=True)
        scores_all = x_flat @ W_index.T - 0.5 * W_norm2.unsqueeze(0)
        scores, indices = torch.topk(scores_all, k=k, dim=-1, largest=True)

        selected_w_norm2 = W_norm2[indices]
        selected_ip = scores + 0.5 * selected_w_norm2
        dist_sq = x_norm2 + selected_w_norm2 - 2.0 * selected_ip

        out_shape = original_shape + (k,)
        return (
            indices.reshape(out_shape),
            dist_sq.reshape(out_shape),
            scores.reshape(out_shape),
        )

    # -- Projective unit-ball geometry (RP^D, default) -----------------------
    #
    # Distance:  d_RP^2(a, b) = min(||a-b||^2, ||a+b||^2)
    #                        = ||a||^2 + ||b||^2 - 2 |<a, b>|
    # Lookup:    score(x, w_i) = |<x, w_i>| - 0.5 * ||w_i||^2
    # Pode:      pode(a, b)         = (a + b) / 2     (midpoint, attractor)
    # W. pode:   wrapped_pode(a, b) = (a - b) / 2     (mid via -b, the
    #                                                  negation rep of b)
    # The projective distance is twice the smaller of |a - pode| and
    # |a - wrapped_pode|, which is the user-facing pode/wrapped-pode
    # framing.
    #
    # NOTE: the **antipode** of a single point p is the *furthest* point
    # from p in the manifold's topology -- SBOW's balancing repulsion
    # target. Unique on the flat torus (wrap(p + 1) per axis); on RP^D
    # not a unique point (orthogonal hyperplane). The wrapped pode is
    # the midpoint via -b, NOT the antipode of the regular pode.

    @staticmethod
    def rp_distance_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Projective squared distance ``min(||a-b||^2, ||a+b||^2)``.

        Reduces the last dim. Range ``[0, max(||a||, ||b||)^2 * 4]``;
        for unit-norm rows bounded above by ``2``.
        """
        inner_abs = (a * b).sum(dim=-1).abs()
        return (a.square().sum(dim=-1) + b.square().sum(dim=-1)
                - 2.0 * inner_abs)

    @staticmethod
    def rp_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Projective similarity, larger is closer. Negation of
        ``rp_distance_sq``; bounded above by 0 (when ``a = +/- b`` and
        ``||a|| == ||b||``).
        """
        return -Lexicon.rp_distance_sq(a, b)

    @staticmethod
    def rp_pode(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Pode of a pair: midpoint ``(a + b) / 2``.

        Equidistant from ``a`` and ``b`` along the regular Euclidean
        line segment. The projective distance from ``a`` to ``b`` is
        ``2 * min(||a - pode||, ||a - wrapped_pode||)``.
        """
        return 0.5 * (a + b)

    @staticmethod
    def rp_wrapped_pode(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Wrapped pode: midpoint via the **negation** of ``b``,
        ``(a - b) / 2``.

        On the projective unit ball this is the "go through the
        ``+/-`` quotient" alternative midpoint. For the SBOW pair-
        attraction gradient, comparing ``||a - pode||`` and
        ``||a - wrapped_pode||`` selects which negation representative
        of ``b`` the pair should converge through. (Despite the name,
        the wrapped pode is *not* the antipode of the regular pode --
        the antipode is the furthest point in the manifold and on
        ``RP^D`` is not a unique point.)
        """
        return 0.5 * (a - b)

    @staticmethod
    def rp_closer_rep(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Closer of ``b`` and ``-b`` to ``a``, picked per row.

        Returns ``sign(<a, b>) * b``; ties (``<a, b> == 0``) resolve to
        ``+b``. The "active negation representative" of ``b`` for
        projective gradient calculations: positive-pair attraction
        targets it, negative-pair repulsion pushes ``a`` away from it.
        Distinct from the **antipode** (the manifold's furthest point
        from ``a`` -- on ``RP^D`` an orthogonal hyperplane, not a
        single point).
        """
        sign = torch.sign((a * b).sum(dim=-1, keepdim=True))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        return sign * b

    @staticmethod
    def rp_scores(x: torch.Tensor, W_index: torch.Tensor,
                  W_norm2: torch.Tensor) -> torch.Tensor:
        """Projective lookup scores ``|<x, w>| - 0.5 * ||w||^2``.

        Argmax over V picks the same row as projective-distance
        argmin. One matmul + elementwise abs + bias subtract.
        """
        if x.shape[-1] != W_index.shape[-1]:
            raise ValueError(
                f"x last dim {x.shape[-1]} must equal "
                f"W_index dim {W_index.shape[-1]}")
        return (x @ W_index.T).abs() - 0.5 * W_norm2

    @staticmethod
    def topk_rp(x: torch.Tensor, W_index: torch.Tensor,
                W_norm2: torch.Tensor, k: int):
        """Exact top-k nearest rows under projective distance on the
        unit ball.

        Returns ``(indices, dist_sq, scores)`` each shape ``(..., k)``.
        ``dist_sq`` is the exact projective squared distance
        ``||x||^2 + ||w||^2 - 2|<x, w>|``.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        V, D = W_index.shape
        k = min(k, V)
        original_shape = x.shape[:-1]
        x_flat = x.reshape(-1, D)

        x_norm2 = x_flat.square().sum(dim=-1, keepdim=True)
        inner = x_flat @ W_index.T
        inner_abs_all = inner.abs()
        scores_all = inner_abs_all - 0.5 * W_norm2.unsqueeze(0)
        scores, indices = torch.topk(scores_all, k=k, dim=-1, largest=True)

        selected_w_norm2 = W_norm2[indices]
        selected_inner_abs = scores + 0.5 * selected_w_norm2
        dist_sq = x_norm2 + selected_w_norm2 - 2.0 * selected_inner_abs

        out_shape = original_shape + (k,)
        return (
            indices.reshape(out_shape),
            dist_sq.reshape(out_shape),
            scores.reshape(out_shape),
        )

    # -- Geometry-dispatching maintenance ------------------------------------

    @torch.no_grad()
    def normalize(self) -> None:
        """Re-project weights onto the active manifold.

        Ball geometry (``self.ball=True``, default): rowwise projection
        so ``||w_i|| <= 1``. LEGACY torus geometry (``self.ball=False``):
        wrap into ``[-1, 1)^D``. Idempotent in both cases.
        """
        if self.ball:
            self.project_unit_ball_()
        else:
            # LEGACY (torus): coordinatewise wrap into the canonical cell.
            self.weight.copy_(Lexicon.wrap(self.weight))

    # ========================================================================
    # LEGACY: torus geometry primitives ``T^D = [-1, 1)^D`` with wrapped MSE.
    # ========================================================================
    # The block below is the prior default geometry and is preserved only so
    # call sites that still reach for ``Lexicon.wrap`` / ``Lexicon.delta`` /
    # ``Lexicon.similarity`` / ``Lexicon.distance_sq`` / ``Lexicon.antipode``
    # / ``Lexicon.inner_distance`` / ``Lexicon.outer_distance`` /
    # ``Lexicon.random`` keep working unchanged during the transition to the
    # projective unit ball. New code MUST use the projective primitives
    # above (``rp_*``) or the geometry-dispatching ``normalize()``.
    #
    # Removal plan: when no in-tree call site references any of these names,
    # delete this entire block and the ``torus`` branch in ``__init__`` /
    # ``normalize``. There are no other entry points; the block is
    # self-contained.
    # ========================================================================

    @staticmethod
    def wrap(x: torch.Tensor) -> torch.Tensor:
        """LEGACY (torus). Bring ``x`` into ``[-1, 1)^D``. Idempotent.

        Differentiable almost everywhere; gradients flow as if wrap
        were the identity.
        """
        return torch.remainder(x + 1.0, 2.0) - 1.0

    @staticmethod
    def delta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """LEGACY (torus). Signed shortest-path per-axis displacement
        from ``a`` to ``b``; result in ``[-1, 1)``.
        """
        return Lexicon.wrap(b - a)

    @staticmethod
    def distance_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """LEGACY (torus). Mean squared per-axis wrap distance,
        reduces the last dim. Range ``[0, 1]``.
        """
        return Lexicon.delta(a, b).square().mean(dim=-1)

    @staticmethod
    def similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """LEGACY (torus). Wrapped-MSE similarity ``-distance_sq``;
        range ``[-1, 0]``, larger is closer.
        """
        return -Lexicon.distance_sq(a, b)

    @staticmethod
    def inner_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """LEGACY (torus). Per-axis short-way distance, range ``[0, 1]``."""
        return Lexicon.delta(a, b).abs()

    @staticmethod
    def outer_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """LEGACY (torus). Per-axis long-way distance, range ``[1, 2]``.
        ``inner + outer == 2`` per axis.
        """
        return 2.0 - Lexicon.inner_distance(a, b)

    @staticmethod
    def antipode(p: torch.Tensor) -> torch.Tensor:
        """LEGACY (torus). Per-axis ``+1 (mod 2)`` shift; the unique
        point at maximum torus distance from ``p``.
        """
        return Lexicon.wrap(p + 1.0)

    @staticmethod
    def random(shape, *, device=None, dtype=torch.float32) -> torch.Tensor:
        """LEGACY (torus). Uniform sample on ``T^D = [-1, 1)^D``.
        Initialization for a ``torus=True`` Lexicon.
        """
        return torch.empty(shape, device=device, dtype=dtype).uniform_(-1.0, 1.0)


@torch.no_grad()
def topk_rp_chunked(
    x: torch.Tensor,
    W_index: torch.Tensor,
    W_norm2: torch.Tensor,
    k: int,
    *,
    chunk_size: int = 131_072,
):
    """Exact chunked top-k nearest lookup under projective L2 in the unit ball.

    Avoids materializing a full ``(B, V)`` score matrix; scores in chunks of
    ``chunk_size`` lexicon rows and merges per-chunk top-k results. Score
    is ``|<x, w>| - 0.5 * ||w||^2`` (projective lookup); returned
    ``dist_sq`` is the exact projective squared distance
    ``||x||^2 + ||w||^2 - 2 |<x, w>|``.

    Args:
        x: ``[..., D]`` query.
        W_index: ``[V, D]`` lexicon matrix.
        W_norm2: ``[V]`` precomputed squared row norms of ``W_index``.
        k: number of nearest rows to return.
        chunk_size: rows of ``W_index`` to score per pass.

    Returns:
        ``(indices, dist_sq, scores)`` each shape ``(..., k)``.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    V, D = W_index.shape
    k = min(k, V)
    original_shape = x.shape[:-1]
    x_flat = x.reshape(-1, D)

    best_scores = None
    best_indices = None

    for start in range(0, V, chunk_size):
        end = min(start + chunk_size, V)
        Wc = W_index[start:end]
        Nc = W_norm2[start:end]

        scores_c = (x_flat @ Wc.T).abs() - 0.5 * Nc.unsqueeze(0)

        local_k = min(k, end - start)
        scores_k, indices_k = torch.topk(
            scores_c, k=local_k, dim=-1, largest=True)
        indices_k = indices_k + start

        if best_scores is None:
            best_scores = scores_k
            best_indices = indices_k
        else:
            merged_scores = torch.cat([best_scores, scores_k], dim=-1)
            merged_indices = torch.cat([best_indices, indices_k], dim=-1)
            best_scores, pos = torch.topk(
                merged_scores, k=k, dim=-1, largest=True)
            best_indices = merged_indices.gather(-1, pos)

    x_norm2 = x_flat.square().sum(dim=-1, keepdim=True)
    Wk_norm2 = W_norm2[best_indices]
    selected_inner_abs = best_scores + 0.5 * Wk_norm2
    dist_sq = x_norm2 + Wk_norm2 - 2.0 * selected_inner_abs

    out_shape = original_shape + (k,)
    return (
        best_indices.reshape(out_shape),
        dist_sq.reshape(out_shape),
        best_scores.reshape(out_shape),
    )


@torch.no_grad()
def topk_l2_chunked(
    x: torch.Tensor,
    W_index: torch.Tensor,
    W_norm2: torch.Tensor,
    k: int,
    *,
    chunk_size: int = 131_072,
):
    """Exact chunked top-k nearest lookup under plain (non-projective)
    Euclidean L2 in the unit ball.

    Avoids materializing a full ``(B, V)`` score matrix; instead scores
    in chunks of ``chunk_size`` lexicon rows and merges per-chunk
    top-k results. The final ``dist_sq`` is exact.

    Args:
        x: ``[..., D]`` query.
        W_index: ``[V, D]`` lexicon matrix.
        W_norm2: ``[V]`` precomputed squared row norms of ``W_index``.
        k: number of nearest rows to return.
        chunk_size: rows of ``W_index`` to score per pass.

    Returns:
        ``(indices, dist_sq, scores)`` each shape ``(..., k)``.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    V, D = W_index.shape
    k = min(k, V)
    original_shape = x.shape[:-1]
    x_flat = x.reshape(-1, D)

    best_scores = None
    best_indices = None

    for start in range(0, V, chunk_size):
        end = min(start + chunk_size, V)
        Wc = W_index[start:end]
        Nc = W_norm2[start:end]

        scores_c = x_flat @ Wc.T - 0.5 * Nc.unsqueeze(0)

        local_k = min(k, end - start)
        scores_k, indices_k = torch.topk(
            scores_c, k=local_k, dim=-1, largest=True)
        indices_k = indices_k + start

        if best_scores is None:
            best_scores = scores_k
            best_indices = indices_k
        else:
            merged_scores = torch.cat([best_scores, scores_k], dim=-1)
            merged_indices = torch.cat([best_indices, indices_k], dim=-1)
            best_scores, pos = torch.topk(
                merged_scores, k=k, dim=-1, largest=True)
            best_indices = merged_indices.gather(-1, pos)

    x_norm2 = x_flat.square().sum(dim=-1, keepdim=True)
    Wk_norm2 = W_norm2[best_indices]
    selected_ip = best_scores + 0.5 * Wk_norm2
    dist_sq = x_norm2 + Wk_norm2 - 2.0 * selected_ip

    out_shape = original_shape + (k,)
    return (
        best_indices.reshape(out_shape),
        dist_sq.reshape(out_shape),
        best_scores.reshape(out_shape),
    )


#region Layers


class Layer(nn.Module):
    """Base class for custom layers with optional symbol/object axis swapping.

    Composite layers should register their child layers in ``self.layers``
    so that the ergodic interface (set_sigma, observe_sigma, etc.) and
    paramUpdate are automatically forwarded to them.
    """
    def __init__(self, nInput, nOutput):
        """Initialize Layer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super(Layer, self).__init__()
        self.nInput       = nInput
        self.nOutput      = nOutput
        self.batch        = 0
        self.layers       = []  # child layers; populate in subclass __init__
        self.n_candidates = 0

    @staticmethod
    def random_start(shape, *, inputs=1, scale=None, device=None, dtype=None):
        """The start of a learned number: drawn from a normal of standard
        deviation ``scale``, by default ``architecture.sigmaStartScale`` over
        the square root of ``inputs`` (the inputs the unit reads), as an
        MLP's weights begin. Every weight that begins anew begins here: a
        Sigma's entry when it is made or when its index changes, and a
        position in the wiring space."""
        if scale is None:
            scale = float(TheXMLConfig.get('architecture.sigmaStartScale')) / math.sqrt(max(1, int(inputs)))
        # Scaled in place: one tensor of the shape, not two.
        return torch.randn(shape, device=device, dtype=dtype).mul_(float(scale))

    def freeze(self, learn=False):
        """Freeze all params (learn=False) or unfreeze them (learn=True)."""
        for param in self.parameters():
            param.requires_grad = not learn
    def getParameters(self):
        """Return optimizable parameters owned by this module."""
        params = [p for n, p in self.named_parameters()]
        return params

    # --- Ergodic interface: dispatched to self.layers automatically ---
    def paramUpdate(self):
        """In-place parameter update hook called once per training step."""
        for layer in self.layers:
            layer.paramUpdate()
    def set_sigma(self, sigma):
        """Set the exploration sigma scale on this module."""
        for layer in self.layers:
            layer.set_sigma(sigma)
    def observe_sigma(self):
        """Observe sigma.

        See class docstring for the operation contract.
        """
        for layer in self.layers:
            layer.observe_sigma()
    def sigma_to_ergodic(self):
        """Sigma to ergodic.

        See class docstring for the operation contract.
        """
        for layer in self.layers:
            layer.sigma_to_ergodic()

    def Start(self):
        """Per-sentence state reset. Cascades to child layers.

        Layers with per-call state (e.g. accumulating regularizer
        buffers) override this to clear that state. The default walks
        self.layers.
        """
        for layer in self.layers:
            if hasattr(layer, 'Start'):
                layer.Start()

    def End(self):
        """Per-batch teardown. Counterpart to Start().

        Cascades End() to child layers so any per-call scratch state
        cleared in Start() is also released at batch completion. The
        default walks self.layers; subclasses with additional per-call
        caches override to drop them.
        """
        for layer in self.layers:
            if hasattr(layer, 'End'):
                layer.End()

    def forward(self, x):
        """Identity pass-through (subclasses override)."""
        batch = x.shape[0]
        return x
    def reverse(self, y):
        """Identity pass-through (subclasses override)."""
        batch = y.shape[0]
        # For 3D tensors, nOutput matches the last dim (embedding), not dim 1 (sequence)
        if y.ndim == 3:
            assert y.shape[2] == self.nOutput
        else:
            assert y.shape[1] == self.nOutput
        return y

    # --- Implicit layer-resident candidate nodes (Pi / Sigma) ----------
    def _candidate_init_scale(self) -> float:
        return 0.25 / math.sqrt(max(1, int(self.nInput)))

    def enable_candidates(self, n_candidates: int = 8, *, device=None, dtype=None) -> None:
        """Enable ``n_candidates`` dense candidate rows living directly in this layer."""
        k = int(n_candidates)
        if k <= 0:
            raise ValueError("n_candidates must be positive")
        self.n_candidates = k
        if device is None or dtype is None:
            ref = next(self.parameters(), None)
            if ref is None:
                ref = next(self.buffers(), None)
            if ref is not None:
                device = ref.device if device is None else device
                dtype = ref.dtype if dtype is None else dtype
        if dtype is None:
            dtype = torch.float32
        w = torch.randn(k, int(self.nInput), device=device, dtype=dtype) * self._candidate_init_scale()
        self.candidate_weight = nn.Parameter(w)
        # Start a new readout at zero so existing sparse graphs retain
        # their response until the upper loss trains the new connections.
        self.candidate_gain = nn.Parameter(w.new_zeros(k))
        self.register_buffer(
            "_candidate_activity",
            torch.zeros(k, device=w.device, dtype=w.dtype),
            persistent=False,
        )

    def forward_candidates(self, x: torch.Tensor, *, competitive: bool = False) -> torch.Tensor:
        """Dense projection of ``x`` onto candidate rows inside the computation graph."""
        if not getattr(self, "n_candidates", 0) or getattr(self, "candidate_weight", None) is None:
            return x.new_zeros(*x.shape[:-1], 0)
        out = F.linear(x, self.candidate_weight.to(x))
        if competitive:
            winner = out.argmax(dim=-1, keepdim=True)
            win_mask = torch.zeros_like(out).scatter_(-1, winner, 1.0)
            out = out * win_mask
        if not torch.compiler.is_compiling():
            with torch.no_grad():
                reduce_dims = tuple(range(out.ndim - 1))
                act = out.detach().abs().mean(dim=reduce_dims) if reduce_dims else out.detach().abs()
                self._candidate_activity.mul_(0.875).add_(0.125 * act.to(self._candidate_activity))
        return out

    def candidate_rows(self, values, inputs):
        """Dense rows over a selected [input, ...] field, without padding it.

        Input addresses include the delayed block on a recurrent Sigma.
        Negative addresses are empty seats. Each lane is independent.
        """
        ids = torch.as_tensor(inputs, device=values.device, dtype=torch.long)
        valid = (ids >= 0) & (ids < self.nInput)
        weights = self.candidate_weight.index_select(1, ids.clamp(0, self.nInput - 1))
        weights = weights.to(values) * valid.to(values)
        return F.linear(values.movedim(0, -1), weights).movedim(-1, 0)

    def candidate_feedback(self, candidates, inputs):
        """Project temporary rows back through their own receptive fields."""
        ids = torch.as_tensor(inputs, device=candidates.device, dtype=torch.long)
        valid = (ids >= 0) & (ids < self.nInput)
        weights = self.candidate_weight.index_select(1, ids.clamp(0, self.nInput - 1))
        weights = weights.to(candidates) * valid.to(candidates)
        readout = candidates.movedim(0, -1) * self.candidate_gain.to(candidates)
        return F.linear(readout, weights.T).movedim(-1, 0)

    def candidate_l1_penalty(self):
        """Mean L1 magnitude of live candidate rows inside this layer, or ``None``."""
        if not getattr(self, "n_candidates", 0) or getattr(self, "candidate_weight", None) is None:
            return None
        return self.candidate_weight.abs().mean()

    def _existing_candidate_inputs(self, row: int) -> set[int]:
        return set()

    def _admit_candidate_entry(self, row: int, inp: int, val: float, *, optimizer=None):
        raise NotImplementedError(f"{type(self).__name__} must implement _admit_candidate_entry")

    @torch.no_grad()
    def _reset_candidate_slot(self, slot: int, *, optimizer=None) -> None:
        w = self.candidate_weight.data[slot]
        fresh = torch.randn(int(self.nInput), device=w.device, dtype=w.dtype) * self._candidate_init_scale()
        w.copy_(fresh)
        self._candidate_activity[slot] = 0.0
        self.candidate_gain[slot] = 0.
        if optimizer is not None:
            for value in optimizer.state.get(self.candidate_gain, {}).values():
                if torch.is_tensor(value) and value.shape == self.candidate_gain.shape:
                    value[slot].zero_()
        if optimizer is not None and self.candidate_weight in optimizer.state:
            st = optimizer.state[self.candidate_weight]
            for buf_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
                if buf_key in st and torch.is_tensor(st[buf_key]):
                    st[buf_key][slot].zero_()

    @torch.no_grad()
    def promote_candidates(
        self,
        target_rows,
        *,
        top_k: int = 4,
        min_concentration: float = 0.5,
        min_weight: float = 0.1,
        optimizer=None,
        return_slot: bool = False,
    ):
        """Promote positive concentrated candidate rows into sparse layer entries."""
        if not getattr(self, "n_candidates", 0) or getattr(self, "candidate_weight", None) is None:
            return []
        weights_det = self.candidate_weight.detach()
        if weights_det.numel() == 0 or float(weights_det.clamp_min(0.0).amax()) < float(min_weight):
            return []
        targets = iter(target_rows)
        promoted = []
        k = min(int(top_k), int(self.nInput))
        if k <= 0:
            return []
        eps = 2.0 ** -20
        for s in range(self.n_candidates):
            w = weights_det[s]
            pos_w = w.clamp_min(0.0)
            total = float(w.abs().sum())
            if total <= 0.0:
                continue
            top_vals, top_idx = torch.topk(pos_w, k)
            if float(top_vals[0]) < min_weight:
                continue
            if float(top_vals.sum()) / max(total, eps) < min_concentration:
                continue
            try:
                row = int(next(targets))
            except StopIteration:
                break
            existing = self._existing_candidate_inputs(row)
            added = []
            for inp, mag in zip(top_idx.tolist(), top_vals.tolist()):
                if mag < min_weight:
                    continue
                val = float(w[inp])
                if val < min_weight or int(inp) in existing:
                    continue
                entry = self._admit_candidate_entry(row, int(inp), val, optimizer=optimizer)
                if entry is None:
                    continue
                existing.add(int(inp))
                added.append(entry)
            if added:
                promoted.append((s, row, added) if return_slot else (row, added))
                self._reset_candidate_slot(s, optimizer=optimizer)
        return promoted

    def save_candidate_rows(self, destination, prefix, keep_vars):
        if self.n_candidates:
            for name in ('candidate_weight', 'candidate_gain'):
                parameter = getattr(self, name)
                destination[prefix + name] = parameter if keep_vars else parameter.detach()

    @torch.no_grad()
    def load_candidate_rows(self, state_dict, prefix):
        if self.n_candidates:
            for name in ('candidate_weight', 'candidate_gain'):
                if prefix + name in state_dict:
                    parameter = getattr(self, name)
                    saved = state_dict[prefix + name]
                    if parameter.shape != saved.shape:
                        raise ValueError('candidate checkpoint width mismatch')
                    parameter.copy_(saved)

    def _ensure_candidate_state_dict(self, state_dict, prefix: str):
        if self.n_candidates and prefix + "candidate_gain" not in state_dict:
            state_dict = dict(state_dict)
            state_dict[prefix + "candidate_gain"] = torch.zeros_like(self.candidate_gain)
        if (
            getattr(self, "n_candidates", 0)
            and getattr(self, "candidate_weight", None) is not None
            and prefix + "candidate_weight" not in state_dict
        ):
            state_dict = dict(state_dict)
            state_dict[prefix + "candidate_weight"] = self.candidate_weight.detach().clone()
        return state_dict


class SparsePositiveSVDLayer(Layer):
    """Shared sparse positive matrix with cached consolidation SVD and candidate pool.

    Stores at most ``max_k`` strictly non-negative entries per row (no ``common``,
    no pivots, exact zero off-support); full rows extend onto tied rows via
    ``tied_next`` without evicting live entries. A dense candidate pool competes
    winner-takes-step and promotes concentrated positive entries. Consolidation
    computes compact exact SVD factors over the occupied submatrix into static
    buffers; sentence reverse runs a single transposed SVD pass plus optional
    1-step differentiable Cauchy ``W^T`` refinement (or falls back to ``cgls_solve_free``
    when occupied rank exceeds ``max_svd_rank``).
    """

    EPS = 2.0 ** -20

    def __init__(self, nInput, nOutput, *, max_k=8, n_candidates=None,
                 max_svd_rank=512, rcond=2.0 ** -12, damp=2.0 ** -20,
                 cgls_steps=16, refine_step=True, tied_headroom=None, compact_svd=False):
        super().__init__(int(nInput), int(nOutput))
        if n_candidates is None:
            n_candidates = int(TheXMLConfig.get('architecture.candidateNodes', default=8))
        self.max_k = int(max_k)
        self.n_candidates = max(0, int(n_candidates))
        self.max_svd_rank = int(max_svd_rank)
        self.rcond = float(rcond)
        self.damp = float(damp)
        self.cgls_steps = int(cgls_steps)
        self.refine_step = bool(refine_step)
        self.compact_svd = bool(compact_svd)
        self._compact_svd_factors = None
        headroom = int(nOutput) if tied_headroom is None else int(tied_headroom)
        self.max_out = int(nOutput) + max(0, headroom)
        self.active_out = int(nOutput)
        self.svd_cap = min(self.nInput, self.max_out, self.max_svd_rank) if (self.nInput > 0 and self.max_out > 0) else 0

        self.register_buffer("indices", torch.full((self.max_out, self.max_k), -1, dtype=torch.long))
        self.register_buffer("mask", torch.zeros((self.max_out, self.max_k), dtype=torch.bool))
        self.register_buffer("tied_next", torch.full((self.max_out,), -1, dtype=torch.long))
        self.register_buffer("_active_out_buf", torch.tensor(self.active_out, dtype=torch.long))
        if self.compact_svd:
            self.register_buffer("svd_u", torch.zeros((0, 0), dtype=torch.float32))
            self.register_buffer("svd_s_inv", torch.zeros((0,), dtype=torch.float32))
            self.register_buffer("svd_vh", torch.zeros((0, 0), dtype=torch.float32))
        else:
            self.register_buffer("svd_u", torch.zeros((self.max_out, self.svd_cap), dtype=torch.float32))
            self.register_buffer("svd_s_inv", torch.zeros((self.svd_cap,), dtype=torch.float32))
            self.register_buffer("svd_vh", torch.zeros((self.svd_cap, self.nInput), dtype=torch.float32))
        self.register_buffer("_svd_active_buf", torch.tensor(False, dtype=torch.bool))
        self._svd_active = False

        self.raw_values = nn.Parameter(torch.zeros((self.max_out, self.max_k), dtype=torch.float32))
        if self.n_candidates > 0:
            self.enable_candidates(self.n_candidates, device=self.raw_values.device, dtype=self.raw_values.dtype)
        else:
            self.register_parameter("candidate_weight", None)
            self.register_buffer("_candidate_activity", torch.zeros(0, dtype=torch.float32), persistent=False)

    def weights(self):
        """Strictly non-negative masked weights ``[max_out, max_k]`` (STE clamp at 0)."""
        w = self.raw_values
        nonneg = w + (w.clamp_min(0.0) - w).detach()
        return torch.where(self.mask, nonneg.clamp_min(0.0), 0.0)

    def _safe_idx(self):
        return self.indices.clamp(0, max(0, self.nInput - 1))

    def forward_linear(self, x):
        """``O(max_out * max_k)`` Sigma forward ``x @ W^T`` -> ``[..., max_out]``."""
        w = self.weights().to(x)
        gathered = x[..., self._safe_idx()]
        return (gathered * w).sum(dim=-1)

    def adjoint_linear(self, y):
        """``O(max_out * max_k)`` Sigma adjoint ``y @ W`` -> ``[..., nInput]``."""
        w = self.weights().to(y)
        contrib = y.unsqueeze(-1) * w
        lead = y.shape[:-1]
        out = y.new_zeros(*lead, self.nInput)
        flat_idx = self._safe_idx().reshape(1, -1).expand(*([1] * len(lead)), -1)
        flat_idx = flat_idx.expand(*lead, -1).reshape(-1, self.max_out * self.max_k)
        flat_val = contrib.reshape(-1, self.max_out * self.max_k)
        return out.reshape(-1, self.nInput).scatter_add(1, flat_idx, flat_val).reshape(*lead, self.nInput)

    def forward_pi(self, memberships):
        """Monotone log-domain Pi forward ``exp(log(m) @ W^T)`` with zero absorber."""
        w = self.weights().to(memberships)
        safe_idx = self._safe_idx()
        gathered_m = memberships[..., safe_idx]
        logs = torch.log(gathered_m.clamp_min(self.EPS))
        weighted = (logs * w).sum(dim=-1)
        has_entry = self.mask.any(dim=-1)
        zero_hit = (self.mask & (gathered_m <= self.EPS)).any(dim=-1)
        return torch.where(has_entry & ~zero_hit, torch.exp(weighted.clamp_max(0.0)), 0.0)

    def forward(self, x, *, mode='sigma'):
        if mode == 'pi':
            return self.forward_pi(x)
        if mode == 'sigma':
            return self.forward_linear(x)
        raise ValueError(f"unknown SparsePositiveSVDLayer mode {mode!r}")

    def forward_candidates(self, x, *, competitive=True):
        """Dense candidate pool forward with winner-takes-step routing."""
        return super().forward_candidates(x, competitive=competitive)

    @torch.no_grad()
    def consolidate(self):
        """Refresh static SVD buffers from the compact occupied submatrix."""
        if not self.compact_svd:
            self.svd_u.zero_()
            self.svd_s_inv.zero_()
            self.svd_vh.zero_()
        occ_rows = self.mask.any(dim=-1).nonzero(as_tuple=False).flatten()
        occ_cols = self.indices[self.mask].unique(sorted=True)
        occ_cols = occ_cols[(occ_cols >= 0) & (occ_cols < self.nInput)]
        if len(occ_rows) == 0 or len(occ_cols) == 0:
            self._compact_svd_factors = None
            self._svd_active_buf.fill_(True)
            self._svd_active = True
            return
        sub_rank = min(len(occ_rows), len(occ_cols))
        if sub_rank > self.svd_cap:
            self._compact_svd_factors = None
            self._svd_active_buf.fill_(False)
            self._svd_active = False
            return
        w_full = self.weights()[:self.max_out]
        col_lookup = occ_cols.new_full((self.nInput + 1,), -1)
        col_lookup[occ_cols] = torch.arange(len(occ_cols), device=occ_cols.device)
        sub_w = w_full.new_zeros((len(occ_rows), len(occ_cols)))
        sub_mask = self.mask[occ_rows]
        sub_idx = self.indices[occ_rows]
        local_cols = torch.where(sub_mask, col_lookup[sub_idx.clamp(0, self.nInput)], 0)
        sub_vals = torch.where(sub_mask, w_full[occ_rows], 0.0)
        sub_w.scatter_add_(1, local_cols, sub_vals)
        u, s, vh = torch.linalg.svd(sub_w, full_matrices=False)
        cutoff = self.rcond * s[:1].clamp_min(1.0)
        s_inv = torch.where(s > cutoff, s / (s * s + self.damp * self.damp), 0.0)
        if self.compact_svd:
            self._compact_svd_factors = (
                occ_rows.detach(),
                occ_cols.detach(),
                u[:, :sub_rank].detach(),
                s_inv[:sub_rank].detach(),
                vh[:sub_rank, :].detach(),
            )
        else:
            self.svd_u[occ_rows, :sub_rank] = u[:, :sub_rank].to(self.svd_u)
            self.svd_s_inv[:sub_rank] = s_inv[:sub_rank].to(self.svd_s_inv)
            self.svd_vh[:sub_rank, occ_cols] = vh[:sub_rank, :].to(self.svd_vh)
        self._svd_active_buf.fill_(True)
        self._svd_active = True

    def reverse_linear(self, y, *, refine=None):
        """Single transposed SVD pass with optional 1-step Cauchy ``W^T`` refinement, or CGLS fallback."""
        use_refine = self.refine_step if refine is None else bool(refine)
        if y.shape[-1] < self.max_out:
            y = torch.cat((y, y.new_zeros(*y.shape[:-1], self.max_out - y.shape[-1])), dim=-1)
        if not self._svd_active:
            from SigmaPi4 import cgls_solve_free
            return cgls_solve_free(
                self.forward_linear,
                self.adjoint_linear,
                y,
                steps=self.cgls_steps,
                damping=self.damp,
                sum_dim=-1,
            )
        if self.compact_svd:
            if self._compact_svd_factors is None:
                x0 = y.new_zeros(*y.shape[:-1], self.nInput)
            else:
                occ_rows, occ_cols, u, s_inv, vh = self._compact_svd_factors
                y_occ = y.index_select(-1, occ_rows.to(y.device))
                x0_occ = ((y_occ @ u.to(y)) * s_inv.to(y)) @ vh.to(y)
                x0 = y.new_zeros(*y.shape[:-1], self.nInput)
                idx = occ_cols.to(y.device).reshape(*([1] * (x0_occ.ndim - 1)), -1).expand_as(x0_occ)
                x0 = x0.scatter_add(-1, idx, x0_occ)
        else:
            x0 = ((y @ self.svd_u.to(y)) * self.svd_s_inv.to(y)) @ self.svd_vh.to(y)
        if not use_refine:
            return x0
        res = y - self.forward_linear(x0)
        g = self.adjoint_linear(res)
        wg = self.forward_linear(g)
        denom = (wg * wg).sum(dim=-1, keepdim=True)
        num = (g * g).sum(dim=-1, keepdim=True)
        alpha = torch.where(denom > self.EPS, num / denom.clamp_min(self.EPS), 0.0)
        return x0 + alpha * g

    def reverse_pi(self, y, *, refine=None):
        """Log-domain Pi reverse via shared SVD core."""
        log_y = torch.where(y > self.EPS, torch.log(y.clamp_min(self.EPS)), 0.0)
        return torch.exp(self.reverse_linear(log_y, refine=refine))

    def tied_chain(self, row):
        """Return ``row`` followed by its linked tied extension rows."""
        chain = [int(row)]
        cur = int(self.tied_next[int(row)])
        while cur >= 0:
            chain.append(cur)
            cur = int(self.tied_next[cur])
        return chain

    @torch.no_grad()
    def admit(self, row, inp, weight):
        """Insert or update a non-negative entry; allocate a tied extension if full."""
        cur = int(row)
        inp = int(inp)
        val = max(0.0, float(weight))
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
                raise RuntimeError("SparsePositiveSVDLayer tied extension capacity exhausted")
            ext = self.active_out
            self.active_out += 1
            self._active_out_buf.fill_(self.active_out)
            self.tied_next[cur] = ext
            self.indices[ext, 0] = inp
            self.mask[ext, 0] = True
            self.raw_values.data[ext, 0] = val
            return ext, 0

    @torch.no_grad()
    def forget_zeroed(self, *, min_weight=2.0 ** -10):
        """Remove entries below ``min_weight`` and compact each row's slots."""
        removed = 0
        w = self.weights().detach()
        for r in range(self.active_out):
            kept = []
            for k in range(self.max_k):
                if self.mask[r, k]:
                    if float(w[r, k]) < min_weight:
                        removed += 1
                    else:
                        kept.append((int(self.indices[r, k]), float(self.raw_values.data[r, k])))
            self.mask[r].zero_()
            self.indices[r].fill_(-1)
            self.raw_values.data[r].zero_()
            for k, (inp, val) in enumerate(kept):
                self.indices[r, k] = inp
                self.mask[r, k] = True
                self.raw_values.data[r, k] = val
        return removed

    def _admit_candidate_entry(self, row: int, inp: int, val: float, *, optimizer=None):
        dest_row, slot = self.admit(row, inp, val)
        return (dest_row, slot, inp, val)

    @torch.no_grad()
    def promote_candidates(self, target_rows, *, optimizer=None, top_k=4,
                           min_concentration=0.5, min_weight=2.0 ** -3):
        """Promote positive concentrated candidates into sparse rows and reset only those candidate slots."""
        return super().promote_candidates(
            target_rows,
            optimizer=optimizer,
            top_k=top_k,
            min_concentration=min_concentration,
            min_weight=min_weight,
            return_slot=True,
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        state_dict = self._ensure_candidate_state_dict(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        self.active_out = int(self._active_out_buf.item())
        self._svd_active = bool(self._svd_active_buf.item())
class ErgodicLayer(Layer):
    """Layer base class that adapts its explore/exploit balance over training.

    Tracks **sigma** -- the running variance of the layer's gradient energy.
    Sigma drives scalar bias and var that broadcast over any weight shape:

        var  = sigma / (sigma + kappa)      exploration noise
        bias = 1 - var                      weight trust

    Low sigma (consistent gradient, found a minimum) -> high bias, low var.
    High sigma (unstable gradient) -> low bias, high var.

    Subclasses mix learned weights (scaled by ``bias``) with random noise
    (scaled by ``var``) in their forward passes:
        effective_weight = bias * W + var * noise

    External control via ``set_sigma(sigma)``:
        sigma=1: responsive exploration (low kappa)
        sigma=0: suppress exploration (high kappa, var ~= 0)

    ``ergodic=False`` (default): sigma tracking is still wired but
    sigma_to_ergodic / paramUpdate are no-ops, keeping bias=1, var=0.
    """
    def __init__(self, nInput, nOutput, ergodic=False):
        """Initialize ErgodicLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(nInput, nOutput)
        self.ergodic = ergodic

        # --- Scalar explore/exploit (broadcasts over any weight shape) -----
        # Start in pure-exploit mode; sigma_to_ergodic drives these after
        # the first gradient step.
        self.register_buffer('bias', torch.ones(1))
        self.register_buffer('var',  torch.zeros(1))

        # --- Scalar sigma: running gradient variance ----------------------
        self.register_buffer('sigma',      torch.zeros(1))
        self.register_buffer('sigma_mean', torch.zeros(1))
        self.register_buffer('sigma_step', torch.tensor(0))
        self.sigma_beta = 0.99
        self.sigma_kappa = 0.01

        self.dropoutRate = 0.0
        # Initialize in moderate exploration mode
        self.set_sigma(0.5)

    def getParameters(self):
        """Return learnable params (var/bias are buffers, not parameters)."""
        return list(self.parameters())

    def set_sigma(self, sigma):
        """Control exploration meta-parameters.

        sigma=1: encourage exploration (low kappa, responsive to gradient variance)
        sigma=0: suppress exploration (high kappa, var ~= 0)
        """
        if sigma == 0:
            self.sigma_kappa = 1e6
        else:
            self.sigma_kappa = 0.01 / sigma
            self.sigma_beta = 0.99

    @torch.no_grad()
    def observe_sigma(self):
        """Track gradient variance via Welford's algorithm.

        Aggregates mean squared gradient energy across all weight parameters
        into a single scalar, then updates the running mean and variance.
        """
        grad_energy = None
        for name, param in self.named_parameters():
            if param.grad is None or not param.requires_grad:
                continue
            if "noise" in name.lower():
                continue
            energy = param.grad.detach().pow(2).mean()
            grad_energy = energy if grad_energy is None else grad_energy + energy
        if grad_energy is None:
            return
        self.sigma_step += 1
        beta = self.sigma_beta
        delta = grad_energy - self.sigma_mean
        self.sigma_mean.add_((1 - beta) * delta)
        self.sigma.mul_(beta).add_((1 - beta) * delta * (grad_energy - self.sigma_mean))

    @torch.no_grad()
    def sigma_to_ergodic(self):
        """Update scalar bias and var from sigma (gradient variance)."""
        if not self.ergodic:
            return
        # One .item() call instead of two -- the value is reused below.
        # Each .item() is a GPU->CPU sync and runs once per backward step.
        step = self.sigma_step.item()
        if step == 0:
            return
        # Bias-corrected sigma estimate
        s = self.sigma / (1 - self.sigma_beta ** step)
        s = s.clamp(min=0)
        self.var.copy_((s / (s + self.sigma_kappa)).clamp(0, 0.95))
        self.bias.copy_((1.0 - self.var).clamp(min=0.05))

    def paramUpdate(self):
        """In-place parameter update hook called once per training step."""
        if not self.ergodic:
            return
        self.observe_sigma()
        self.sigma_to_ergodic()
class LinearLayer(ErgodicLayer):
    """Standard linear (affine) layer.

    Forward (ergodic):     y = x @ (bias*W + var*noise) [+ bias*biasWeight + var*biasNoise]
    Forward (non-ergodic): y = x @ W [+ b]

    ``bias`` and ``var`` come from the ErgodicLayer explore/exploit schedule.
    When ergodic=False (default), noise buffers are not allocated and forward
    uses the learned weights directly.
    """
    def __init__(self, nInput, nOutput, hasBias=True, naive=False, stable=False, ergodic=False):
        """Initialize LinearLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super(LinearLayer, self).__init__(nInput, nOutput, ergodic=ergodic)
        self.stable  = stable
        self.hasBias = hasBias
        if ergodic:
            self.W = nn.Parameter(torch.eye(self.nInput, self.nOutput))
        else:
            self.W = nn.Parameter((2 * torch.rand(self.nInput, self.nOutput) - 1) / self.nInput)
        if self.hasBias:
            self.biasWeight = nn.Parameter(torch.zeros(1, nOutput))
        if ergodic:
            self.register_buffer('noise', torch.randn(self.nInput, self.nOutput))
            if self.hasBias:
                self.register_buffer('biasNoise', torch.randn(1, nOutput))
        else:
            self.set_sigma(0)

    def resample_noise(self):
        """Draw fresh Gaussian noise matching W shape/device. No-op if not ergodic."""
        if self.ergodic:
            self.noise = torch.randn(self.W.shape, device=TheDevice.get(), dtype=self.W.dtype)
            if self.hasBias:
                self.biasNoise = torch.randn(
                    self.biasWeight.shape,
                    device=TheDevice.get(),
                    dtype=self.biasWeight.dtype,
                )

    def compute_W_current(self):
        """Effective W for outer-product use (respects ergodic noise if active)."""
        if self.ergodic:
            return self.bias * self.W + self.var * self.noise
        return self.W

    def forward(self, x):
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        if self.ergodic:
            self.resample_noise()
            W = self.bias * self.W + self.var * self.noise
        else:
            W = self.W
        output = x @ W
        return output
    def forwardBias(self, x):
        """Forward bias.

        See class docstring for the operation contract.
        """
        if self.hasBias:
            if self.ergodic:
                x = x + self.bias * self.biasWeight + self.var * self.biasNoise
            else:
                x = x + self.biasWeight
        return x

    def _effective_bias(self):
        """Bias for log-space use (unconstrained)."""
        if not self.hasBias:
            return 0
        if self.ergodic:
            return self.bias * self.biasWeight + self.var * self.biasNoise
        return self.biasWeight

    @staticmethod
    def test():
        """Self-test; verifies the round-trip / invariant."""
        nInput, nOutput = 3, 4
        layer = LinearLayer(nInput=nInput, nOutput=nOutput)
        input = torch.rand((1, nInput), device=TheDevice.get())
        output = layer(input)

        print(f"Input: {input}")
        print(f"After forward linear: {output}")
class NonNegativeLinearLayer(LinearLayer):
    """LinearLayer with entry-wise non-negative W via softplus.

    Applies softplus to the raw weight matrix so that all entries of the
    effective W are non-negative.  This preserves the monotonicity property
    of NonNegativeInvertibleLinearLayer without the LDU factorisation or
    invertibility machinery.

    Parameters are initialised so that softplus(raw) ~= 1.0 (near-identity
    scaling), matching the NonNegativeInvertibleLinearLayer convention.
    """

    def __init__(self, nInput, nOutput, hasBias=True, naive=False, stable=False, ergodic=False):
        """Initialize NonNegativeLinearLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(nInput, nOutput, hasBias=hasBias, naive=naive, stable=stable, ergodic=ergodic)
        with torch.no_grad():
            self.W.fill_(math.log(math.e - 1))  # softplus_inverse(1.0)

    def _get_W(self):
        """Effective weight matrix, non-negative by construction."""
        return nn.functional.softplus(self.W)

    def compute_W_current(self):
        """Compute w current.

        See class docstring for the operation contract.
        """
        if self.ergodic:
            return nn.functional.softplus(self.bias * self.W + self.var * self.noise)
        return self._get_W()

    def forward(self, x):
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        if self.ergodic:
            self.resample_noise()
            W = nn.functional.softplus(self.bias * self.W + self.var * self.noise)
        else:
            W = self._get_W()
        return x @ W

    def _effective_bias(self):
        """Bias constrained to non-negative via softplus, matching NonNegativeInvertibleLinearLayer."""
        if not self.hasBias:
            return 0
        if self.ergodic:
            raw = self.bias * self.biasWeight + self.var * self.biasNoise
            return F.softplus(raw)
        return F.softplus(self.biasWeight)

    def forwardBias(self, x):
        """Forward bias.

        See class docstring for the operation contract.
        """
        if self.hasBias:
            x = x + self._effective_bias()
        return x
def unit_triangular_inverse(T, *, upper=True):
    """Exact solve-free inverse of a unit triangular matrix ``[..., n, n]``.

    Uses the recursive 2x2 block identity
    ``[[A, C], [0, B]]^-1 = [[A^-1, -A^-1 C B^-1], [0, B^-1]]`` bottom-up over
    ``ceil(log2(n))`` batched GEMMs after padding to a power of two with an
    identity tail. Lower triangular matrices invert by transposing twice.
    """
    if not upper:
        return unit_triangular_inverse(T.transpose(-1, -2), upper=True).transpose(-1, -2)
    n = T.shape[-1]
    if n == 0:
        return T.clone()
    if n == 1:
        return torch.ones_like(T)
    m = 1 << (n - 1).bit_length()
    if m > n:
        pad = m - n
        lead = T.shape[:-2]
        top = torch.cat((T, T.new_zeros(*lead, n, pad)), dim=-1)
        bot_left = T.new_zeros(*lead, pad, n)
        bot_right = torch.eye(pad, dtype=T.dtype, device=T.device).expand(*lead, pad, pad)
        T_pad = torch.cat((top, torch.cat((bot_left, bot_right), dim=-1)), dim=-2)
    else:
        T_pad = T
    lead = T_pad.shape[:-2]
    if lead:
        T_flat = T_pad.reshape(-1, m, m)
        B = T_flat.shape[0]
        inv_diag = torch.ones((B, m, 1, 1), dtype=T.dtype, device=T.device)
        b = 1
        while b < m:
            g = m // (2 * b)
            A_inv = inv_diag[:, 0::2]
            B_inv = inv_diag[:, 1::2]
            diag_blocks = torch.diagonal(
                T_flat.reshape(B, g, 2 * b, g, 2 * b), dim1=1, dim2=3
            ).movedim(-1, 1)
            C = diag_blocks[:, :, :b, b:]
            C_inv = -(A_inv @ C @ B_inv)
            top_row = torch.cat((A_inv, C_inv), dim=-1)
            bot_row = torch.cat((torch.zeros_like(A_inv), B_inv), dim=-1)
            inv_diag = torch.cat((top_row, bot_row), dim=-2)
            b <<= 1
        return inv_diag[:, 0, :n, :n].reshape(*lead, n, n)
    inv_diag = torch.ones((m, 1, 1), dtype=T.dtype, device=T.device)
    b = 1
    while b < m:
        g = m // (2 * b)
        A_inv = inv_diag[0::2]
        B_inv = inv_diag[1::2]
        diag_blocks = torch.diagonal(
            T_pad.reshape(g, 2 * b, g, 2 * b), dim1=0, dim2=2
        ).movedim(-1, 0)
        C = diag_blocks[:, :b, b:]
        C_inv = -(A_inv @ C @ B_inv)
        top_row = torch.cat((A_inv, C_inv), dim=-1)
        bot_row = torch.cat((torch.zeros_like(A_inv), B_inv), dim=-1)
        inv_diag = torch.cat((top_row, bot_row), dim=-2)
        b <<= 1
    return inv_diag[0, :n, :n]


class InvertibleLinearLayer(ErgodicLayer):
    """Exactly-invertible linear layer factored as W = L @ D_embed @ U.

    L is unit-lower-triangular [nInput, nInput], D is diagonal [rank],
    U is unit-upper-triangular [nOutput, nOutput].  D_embed zero-pads D
    into [nInput, nOutput] for rectangular cases.

    Non-ergodic inverse is exact via triangular solves: W^-^1 = U^-^1 D^-^1 L^-^1.

    Ergodic mode injects noise into each factor before extracting the
    triangular structure, preserving the LDU form so the exact inverse is
    always available -- no approximation or SVD required:
        L_eff = I + strict_lower(raw_L + t * noise_raw_L)
        U_eff = I + strict_upper(raw_U + t * noise_raw_U)
        d_eff = b * d_effective + t * noise_d
        W_eff = L_eff @ D_eff_embed @ U_eff

    stable=True clamps d to [eps, 1] magnitude (sign preserved) via
    _d_effective(), keeping W well-conditioned and invertible.

    naive=False (default): sequential triangular solves, no W materialisation.
    naive=True: materialise W_eff as a dense matrix; reverse materialises the
    dense LDU inverse.
    """
    def __init__(self, nInput, nOutput, naive=False, ergodic=False,
                 hasBias=True, stable=False):
        """Initialize InvertibleLinearLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(nInput, nOutput, ergodic=ergodic)
        self.naive   = naive
        self.hasBias = hasBias
        self.stable  = stable
        self.rank    = min(nInput, nOutput)

        # LDU learned parameters
        self.raw_L = nn.Parameter(torch.zeros(nInput, nInput))
        self.d     = nn.Parameter(torch.ones(self.rank))
        self.raw_U = nn.Parameter(torch.zeros(nOutput, nOutput))
        if hasBias:
            self.biasWeight = nn.Parameter(torch.zeros(1, nOutput))
        if ergodic:
            # Factor-level noise: perturb each LDU factor independently
            self.register_buffer('noise_raw_L', torch.randn(nInput, nInput))
            self.register_buffer('noise_raw_U', torch.randn(nOutput, nOutput))
            self.register_buffer('noise_d',     torch.ones(self.rank))
            if hasBias:
                self.register_buffer('biasNoise', torch.randn(1, nOutput))

    # --- Factor helpers ---
    @staticmethod
    def _stable_diagonal(d):
        """Bound |d| away from zero, choosing the positive branch at zero.

        ``sign(d) * clamp(abs(d))`` leaves an exactly zero learned, gated,
        or noise-cancelled diagonal at zero because sign(0) == 0. That makes
        the supposedly invertible LDU singular. Both directions must use
        this same effective diagonal, including the ergodic path.
        """
        sign = torch.where(d < 0, -torch.ones_like(d), torch.ones_like(d))
        return sign * d.abs().clamp(epsilon, 1.0)

    def _L(self):
        """Unit-lower-triangular: strict lower of raw_L + I."""
        return torch.tril(self.raw_L, diagonal=-1) + torch.eye(
            self.nInput, device=self.raw_L.device, dtype=self.raw_L.dtype)

    def _U(self):
        """Unit-upper-triangular: strict upper of raw_U + I."""
        return torch.triu(self.raw_U, diagonal=1) + torch.eye(
            self.nOutput, device=self.raw_U.device, dtype=self.raw_U.dtype)

    def _d_effective(self):
        """Return d clamped to [eps, 1] magnitude with sign preserved when
        stable=True, else raw self.d.  Stability constraint lives here only.

        When a caller has stashed a per-call ``_current_gate`` (a ``[rank]``
        tensor of bounded multipliers, by convention in ``[-1, 1]`` via a
        tanh reparam owned by the caller -- see ChangeLayer / LowerLayer),
        d is multiplied by it before the stable-clamp so the existing
        clamp bounds the gated value. With ``gate=None`` (default), this
        is a no-op and the layer behaves identically to its un-gated
        baseline.
        """
        d = self.d
        gate = getattr(self, '_current_gate', None)
        if gate is not None:
            d = d * gate
        if self.stable:
            return self._stable_diagonal(d)
        return d

    def _d_effective_for_gate(self, gate):
        """Pure counterpart of ``_d_effective`` with an explicit gate."""
        d = self.d if gate is None else self.d * gate
        if self.stable:
            return self._stable_diagonal(d)
        return d

    def _D_embed(self):
        """Embed _d_effective() into [nInput, nOutput] rectangular diagonal."""
        d = self._d_effective()
        # ``D[i, i] = d[i]`` issued one MPS command per diagonal entry.  This
        # helper is on every structured grammar operator's hot path, so the
        # old Python loop created hundreds of tiny dispatches per sentence.
        # Build the rank-square diagonal in one tensor operation, then pad it
        # to the documented rectangular LDU shape.  Both routes have exactly
        # the same gradients and zero off-diagonal entries.
        # diag's backward returns a strided diagonal view. AOT's cond
        # backward cannot merge that with the unselected branch's dense
        # zero gradient. This identical diagonal construction reduces to a
        # contiguous vector gradient in both branches.
        square = torch.eye(self.rank, device=d.device, dtype=d.dtype) * d[None, :]
        return F.pad(
            square,
            (0, int(self.nOutput) - int(self.rank),
             0, int(self.nInput) - int(self.rank)))

    # --- Noise resampling ---
    def resample_noise(self):
        """Resample noise.

        See class docstring for the operation contract.
        """
        if not self.ergodic:
            return
        # Mask to the entries that survive tril/triu, then unit-normalise so
        # that var is the exact Frobenius norm of the perturbation regardless
        # of matrix size.
        n_L = torch.tril(torch.randn_like(self.noise_raw_L), diagonal=-1)
        self.noise_raw_L = n_L / (n_L.norm() + 1e-8)

        n_U = torch.triu(torch.randn_like(self.noise_raw_U), diagonal=1)
        self.noise_raw_U = n_U / (n_U.norm() + 1e-8)

        n_d = torch.randn_like(self.noise_d)
        self.noise_d = n_d / (n_d.norm() + 1e-8)

        if self.hasBias:
            n_b = torch.randn_like(self.biasNoise)
            self.biasNoise = n_b / (n_b.norm() + 1e-8)

    # --- Effective ergodic factors ---
    def _L_eff(self):
        """L_eff = I + strict_lower(raw_L + var * noise_raw_L).
        noise_raw_L is pre-masked to strict lower triangular and unit-normalised."""
        raw = self.raw_L + self.var * self.noise_raw_L
        return (torch.tril(raw, diagonal=-1)
                + torch.eye(self.nInput, device=raw.device, dtype=raw.dtype))

    def _U_eff(self):
        """U_eff = I + strict_upper(raw_U + var * noise_raw_U).
        noise_raw_U is pre-masked to strict upper triangular and unit-normalised."""
        raw = self.raw_U + self.var * self.noise_raw_U
        return (torch.triu(raw, diagonal=1)
                + torch.eye(self.nOutput, device=raw.device, dtype=raw.dtype))

    def _d_eff(self):
        """d_eff = bias * d_effective + var * noise_d.
        noise_d is unit-normalised so var is the exact L2 norm of the perturbation.
        When stable=True, clamp magnitude to [eps, 1] so W_inv never blows up."""
        d = self.bias * self._d_effective() + self.var * self.noise_d
        if self.stable:
            d = self._stable_diagonal(d)
        return d

    def _d_eff_for_gate(self, gate):
        d = (
            self.bias * self._d_effective_for_gate(gate)
            + self.var * self.noise_d)
        if self.stable:
            d = self._stable_diagonal(d)
        return d

    # --- W materialisation ---
    def compute_W(self):
        """W = L @ D_embed @ U.  Shape [nInput, nOutput]."""
        return self._L() @ self._D_embed() @ self._U()

    def compute_Winverse(self):
        """W^-^1 = U^-^1 @ D_embed^-^1 @ L^-^1.  Shape [nOutput, nInput].
        Uses _d_effective() so stable=True is automatically respected."""
        L = self._L()
        U = self._U()
        if self.naive:
            I_in  = torch.eye(self.nInput,  device=L.device, dtype=L.dtype)
            I_out = torch.eye(self.nOutput, device=U.device, dtype=U.dtype)
            L_inv = torch.linalg.solve_triangular(L, I_in,  upper=False, unitriangular=True)
            U_inv = torch.linalg.solve_triangular(U, I_out, upper=True,  unitriangular=True)
        else:
            L_inv = unit_triangular_inverse(L, upper=False)
            U_inv = unit_triangular_inverse(U, upper=True)
        d = self._d_effective()
        D_inv = F.pad(
            torch.diag(d.reciprocal()),
            (0, int(self.nInput) - int(self.rank),
             0, int(self.nOutput) - int(self.rank)))
        return U_inv @ D_inv @ L_inv

    def compute_W_current(self):
        """Materialise W using current ergodic factors if ergodic, else clean W."""
        if not self.ergodic:
            return self.compute_W()
        L = self._L_eff()
        d = self._d_eff()
        U = self._U_eff()
        D = torch.zeros(self.nInput, self.nOutput, device=d.device, dtype=d.dtype)
        for i in range(self.rank):
            D[i, i] = d[i]
        return L @ D @ U

    def compute_Winverse_current(self):
        """Exact inverse of compute_W_current(). Shape [nOutput, nInput]."""
        if not self.ergodic:
            return self.compute_Winverse()
        L = self._L_eff()
        d = self._d_eff()
        U = self._U_eff()
        if self.naive:
            I_in  = torch.eye(self.nInput,  device=L.device, dtype=L.dtype)
            I_out = torch.eye(self.nOutput, device=U.device, dtype=U.dtype)
            L_inv = torch.linalg.solve_triangular(L, I_in,  upper=False, unitriangular=True)
            U_inv = torch.linalg.solve_triangular(U, I_out, upper=True,  unitriangular=True)
        else:
            L_inv = unit_triangular_inverse(L, upper=False)
            U_inv = unit_triangular_inverse(U, upper=True)
        D_inv = F.pad(
            torch.diag(d.reciprocal()),
            (0, int(self.nInput) - int(self.rank),
             0, int(self.nOutput) - int(self.rank)))
        return U_inv @ D_inv @ L_inv

    # --- Parameterised sequential apply / solve ---
    def _apply_ldu(self, x, L, d, U):
        """Apply x @ L @ D_embed(d) @ U sequentially.  d is a [rank] vector.
        Supports arbitrary leading batch dimensions."""
        orig_shape = x.shape
        x = x.reshape(-1, orig_shape[-1])
        x = x @ L
        if self.nInput <= self.nOutput:
            scaled = x * d
            if self.nOutput > self.nInput:
                pad = torch.zeros(x.shape[0], self.nOutput - self.nInput,
                                  device=x.device, dtype=x.dtype)
                x = torch.cat([scaled, pad], dim=-1)
            else:
                x = scaled
        else:
            # rank == nOutput here (min(nInput,nOutput)), so no zero-pad needed
            x = x[..., :self.rank] * d
        x = x @ U
        out_shape = list(orig_shape); out_shape[-1] = self.nOutput
        return x.reshape(out_shape)

    def _solve_ldu(self, y, L, d, U):
        """Solve y @ (L D U) = x exactly via triangular inverses.  d is [rank].
        Supports arbitrary leading batch dimensions."""
        orig_shape = y.shape
        y = y.reshape(-1, orig_shape[-1])
        if self.naive:
            y = torch.linalg.solve_triangular(U.T, y.T, upper=False, unitriangular=True).T
        else:
            y = y @ unit_triangular_inverse(U, upper=True)
        if self.nInput <= self.nOutput:
            # rank == nInput here (min(nInput,nOutput)), so no zero-pad needed
            y = y[..., :self.rank] / d
        else:
            y = y / d
            pad = torch.zeros(y.shape[0], self.nInput - self.rank,
                              device=y.device, dtype=y.dtype)
            y = torch.cat([y, pad], dim=-1)
        if self.naive:
            y = torch.linalg.solve_triangular(L.T, y.T, upper=True, unitriangular=True).T
        else:
            y = y @ unit_triangular_inverse(L, upper=False)
        out_shape = list(orig_shape); out_shape[-1] = self.nInput
        return y.reshape(out_shape)

    def _apply_forward(self, x):
        """Non-ergodic sequential forward using clean L, d, U."""
        return self._apply_ldu(x, self._L(), self._d_effective(), self._U())

    def _solve_reverse(self, y):
        """Non-ergodic sequential reverse using clean L, d_effective, U."""
        return self._solve_ldu(y, self._L(), self._d_effective(), self._U())

    # --- Public matmul-free apply / solve --------------------------
    # ``compute_W_current`` / ``compute_Winverse_current`` materialise
    # the full ``[D, N]`` / ``[N, D]`` matrix; callers that only need
    # ``x @ W`` or ``y @ W^-1`` against a batched RHS pay an O(n^3)
    # build + an O(b*n^2) matmul.  These wrappers skip the build:
    # apply_W_current runs ``x @ L @ D_embed @ U`` directly via three
    # cheap matmuls; apply_Winverse_current runs two triangular solves
    # plus a diagonal divide -- total cost O(b*n^2).  No dense W or
    # W^-1 is ever materialised in either path, so transient memory
    # stays at O(b*n) for the intermediate states.

    def apply_W_current(self, x, gate=None):
        """Return ``x @ W_current`` without materialising W.

        Ergodic-aware: uses ``L_eff / d_eff / U_eff`` when
        ``self.ergodic`` is True, else the clean factors.  Matches
        the math of ``compute_W_current()`` but routes through the
        per-factor matmul chain so transient memory is ``O(b*n)``
        rather than ``O(n^2)``.
        """
        self._current_gate = gate
        try:
            if self.ergodic:
                return self._apply_ldu(
                    x, self._L_eff(), self._d_eff(), self._U_eff())
            return self._apply_forward(x)
        finally:
            self._current_gate = None

    def functional_Winverse(self, gate=None):
        """``W^-1`` ``[nOutput, nInput]`` from the current clean factors,
        without per-call module mutation (a ``while_loop`` body cannot stash
        ``_current_gate``); non-ergodic factors, ``gate`` through the
        diagonal like ``functional_forward``."""
        L = self._L()
        U = self._U()
        d = self._d_effective_for_gate(gate)
        if self.naive:
            I_in = torch.eye(self.nInput, device=L.device, dtype=L.dtype)
            I_out = torch.eye(self.nOutput, device=U.device, dtype=U.dtype)
            L_inv = torch.linalg.solve_triangular(L, I_in, upper=False, unitriangular=True)
            U_inv = torch.linalg.solve_triangular(U, I_out, upper=True, unitriangular=True)
        else:
            L_inv = unit_triangular_inverse(L, upper=False)
            U_inv = unit_triangular_inverse(U, upper=True)
        D_inv = F.pad(torch.diag(1.0 / d),
                      (0, int(self.nInput) - int(self.rank),
                       0, int(self.nOutput) - int(self.rank)))
        return U_inv @ D_inv @ L_inv

    def functional_reverse(self, y, gate=None, W_inv=None):
        """``y @ W^-1`` without module mutation (the tied inverse of
        ``functional_forward`` up to the bias, which the callers handle as
        their ``reverse`` does).  ``W_inv`` may be passed precomputed by
        ``functional_Winverse`` so a loop body does not rebuild (and its
        backward does not save) the ``[n, n]`` factors at every step."""
        if W_inv is None:
            W_inv = self.functional_Winverse(gate)
        out_shape = list(y.shape)
        out_shape[-1] = int(self.nInput)
        return (y.reshape(-1, int(self.nOutput)) @ W_inv).reshape(out_shape)

    def apply_Winverse_current(self, y, gate=None):
        """Return ``y @ Winverse_current`` without materialising W^-1.

        Ergodic-aware mirror of ``apply_W_current``: uses two
        triangular solves (``solve_triangular(L, ...)`` and
        ``solve_triangular(U, ...)``) on the RHS plus a diagonal
        divide.  Cost is ``O(b * n^2)`` and transient memory is
        ``O(b * n)``; the legacy ``y @ compute_Winverse_current()``
        path materialises ``L^-1`` / ``U^-1`` / ``D^-1`` (3 × ``O(n^2)``
        scratch) and chains two ``O(n^3)`` matmuls.
        """
        self._current_gate = gate
        try:
            if self.ergodic:
                return self._solve_ldu(
                    y, self._L_eff(), self._d_eff(), self._U_eff())
            return self._solve_reverse(y)
        finally:
            self._current_gate = None

    def functional_forward(self, x, gate=None):
        """Apply the current factors without per-call module mutation.

        Recurrent higher-order operators cannot stash ``_current_gate`` or
        resample noise on a captured module.  Their ungated path uses the
        already-current factors and returns the same numerical transform as
        ``forward(x)`` for non-ergodic layers.
        """
        L = self._L_eff() if self.ergodic else self._L()
        U = self._U_eff() if self.ergodic else self._U()
        d = (
            self._d_eff_for_gate(gate) if self.ergodic
            else self._d_effective_for_gate(gate))
        if self.naive:
            W = L @ F.pad(
                # Match _D_embed's dense conditional-backward layout.
                torch.eye(self.rank, device=d.device, dtype=d.dtype) * d[None, :],
                (0, int(self.nOutput) - int(self.rank),
                 0, int(self.nInput) - int(self.rank))) @ U
            orig_shape = x.shape
            out_shape = list(orig_shape)
            out_shape[-1] = self.nOutput
            y = (x.reshape(-1, self.nInput) @ W).reshape(out_shape)
        else:
            y = self._apply_ldu(x, L, d, U)
        return self.forwardBias(y)

    # --- Forward / Reverse ---
    def forward(self, x, gate=None):
        """Apply the LDU transform with optional ergodic noise injection.

        Ergodic (self.ergodic=True):
          Resamples noise at the start, then builds effective factors:
            L_eff = I + strict_lower(raw_L + t * noise_raw_L)
            U_eff = I + strict_upper(raw_U + t * noise_raw_U)
            d_eff = b * d_effective + t * noise_d
          naive=True: materialise W_eff = L_eff D_eff U_eff, dense matmul.
          naive=False: sequential triangular solves via _apply_ldu.
          Stored noise buffers remain unchanged after this call so that
          reverse() can reconstruct the identical factors exactly.

        Non-ergodic (self.ergodic=False):
          naive=True: materialise W = L D U, dense matmul.
          naive=False: sequential triangular solves.

        ``gate``: optional ``[rank]`` tensor multiplied into the diagonal
        ``d`` before the stable-clamp. Used by rule layers (ChangeLayer /
        LowerLayer) to select a low-rank slice of the operator. With
        ``gate=None`` (default), behavior is unchanged from the un-gated
        baseline.
        """
        if not self.ergodic:
            return self.functional_forward(x, gate=gate)
        self._current_gate = gate
        try:
            if self.ergodic:
                self.resample_noise()
            if self.naive:
                W = self.compute_W_current()
                orig_shape = x.shape
                out_shape = list(orig_shape); out_shape[-1] = self.nOutput
                y = (x.reshape(-1, self.nInput) @ W).reshape(out_shape)
            else:
                if self.ergodic:
                    y = self._apply_ldu(x, self._L_eff(), self._d_eff(), self._U_eff())
                else:
                    y = self._apply_forward(x)
            y = self.forwardBias(y)
            return y
        finally:
            self._current_gate = None
    def _effective_bias(self):
        """Bias value for external use (e.g. PiLayer logit mode)."""
        if not self.hasBias:
            return 0
        if self.ergodic:
            return self.bias * self.biasWeight + self.var * self.biasNoise
        return self.biasWeight

    def forwardBias(self, x):
        """Forward bias.

        See class docstring for the operation contract.
        """
        if self.hasBias:
            if self.ergodic:
                x = x + self.bias * self.biasWeight + self.var * self.biasNoise
            else:
                x = x + self.biasWeight
        return x
    def forwardBiasInterleaved(self, x):
        """Forward bias interleaved.

        See class docstring for the operation contract.
        """
        if self.hasBias:
            # [..., 2*S, nOut]: pairs along dim=-2, alternate +b/-b every row
            signs = x.new_ones(x.shape[-2], 1)
            signs[1::2, 0] = -1
            bWeight = signs * self.biasWeight
            if self.ergodic:
                bNoise = signs * self.biasNoise
                x = x + self.bias * bWeight + self.var * bNoise
            else:
                x = x + bWeight
        return x

    def reverseBias(self, y):
        """Reverse bias.

        See class docstring for the operation contract.
        """
        if self.hasBias:
            if self.ergodic:
                y = y - (self.bias * self.biasWeight + self.var * self.biasNoise)
            else:
                y = y - self.biasWeight
        return y

    def reverseBiasInterleaved(self, y):
        """Reverse bias interleaved.

        See class docstring for the operation contract.
        """
        if self.hasBias:
            # [..., 2*S, nOut]: pairs along dim=-2, alternate +b/-b every row
            signs = y.new_ones(y.shape[-2], 1)
            signs[1::2, 0] = -1
            bWeight = signs * self.biasWeight
            if self.ergodic:
                bNoise = signs * self.biasNoise
                y = y - (self.bias * bWeight + self.var * bNoise)
            else:
                y = y - bWeight
        return y
    def reverse(self, y, gate=None):
        """Invert the LDU transform.

        Ergodic (self.ergodic=True):
          Reconstructs L_eff, d_eff, U_eff from the noise buffers set during
          the preceding forward() call -- no new resampling is done until after
          the result is computed.
          naive=False: triangular solves (exact, no materialisation).
          naive=True: materialise the dense LDU inverse.
          Resamples noise at end so the layer is ready for the next forward().

        Non-ergodic (self.ergodic=False):
          naive=True: materialise W_inv = U_inv D_inv L_inv, dense matmul.
          naive=False: sequential triangular solves.

        ``gate``: same gate tensor that was passed to ``forward``. The
        gate enters via ``_d_effective`` (and the ergodic ``_d_eff``),
        which in turn drives both ``compute_W_current`` (forward) and
        ``compute_Winverse_current`` (reverse), so the inverse uses
        ``1/(d * gate)`` automatically -- no separate gate-aware-reverse
        code path. With ``gate=None``, behavior is unchanged.
        """
        self._current_gate = gate
        try:
            y = self.reverseBias(y)
            if self.naive:
                W_inv = self.compute_Winverse_current()
                orig_shape = y.shape
                out_shape = list(orig_shape); out_shape[-1] = self.nInput
                result = (y.reshape(-1, self.nOutput) @ W_inv).reshape(out_shape)
            else:
                if self.ergodic:
                    result = self._solve_ldu(y, self._L_eff(), self._d_eff(), self._U_eff())
                else:
                    result = self._solve_reverse(y)
            if self.ergodic:
                self.resample_noise()
            return result
        finally:
            self._current_gate = None

    @staticmethod
    def test():
        """Self-test; verifies the round-trip / invariant."""
        torch.manual_seed(42)
        device = TheDevice.get()
        nInput, nOutput = 7, 11

        # Non-ergodic roundtrip (expand)
        layer = InvertibleLinearLayer(nInput=nInput, nOutput=nOutput, hasBias=False)
        layer.set_sigma(0)
        x = torch.randn(5, nInput, device=device)
        y = layer.forward(x)
        x_rec = layer.reverse(y)
        err = torch.norm(x - x_rec) / torch.norm(x)
        assert err < 1e-4, f"roundtrip error: {err:.2e}"
        print(f"InvertibleLinearLayer roundtrip: err={err:.2e} OK")

        # With bias
        layer2 = InvertibleLinearLayer(nInput=nInput, nOutput=nOutput, hasBias=True)
        layer2.set_sigma(0)
        y2 = layer2.forward(x)
        x_rec2 = layer2.reverse(y2)
        err2 = torch.norm(x - x_rec2) / torch.norm(x)
        assert err2 < 1e-4, f"bias roundtrip error: {err2:.2e}"
        print(f"InvertibleLinearLayer bias roundtrip: err={err2:.2e} OK")

        # Square W @ W_inv = I
        layer3 = InvertibleLinearLayer(nInput=5, nOutput=5, hasBias=False)
        layer3.set_sigma(0)
        W = layer3.compute_W(); W_inv = layer3.compute_Winverse()
        id_err = torch.norm(W @ W_inv - torch.eye(5, device=W.device))
        assert id_err < 1e-4, f"W@W_inv identity err: {id_err:.2e}"
        print(f"InvertibleLinearLayer W@W_inv identity: err={id_err:.2e} OK")

        # Ergodic roundtrip (factor-level noise -> exact inverse)
        elayer = InvertibleLinearLayer(nInput=5, nOutput=5, ergodic=True, stable=True)
        with torch.no_grad():
            elayer.var.fill_(0.2)
            elayer.bias.fill_(0.8)
        x3 = torch.randn(4, 5, device=device)
        y3 = elayer.forward(x3)
        x_rec3 = elayer.reverse(y3)
        err3 = torch.norm(x3 - x_rec3) / torch.norm(x3)
        assert err3 < 1e-4, f"ergodic roundtrip error: {err3:.2e}"
        print(f"InvertibleLinearLayer ergodic roundtrip: err={err3:.2e} OK")

        print("All InvertibleLinearLayer tests passed!")


class LDUReadout(ErgodicLayer):
    """The forward LDU projection with only output-relevant factor entries.

    For rank r=min(nInput,nOutput), x @ L @ D_embed @ U is exactly
    (x @ L[:, :r] * d) @ U[:r, :]. The remaining factor entries cannot
    influence an output or its gradient. Keep these rectangular factors so
    a long generated surface does not allocate an input-width square matrix.
    This answer readout preserves every input coordinate; it is not an input
    reconstruction inverse. Existing inverse-capable layers keep their layout.
    """

    def __init__(self, nInput, nOutput, hasBias=True):
        super().__init__(nInput, nOutput, ergodic=False)
        self.rank = min(nInput, nOutput)
        self.hasBias = hasBias
        self.raw_L = nn.Parameter(torch.zeros(nInput, self.rank))
        self.d = nn.Parameter(torch.ones(self.rank))
        self.raw_U = nn.Parameter(torch.zeros(self.rank, nOutput))
        # A pole-only exclusion can leave an occupied, silent leading role.
        # A truncated identity would then hide every later role until training.
        # Fold the remaining input coordinates into the initial readout, with
        # unit-norm columns and no RNG consumption. Saved factors still load
        # verbatim; this only initializes a new answer reader.
        if self.rank and nInput > self.rank:
            rows = torch.arange(self.rank, nInput, device=self.raw_L.device)
            columns = rows.remainder(self.rank)
            with torch.no_grad():
                self.raw_L[rows, columns] = 1.
                counts = (nInput + self.rank - 1 - torch.arange(
                    self.rank, device=self.d.device)) // self.rank
                self.d.copy_(counts.to(self.d).rsqrt())
        if hasBias:
            self.biasWeight = nn.Parameter(torch.zeros(1, nOutput))
        self.register_buffer("_readout_format", torch.tensor(1, dtype=torch.int64))

    def forward(self, x):
        lower = torch.tril(self.raw_L, diagonal=-1) + torch.eye(
            self.nInput, self.rank, device=x.device, dtype=x.dtype)
        upper = torch.triu(self.raw_U, diagonal=1) + torch.eye(
            self.rank, self.nOutput, device=x.device, dtype=x.dtype)
        result = ((x @ lower) * self.d) @ upper
        return result + self.biasWeight if self.hasBias else result

    def reverse(self, y):
        raise NotImplementedError("LDUReadout is an output projection, not a reconstruction inverse")


class ConceptualCombine(Layer):
    r"""Square, exactly-invertible 2-STREAM conceptual bind (C-10).

    Asymmetric-vq plan sec.5 (rev. 2026-06-09; slot geometry corrected
    2026-06-10): a concept is the REVERSIBLE BIND of its perceptual form
    (PS) and symbolic form (WS). The two streams are stacked along the
    VECTOR axis -- ``N`` slots each, ``2N`` total -- and ONE cascade runs
    over the flattened ``2N * D`` slab (``16 * nDim`` for the production
    parallel config: ``2^14`` exactly, zero pad), so the bind mixes ACROSS
    slots, not merely within each position. Wraps an
    :class:`InvertibleLinearLayer` (the dense LDU, ``full`` / ``last``) or
    the base :class:`GrammarLayer` butterfly cascade (``butterfly``)::

        CS_t = ILL_t( stack[ PS_t ; WS_t ] )        # forward bind
        [ PS_t ; WS_t ] = ILL_t^{-1}( CS_t )        # exact reverse

    with ``PS_t, WS_t`` of shape ``[..., N, D]`` (the FULL muxed event
    width: the where/when band PARTICIPATES in the bind, option B -- the
    spec's ``16 * nDim`` arithmetic is the event width, ``nDim`` being the
    config event width). ``CS_t`` is the
    WHOLE mixed bind, flattened (``[..., M]``, ``M = next_pow2(2N*D)``);
    the PS / WS VIEWS are its slot-halves -- ``views(CS)[0] ==``
    vectors ``0..N-1``, ``views(CS)[1] ==`` vectors ``N..2N-1`` -- exactly
    the row-windows a Phase-5/6 ``.active`` index view can express. There
    is NO augment and NO carrier/augment split. This retires the 3-stream
    design's pathologies at the source (doc/plans/2026-06-09-asymmetric-
    vq-symbolic-ws.md sec.5):

      * **contraction gone** -- nothing is shed to an augment; the carrier
        holds the full bind, so there is no rank bottleneck and no
        per-stage scale collapse (the old design read the carrier from the
        ps-slot only -- 1/3 rank -- bleeding 2/3 to the augment per stage);
      * **exact inversion, no augment threading** -- the layer is a true
        bijection on its operating width, so ``CS -> (PS, WS)`` is exact by
        construction; the whole augment-pairing reverse is deleted
        (``reverse_dropped`` retired with it);
      * **right semantics** -- the mix of the three alphas is ABSORBED into
        the learned weights; the carrier is the bind, not a slice.

    The bind is kept PURELY LINEAR: a saturating squash inside the combine
    would break exact inversion; PS/WS arrive already bounded (codebook /
    fold), norm-carried through the layer (the +-1 OPERATING RANGE is an
    input contract, not a tanh).

    The span is selected by the global ``<sigmaPi>`` knob via
    :meth:`Spaces.Space.sigma_pi_mode` (``last`` | ``butterfly`` | ``full``),
    matching the PS.Pi / WS.Sigma construction in Spaces.py so behaviour is
    consistent across the codebase:

      * ``full``      -- ONE dense LDU over the whole ``[..., 2D]`` slab
                         (the wide<->deep invertible bridge).
      * ``last``      -- per-slot square fold over the last dim; for this
                         per-position bind the slot IS the ``2D`` content
                         vector, so it is the same single dense LDU as
                         ``full`` (no cross-position flatten).
      * ``butterfly`` -- the O(M log M) cross-element 2x2-LDU cascade over a
                         POWER-OF-TWO width ``M = next_pow2(2D)``. The base
                         GrammarLayer cascade is PURELY LINEAR: each node is a
                         bare 2x2 LDU pair op (:meth:`GrammarLayer.
                         _butterfly_pair_forward` /
                         :meth:`GrammarLayer._butterfly_pair_reverse`), whose
                         closed-form per-node inverse (sign-flip on the
                         off-diagonals + reciprocals on the diagonals) makes
                         the cascade an exact bijection on ``R^M`` -- there is
                         no pi (atanh/tanh) fold. (PiLayer / SigmaLayer inject
                         that nonlinearity via their ``forward`` / ``reverse``
                         overrides, which the BARE GrammarLayer here never
                         calls; ``_butterfly_pair_op`` in SigmaLayer is dead
                         code on this path.) Sizing the layer at ``M`` (so the
                         layer's ``N == M_total == M``) is what makes the
                         round-trip exact: nothing is zero-padded or stripped,
                         so the per-node bijection covers every coordinate the
                         cascade writes into.

    Unlike PiLayer/SigmaLayer this combine is a PLAIN invertible linear map
    (no multiplicative log-domain fold): the conceptual carrier is a linear
    mixture, so the dense path uses ``InvertibleLinearLayer`` directly and the
    butterfly path uses the bare linear cascade.

    Shape conventions (both paths): arbitrary leading batch dims ``[..., D]``
    per stream. ``ConceptualCombine`` itself flattens all leading dims to a
    single batch dim before calling the wrapped layer and restores them on the
    outputs, so the butterfly path no longer relies on GrammarLayer's own
    multi-dim flatten (which would mix the wrong axes for ``[B, T, D]``).

    This is a self-contained layer; wiring into the Models forward path is a
    later task.
    """

    def __init__(self, content_dim, n_vectors=1, naive=False,
                 sigma_pi_mode="full", hasBias=True, ergodic=False,
                 n_streams=2, nonlinear=False):
        """Build the per-stage square 2-stream slot bind.

        Args:
            content_dim: ``D`` -- the per-vector width: the FULL muxed
                event width (``cs.muxedSize`` == the config ``nDim``), so
                the where/when band participates in the bind (option B).
            n_vectors: ``N`` -- the per-stream slot count. The streams
                stack to ``2N`` vectors and the wrapped layer is square
                over ``M = next_pow2(2 * N * D)`` (``== 2ND`` when that is
                a power of two -- the production 16*1024 = 2^14 case).
            naive: forwarded to ``InvertibleLinearLayer`` (dense path only);
                ``naive=False`` routes reverse through the exact structured
                ``_solve_ldu`` (the design's required path -- do NOT use
                ``naive=True`` / pinv).
            sigma_pi_mode: the global ``<sigmaPi>`` span; one of
                ``last`` | ``butterfly`` | ``full`` (legacy ``<butterfly>``
                boolean accepted). Normalised via ``Space.sigma_pi_mode``.
            hasBias: forwarded to the dense ``InvertibleLinearLayer``. The
                butterfly cascade is bias-free by construction.
            ergodic: forwarded to the dense ``InvertibleLinearLayer`` (noise
                injection preserving the exact LDU inverse). Ignored by the
                butterfly path (the base cascade has no ergodic mode).
        """
        D = int(content_dim)
        Nv = int(n_vectors)
        if D < 1 or Nv < 1:
            raise ValueError(
                f"ConceptualCombine: content_dim and n_vectors must be "
                f">= 1; got D={D}, N={Nv}")
        S = int(n_streams)
        if S < 2:
            raise ValueError(
                f"ConceptualCombine: n_streams must be >= 2; got {S}")
        N = S * Nv * D
        super().__init__(N, N)
        self.content_dim = D
        self.n_vectors = Nv
        self.n_streams = S
        # nonlinear: saturate the bound concept onto the unit ball (+-1) with a
        # tanh fold (forward) + atanh (reverse). The linear bind alone is a GLM
        # over the per-stream inputs and cannot represent a non-separable
        # function (e.g. XOR); the tanh at concept formation supplies the joint
        # nonlinearity, and atanh keeps the map an exact bijection.
        self.nonlinear = bool(nonlinear)
        self.combine_dim = N  # flattened S*N*D stack [stream0-slots ; stream1 ; ...]

        # Normalise the <sigmaPi> span the same way the spaces do; a lazy
        # import keeps Layers.py free of a Spaces import cycle (Spaces
        # imports Layers). Fall back to the documented enum if Spaces is
        # unavailable at construction time.
        try:
            from Spaces import Space
            mode = Space.sigma_pi_mode(sigma_pi_mode)
        except Exception:
            if isinstance(sigma_pi_mode, bool):
                mode = "butterfly" if sigma_pi_mode else "last"
            elif sigma_pi_mode is None:
                mode = "last"
            else:
                v = str(sigma_pi_mode).strip().lower()
                if v in ("last", "butterfly", "full"):
                    mode = v
                elif v in ("true", "1"):
                    mode = "butterfly"
                elif v in ("false", "0", ""):
                    mode = "last"
                else:
                    raise ValueError(
                        "ConceptualCombine: sigma_pi_mode must be "
                        f"last|butterfly|full; got {sigma_pi_mode!r}")
        self.sigma_pi_mode = mode

        if mode == "butterfly":
            # Cross-element linear 2x2-LDU cascade over the WHOLE flattened
            # 2N*D stack -- the bind mixes across slots, the same
            # cross-position reach PS.sigma / WS.pi get from their
            # flattened cascades. The base GrammarLayer cascade is
            # plain-linear and exactly invertible (closed-form per-node
            # inverse); no pi (atanh/tanh) fold.
            #
            # CRITICAL: size the cascade at M = next power of two >= 2N*D,
            # NOT at 2N*D. The GrammarLayer butterfly cascade structurally
            # runs over next_pow2(N) and, if N is not itself a power of
            # two, _butterfly_flatten zero-pads up to that width while
            # _butterfly_unflatten strips back down to N -- discarding the
            # coords the cascade wrote into the padded tail, which the
            # zero-re-padding reverse cannot recover (round-trip error at
            # non-identity weights). By constructing the layer with
            # N == M (a power of two) the layer's N == M_total == M, so
            # NOTHING is padded or stripped and the cascade is an exact
            # bijection on the full R^M. ConceptualCombine owns the
            # 2ND->M zero-pad (forward) and the M->2ND read-back (reverse)
            # itself. For the production parallel config (N=8, D=1024)
            # M == 16384 == 2^14 exactly: zero pad, zero waste.
            M = 1 << ((N - 1).bit_length())  # next pow2 >= 2ND
            self.combine_padded = M          # cascade operating width
            self.layer = GrammarLayer(M, M, butterfly=True, N=M)
        else:
            # "full" and "last": a single dense LDU over the whole
            # flattened 2N*D stack (per-position and flattened coincide
            # once the stack is flattened), so both map to one
            # InvertibleLinearLayer. Square, no padding. Practical only
            # at small test widths -- production uses butterfly.
            self.combine_padded = N
            self.layer = InvertibleLinearLayer(
                N, N, naive=naive, ergodic=ergodic,
                hasBias=hasBias, stable=True)
        # The carrier IS the full bind: the layer's operating width.
        self.carrier_dim = self.combine_padded
        self.layers.append(self.layer)
        # The CORPUS CALLOSUM (Alec, 2026-06-10): when CS glues the bind's
        # two views for operation (until OutputSpace accepts both views as
        # two subspaces), the halves are literally STACKED along the vector
        # axis (2N vectors) and glued by a learned [2N, N] matrix over the
        # SLOT axis (channel-preserving). Initialised to AVERAGING
        # (0.5 * [I_N ; I_N]) so the glue starts as the balanced mix of the
        # two hemispheres and learns its own routing from there. Tiny
        # parameter cost (2N*N scalars; 128 for the production 16x8).
        _cal = torch.zeros(S * Nv, Nv)
        _eye = torch.eye(Nv)
        for _s in range(S):                       # averaging init: (1/S) I per stream
            _cal[_s * Nv:(_s + 1) * Nv, :] = (1.0 / S) * _eye
        self.callosum = nn.Parameter(_cal)

    def _combine(self, *streams):
        """Stack the ``n_streams`` ``[..., N, D]`` streams along the VECTOR axis
        into ``[..., S*N, D]`` (order: stream 0, 1, ...; the 2-stream case is
        ``[ps-slots ; ws-slots]``)."""
        return torch.cat(streams, dim=-2)

    def _split_streams(self, x):
        """Split ``[..., S*N, D]`` into ``n_streams`` slices each ``[..., N, D]``
        (2-stream case returns ``(ps, ws)``)."""
        Nv = self.n_vectors
        return tuple(x[..., s * Nv:(s + 1) * Nv, :]
                     for s in range(self.n_streams))

    def views(self, carrier):
        """The PS / WS views of a bind: its slot-halves.

        ``carrier`` is the ``[..., M]`` flat bind ``forward`` returned.
        Returns ``(ps_view, ws_view)``, each ``[..., N, D]`` -- vectors
        ``0..N-1`` and ``N..2N-1`` of the STORED mix (the row-windows a
        Phase-5/6 ``.active`` index view expresses; NOT the inverse's
        halves, so a consumer of the views keeps the bind in its gradient
        path).
        """
        leading = tuple(carrier.shape[:-1])
        body = carrier[..., :self.combine_dim].reshape(
            *leading, self.n_streams * self.n_vectors, self.content_dim)
        return tuple(v.contiguous() for v in self._split_streams(body))

    def glue(self, carrier):
        """The corpus-callosum glue: the STACKED views reduced to N vectors.

        Reads the bind's ``[..., 2N, D]`` stack (both views, literally
        stacked) and applies the learned ``[2N, N]`` callosum over the
        slot axis: ``out[..., n, :] = sum_k callosum[k, n] *
        stack[..., k, :]``. Channel-preserving; init = averaging the two
        hemispheres. This is the head-facing N-vector operation event
        until OutputSpace accepts both views directly.
        """
        leading = tuple(carrier.shape[:-1])
        stack = carrier[..., :self.combine_dim].reshape(
            *leading, self.n_streams * self.n_vectors, self.content_dim)
        # [..., S*N, D] x [S*N, N] -> [..., N, D] over the slot axis.
        glued = torch.einsum("...kd,kn->...nd", stack, self.callosum)
        return glued.contiguous()

    @staticmethod
    def _flatten_leading(x):
        """Flatten all leading dims to a single batch dim.

        ``[..., W] -> ([B', W], leading_shape)`` where ``B'`` is the
        product of the leading dims. The combine owns this flatten (rather
        than delegating to GrammarLayer's multi-dim flatten, which would
        mix the wrong axes for ``[B, T, D]`` inputs) so the wrapped layer
        always sees a clean ``[B', W]`` matrix.
        """
        leading = tuple(x.shape[:-1])
        return x.reshape(-1, x.shape[-1]), leading

    def forward(self, *streams):
        """The bind: ``CS = layer(flatten(stack[stream0 ; stream1 ; ...]))``.

        Stacks the ``n_streams`` ``[..., N, D]`` streams along the vector axis
        into ``[..., S*N, D]``, flattens the trailing ``(S*N, D)`` into ``S*N*D``
        (and all leading dims to a single batch dim), zero-pads
        ``S*N*D -> M`` (the operating width; empty for the production
        ``16*1024 = 2^14`` case), applies the wrapped invertible layer, and
        restores the leading dims.

        Returns the FULL ``[..., M]`` flat carrier ``CS`` -- the whole
        mixed bind. There is no augment: the carrier and the bind are the
        same tensor, which is what makes :meth:`reverse` an exact inversion
        with nothing threaded alongside. Use :meth:`views` for the
        ``[..., N, D]`` PS / WS slot-half windows.
        """
        x = self._combine(*streams)                # [..., S*N, D]
        leading = tuple(x.shape[:-2])
        flat = x.reshape(-1, self.combine_dim)     # [B', S*N*D]
        if self.combine_padded > self.combine_dim:
            pad = flat.new_zeros(
                flat.shape[0], self.combine_padded - self.combine_dim)
            flat = torch.cat([flat, pad], dim=-1)  # [B', M]
        out = self.layer.forward(flat)             # [B', M]
        if self.nonlinear:
            # Concepts live on the unit ball (+-1): saturate the bind.
            # ``reverse`` applies atanh so the map stays an exact bijection.
            out = torch.tanh(out)
        # A5 fullgraph fix (kept from the 3-stream design): force a
        # materialised, non-aliasing output so no view of a padded
        # intermediate escapes the forward (AOT autograd's output-alias
        # epilogue chokes on views whose recorded base width differs from
        # the runtime base).
        return out.contiguous().reshape(*leading, self.carrier_dim)

    def reverse(self, carrier):
        """Exact reverse: ``[ps ; ws] = layer^{-1}(CS)``.

        Flattens leading dims, applies the layer's exact structured inverse
        (dense ``naive=False`` -> ``_solve_ldu``; butterfly -> the per-node
        closed-form pair reverse), reads back the first ``2N*D`` coords
        (the ``M - 2N*D`` tail is the recovered zero-pad, ~0), un-flattens
        to ``[..., 2N, D]``, and splits into ``(ps, ws)`` each
        ``[..., N, D]``. Exact to the solve / cascade tolerance -- by
        construction, with NOTHING threaded: the carrier IS the whole bind.
        """
        flat, leading = self._flatten_leading(carrier)  # [B', M]
        if self.nonlinear:
            # Invert the forward tanh: atanh(tanh(z)) == z. Clamp just inside
            # (-1, 1) so saturated coords don't map to +-inf (matches the
            # forward tanh().clamp() contract used elsewhere).
            flat = bounded_atanh(flat, 1e-6, bounded=False)
        x = self.layer.reverse(flat)                    # [B', M]
        body = x[..., :self.combine_dim].reshape(
            *leading, self.n_streams * self.n_vectors, self.content_dim)
        return tuple(v.contiguous() for v in self._split_streams(body))


class NonNegativeInvertibleLinearLayer(InvertibleLinearLayer):
    """InvertibleLinearLayer whose W = L @ D @ U is entry-wise non-negative.

    Applies softplus to off-diagonal entries of L and U, and to the
    diagonal d, so that all factors are non-negative.  Since the product
    of non-negative matrices is non-negative, W >= 0 by construction.

    The exact LDU inverse (triangular solves) is still available -- the
    inverse of a non-negative W is not itself non-negative, but that's
    fine since only the forward W needs the constraint.

    Parameters are initialised so that softplus(raw) starts near the
    identity: raw_L, raw_U off-diagonals at -5 (softplus(-5) ~ 0.007),
    d at softplus_inverse(1) ~ 0.541.
    """

    def __init__(self, nInput, nOutput, naive=False, ergodic=False,
                 hasBias=True, stable=False):
        """Initialize NonNegativeInvertibleLinearLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(nInput, nOutput, naive=naive, ergodic=ergodic,
                         hasBias=hasBias, stable=stable)
        # Re-initialise so softplus(raw) gives near-identity W.
        with torch.no_grad():
            # softplus(-5) ~ 0.007 ~= 0 for off-diagonals
            self.raw_L.fill_(-5.0)
            self.raw_U.fill_(-5.0)
            # softplus(0.5414) ~ 1.0 for diagonal
            self.d.fill_(math.log(math.e - 1))  # softplus_inverse(1.0)

    # --- Non-negative factor helpers ---
    def _L(self):
        """Unit-lower-triangular with non-negative off-diagonals."""
        off = torch.tril(nn.functional.softplus(self.raw_L), diagonal=-1)
        return off + torch.eye(self.nInput, device=self.raw_L.device, dtype=self.raw_L.dtype)

    def _U(self):
        """Unit-upper-triangular with non-negative off-diagonals."""
        off = torch.triu(nn.functional.softplus(self.raw_U), diagonal=1)
        return off + torch.eye(self.nOutput, device=self.raw_U.device, dtype=self.raw_U.dtype)

    def _d_effective(self):
        """Strictly positive diagonal via softplus."""
        d = nn.functional.softplus(self.d)
        gate = getattr(self, '_current_gate', None)
        if gate is not None:
            d = d * gate
        if self.stable:
            d = d.clamp(epsilon, 1.0)
        return d

    def _d_effective_for_gate(self, gate):
        d = nn.functional.softplus(self.d)
        if gate is not None:
            d = d * gate
        if self.stable:
            d = d.clamp(epsilon, 1.0)
        return d

    # --- Ergodic overrides ---
    def _L_eff(self):
        """Ergodic L with non-negative off-diagonals."""
        raw = self.raw_L + self.var * self.noise_raw_L
        off = torch.tril(nn.functional.softplus(raw), diagonal=-1)
        return off + torch.eye(self.nInput, device=raw.device, dtype=raw.dtype)

    def _U_eff(self):
        """Ergodic U with non-negative off-diagonals."""
        raw = self.raw_U + self.var * self.noise_raw_U
        off = torch.triu(nn.functional.softplus(raw), diagonal=1)
        return off + torch.eye(self.nOutput, device=raw.device, dtype=raw.dtype)

    def _d_eff(self):
        """Ergodic d, strictly positive via softplus."""
        d_base = nn.functional.softplus(self.d)
        d = self.bias * d_base + self.var * self.noise_d
        d = nn.functional.softplus(d)  # ensure positive after noise
        gate = getattr(self, '_current_gate', None)
        if gate is not None:
            d = d * gate
        if self.stable:
            d = d.clamp(epsilon, 1.0)
        return d

    def _d_eff_for_gate(self, gate):
        d_base = nn.functional.softplus(self.d)
        d = self.bias * d_base + self.var * self.noise_d
        d = nn.functional.softplus(d)
        if gate is not None:
            d = d * gate
        if self.stable:
            d = d.clamp(epsilon, 1.0)
        return d


    # _effective_bias, forwardBias, reverseBias inherited from
    # InvertibleLinearLayer -- no constraint needed with symmetric
    # log domain (-inf, +inf).


class ContractiveInvertibleLinearLayer(NonNegativeInvertibleLinearLayer):
    r"""Non-negative LDU layer under the meronymic weight law
    (MeronomySpec §4; MeronomyPlan Stage 1).

    A NEW class beside :class:`NonNegativeInvertibleLinearLayer`, not a
    modification of it -- legacy layers and checkpoints are untouched.
    All constraints hold BY CONSTRUCTION (softplus reparametrization),
    at init and after arbitrary optimizer steps (spec §10.10):

        diag(W)    >= 1   d = 1 + softplus(raw); init raw = -5 => d ~ 1
        offdiag(W) >= 0   softplus-LDU as in the parent
        b          <= 0   b = -softplus(raw); init raw = -5 => b ~ 0

    Applied to log-memberships (log m <= 0, PiLayer2), contraction is a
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


# =====================================================================
# SurfaceSchema -- universal surface-realization templates (UG = shared
# templates). doc/plans/2026-05-30-subsymbolic-analyzer-terminal-emitter
# .md ("Absorb / Emit / Swap codification"). Each operator declares one
# of five templates describing how its surface marker and operand order
# describe operand order and marker slots. Actual spellings are surface
# grammar leaves; the retired analyzer's per-operator spelling registry
# has no role in realization. Two operators "share one template" when they reference the
# same singleton -- conjunction / disjunction / isEqual are surface-
# indiscriminable and all use T2, discriminated by the slot-0 operator
# vector rather than by distinct schemas.
# =====================================================================
class SurfaceSchema:
    """One universal surface-realization template (T1-T5).

    Fields:
      template_id      'T1'..'T5'.
      name             human-readable template name.
      arity            operand count the template realizes (1 or 2).
      has_marker       True iff the template carries a learned marker slot.
      marker_position  where the marker sits: 'PRE' / 'INFIX' / 'SUF' /
                       'CIRCUM' / 'LEARNED' (position itself learned) /
                       'NONE'.
      order_mode       how operand order is realized: 'TRIVIAL' (unary),
                       'FREE' ({id,swap} either, unrecorded), 'MARKED'
                       ({id,swap} recorded), 'ELISION' (one survives, the
                       other absorbed).
      selects_op       True iff the marker may select which operator fires
                       (e.g. and / or / copula share one INFIX schema).

    Equality is by ``template_id`` so equal templates compare equal even
    if not the same object; the canonical templates below are singletons,
    so ``is`` also holds for operators that share a template.
    """

    __slots__ = ('template_id', 'name', 'arity', 'has_marker',
                 'marker_position', 'order_mode', 'selects_op')

    def __init__(self, template_id, name, arity, has_marker,
                 marker_position, order_mode, selects_op=False):
        """Store the template fields; see class docstring."""
        self.template_id = template_id
        self.name = name
        self.arity = int(arity)
        self.has_marker = bool(has_marker)
        self.marker_position = marker_position
        self.order_mode = order_mode
        self.selects_op = bool(selects_op)

    def __eq__(self, other):
        return (isinstance(other, SurfaceSchema)
                and other.template_id == self.template_id)

    def __hash__(self):
        return hash(self.template_id)

    def __repr__(self):
        return (f"SurfaceSchema({self.template_id} {self.name} "
                f"arity={self.arity} marker={self.has_marker} "
                f"order={self.order_mode})")


# The five universal templates. T4 (bare juxtapose) is the default base
# schema (GrammarLayer.surface_schema) so any operator round-trips by bare
# concatenation even before a marker is learned.
T1_UNARY_AFFIX = SurfaceSchema(
    'T1', 'UNARY_AFFIX', 1, True, 'LEARNED', 'TRIVIAL')
T2_BINARY_INFIX = SurfaceSchema(
    'T2', 'BINARY_INFIX', 2, True, 'INFIX', 'FREE', selects_op=True)
T3_BINARY_DIRECTIONAL = SurfaceSchema(
    'T3', 'BINARY_DIRECTIONAL', 2, True, 'LEARNED', 'MARKED')
T4_BINARY_JUXTAPOSE = SurfaceSchema(
    'T4', 'BINARY_JUXTAPOSE', 2, False, 'NONE', 'MARKED')
T5_BINARY_ELISION = SurfaceSchema(
    'T5', 'BINARY_ELISION', 2, False, 'NONE', 'ELISION')


class GrammarLayer(Layer):
    """Base class for layers that implement grammar rule operators.

    A GrammarLayer wraps a tensor kernel as a proper Layer with a
    known arity, invertibility flag, and canonical rule_name. The
    Grammar's ``rule_probability`` lookup uses ``rule_name`` to gate
    the layer's contribution in the bottom-up forward path; the
    SyntacticLayer dispatches the layer top-down by the same name.

    Note (2026-04-30): ``PiLayer`` / ``SigmaLayer`` inherit directly
    from GrammarLayer so the parameterized fold layers ARE Grammar
    layers, not wrapped by separate IntersectionLayer / UnionLayer
    adapters. The wrappers remain for
    back-compat but are no longer the only path to attach a rule_name
    to a parameterized fold.

    ``Ops`` itself is in the process of being demoted to a private
    math-kernel namespace; new operators should derive from
    GrammarLayer rather than adding methods to Ops. See module-level
    docstring for the migration direction.

    Class attributes (override in subclasses):
        rule_name:   canonical operator name as it appears in grammar
                     bodies (e.g. "not", "intersection", "union").
        arity:       1 for unary, 2 for binary.
        invertible:  True if reverse() recovers the input exactly.
        lossy:       True if forward() loses information (no exact
                     reverse possible).
        space_role:        which space the operator runs in:
                       'S' -- symbols (default; most ops live here)
                       'C' -- concepts (intersection / union)
                       'P' -- percepts (rare)
                     Used by the chart and per-space SyntacticLayer
                     to gate which rules can fire in which space.
        reads_activation: True iff the op consumes the bivector
                     activation ``[..., 2]`` from
                     ``subspace.materialize(mode='activation')``
                     rather than the muxed event tensor. The
                     per-space dispatcher consults this flag to
                     pick the right read source. Default False
                     (muxed event read via ``materialize()``).
    """
    rule_name        = ""
    arity            = 1
    invertible       = False
    lossy            = False
    # The stores the operator reads and writes where it is, bound by the
    # language space (``OperatorStores``); none until then.
    stores           = None
    # Its place among its kind's rules of the grammar, set with the stores.
    menu_place       = None
    space_role             = 'SS'
    reads_activation = False

    # Computation and grammatical roles are declarations, independent of the
    # spelling used to register or rename a rule.
    # Pure structural kernels write the selected serial carrier; their
    # generation face emits percepts under the walk's work meter. These are
    # one declaration, narrowed by the face, never extra effects at runtime.
    effect_reads = ('percept', 'knowing', 'symbolic', 'serial', 'priming', 'budget')
    effect_writes = ('serial', 'percept', 'budget')
    footprint_reads = ('form', 'meaning', 'poles')
    footprint_writes = ('form', 'meaning')
    field_eligible = False
    case_head_role = 0
    inverse_kind = None
    clause_form = None
    head_role = 0
    relation_kind = None
    scope_transparent = False
    polarity_effect = None
    same_reference_idempotent = False
    predicate_identity = None
    meaning_layout = None
    percept_band = None

    def content_operand(self, value):
        """Percept coordinates are positions, not cube membership evidence."""
        if self.percept_band is None or value.shape[-1] != self.percept_band[2]:
            return value
        start,end,_ = self.percept_band
        return torch.cat((value[...,:start],torch.zeros_like(value[...,start:end]),value[...,end:]),-1)
    meaning_rule = None
    meaning_head_role = 0
    meaning_inverse = False
    determiner_mode = None
    order_delta = 0
    reference_modes = ()
    thought_predicate_identity = None
    substrate = False
    mandatory = False

    def compose_extend(self, *operands, context=None):
        from Extension import compose
        return compose(self, operands, context)

    def generate_extend(self, parent, *operands, context=None):
        from Extension import generate
        return generate(self, parent, operands, context)

    def compose_blocks(self, kernel, *operands, counts=None, action_context=None, whole=None, **kwargs):
        """Compose meaning; carry the leaf-weighted form centroid alongside it."""
        layout = self.meaning_layout
        if layout is None or operands[0].shape[-1] != layout[1]:
            return kernel(*operands, **kwargs)
        form_width, _ = layout
        from MeaningKernels import centroid
        if whole is not None:
            from FormCentroids import pad_whole
            whole = pad_whole(whole, form_width)
        form = centroid(tuple(value[..., :form_width] for value in operands), counts, whole=whole)
        meanings = tuple(value[..., form_width:] for value in operands)
        from MeaningCodes import compose
        if self.meaning_rule is not None:
            meaning = compose(self.meaning_rule, *meanings)
        elif callable(getattr(self, 'compose_case_meaning', None)):
            meaning = self.compose_case_meaning(*meanings, view=kwargs.get('case_view'))
        elif getattr(self, 'meaning_action', None) is not None:
            context = {} if action_context is None or self.rule_name == 'modifier' else dict(action_context)
            if context.get('object_value') is not None:
                context['object_value'] = context['object_value'][..., form_width:]
            meaning = self.meaning_action(meanings[0], meanings[1], **context)
        elif getattr(self, 'meaning_basis', None) is not None:
            # Its OBJECT reference carries the basis source. The phrase's
            # gain remains the verb's meaning, without an extra LaneKernel.
            meaning = meanings[0]
        elif getattr(self, 'meaning_kernel', None) is not None:
            head = self.meaning_head_role
            meaning = self.meaning_kernel(meanings[head], None if len(meanings) == 1 else meanings[1-head],
                                          inverse=self.meaning_inverse)
        else:
            meaning = meanings[self.meaning_head_role]
        return assert_cube(torch.cat((form, meaning), -1))

    def reverse_blocks(self, parent, reference, *, counts=(1, 1), reference_right=True,
                       action_context=None, whole=None):
        """Undo a meaning kernel given its context and split the form centroid."""
        from MeaningKernels import split_centroid
        form_width, _ = self.meaning_layout
        if whole is not None:
            from FormCentroids import pad_whole
            whole = pad_whole(whole, form_width)
        if getattr(self, 'meaning_action', None) is not None:
            if not reference_right:
                self.raise_no_inverse('an action requires its operator as the known operand')
            context = {} if action_context is None else dict(action_context)
            if context.get('object_value') is not None:
                context['object_value'] = context['object_value'][..., form_width:]
            meaning = self.meaning_action(parent[..., form_width:], reference[..., form_width:],
                                          inverse=True, **context)
        elif getattr(self, 'meaning_kernel', None) is not None:
            if reference_right != (self.meaning_head_role == 0):
                self.raise_no_inverse('a head kernel requires the other operand')
            meaning = self.meaning_kernel(parent[..., form_width:], reference[..., form_width:], inverse=True)
        elif getattr(self, 'meaning_basis', None) is not None:
            if not reference_right:
                self.raise_no_inverse('a phrase basis requires its object as the known operand')
            meaning = assert_cube(parent[..., form_width:])
        elif self.meaning_rule == 'sum':
            meaning = parent[..., form_width:] * 2 - reference[..., form_width:]
        else:
            self.raise_no_inverse('this exact rule requires a candidate search')
        form = split_centroid(parent[..., :form_width], reference[..., :form_width:], counts,
                              known_right=reference_right, whole=whole)
        missing = torch.cat((form, meaning), -1)
        return (missing, reference) if reference_right else (reference, missing)

    def compose_from_grammar_context(self, operands, *, context):
        """Adapt this legacy tensor layer to the public structural-face call.

        The grammar dispatcher validates the immutable context and arity before
        reaching this compatibility adapter.  Existing tensor kernels keep
        their narrow ``compose(left, right)`` / ``compose(value)`` signatures;
        new grammar layers may override this method when they genuinely need
        the owner-selected word stream or priming snapshot.
        """
        operands = tuple(operands)
        if len(operands) != int(self.arity):
            raise ValueError(
                f"{type(self).__name__} expects {self.arity} structural operands, "
                f"got {len(operands)}")
        from FormCentroids import selected
        return self.compose_blocks(self.compose, *operands,
            counts=getattr(context, 'leaf_counts', None),
            whole=selected(getattr(context, 'form_context', None), len(operands), operands[0], self),
            action_context=getattr(context, 'action_context', None))

    def generate_from_grammar_context(self, result, *, context):
        """Adapt legacy ``generate`` kernels to the public reverse-face call."""
        if self.meaning_layout is not None and result.shape[-1] == self.meaning_layout[1]:
            witness = getattr(context, 'reference', None)
            if witness is not None:
                from FormCentroids import selected
                return self.reverse_blocks(result, witness,
                    counts=getattr(context, 'leaf_counts', None) or (1, 1),
                    whole=selected(getattr(context, 'form_context', None), self.arity, result, self),
                    action_context=getattr(context, 'action_context', None))
            if self.arity == 2:
                self.raise_no_inverse('a meaning fold needs a reference or the candidate search')
        return self.generate(result)

    def raise_no_inverse(self, why=""):
        """Serial-derivation fail-loud contract (2026-07-04 plan, Task 1):
        a rule with no faithful reverse RAISES instead of fabricating an
        identity/pseudo split -- the error inventory is the Gate-S1
        decision procedure (write a real reverse() or remove the rule)."""
        detail = f" [{why}]" if why else ""
        raise NotImplementedError(
            f"{type(self).__name__} rule '{self.rule_name}' "
            f"(arity {self.arity}, space_role {self.space_role}): no "
            f"faithful reverse(){detail} -- write a real reverse() or "
            f"remove the rule from the grammar "
            f"(serial-derivation plan 2026-07-04, Gate S1 inventory).")

    # Surface-realization template (SurfaceSchema, above). T4 BINARY_
    # JUXTAPOSE is the default base schema -- bare concatenation, no
    # marker -- so any operator round-trips even before it learns a
    # marker. Concrete operators override this with their template
    # (see GRAMMAR_LAYER_CLASSES schema assignment in Language.py).
    surface_schema   = T4_BINARY_JUXTAPOSE

    # Chart authority registration -- Surface-3 wiring (see
    # doc/three-surfaces.md). The model being built names its
    # SymbolSubSpace as the authority; every GrammarLayer constructed
    # meanwhile adds itself to that authority's roster and keeps a weak
    # reference to it as its own, so its `gated_run(x, fn, *args)` consults the
    # grammar of the model it belongs to. The class holds a weak
    # reference too, so it does not keep a finished model alive. No
    # authority -> layers run unconditionally.
    _chart_authority_ref = None

    def __init__(self, nInput=0, nOutput=0, butterfly=False, N=None):
        """Initialize GrammarLayer; allocate state for the class contract.

        See class docstring for invariants.

        Stage 5 (doc/plans/2026-05-26-two-loop-pi-sigma-substrate.md;
        2026-05-27 revision): when ``butterfly=True``, allocate an
        FFT-style element-pair butterfly cascade over a flattened
        ``[B, M]`` view where ``M`` is the total element count
        (rounded up to the next power of two). Each cascade node is a
        single ``2 x 2`` LDU-factored block (``L``: unit lower-tri /
        one off-diag scalar; ``d``: 2 diagonal scalars; ``U``: unit
        upper-tri / one off-diag scalar). The 2-element per-pair op
        mixes pairs of elements; ``log2(M)`` levels with bit-reversal
        permutations between them connect every pair of elements
        across the whole flattened vector.

        ``N`` is the **flattened element count** (e.g., ``nInput *
        nInputDim`` for a per-position-D layer). Padded to the next
        power of two internally; the pad slots are zero-init and
        contribute identity at forward / reverse. Callers may pass
        ``N=None`` to defer; the wrapping space (e.g. ``PartSpace``)
        auto-computes it.

        Per-node LDU storage (vs the prior single packed ``W`` Parameter
        and ``torch.linalg.solve`` inverse): for ``2 x 2`` nodes the
        inverse is closed-form (sign-flip on off-diagonals + reciprocals
        on diagonals), no matrix solve required. This matches what
        PiLayer / SigmaLayer's invertibility already does at the layer
        level — the cascade uses the same parameterization on each
        node.
        """
        super().__init__(nInput, nOutput)
        # Freeze the configured split on the operator; numeric models retain
        # their original kernels and consume exactly the original RNG stream.
        if TheXMLConfig.get('architecture.data.dataType', default=None) == 'embedding':
            form_width = int(TheXMLConfig.space('PartSpace', 'nDim'))
            code_width = int(TheXMLConfig.space('ConceptualSpace', 'nDim'))
            from architecture import canonical_shape
            band = sum(canonical_shape('PartSpace'))
            if form_width >= band and code_width >= form_width and nInput in (0,code_width):
                self.percept_band = (form_width-band,form_width,code_width)
            if code_width > form_width and nInput in (0, code_width):
                self.meaning_layout = (form_width, code_width)
                width = code_width - form_width
                if self.rule_name in ('change', 'modifier'):
                    from MeaningKernels import MeaningAction
                    self.meaning_action = MeaningAction(width,
                        capacity=int(TheXMLConfig.space('ConceptualSpace', 'verbGroups')),
                        reflections=int(TheXMLConfig.space('ConceptualSpace', 'verbBasisReflections')),
                        fit=float(TheXMLConfig.space('ConceptualSpace', 'verbGroupFit')),
                        modifier=self.rule_name == 'modifier')
                elif self.rule_name == 'verb':
                    from MeaningKernels import MeaningBasis
                    self.meaning_basis = MeaningBasis(width,
                        reflections=int(TheXMLConfig.space('ConceptualSpace', 'verbBasisReflections')))
                elif (self.rule_name and self.meaning_rule is None and
                      self.rule_name not in ('symbolize', 'interpret', 'bind', 'swap', 'focus',
                                             'and', 'or', 'marker', 'pending')):
                    from MeaningKernels import LaneKernel
                    self.meaning_kernel = LaneKernel(width)
        # -- Butterfly cascade state (Stage 5, 2026-05-27 revision) --
        # FFT-style element-pair cascade over a flattened element axis.
        # Each node is a 2-element op with a 2x2 LDU block (4 scalars).
        # Identity init makes ``forward(x) == x`` at init.
        self.butterfly = bool(butterfly)
        if self.butterfly:
            if N is None or int(N) <= 0:
                raise ValueError(
                    "GrammarLayer: butterfly=True requires N >= 2 "
                    "(total flattened element count); got N={N!r}")
            N_in = int(N)
            if N_in < 2:
                raise ValueError(
                    f"GrammarLayer.butterfly: N must be >= 2; got {N_in}")
            # Pad to next power of two (FFT cascade structurally
            # requires 2^k); the extra slots are zero-padded at
            # forward time and stripped at the end.
            M = 1
            while M < N_in:
                M *= 2
            n_levels = int(math.log2(M))
            self.N = N_in            # nominal (unpadded) element count
            self.M_total = M         # padded power-of-two for the cascade
            self.n_levels = n_levels
            # The cascade composes square (nInput == nOutput required
            # so reverse round-trips at the layer level).
            if int(nInput) != int(nOutput):
                raise ValueError(
                    "GrammarLayer.butterfly: nInput must equal "
                    f"nOutput (got {nInput} vs {nOutput})")
            # Packed per-pair LDU storage. Each node owns 4 scalars:
            #   L: single sub-diagonal entry (the [1, 0] of the 2x2 L)
            #   d0, d1: the two diagonal entries
            #   U: single super-diagonal entry (the [0, 1] of the 2x2 U)
            # Identity init: L=0, d0=d1=1, U=0 → W=I per node.
            pair_count = M // 2
            self.butterfly_L = nn.Parameter(
                torch.zeros(n_levels, pair_count))
            self.butterfly_d = nn.Parameter(
                torch.ones(n_levels, pair_count, 2))
            self.butterfly_U = nn.Parameter(
                torch.zeros(n_levels, pair_count))
            # Per-level bit-reversal permutations placing XOR-
            # neighbour elements adjacent before pair-pack.
            perms = self._build_butterfly_perms(M, n_levels)
            self.register_buffer('butterfly_perms', perms)
        # Auto-register with the chart authority (if any). Only
        # layers that carry a non-empty rule_name participate; the
        # base GrammarLayer with rule_name="" stays anonymous.
        authority = GrammarLayer.chart_authority()
        if authority is not None and self.rule_name:
            try:
                authority.register_grammar_layer(self)
            except AttributeError:
                # Authority object is not a SyntacticLayer-shaped
                # registrar; the layer stays ungated.
                pass
            else:
                # A weak reference, not a submodule: the authority is
                # the owning model's space, not a part of this layer.
                self.__dict__['_chart_authority_ref'] = weakref.ref(authority)

    # ---------------------------------------------------------------
    # Butterfly cascade machinery (Stage 5).
    # ---------------------------------------------------------------
    @staticmethod
    def _build_butterfly_perms(N, n_levels):
        """Per-level permutation that makes XOR-neighbours adjacent.

        At level ``k`` (0-indexed) the cascade pairs slot ``i`` with
        slot ``i XOR (1 << k)``.  The permutation reorders the slot
        axis so that XOR-neighbours land in adjacent positions; the
        pair-pack reshape then groups them, the per-pair op fires,
        and the inverse permutation re-scatters the result.

        Returns a buffer ``[n_levels, N]`` of forward permutation
        indices.  ``_butterfly_inverse_perm`` is computed on demand
        from this -- not stored separately because each forward perm
        already costs ``N`` ints per level and the inverse is just
        a scatter.
        """
        perms = torch.empty((n_levels, N), dtype=torch.long)
        for k in range(n_levels):
            stride = 1 << k
            block = stride << 1
            order = []
            for start in range(0, N, block):
                for offset in range(stride):
                    order.append(start + offset)
                    order.append(start + offset + stride)
            perms[k] = torch.tensor(order, dtype=torch.long)
        return perms

    @staticmethod
    def _butterfly_inverse_perm(perm):
        """Return the inverse permutation: ``inv[perm[i]] = i``."""
        # ``empty`` (contiguous), not ``empty_like``: ``perm`` is a non-contiguous
        # view, so ``empty_like`` lowers to ``aten.empty_permuted`` (no portable
        # ExecuTorch kernel). ``inv`` is fully overwritten below -> identical.
        inv = torch.empty(perm.shape, dtype=perm.dtype, device=perm.device)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        return inv

    # -- 2x2 LDU per-pair scalar ops (the cascade primitive) -----------
    #
    # Each node owns 4 scalars: L (sub-diag), d0, d1 (diag), U (super-
    # diag). The full 2x2 matrix is W = L_node @ D_node @ U_node where
    #   L_node = [[1, 0], [L, 1]]
    #   D_node = diag(d0, d1)
    #   U_node = [[1, U], [0, 1]]
    # Forward pair op: y = L_node @ D_node @ U_node @ x
    #   u_x_0 = x0 + U*x1
    #   u_x_1 = x1
    #   du_x_0 = d0 * u_x_0
    #   du_x_1 = d1 * u_x_1
    #   y0 = du_x_0
    #   y1 = L * du_x_0 + du_x_1
    # Reverse pair op: x = U_node^-1 @ D_node^-1 @ L_node^-1 @ y
    #   L_inv @ y: [y0, y1 - L*y0]
    #   D_inv @ ...: [.../d0, .../d1]
    #   U_inv @ ...: [a - U*b, b]
    # No torch.linalg.solve; no matrix inverse. Pure scalar ops.

    # Lower bound for the 2x2-LDU diagonal magnitude. Larger than the
    # full-LDU ``epsilon`` (1e-7) because the butterfly is a CASCADE: the
    # reverse divides by ``|d|`` at EVERY level, so ``(1/eps)^n_levels`` must
    # stay finite. 1e-3 bounds the worst-case reverse amplification while
    # leaving ``d`` essentially free near its unit (identity) init.
    _BUTTERFLY_D_EPS = 1e-3

    @staticmethod
    def _stable_pair_d(d_node):
        """Clamp the 2x2-LDU diagonal away from zero: ``|d|`` in
        ``[_BUTTERFLY_D_EPS, 1]``, sign preserved, and ``d == 0 -> +eps``
        (a plain ``sign(0)=0`` would otherwise leave it at zero).

        The reverse pair op divides by ``d``; an unclamped learnable diagonal
        that drifts to ~0 makes ``1/d`` blow up -- the radix reverse
        divergence (a ``d`` reaching 0 / a flushed denormal on MPS). Applied
        IDENTICALLY in the forward and reverse pair ops so ``x*d`` then
        ``/d`` cancel exactly: the cascade stays structurally invertible.
        """
        sign = torch.sign(d_node) + (d_node == 0).to(d_node.dtype)
        return sign * d_node.abs().clamp(GrammarLayer._BUTTERFLY_D_EPS, 1.0)

    def _butterfly_pair_forward(self, x_pair, L_node, d_node, U_node):
        """Apply 2x2 LDU pair op forward: y = L @ D @ U @ x_pair.

        Args:
            x_pair: ``[B, M, 2]`` paired input (M = total // 2).
            L_node: ``[M]`` sub-diagonal scalars.
            d_node: ``[M, 2]`` diagonal scalars.
            U_node: ``[M]`` super-diagonal scalars.

        Returns:
            ``[B, M, 2]`` paired output.
        """
        d_node = self._stable_pair_d(d_node)
        x0 = x_pair[..., 0]
        x1 = x_pair[..., 1]
        # U: [[1, U], [0, 1]]
        u_x0 = x0 + U_node * x1
        u_x1 = x1
        # D: diag(d0, d1)
        du_x0 = d_node[..., 0] * u_x0
        du_x1 = d_node[..., 1] * u_x1
        # L: [[1, 0], [L, 1]]
        y0 = du_x0
        y1 = L_node * du_x0 + du_x1
        return torch.stack([y0, y1], dim=-1)

    def _butterfly_pair_reverse(self, y_pair, L_node, d_node, U_node):
        """Apply 2x2 LDU pair op reverse: x = U^-1 @ D^-1 @ L^-1 @ y.

        Closed-form inverse from the LDU scalars (sign-flips on the
        off-diagonals + reciprocals on the diagonals). No matrix
        solve required.
        """
        d_node = self._stable_pair_d(d_node)
        y0 = y_pair[..., 0]
        y1 = y_pair[..., 1]
        # L^-1 = [[1, 0], [-L, 1]]
        a0 = y0
        a1 = y1 - L_node * y0
        # D^-1 = diag(1/d0, 1/d1)
        b0 = a0 / d_node[..., 0]
        b1 = a1 / d_node[..., 1]
        # U^-1 = [[1, -U], [0, 1]]
        x0 = b0 - U_node * b1
        x1 = b1
        return torch.stack([x0, x1], dim=-1)

    def _butterfly_flatten(self, x):
        """Flatten ``x`` to ``[B, M_total]`` (padded with zeros).

        Accepts any shape with leading batch dim B; flattens the
        remaining dims, then right-pads with zeros to reach
        ``self.M_total`` (the next power of two ≥ ``self.N``).

        Returns ``(flat, original_shape)`` where ``original_shape`` is
        the tuple of dims after B (for unflatten).
        """
        original_shape = tuple(x.shape[1:])
        B = x.shape[0]
        flat = x.reshape(B, -1)
        n = flat.shape[1]
        if n < self.M_total:
            pad = torch.zeros(
                B, self.M_total - n,
                device=flat.device, dtype=flat.dtype)
            flat = torch.cat([flat, pad], dim=1)
        elif n > self.M_total:
            # Should not happen if constructor sized M_total correctly,
            # but guard against caller passing larger input than spec'd.
            raise RuntimeError(
                f"butterfly_flatten: input has {n} elements per batch "
                f"row but cascade is sized for M_total={self.M_total}.")
        return flat, original_shape

    def _butterfly_unflatten(self, flat, original_shape):
        """Inverse of ``_butterfly_flatten``: strip pad, reshape."""
        B = flat.shape[0]
        n = 1
        for d in original_shape:
            n *= d
        return flat[:, :n].reshape((B,) + original_shape)

    def _butterfly_live_factors(self, level, n_live):
        """Pin every pair touching padding to identity in BOTH directions.

        Zero-padding alone is not invertible after training: a learned pair
        can move live information into a padded coordinate which unflatten
        discards. Identity on those pairs makes the zero-pad subspace
        invariant, so the stripped result still has a genuine inverse.
        Use the actual flattened input width (callers may use less than N).
        Masks are derived from existing permutation buffers, introducing no
        checkpoint state and costing nothing on the unpadded path.
        """
        L = self.butterfly_L[level]
        d = self.butterfly_d[level]
        U = self.butterfly_U[level]
        if n_live == self.M_total:
            return L, d, U
        live = (self.butterfly_perms[level].reshape(-1, 2) < n_live).all(-1)
        return (torch.where(live, L, 0.0),
                torch.where(live.unsqueeze(-1), d, 1.0),
                torch.where(live, U, 0.0))

    def _butterfly_forward(self, x):
        """FFT-style element-pair butterfly cascade forward.

        Flattens ``x`` to a 1-D-per-batch vector of length ``M_total``
        (padded power-of-two). At each level:
          1. Permute along the element axis (XOR-neighbour pairs
             adjacent).
          2. Pack adjacent pairs into ``[B, M_total // 2, 2]``.
          3. Apply 2x2 LDU pair op with the level's L, d, U scalars.
          4. Unpack to ``[B, M_total]``.
          5. Inverse-permute to restore the natural element order.

        Identity init (L=0, d0=d1=1, U=0) makes ``forward(x) == x``
        at init (modulo the zero-pad strip).
        """
        flat, original_shape = self._butterfly_flatten(x)
        n_live = math.prod(original_shape)
        for level in range(self.n_levels):
            perm = self.butterfly_perms[level]
            inv_perm = self._butterfly_inverse_perm(perm)
            flat = flat[:, perm]
            pair = flat.reshape(flat.shape[0], -1, 2)
            pair = self._butterfly_pair_forward(
                pair, *self._butterfly_live_factors(level, n_live))
            flat = pair.reshape(flat.shape[0], -1)
            flat = flat[:, inv_perm]
        return self._butterfly_unflatten(flat, original_shape)

    def _butterfly_reverse(self, y):
        """Inverse of ``_butterfly_forward`` (LDU sign-flip + reciprocal).

        Runs the per-level inverse pair op in reverse level order.
        Composed with ``_butterfly_forward`` this restores the input
        up to numerical precision. Pairs touching padding remain identity
        after training too, so stripping the pad cannot discard information.
        """
        flat, original_shape = self._butterfly_flatten(y)
        n_live = math.prod(original_shape)
        for level in reversed(range(self.n_levels)):
            perm = self.butterfly_perms[level]
            inv_perm = self._butterfly_inverse_perm(perm)
            flat = flat[:, perm]
            pair = flat.reshape(flat.shape[0], -1, 2)
            pair = self._butterfly_pair_reverse(
                pair, *self._butterfly_live_factors(level, n_live))
            flat = pair.reshape(flat.shape[0], -1)
            flat = flat[:, inv_perm]
        return self._butterfly_unflatten(flat, original_shape)

    def forward(self, x):
        """Default forward dispatch.

        When ``self.butterfly`` is True, runs the butterfly cascade.
        Otherwise raises: subclasses must override ``forward`` for
        their non-butterfly behaviour.
        """
        if self.butterfly:
            return self._butterfly_forward(x)
        raise NotImplementedError(
            f"{type(self).__name__}.forward: not implemented "
            "(set butterfly=True to use the cascade or override "
            "forward in the subclass)")

    def reverse(self, y):
        """Default reverse dispatch.

        When ``self.butterfly`` is True, runs the butterfly cascade
        inverse. Otherwise raises.
        """
        if self.butterfly:
            return self._butterfly_reverse(y)
        raise NotImplementedError(
            f"{type(self).__name__}.reverse: not implemented")

    @classmethod
    def set_chart_authority(cls, syntactic_layer):
        """Name ``syntactic_layer`` as the chart authority of the model
        being built. GrammarLayer instances constructed while it lives
        register with it and keep it as their own; existing instances can
        be registered manually via the authority's
        ``register_grammar_layer`` method. The class keeps a weak
        reference only.

        Pass ``None`` to clear the authority.
        """
        GrammarLayer._chart_authority_ref = (
            None if syntactic_layer is None else weakref.ref(syntactic_layer))

    @staticmethod
    def chart_authority():
        """The chart authority new layers register with, or ``None``."""
        ref = GrammarLayer._chart_authority_ref
        return None if ref is None else ref()

    # -- Sentence / sugar absorption marker -----------------------------
    #
    # ``absorb(left, right)`` is a base-class method available on every
    # GrammarLayer subclass. Forward semantics: return ``left`` -- a
    # binary left-pass that discards ``right``. The grammar fires it
    # to consume syntactic sugar (whitespace, punctuation, low-
    # semantic-weight tokens, sentence boundary markers) into a
    # surrounding constituent without contributing to it.
    #
    # Lossy by contract: the right operand is unrecoverable; the
    def absorb(self, left, right):
        """Consume a structural marker and keep its content operand."""
        return left

    def gated_run(self, x, fn, *fn_args, **fn_kwargs):
        """Soft-gate the layer's forward through the chart authority.

        If the layer has no authority, this is a passthrough: returns
        ``fn(x, *fn_args, **fn_kwargs)``.

        If an authority is registered, queries
        ``authority.should_run_rule(rule_name)`` -> probability ``p``
        in [0, 1], then returns the soft mixture
        ``p * fn(x, ...) + (1 - p) * x`` so gradient flows through
        both branches. ``p == 1.0`` short-circuits to the un-mixed
        forward (the structural fast path the existing space-forward
        code already uses for `union(C, C)` / `Contiguous(S)` /
        `not(S)` gating).
        """
        ref = self.__dict__.get('_chart_authority_ref')
        auth = None if ref is None else ref()
        if auth is None or not self.rule_name:
            return fn(x, *fn_args, **fn_kwargs)
        try:
            p = float(auth.should_run_rule(self.rule_name))
        except Exception:
            return fn(x, *fn_args, **fn_kwargs)
        if p >= 1.0 - 1e-9:
            return fn(x, *fn_args, **fn_kwargs)
        if p <= 1e-9:
            return x
        return p * fn(x, *fn_args, **fn_kwargs) + (1.0 - p) * x

    # -- Binary tensor op contract for the chart parser --------------
    #
    # ``compose(*operands)`` is the arity-aware binary tensor op the
    # CKY chart driver calls to combine child span vectors into a
    # parent span vector. ``decompose(parent)`` is the matching inverse
    # used by the outside pass / reconstruction loss to push gradients
    # back into child cells.
    #
    # Shape contract:
    #   arity == 1: compose(x: [..., D]) -> [..., D'];
    #               decompose(y: [..., D']) -> [..., D]
    #   arity == 2: compose(left: [..., D], right: [..., D]) -> [..., D'];
    #               decompose(y: [..., D']) -> (left, right)
    #
    # The base class provides arity-aware default implementations:
    # arity-1 layers route through ``forward`` / ``reverse``; arity-2
    # layers raise NotImplementedError until a subclass plugs in the
    # binary parameterization. Lossy layers can override decompose
    # with a pseudo-inverse (e.g. identity).
    def _check_bivector_shape(self, x):
        """Validate that ``x`` carries at least the bivector pole pair
        in its last dim.

        Every grammar op that consumes per-position activations expects
        a tensor whose trailing dim begins with the ``[pos, neg]``
        bivector. The materialized event tensor passed in by the
        dispatcher has shape ``[B, V, nWhat + nWhere + nWhen]`` with
        the bivector at ``[..., :2]`` (nWhat == 2 by convention);
        callers that pass a narrower tensor are working on degenerate
        input (e.g. an empty subspace) and the op cannot proceed.

        Centralised here so subclasses don't each re-implement the
        check; raises a uniform ``ValueError`` carrying the offending
        shape and the calling subclass name.
        """
        if not torch.is_tensor(x):
            raise ValueError(
                f"{type(self).__name__}: expected a Tensor, got "
                f"{type(x).__name__}")
        if x.shape[-1] < 2:
            raise ValueError(
                f"{type(self).__name__}: expected last dim >= 2 "
                f"(the .what bivector poles); got shape "
                f"{tuple(x.shape)}")

    def __call__(self, *operands, **options):
        """With no operands the operator reads the end of the vine where it
        is and writes its node there (:meth:`in_place`); with operands, its
        kernel on them."""
        if not operands and not options:
            return self.in_place()
        return super().__call__(*operands, **options)

    def in_place(self):
        """The operator with no operands (item 1.4; Alec, 2026-12-04): read
        what it needs at the end of the vine of the stores it is bound to and
        write its node there. A binary rule reads the last two entries, a
        unary rule the last; where what it needs does not stand, nothing is
        written. Returns ``[B]``, the rows written."""
        stores = self.stores
        if stores is None or not stores.is_open:
            raise RuntimeError(f'{self.rule_name or type(self).__name__} has no open stores to write: '
                               'a round of the loop opens them')
        from OperatorStores import BINARY, SWAP, UNARY
        if self.rule_name == 'bind':
            # A referent is chosen among what MTM reaches, by the menu.
            raise NotImplementedError('bind takes its referent from the round that chose it')
        head = int(getattr(self, 'head_role', 0) or 0) or None
        if int(self.arity) == 1:
            value, present = stores.end()
            made = self.compose_blocks(self.compose, value[:, None])[:, 0]
            from FieldLogic import TRUTH_ACTION
            return stores.write(made, UNARY, present=present, arity=1,
                                truth_action=TRUTH_ACTION.get(self.rule_name),
                                operator=stores.concept(UNARY, self.menu_place))
        if getattr(self, 'preserves_pair', False):
            # Swap exchanges the sides of a node a binary rule made, wherever
            # it is in the tree: the one whose value best matches what stands
            # at the end of the vine.
            value, _ = stores.end()
            return stores.write(value, SWAP, present=stores.binary_node(), head_role=head)
        older, newest, present = stores.pair()
        made = self.compose_blocks(self.compose, older[:, None], newest[:, None])[:, 0]
        return stores.write(made, BINARY, present=present, head_role=head,
                            operator=stores.concept(BINARY, self.menu_place))

    def compose(self, *operands):
        """Combine child operand(s) into a parent vector.

        Default routes arity-1 through ``forward``. Arity-2 subclasses
        must override.
        """
        if self.arity == 1:
            if len(operands) != 1:
                raise ValueError(
                    f"{type(self).__name__}.compose: arity 1 expects "
                    f"1 operand, got {len(operands)}")
            return self.forward(operands[0])
        raise NotImplementedError(
            f"{type(self).__name__}.compose: arity-{self.arity} "
            f"binary tensor op not implemented")

    def generate(self, parent):
        """Inverse of ``compose``: split a parent into its operand(s).

        Default routes arity-1 through ``reverse`` when invertible,
        otherwise returns the parent unchanged (lossy identity
        recovery). Arity-2 subclasses must override.

        Renamed from ``decompose`` (2026-05-01) to align with the
        ``<compose>`` / ``<generate>`` grammar XML sections and the
        chart's parse / generate vocabulary. ``decompose`` is kept
        as a back-compat alias on every GrammarLayer.
        """
        if self.arity == 1:
            if self.invertible:
                return self.reverse(parent)
            return parent
        raise NotImplementedError(
            f"{type(self).__name__}.generate: arity-{self.arity} "
            f"binary tensor op not implemented")

    def decompose(self, *args, **kwargs):
        """Back-compat alias for ``generate``. Renamed 2026-05-01;
        existing call sites that invoke ``layer.decompose(...)``
        keep working unchanged."""
        return self.generate(*args, **kwargs)


class OperationSignature(NamedTuple):
    """Explicit grammar values only. Stores and execution context are implicit."""
    inputs: int
    outputs: int

    def reverse(self):
        return OperationSignature(self.outputs, self.inputs)


class UnaryOperation(GrammarLayer):
    """One operand produces one result. Context is supplied separately."""
    signature = OperationSignature(1, 1)
    arity = signature.inputs

    def compose(self, value):
        return self.forward(value)


class BinaryOperation(GrammarLayer):
    """Two ordered operands produce one result."""
    signature = OperationSignature(2, 1)
    arity = signature.inputs

    def compose(self, left, right):
        return self.forward(left, right)


class PairOperation(GrammarLayer):
    """Both directions read and return an ordered pair."""
    signature = OperationSignature(2, 2)
    arity = signature.inputs
    preserves_pair = True

    def compose(self, left, right):
        return self.forward(left, right)

    def generate(self, left, right):
        return self.reverse(left, right)

    def generate_from_grammar_context(self, left, right, *, context):
        return self.generate(left, right)


class SigmaLayer(GrammarLayer):
    """Additive chart map used by the grammar's ChangeLayer.

    Lift owns the operand assembly and dispatch. Perceptual towers use
    their native meronomies; they do not own this fold.

    With ``nonlinear=True``, ``forward`` charts its input through atanh,
    applies the inner linear map, then returns tanh of the result. For the
    default plain host this is ``tanh(atanh(x) @ W)``; the invertible host
    also applies its affine bias. An immediately preceding Pi tanh is
    cancelled by this entry chart away from clipping: stacking these bounded
    charts does not create a hidden nonlinear feature layer. With
    ``nonlinear=False``, ``forward`` returns the raw inner map result.
    ``reverse`` mirrors the same chart choice.

    When ``invertible=True``, uses an invertible linear layer so
    ``reverse()`` is available via the exact LDU inverse.  When
    ``invertible=False`` (default), uses a plain LinearLayer.

    Weight initialization (non-ergodic) is scaled by 1/nInput so that
    the output stays in [-1, 1] at init when input is in [-1, 1].

    All ergodic machinery lives in the inner layer; SigmaLayer dispatches
    the ergodic interface (set_sigma, observe_sigma, etc.) there.

    ``monotonic`` selects the weight constraint (only meaningful with
    ``invertible=True``):
        monotonic=True:  W >= 0 (NonNegativeInvertibleLinearLayer) -- ordering preserved
        monotonic=False: W unrestricted (InvertibleLinearLayer)    -- bitonic response
    """
    _bounded_backward = False

    substrate = True
    host_reverse_method = '_sigma_reverse'

    def __init__(self, nInput, nOutput, ergodic=False, naive=True,
                 invertible=False, nonlinear=True, stable=False,
                 monotonic=False, butterfly=False, N=None, unit_interval=False):
        """Initialize SigmaLayer; allocate state for the class contract.

        See class docstring for invariants.

        ``butterfly`` / ``N`` (Stage 5, doc/plans/2026-05-26-two-loop-
        pi-sigma-substrate.md): when ``butterfly=True``, the layer
        delegates ``forward`` / ``reverse`` to the inherited
        GrammarLayer butterfly cascade. ``N`` is the per-position
        slot count and must be a power of two; ``nInput == nOutput``
        defines D, the per-slot feature width. The per-pair op is
        sigma-style (atanh -> matmul -> tanh) applied at each
        cascade node.
        """
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)
        self.invertible = invertible
        self.ergodic    = ergodic
        self.nonlinear  = nonlinear
        self.unit_interval = bool(unit_interval)
        if self.unit_interval and not nonlinear:
            raise ValueError("cube maps require their coordinate chart")
        self.stable     = stable
        self.monotonic  = monotonic
        self.activation = torch.zeros(1, nOutput, 1)
        if self.butterfly:
            # In butterfly mode the cascade owns the parameterised
            # weight; no separate inner LDU layer is needed for the
            # unary feature fold (per-pair op runs on packed pairs).
            # ``self.layer`` is left unset; the legacy unary forward
            # path is replaced by ``_butterfly_forward``.
            self.layer = None
        else:
            if invertible:
                if monotonic:
                    self.layer = NonNegativeInvertibleLinearLayer(nInput, nOutput, hasBias=True, naive=naive, ergodic=ergodic, stable=stable)
                else:
                    self.layer = InvertibleLinearLayer(nInput, nOutput, hasBias=True, naive=naive, ergodic=ergodic, stable=stable)
            else:
                self.layer = LinearLayer(nInput, nOutput, hasBias=True, naive=naive, ergodic=ergodic)
            self.layers.append(self.layer)

    def _chart(self, value):
        if self.unit_interval:
            return cube_chart(value, bounded=self._bounded_backward)
        return bounded_atanh(value, bounded=self._bounded_backward)

    def _unchart(self, value):
        return cube_unchart(value) if self.unit_interval else torch.tanh(value)

    @property
    def bias(self): return self.layer.bias
    @property
    def var(self):  return self.layer.var

    # -- Inner Sigma transform on packed features --
    def _sigma_inner_forward(self, packed, binary=False, gate=None):
        """Apply atanh -> linear -> tanh on a packed [..., 2D] tensor."""
        if binary:
            packed = Ops.top2_select_ste(packed)
        if self.nonlinear:
            packed = self._chart(packed)
        out = (self.layer.forward(packed, gate=gate) if gate is not None
               else self.layer.forward(packed))
        if self.nonlinear:
            out = self._unchart(out)
        self.activation = out.detach()
        return out

    # -- Butterfly per-pair op -----------------------------------
    def _butterfly_pair_op(self, x_pair, W_node):
        """Sigma-style per-pair op for the butterfly cascade.

        atanh -> einsum -> tanh applied per pair (the same math the
        unary ``forward`` path uses, but per-pair-batched over the
        packed pair axis).
        """
        if self.nonlinear:
            x_pair = self._chart(x_pair)
        out = torch.einsum('bmi,mij->bmj', x_pair, W_node)
        if self.nonlinear:
            out = self._unchart(out)
        return out

    def _butterfly_pair_op_reverse(self, y_pair, W_inv_node):
        """Reverse of ``_butterfly_pair_op``; inverts the per-pair op."""
        if self.nonlinear:
            y_pair = self._chart(y_pair)
        out = torch.einsum('bmi,mij->bmj', y_pair, W_inv_node)
        if self.nonlinear:
            out = self._unchart(out)
        return out

    def compute_forward(self, x, binary=False):
        """Pure ungated Sigma computation for a recurrent HOP body."""
        if self.butterfly:
            if self.nonlinear:
                x = self._chart(x)
            y = self._butterfly_forward(x)
            return self._unchart(y) if self.nonlinear else y
        if binary:
            x = Ops.top2_select_ste(x)
        if self.nonlinear:
            x = self._chart(x)
        if hasattr(self.layer, "functional_forward"):
            y = self.layer.functional_forward(x)
        else:
            y = self.layer.forward(x)
        return self._unchart(y) if self.nonlinear else y

    def forward(self, x, binary=False, gate=None):
        """Apply the additive OR fold.

        ``binary=True`` selects the top-2 input operands (by |x|) via
        Ops.top2_select_ste before the atanh entry transform; the rest
        drop to 0 in additive domain (silent in the OR).  Backward is
        STE -- gradient flows to every input as if no selection ran.

        ``gate`` (optional): per-call ``[rank]`` tensor passed through
        to the inner ``InvertibleLinearLayer`` as a multiplicative gate
        on its diagonal. Used by rule layers (ChangeLayer / LowerLayer)
        to select a low-rank slice of the operator. The gating lives
        inside the LDU layer; SigmaLayer just passes it through.

        Butterfly mode (``self.butterfly``): wrap the FFT-style
        element-pair cascade (per the 2026-05-27 revision) with the
        same atanh / tanh transforms as the per-position path. The
        cascade replaces the ``W @ x`` linear core; the surrounding
        nonlinearity preserves the sigma semantics. ``binary`` and
        ``gate`` are not honoured in butterfly mode.
        """
        if self.butterfly:
            if self.nonlinear:
                x = self._chart(x)
            y = self._butterfly_forward(x)
            if self.nonlinear:
                y = self._unchart(y)
            self.activation = y.detach()
            return y
        if binary:
            x = Ops.top2_select_ste(x)
        if self.nonlinear:
            x = self._chart(x)
        y = self.layer.forward(x, gate=gate) if gate is not None else self.layer.forward(x)
        if self.nonlinear:
            y = self._unchart(y)
        self.activation = y.detach()
        return y

    def reverse(self, y, gate=None):
        """Invert tanh then apply W^-1 then tanh. Requires invertible=True.

        ``gate`` (optional): same gate tensor passed to ``forward``;
        flows through to the inner LDU layer's reverse so the inverse
        uses ``1/(d * gate)``.

        Butterfly mode: wrap ``_butterfly_reverse`` with atanh / tanh
        symmetric to forward.
        """
        if self.butterfly:
            if self.nonlinear:
                y = self._chart(y)
            x = self._butterfly_reverse(y)
            if self.nonlinear:
                x = self._unchart(x)
            self.activation = x.detach()
            return x
        if self.nonlinear:
            y = self._chart(y)
        x = self.layer.reverse(y, gate=gate) if gate is not None else self.layer.reverse(y)
        if self.nonlinear:
            x = self._unchart(x)
        self.activation = x.detach()
        return x

    # -- Binary tensor ops (chart parser) -----------------------------
    #
    # ``forward(x: [..., D])`` is the unary feature-fold form: it
    # applies the OR-fold linear transform within a single operand's
    # feature axis. The chart parser needs the *binary* form: combine
    # two operand vectors (one per child span) into one parent vector
    # via the same parameterization. For the OR-fold the natural
    # binary semantics is the additive (logit-domain) sum -- atanh
    # the operands, sum across operands, then apply the same linear
    # + tanh. ``compose`` and ``decompose`` close the loop with a
    # balanced inverse so the chart can also push parent gradients
    # back into child cells.
    def compose(self, left, right, gate=None):
        """Binary OR fold: combine two ``[..., D]`` operands into one.

        Args:
            left, right: ``[..., D]`` in [-1, 1].
            gate: optional per-call ``[rank]`` multiplier on the inner
                LDU's diagonal (used by ChangeLayer for low-rank slicing).

        Returns:
            ``[..., nOutput]`` in [-1, 1].
        """
        if self.nonlinear:
            a_l = self._chart(left)
            a_r = self._chart(right)
        else:
            a_l = left
            a_r = right
        a_sum = a_l + a_r
        out = (self.layer.forward(a_sum, gate=gate) if gate is not None
               else self.layer.forward(a_sum))
        if self.nonlinear:
            out = self._unchart(out)
        if not torch.compiler.is_compiling():
            self.activation = out.detach()
        return out

    def synthesize_over_set(self, part_codes, mask=None):
        """σ-fold a SET of M codes ``[..., M, D]`` into ONE code ``[..., D]``
        that geometrically contains them (doc/specs/mereological-order-
        raising.md: a higher-order PART synthesized from its constituents).

        The M-way generalization of :meth:`compose`'s binary atanh-sum: every
        constituent's logit contributes additively before one shared
        ``self.layer.forward`` + ``tanh``, so the parent contains all M.
        Order-invariant, ``M -> 1``, reuses the SAME ``self.layer`` (NO new
        parameters), and for ``M == 2`` reduces exactly to ``compose``. The
        balanced split in :meth:`generate` inverts it (each constituent
        ``= tanh(s / M)``) when the inner layer is invertible -- the explicit
        ``part_chain`` provenance is the fallback when it is not."""
        a = self._chart(part_codes) if self.nonlinear else part_codes
        if mask is not None:
            valid = mask.to(device=part_codes.device, dtype=torch.bool)
            a = torch.where(valid.unsqueeze(-1), a, torch.zeros_like(a))
        a_sum = a.sum(dim=-2)
        out = self.layer.forward(a_sum)
        if self.nonlinear:
            out = self._unchart(out)
        return out

    def generate(self, parent, gate=None):
        """Inverse of compose; balanced split.

        Given ``y = tanh((atanh(left) + atanh(right)) @ W + b)`` the
        reconstruction recovers the pre-transform sum
        ``s = atanh(left) + atanh(right) = layer.reverse(atanh(y))``
        and assigns ``left == right == tanh(s/2)``. Round-trip
        ``compose(*generate(y)) == y`` when the inner layer is
        invertible.

        Args:
            parent: ``[..., nOutput]`` in [-1, 1].
            gate: same gate passed to ``compose``.

        Returns:
            ``(left, right)``: each ``[..., nInput]`` in [-1, 1].

        Requires ``invertible=True`` on the inner LinearLayer.
        """
        if self.nonlinear:
            a_y = self._chart(parent)
        else:
            a_y = parent
        a_sum = (self.layer.reverse(a_y, gate=gate) if gate is not None
                 else self.layer.reverse(a_y))
        half = a_sum * 0.5
        if self.nonlinear:
            op = self._unchart(half)
        else:
            op = half
        return op, op

    def generate_functional(self, parent, gate=None, W_inv=None, reference=None,
                            reference_side=None):
        """``generate`` without module mutation (compiled reverse loops);
        ``W_inv`` is the inner layer's precomputed inverse (optional)."""
        a_y = self._chart(parent) if self.nonlinear else parent
        a_sum = self.layer.functional_reverse(
            a_y - self.layer._effective_bias(), gate=gate, W_inv=W_inv)
        half = a_sum * 0.5
        op = self._unchart(half) if self.nonlinear else half
        if reference is None:
            return op, op
        right, known = reference_side
        ref_chart = (self._chart(reference)
                     if self.nonlinear else reference)
        remainder = a_sum - ref_chart
        remainder = self._unchart(remainder) if self.nonlinear else remainder
        left = torch.where(right[:, None], remainder, reference)
        right_value = torch.where(right[:, None], reference, remainder)
        return torch.where(known[:, None], left, op), torch.where(known[:, None], right_value, op)

    @staticmethod
    def test():
        """Self-test; verifies the round-trip / invariant."""
        nInput, nOutput = 3, 4
        layer = SigmaLayer(nInput=nInput, nOutput=nOutput, nonlinear=True)

        x = torch.randn((2, 5, nInput), device=TheDevice.get())
        layer.set_sigma(0.999)

        criterion = nn.MSELoss()
        # Local import: Layers.py is imported by Optimizer's eventual
        # callers; keep the dep local to this smoke-test path to avoid
        # any import-order surprise during module load.
        from Optimizer import Adam
        optimizer = Adam(layer.getParameters(), lr=float(TheXMLConfig.training("learningRate")))
        optimizer.zero_grad()
        y = layer(x)
        loss = criterion(y, y)
        loss.backward()
        print(f"Original input: {x}")
        print(f"After linear: {y}")

        nInput, nOutput = 5, 7
        layer = SigmaLayer(nInput=nInput, nOutput=nOutput, naive=False,
                           invertible=True, nonlinear=True)
        x = torch.randn((2, 5, nInput), device=TheDevice.get())
        layer.set_sigma(0.0)
        y = layer.forward(x)
        y_inv = layer.reverse(y)
        assert torch.norm(x - y_inv) < 0.00001
        layer = SigmaLayer(nInput=nInput, nOutput=nOutput, naive=True,
                           invertible=True, nonlinear=True)
        x = torch.randn((4, 8, nInput), device=TheDevice.get())
        layer.set_sigma(0.0)
        y = layer.forward(x)
        assert y.shape == (4, 8, nOutput), "Incorrect Size"
        y_inv = layer.reverse(y)
        assert torch.norm(x - y_inv) < 0.00001
        print("SigmaLayer tests passed.")


class RunStructureLayer(Layer):
    """Fixed-shape mereological run / gap / containment structure over a SET of
    ``.where`` brackets (``doc/specs/mereological-order-raising.md``).

    Given the sibling part spans under a candidate whole -- ``spans``
    ``[..., K, 2]`` of ``(start, end)`` with a ``valid`` mask -- it reports how
    many CONTIGUOUS RUNS they form (``n_runs`` == the part count == the
    part/whole ratio numerator) plus the pairwise containment mask (the
    ``A isa B`` test). Subsymbolic + compiled-forward-safe: NO host-side control
    flow, no sort, no variable shapes. A span ``i`` starts a new run iff NO
    valid earlier span (by start, index tie-broken) reaches ``start_i - tol`` --
    one ``[..., K, K]`` broadcast of comparisons + an ``any``-reduction, O(K^2)
    over the small slot count K. Parameter-free (a measure), but a real
    ``Layer`` so the Start/End/Reset/paramUpdate cascade reaches it via
    ``self.layers``.
    """

    def __init__(self, nWhere=2, contiguity_tol=0.5):
        """``nWhere`` is the bracket width (2); ``contiguity_tol`` is the error
        band around "the spans touch" (gap ~= 0): touching / overlapping spans
        (gap 0) merge into one run, while a skipped position (gap >= 1, e.g. a
        space that is not itself a part -- a word boundary) opens a new run."""
        super().__init__(nWhere, nWhere)
        self.contiguity_tol = float(contiguity_tol)

    def forward(self, spans, valid=None, tol=None):
        """``spans`` ``[..., K, 2]`` (start, end). ``valid`` ``[..., K]`` bool
        (default ``end > start`` -- analysis-span pads are ``(0, 0)``).

        Returns a dict of FIXED-SHAPE tensors:
            ``n_runs`` / ``n_gaps`` ``[...]`` (long);
            ``is_run_start`` / ``valid`` ``[..., K]`` (bool);
            ``contained_mask`` ``[..., K, K]`` bool (``[..., i, j]`` = span i
                within span j: ``start_i >= start_j - tol`` and
                ``end_i <= end_j + tol``, both valid; the diagonal is True);
            ``ratio`` ``[...]`` (== ``n_runs``, the routing input: one run =>
                singleton / refine, many => integrate / disintegrate);
            ``span_extent`` ``[..., K]`` per-part width (0 for pads);
            ``max_extent`` / ``total_extent`` ``[...]`` -- the extent dimension
                the run-count misses: a singleton with large ``max_extent`` is a
                long part that property-tiling should analyse;
            ``tightest_container`` ``[..., K]`` (long) -- force #1: for each span
                the index of its SMALLEST strict container (the smallest whole
                over it), or ``-1`` when none. The "A isa B" edge with no
                intervening smaller whole;
            ``route_hint`` ``[...]`` (long) -- the three-aspect routing class:
                ``0`` NULL (no valid runs), ``1`` REFINE (one contiguous run /
                singleton), ``2`` RAISE (>1 run / discontiguous).
        """
        tol = self.contiguity_tol if tol is None else float(tol)
        starts = spans[..., 0]
        ends = spans[..., 1]
        if valid is None:
            valid = ends > starts
        K = int(starts.shape[-1])
        idx = torch.arange(K, device=spans.device)
        si = starts.unsqueeze(-1)                  # [..., K, 1] (i)
        sj = starts.unsqueeze(-2)                  # [..., 1, K] (j)
        ei = ends.unsqueeze(-1)
        ej = ends.unsqueeze(-2)                    # [..., 1, K]
        vj = valid.unsqueeze(-2)                   # [..., 1, K]
        # j precedes i (start order, index tie-break) AND j's end reaches i's
        # start within tol -> i is connected to an earlier span.
        precedes = (sj < si) | ((sj == si)
                                & (idx.unsqueeze(-1) > idx.unsqueeze(-2)))
        reaches = ej >= (si - tol)
        has_earlier = (precedes & reaches & vj).any(dim=-1)        # [..., K]
        is_run_start = valid & (~has_earlier)
        n_runs = is_run_start.sum(dim=-1)                           # [...]
        n_gaps = (n_runs - 1).clamp(min=0)
        contained_mask = ((si >= sj - tol) & (ei <= ej + tol)
                          & valid.unsqueeze(-1) & vj)               # [..., K, K]
        # Extent signals (the "how WIDE is each part" dimension, fixed-shape):
        # the run-count alone cannot tell a basic-level word from a long
        # single part (e.g. "antidisestablishmentarianism" -> 1 run, extent 28).
        # A singleton (n_runs == 1) with a LARGE max_extent is the
        # property-tiling-analysis trigger that n_runs misses; routing combines
        # the two. Pads (invalid) contribute 0.
        span_extent = (ends - starts).clamp(min=0) * valid.to(ends.dtype)  # [..., K]
        max_extent = span_extent.amax(dim=-1)                              # [...]
        total_extent = span_extent.sum(dim=-1)                            # [...]
        # Force #1 -- the TIGHTEST link (doc/specs/mereological-order-raising.md:
        # "link the largest part with the smallest whole; skip when a bigger
        # part or smaller whole already subsumes the relation"). For each span i
        # (a candidate part), pick its SMALLEST STRICT container j (i != j, i in
        # j, minimal extent) -- that is the smallest whole over it; -1 when none.
        # Fixed-shape: mask the diagonal out of contained_mask, fill non-container
        # extents with +big, argmin over j. (Ties -> lowest index, the repo's
        # index tie-break.) This is the "A isa B" edge with no intervening whole.
        eye = torch.eye(K, dtype=torch.bool, device=spans.device)
        eye = eye.view((1,) * (contained_mask.dim() - 2) + (K, K))
        strict = contained_mask & (~eye)                            # [..., K, K]
        has_container = strict.any(dim=-1)                          # [..., K]
        _BIG = float(2 ** 30)
        cand_ext = torch.where(
            strict, span_extent.unsqueeze(-2),
            torch.full_like(span_extent.unsqueeze(-2), _BIG))       # [..., K, K]
        argmin_j = cand_ext.argmin(dim=-1)                          # [..., K]
        tightest_container = torch.where(
            has_container, argmin_j, torch.full_like(argmin_j, -1))  # [..., K]
        # Three-aspect routing hint (doc/specs/mereological-order-raising.md
        # "contiguity routes refine vs raise"): per whole, classify its .where
        # run-structure -- 0 = NULL (no valid runs, nothing to act on);
        # 1 = REFINE (one contiguous run = a localized singleton -> chunk finer
        # / property-tile); 2 = RAISE (>1 run = discontiguous -> raise order).
        # A computed signal from n_runs; the routing ACTION (the feedback loop)
        # consumes it later.
        route_hint = torch.where(
            n_runs <= 0, torch.zeros_like(n_runs),
            torch.where(n_runs == 1, torch.ones_like(n_runs),
                        torch.full_like(n_runs, 2)))                  # [...]
        return {"n_runs": n_runs, "n_gaps": n_gaps,
                "is_run_start": is_run_start, "valid": valid,
                "contained_mask": contained_mask, "ratio": n_runs,
                "span_extent": span_extent, "max_extent": max_extent,
                "total_extent": total_extent,
                "tightest_container": tightest_container,
                "route_hint": route_hint}


# Char-class property tiling (doc/specs/mereological-order-raising.md "Analysis
# = property-tiling"). A char-class property is a BINARY TILING of a byte input
# into {has-class} / {not} -- the analysis-side (WholeSpace π) dual of a
# synthesis chunk. ASCII byte ranges (inclusive) per class; selecting a SET of
# classes ORs them (the analysis-side OR over .index-selected properties, dual
# to PartSpace's AND over particles).
# Primitive byte properties.  These are predicates, not an exclusive token
# vocabulary: an ASCII capital satisfies both LETTER and CAPITAL.  WholeSpace
# owns one vector per primitive property; combinations are represented by
# simultaneous property activation and become concepts only after the
# PartSpace/WholeSpace streams meet in ConceptualSpace.
LETTER, DIGIT, WHITESPACE, PUNCT = 0, 1, 2, 3
CAPITAL, CONTROL, HIGH_BYTE, PAD = 4, 5, 6, 7
# Key-only sentinel for the generic "word" whole-TYPE (a whole, not a tiling
# predicate): used as a property_class_whole key, never passed to
# char_class_region (whose spans come from the whitespace analysis cut).
WORD = 100
# The two POLES of the relation-only CS symbol lattice (Alec 2026-07-02): in
# presence space NOTHING = [0,0,...] (bottom; as a PART it contributes W @ 0 = 0
# -- no edge needed) and EVERYTHING = [1,1,...] (top; as a WHOLE it contributes
# the sum of its weights -- realized as the constant-1 "everything" column of
# the percept SparseLayer, i.e. a learnable bias). A freshly-minted OBJECT
# concept B starts maximally unspecified -- Parts(B)={NOTHING},
# Wholes(B)={EVERYTHING} -- and successive refinement replaces the poles with
# concrete codes (for text: letters below, the sentence above). The ids stay
# key-only sentinels in the relation table, never tiling predicates.
EVERYTHING = 101
NOTHING = 102
UNIVERSE = EVERYTHING   # back-compat alias (pre-2026-07-02 name)
ATOM = NOTHING          # back-compat alias (pre-2026-07-02 name)
_CHAR_CLASS_RANGES = {
    LETTER: [(65, 90), (97, 122)],          # A-Z, a-z
    DIGIT: [(48, 57)],                       # 0-9
    WHITESPACE: [(9, 13), (32, 32)],         # tab, LF, VT, FF, CR, space
    PUNCT: [(33, 47), (58, 64), (91, 96), (123, 126)],   # ASCII punctuation
    CAPITAL: [(65, 90)],                     # overlaps LETTER by design
    CONTROL: [(1, 8), (14, 31), (127, 127)],
    HIGH_BYTE: [(128, 255)],                 # UTF-8 lead/continuation bytes
    PAD: [(0, 0)],                           # InputSpace NUL/pad sentinel
}


def char_class_region(byte_input, class_ids):
    """Binary-tiling region of ``byte_input`` for a SET of char classes.

    ``byte_input`` ``[..., N]`` (byte values 0..255); ``class_ids`` an iterable
    of the primitive byte-property ids above. Returns a signed
    region ``[..., N]`` in ``{+1, -1}``: ``+1`` where the byte is in ANY
    selected class (the OR-union -- the has-property whole), ``-1`` otherwise
    (the complement whole). Same ``>0 has / <=0 not`` convention as
    :meth:`Codebook.materialize_property`. A fixed 256-entry membership LUT
    (built from the selected classes, then gathered) keeps this a fixed-shape
    tensor op -- no host-side per-position control flow (the class loop is over
    the fixed selected set, not the data)."""
    if not torch.is_tensor(byte_input):
        byte_input = torch.as_tensor(byte_input)
    b = byte_input.long()
    lut = torch.zeros(256, dtype=torch.bool)
    for cid in class_ids:
        for (lo, hi) in _CHAR_CLASS_RANGES[int(cid)]:
            lut[lo:hi + 1] = True
    member = lut.to(b.device)[b.clamp(min=0, max=255)]
    return member.to(torch.float32) * 2.0 - 1.0


class PropertyTilingLayer(Layer):
    """WholeSpace char-class property tiling (doc/specs/mereological-order-
    raising.md): an ANALYSIS op that binary-tiles a byte input into
    ``{has-class}`` / ``{not}`` for a selected SET of char classes
    (``LETTER`` / ``DIGIT`` / ``WHITESPACE`` / ``PUNCT``), OR-unioned -- the
    analysis-side dual of a synthesis chunk. Parameter-free, fixed-shape (like
    :class:`RunStructureLayer`). ``forward(byte_input, class_ids)`` returns the
    signed region ``[..., N]`` in ``{+1, -1}`` (``+1`` = the has-property whole,
    ``-1`` = the complement whole), each carrying a ``.what`` (the class) and,
    via the run/containment measure over the ``+1`` runs, a ``.where``."""

    LETTER, DIGIT, WHITESPACE, PUNCT = LETTER, DIGIT, WHITESPACE, PUNCT

    def __init__(self):
        super().__init__(1, 1)              # parameter-free measure; nominal widths

    def forward(self, byte_input, class_ids):
        """Signed ``{+1,-1}`` tiling region for the OR-union of ``class_ids``."""
        return char_class_region(byte_input, class_ids)


class NegationLayer(Layer):
    """Materialize bivalent or ternary literals for Sigma/Pi logic.

    Canonical DNF keeps negation at the literal level, then builds AND
    terms over those literals and ORs the terms.  The default bivalent
    layer is the signed pair:

        forward(x) = [x, -x]

    With ``ternary=True`` the layer inserts the non-affirming residual
    from the grammar's ternary partition:

        forward(x) = [x, Ops._non_kernel(x), -x]

    For crisp signed values {-1, 0, 1}, exactly one ternary channel is
    positive: affirmation, non-affirming negation, or not-negation.
    Soft values remain a differentiable relaxation of that partition.
    """

    def __init__(self, nInput, ternary=False):
        """Initialize NegationLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        ternary = bool(ternary)
        super().__init__(nInput, (3 if ternary else 2) * nInput)
        self.ternary = ternary

    def forward(self, x):
        """Return [x, -x] or [x, non(x), -x] along the final axis."""
        if x.shape[-1] != self.nInput:
            raise ValueError(
                f"NegationLayer expected last dim {self.nInput}, "
                f"got {x.shape[-1]}")
        if self.ternary:
            return torch.cat((x, Ops._non_kernel(x, monotonic=False), -x), dim=-1)
        return torch.cat((x, -x), dim=-1)

    def reverse(self, y):
        """Collapse a literal bank back to signed variable evidence."""
        if y.shape[-1] != self.nOutput:
            raise ValueError(
                f"NegationLayer.reverse expected last dim {self.nOutput}, "
                f"got {y.shape[-1]}")
        pos = y[..., :self.nInput]
        neg_start = 2 * self.nInput if self.ternary else self.nInput
        neg = y[..., neg_start:neg_start + self.nInput]
        return 0.5 * (pos - neg)

# The grammar's NotLayer (its explicit Not) is in Language.py; the
# implicit network's Not between each Pi and its Sigma is :class:`NotLayer`
# below.

# NonLayer -- moved to Language.py (2026-05-29 grammar-file-refactor §5).


# IntersectionLayer -- moved to Language.py (2026-05-29 grammar-file-refactor §5).


# UnionLayer (ex-UnionLayer; lattice max) -- moved to Language.py (2026-05-29 §5;
# renamed 2026-07-05: 'union' is now the additive concept op).
# ChangeLayer -- moved to Language.py (2026-05-29 grammar-file-refactor §5).


# LowerLayer -- moved to Language.py (2026-05-29 grammar-file-refactor §5).


# Binary SymbolizeLayer retired by the operator catalogue (§3.4).


# ConjunctionLayer -- moved to Language.py (2026-05-29 grammar-file-refactor §5).


# DisjunctionLayer -- moved to Language.py (2026-05-29 grammar-file-refactor §5).


# IsEqualLayer -- moved to Language.py (2026-05-29 grammar-file-refactor §5).


class EqualLayer(GrammarLayer):
    """``C -> equal(C, C)`` -- geometric identity on concept bivectors.

    C-space_role identity: ``equal(A, B)`` returns the mutual-parthood
    score ``part(A, B) * part(B, A)`` on bivector activations,
    yielding 1 where A and B are co-located on the bivector cone
    and 0 where they are disjoint. Acts directly on the concept-space_role
    bivector activation; no codebook lookup is required.

    Compare with the S-space_role ``isEqual`` which produces a single
    parent symbol asserting identity — a higher-epistemic-level
    wholeness operation that cannot be expressed at the subsymbolic
    level.

    Lossy with ``(parent, parent)`` pseudo-inverse on reverse.
    """
    inverse_kind = 'search'
    relation_kind = 'equal'
    predicate_identity = 'equal'
    thought_predicate_identity = 'operation:equal'
    rule_name        = "equal"
    arity            = 2
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = True

    def __init__(self):
        """Initialize EqualLayer."""
        super().__init__(0, 0)

    def forward(self, left, right):
        """Mutual parthood: ``part(left, right) * part(right, left)``."""
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        return Ops._equal_kernel(left, right)

    def reverse(self, parent):
        """Lossy ``(parent, parent)`` pseudo-inverse."""
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            self.raise_no_inverse('a meaning fold needs its context or the candidate search')
        return parent, parent

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        return self.forward(left, right)

    def generate(self, parent):
        """Drive the reverse / generation pass."""
        return self.reverse(parent)


# PartLayer -- moved to Language.py (2026-05-29 grammar-file-refactor §5).


# Query truth carriers retired; thought returns full conceptual content.


def area_op(x, sigma=None):
    """Normalised Gaussian region area: ``min(sigma**2, 1)``.

    Args:
        x: ``[..., D]`` activation (the proposition whose extent we
            measure). Used only for device / dtype routing -- the area
            depends solely on `sigma`.
        sigma: scalar or tensor (mean reduced). When None falls back to
            `_DEFAULT_SUBSYMBOLIC_SIGMA`.

    Returns:
        Scalar tensor on `x.device` / `x.dtype` in [0, 1].
    """
    if sigma is None:
        sigma = _DEFAULT_SUBSYMBOLIC_SIGMA
    if torch.is_tensor(sigma):
        s = sigma.float().mean()
    else:
        s = float(sigma)
        s = (x.new_tensor(s) if torch.is_tensor(x) else torch.tensor(s))
    return torch.clamp(s.pow(2), max=1.0)


def luminosity_op(x_a, x_b, sigma=None):
    """Pairwise luminosity ``area - overlapArea * |t_A - t_B|`` in [-1, 1].

    Both inputs are bivector-tail activations ``[..., D]`` (D >= 2);
    the first two components carry the [pos, neg] poles. Returns a
    scalar consistent with `Mereology.Luminosity`'s pairwise term.
    """
    if sigma is None:
        sigma = _DEFAULT_SUBSYMBOLIC_SIGMA
    sigma_f = float(sigma) if not torch.is_tensor(sigma) else float(
        sigma.float().mean().item())
    a_flat = x_a.reshape(-1, x_a.shape[-1])
    b_flat = x_b.reshape(-1, x_b.shape[-1])
    overlap = _gaussian_kernel_overlap(
        a_flat, b_flat, sigma_f, sigma_f).mean()
    if x_a.shape[-1] >= 2 and x_b.shape[-1] >= 2:
        dot_a = (x_a[..., 0] - x_a[..., 1]).mean()
        dot_b = (x_b[..., 0] - x_b[..., 1]).mean()
    else:
        dot_a = x_a.mean()
        dot_b = x_b.mean()
    disagree = (dot_a - dot_b).abs()
    area = area_op(x_a, sigma_f).to(device=overlap.device, dtype=overlap.dtype)
    lum = area - overlap * disagree
    return torch.clamp(lum, min=-1.0, max=1.0)


def isa_part_op(child, parent, sigma=None):
    """One-step kernel overlap ``K(child, parent)`` in [0, 1] per the
    plan's "is the child contained in the parent at this conceptual
    order" semantics. Floating-point underflow can produce zero.
    """
    if sigma is None:
        sigma = _DEFAULT_SUBSYMBOLIC_SIGMA
    sigma_f = float(sigma) if not torch.is_tensor(sigma) else float(
        sigma.float().mean().item())
    c_flat = child.reshape(-1, child.shape[-1])
    p_flat = parent.reshape(-1, parent.shape[-1])
    overlap = _gaussian_kernel_overlap(
        c_flat, p_flat, sigma_f, sigma_f)
    return overlap.mean()


# GRAMMAR_LAYER_CLASSES -- moved to Language.py (2026-05-29 grammar-file-refactor §5). Backward-compat lookup is provided by the module-level __getattr__ at the end of this file.


# Ops whose .reverse / .generate is a continuous monotonic kernel and
# therefore preserves connectedness of the back-projected fiber. Used
# by Models.BaseModel.hoc_shape / Contiguous to decide whether a leaf
# at the bottom of the derivation tree carries trustworthy
# hyperrectangle geometry.
#
#   pi    -- multiplicative log-domain AND-fold; monotonic LDU.
#   sigma -- additive matmul; monotonic LDU.
#   lift  -- gated SigmaLayer.compose (per-rule rank gate; same LDU).
#   lower -- gated PiLayer.compose (per-rule rank gate; same LDU).
#   not   -- bivector pole swap; bijection (permutation of channels).
#   non   -- per-pole bivector complement [1-pos, 1-neg]; affine
#            self-inverse bijection on each pole.
#
# All others (intersection / union / conjunction / disjunction / equals
# / part / Contiguous / true / false / what / where / when / swap /
# query / absorb) have lossy reverse paths -- the pseudo-inverse
# `(parent, parent)` or a pole projection -- so a leaf whose path
# includes any of them carries degraded contiguity information.
CONTIGUITY_PRESERVING_OPS = frozenset({'pi', 'sigma', 'change', 'lower', 'not', 'non'})


class ConceptsFromPercepts(Layer):
    """Common interface for a first-level concept-activation readout.

    ``percepts[..., i]`` is signed evidence for ONE identified part or
    whole code, not an RMS summary of its native vector. Input positions
    must have stable (space, code) identities; output positions identify
    concepts. The caller owns that mapping, spatial alignment, candidate
    admission (normally at most eight references), and the full parallel
    content needed by reconstruction. This small dense primitive does not
    search a vocabulary or replace that content with scalar activations.

    Multiple references knit into each concept; multiple concepts may be
    present simultaneously. The result is independent tanh activations in
    [-1, 1], not a softmax over concepts. A boolean ``mask`` broadcastable
    to the input marks observed/admitted evidence. Missing references are
    omitted, not treated as observed absence (-1). With no evidence at all
    the result is zero (unknown), even if a learned bias is nonzero.

    ``forward`` and ``conceptsFromPercepts`` have the same tensor contract.
    This readout is not generally invertible: deliberately reject the
    identity ``Layer.reverse`` inherited by ordinary utility layers.
    """

    def __init__(self, nInput, nOutput):
        if not isinstance(nInput, int) or isinstance(nInput, bool) or nInput < 1:
            raise ValueError("nInput must be a positive integer")
        if not isinstance(nOutput, int) or isinstance(nOutput, bool) or nOutput < 1:
            raise ValueError("nOutput must be a positive integer")
        super().__init__(nInput, nOutput)
        # Use the existing additive substrate, but NOT its legacy atanh
        # input chart: the agreed evidence formula is tanh(b + sum(w*g*e)).
        # No inverse is claimed for a scalar concept-activation readout.
        self.sigma = SigmaLayer(nInput, nOutput, nonlinear=False,
                                invertible=False, ergodic=False)
        self.layers.append(self.sigma)

    @property
    def input_weights(self):
        """Actual connection coefficients [input code, output concept]."""
        return self.sigma.layer.W

    @property
    def concept_bias(self):
        """Per-concept bias [1, output concept], not an ergodic multiplier."""
        return self.sigma.layer.biasWeight

    def _preactivation(self, percepts, context):
        raise NotImplementedError("choose Gated or SigmaConceptsFromPercepts")

    def forward(self, percepts, *, mask=None, context=None):
        if percepts.ndim < 1 or percepts.shape[-1] != self.nInput:
            raise ValueError("percepts must end in nInput code-specific activations")
        if not percepts.is_floating_point():
            raise TypeError("percepts must be floating-point signed evidence")
        if mask is not None:
            if mask.dtype != torch.bool:
                raise TypeError("mask must be boolean; absence is an evidence value")
            mask = torch.broadcast_to(mask, percepts.shape)
            # Multiplication by zero would retain NaNs in padding. Missing
            # evidence is excluded from both the value and its gradient.
            percepts = torch.where(mask, percepts, torch.zeros_like(percepts))
        activation = torch.tanh(self._preactivation(percepts, context))
        if mask is not None:
            activation = torch.where(mask.any(dim=-1, keepdim=True), activation,
                                     torch.zeros_like(activation))
        return activation

    def conceptsFromPercepts(self, percepts, *, mask=None, context=None):
        """Named entry point; use __call__ so module hooks still run."""
        return self(percepts, mask=mask, context=context)

    def regularization_loss(self):
        """Explicit, device-local scalar; no hidden training-loop mutation."""
        return self.input_weights.new_zeros(())

    def reverse(self, y):
        raise NotImplementedError(
            "concept activation is not an inverse carrier; decode the collective field")


class GatedConceptsFromPercepts(ConceptsFromPercepts):
    r"""Learned participation followed by a weighted tanh readout.

    g_ic = sigmoid(gate_logits_ic + sum_d context_d * context_weights_dic)
    a_c  = tanh(b_c + sum_i evidence_i * g_ic * input_weights_ic)

    The gate intercept identifies a reference/concept pair; optional local
    context modulates that participation. Context is never a direct output
    shortcut. Sigmoids are not normalized against one another, and there is
    no fixed-two preference, hard top-k, STE, or automatic sparsity penalty.
    Serial recognition can use two inputs, serial construction can use
    more, and parallel recognition can keep a richer selected set.
    """

    def __init__(self, nInput, nOutput, *, context_dim=0):
        if (not isinstance(context_dim, int) or isinstance(context_dim, bool)
                or context_dim < 0):
            raise ValueError("context_dim must be a nonnegative integer")
        super().__init__(nInput, nOutput)
        self.context_dim = context_dim
        self.gate_logits = nn.Parameter(torch.zeros(nInput, nOutput))
        if context_dim:
            self.context_weights = nn.Parameter(
                torch.zeros(context_dim, nInput, nOutput))
        else:
            self.register_parameter("context_weights", None)

    def gates(self, context=None):
        """Return [I,C] or [...,I,C] participation; no evidence is consumed."""
        logits = self.gate_logits
        if context is not None:
            if not self.context_dim:
                raise ValueError("context requires context_dim > 0")
            if context.ndim < 1 or context.shape[-1] != self.context_dim:
                raise ValueError("context must end in context_dim features")
            logits = logits + torch.einsum(
                "...d,dic->...ic", context, self.context_weights)
        # An omitted context means neutral, zero-valued context, leaving
        # the learned reference-specific gate intercepts active.
        return torch.sigmoid(logits)

    def _preactivation(self, percepts, context):
        gates = self.gates(context)
        if context is not None:
            # Context may be shared across the batch, but must not expand
            # the evidence batch or silently create additional locations.
            gates = torch.broadcast_to(
                gates, (*percepts.shape[:-1], self.nInput, self.nOutput))
        weights = self.input_weights * gates
        value = torch.einsum("...i,...ic->...c", percepts, weights)
        # LinearLayer deliberately separates its affine bias from forward.
        return self.sigma.layer.forwardBias(value).reshape(
            *percepts.shape[:-1], self.nOutput)


class SigmaConceptsFromPercepts(ConceptsFromPercepts):
    r"""Simpler tanh(Sigma(e) + b), optionally with connection-wise lasso.

    R(W) = l1_lambda * sum_ic |W_ic| / nOutput

    The penalty is a mean over concepts of each concept's incoming L1
    norm. It does NOT penalize percept activations, bias, whole-codebook
    rows, or LDU factors. A code remains available to other concepts when
    one connection becomes zero. ``l1_lambda=0`` is the unregularized
    control, and no context-dependent selector is present in this variant.

    Choose ONE training route: add ``regularization_loss()`` to the smooth
    loss, OR backpropagate the smooth loss alone, take a plain SGD step,
    then call ``proximal_step_(learning_rate)``. Do not count L1 twice.
    The latter gives exact zeros via the L1 proximal operator; ordinary
    Adam plus an L1 gradient need not. Neither route guarantees a support
    budget of eight, and zero weights alone do not accelerate a dense GEMM.
    """

    def __init__(self, nInput, nOutput, *, l1_lambda=0.0):
        l1_lambda = float(l1_lambda)
        if not math.isfinite(l1_lambda) or l1_lambda < 0:
            raise ValueError("l1_lambda must be finite and nonnegative")
        super().__init__(nInput, nOutput)
        self.l1_lambda = l1_lambda

    def _preactivation(self, percepts, context):
        if context is not None:
            raise ValueError("Sigma baseline has no context selector")
        value = self.sigma(percepts)
        return self.sigma.layer.forwardBias(value).reshape(
            *percepts.shape[:-1], self.nOutput)

    def regularization_loss(self):
        return self.l1_lambda * self.input_weights.abs().sum() / self.nOutput

    @staticmethod
    def from_coefficients(percepts, coefficients, *, mask=None):
        """The same affine/tanh law for an indexed bank of concept rows.

        Each ``coefficients[..., I+1]`` row contains I input weights and
        one bias. Leading dimensions broadcast across locations; this avoids
        evaluating an entire concept inventory to read a handful of rows.
        """
        if int(coefficients.shape[-1]) != int(percepts.shape[-1]) + 1:
            raise ValueError("Sigma coefficients must contain I weights and one bias")
        if mask is not None:
            if mask.dtype != torch.bool:
                raise TypeError("evidence mask must be boolean")
            mask = torch.broadcast_to(mask, percepts.shape)
            percepts = torch.where(mask, percepts, torch.zeros_like(percepts))
        result = torch.tanh(
            (percepts * coefficients[..., :-1]).sum(dim=-1)
            + coefficients[..., -1])
        if mask is not None:
            result = torch.where(mask.any(dim=-1), result, torch.zeros_like(result))
        return result

    @torch.no_grad()
    def proximal_step_(self, learning_rate):
        """Soft-threshold W after plain SGD on the smooth loss, not Adam.

        Threshold lr*lambda/nOutput matches the exact normalization of
        regularization_loss. Bias is untouched, and a later smooth step
        may reactivate a zero edge. This is not permanent topology pruning.
        See Parikh & Boyd, Proximal Algorithms, section 6.5.2 (L1 norm).
        """
        learning_rate = float(learning_rate)
        if not math.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("learning_rate must be finite and nonnegative")
        threshold = learning_rate * self.l1_lambda / self.nOutput
        if threshold:
            weight = self.input_weights
            weight.copy_(weight.sign() * (weight.abs() - threshold).clamp_min(0))
        return self


class PiLayer(GrammarLayer):
    r"""Multiplicative chart map used by the grammar's LowerLayer:
    ``[-1, 1] -> [-1, 1]``.

    Lower owns the operand assembly and dispatch. Perceptual towers use
    their native meronomies; they do not own this fold.

    Both modes share the symmetric log-domain embedding (1+x)/(1-x):

        Forward:  z = _from_mult(exp(W @ log(_to_mult(x)) + b))
        Reverse:  x = _from_mult(exp(W^-^1 @ (log(_to_mult(z)) - b)))

    Entry transform (1+x)/(1-x) = exp(2*atanh(x)):
        x = 0  ->  1  ->  log = 0   : absent = multiplicative identity
        x = +k and x = -k produce equal and opposite log-space contributions

    Exit transform (y-1)/(y+1) is the exact inverse. In ``nonlinear=True``
    mode this gives ``tanh(W @ atanh(x) + b/2)``; a following bounded
    Sigma chart cancels that tanh away from clipping. ``nonlinear=False``
    instead retains the exponential output, ``exp(2*W @ atanh(x) + b)``.
    Those exponential features remain nonlinear under a linear Sigma readout.

    ``monotonic`` selects the weight constraint:
        monotonic=True:  W >= 0 (NonNegativeInvertibleLinearLayer) -- ordering preserved
        monotonic=False: W unrestricted (InvertibleLinearLayer) -- bitonic response
    """

    _eps = 1e-6

    substrate = True
    host_reverse_method = '_pi_reverse'

    def __init__(self, nInput, nOutput, ergodic=False, naive=True,
                 invertible=False, hasBias=True, stable=True,
                 monotonic=False, nonlinear=True,
                 butterfly=False, N=None):
        """Initialize PiLayer; allocate state for the class contract.

        See class docstring for invariants.

        ``butterfly`` / ``N`` (Stage 5, doc/plans/2026-05-26-two-loop-
        pi-sigma-substrate.md): when ``butterfly=True``, the layer
        delegates ``forward`` / ``reverse`` to the inherited
        GrammarLayer butterfly cascade. ``N`` is the per-position
        slot count and must be a power of two; ``nInput == nOutput``
        defines D. The per-pair op is pi-style (atanh -> matmul ->
        tanh) applied at each cascade node.
        """
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)
        self.invertible = invertible
        self.stable     = stable
        self.hasBias    = hasBias
        self.monotonic  = monotonic
        self.nonlinear  = nonlinear
        if self.butterfly:
            # Butterfly mode owns the per-position weight cascade;
            # the legacy unary inner layer is not constructed.
            self.layer = None
        else:
            if invertible:
                if monotonic:
                    self.layer = NonNegativeInvertibleLinearLayer(nInput, nOutput, hasBias=hasBias,
                                                                  naive=naive, ergodic=ergodic,
                                                                  stable=stable)
                else:
                    self.layer = InvertibleLinearLayer(nInput, nOutput, hasBias=hasBias,
                                                       naive=naive, ergodic=ergodic,
                                                       stable=stable)
            else:
                self.layer = LinearLayer(nInput, nOutput, hasBias=hasBias)
            self.layers.append(self.layer)

    @property
    def bias(self):
        if self.layer is None:
            return None
        return self.layer.bias
    @property
    def var(self):
        if self.layer is None:
            return None
        return self.layer.var

    def resample_noise(self):
        """Resample noise.

        See class docstring for the operation contract.
        """
        if self.layer is not None:
            self.layer.resample_noise()

    # -- Symmetric domain transforms ----------------------------------

    # Per-instance switch for the bounded backward of the charts (grammar
    # fold layers set it; space-level layers keep the exact derivative).
    _bounded_backward = False

    # Slope cap of the log-odds chart's GRADIENT (straight-through): the
    # exact chart ``2*atanh(x)`` has derivative ``2/(1-x^2)``, 2e6 at the
    # clamp; nested folds over a long packed row compounded it 100x per
    # level into NaN (2026-09-11, packed FineWeb rows). Beyond ``|x| = 0.9``
    # the backward uses the tangent slope at 0.9 (10.5); the forward value
    # is unchanged.
    _ODDS_SLOPE_CAP_AT = 0.9

    def _log_mult(self, x):
        """``log(_to_mult(x))`` = ``2*atanh(x)``, forward exact (with the
        domain clamp), backward with a bounded slope (see the class note).
        A custom Function keeps the forward expression byte-identical and
        saves only ``x``."""
        if not self._bounded_backward:
            return torch.log(self._to_mult(x))
        return _BoundedLogMult.apply(x, float(self._eps), self._ODDS_SLOPE_CAP_AT)

    def _to_mult(self, x):
        """Map [-1, 1] -> (0, inf), identity at 0 -> 1.

        The clamp into the open ``(-1, 1)`` interval is UNCONDITIONAL:
        ``(1 + x)/(1 - x)`` is positive only there, and its result
        always feeds a ``log`` (the forward fold for both ``nonlinear``
        settings, and the ``nonlinear=True`` reverse). An input at or
        outside ``+-1`` -- e.g. an un-normalized percept on an untrained
        model, since percept normalization runs AFTER ``pi.forward`` --
        would otherwise make the ratio ``<= 0`` and inject
        ``log(<=0) = NaN``. Enforcing the documented ``[-1, 1]`` domain
        keeps the fold finite; strictly in-domain values
        (``|x| < 1 - eps``) are unchanged. The clamp does NOT swallow
        non-finite input (``clamp(nan/inf)`` stays nan/inf), so a genuine
        upstream divergence still propagates and fails loud.
        """
        x = x.clamp(-1 + self._eps, 1 - self._eps)
        return (1 + x) / (1 - x)

    def _from_mult(self, y):
        """Map (0, inf) -> (-1, 1), identity at 1 -> 0."""
        return (y - 1) / (y + 1)

    # -- Butterfly per-pair op (Stage 5) ------------------------------
    def _butterfly_pair_op(self, x_pair, W_node):
        """Pi-style per-pair op for the butterfly cascade.

        atanh -> einsum -> tanh applied per pair. The atanh / tanh
        framing is the unary pi math (the multiplicative AND fold in
        log-mult domain reduces to the same atanh-> linear -> tanh
        kernel once the bias term is dropped, which the cascade does
        intentionally -- the per-node weights carry all parametric
        flexibility).
        """
        if self.nonlinear:
            x_pair = bounded_atanh(x_pair, bounded=self._bounded_backward)
        out = torch.einsum('bmi,mij->bmj', x_pair, W_node)
        if self.nonlinear:
            out = torch.tanh(out)
        return out

    def _butterfly_pair_op_reverse(self, y_pair, W_inv_node):
        """Reverse of ``_butterfly_pair_op``; inverts the per-pair op."""
        if self.nonlinear:
            y_pair = bounded_atanh(y_pair, bounded=self._bounded_backward)
        out = torch.einsum('bmi,mij->bmj', y_pair, W_inv_node)
        if self.nonlinear:
            out = torch.tanh(out)
        return out

    # -- forward / reverse --------------------------------------------

    def compute_forward(self, x, binary=False, gate=None):
        """Pure ungated Pi computation for a recurrent HOP body."""
        if self.butterfly:
            if binary:
                x = Ops.top2_select_ste(x)
            l = self._log_mult(x)
            wl = self._butterfly_forward(l)
            return torch.tanh(wl / 2) if self.nonlinear else torch.exp(wl)
        if binary:
            x = Ops.top2_select_ste(x)
        l = self._log_mult(x)
        if hasattr(self.layer, "functional_forward"):
            l = l.to(self.layer.d.device)
            wl = self.layer.functional_forward(l, gate=gate)
        else:
            W = self.layer.compute_W_current()
            l = l.to(W.device)
            wl = l @ W + self.layer._effective_bias()
        return torch.tanh(wl / 2) if self.nonlinear else torch.exp(wl)

    def forward(self, x, binary=False, gate=None):
        """Apply the log-domain multiplicative AND fold.

        ``binary=True`` selects the top-2 input operands (by |x|) via
        Ops.top2_select_ste before the entry transform; the rest drop
        to 0 in raw domain -> 1 (mult-identity) in mult-domain ->
        factor 1 in the product, i.e. irrelevant to the AND.  Backward
        is STE -- gradient flows to every input as if no selection ran.

        ``gate`` (optional): per-call ``[rank]`` tensor stashed on
        ``self.layer._current_gate`` so that ``compute_W_current``
        -> ``_d_effective`` picks it up. Used by rule layers
        (ChangeLayer / LowerLayer) for low-rank operator slicing.

        Butterfly mode: wrap the FFT-style element-pair cascade with
        the pi log-domain transforms (``_to_mult`` / log / cascade /
        exp / ``_from_mult``). The cascade replaces the ``W @ l``
        linear core in log-mult space; the surrounding nonlinearity
        preserves the pi semantics.
        """
        if self.butterfly:
            if binary:
                x = Ops.top2_select_ste(x)
            l = self._log_mult(x)
            wl = self._butterfly_forward(l)
            if self.nonlinear:
                out = torch.tanh(wl / 2)
            else:
                out = torch.exp(wl)
            return out
        if not self.layer.ergodic:
            return self.compute_forward(x, binary=binary, gate=gate)
        # Inline inner-forward: log-domain multiplicative AND fold.
        self.layer._current_gate = gate
        try:
            if self.layer.ergodic:
                self.resample_noise()
            W = self.layer.compute_W_current()
            x = x.to(W.device)
            if binary:
                x = Ops.top2_select_ste(x)
            l = self._log_mult(x)
            wl = l @ W
            b = self.layer._effective_bias()
            wl = wl + b
            if self.nonlinear:
                out = torch.tanh(wl / 2)
            else:
                out = torch.exp(wl)
        finally:
            self.layer._current_gate = None
        return out

    def reverse(self, y, gate=None):
        """Recover x from y.  Requires invertible=True.

        ``gate`` flows through ``compute_Winverse_current`` ->
        ``_d_effective`` -> ``1/(d * gate)``.

        Butterfly mode: wrap ``_butterfly_reverse`` with pi log-domain
        transforms symmetric to forward.
        """
        if self.butterfly:
            if self.nonlinear:
                l = self._log_mult(y)
            else:
                # ``nonlinear=False`` forward emits a positive mult-domain
                # value (``exp(wl) in (0, inf)``); the reverse ``log`` needs
                # that domain. A reconstruction seed driven from an arbitrary
                # (signed) idea can land <= 0 here -- clamp to the log domain
                # so the leg stays finite instead of injecting
                # ``log(<=0) = NaN``. NaN/Inf inputs (a genuine upstream
                # divergence) still propagate through the clamp and fail loud
                # downstream -- the clamp rescues only finite out-of-domain
                # values, it does not swallow non-finite ones.
                l = torch.log(y.clamp(min=self._eps))
            lx = self._butterfly_reverse(l)
            # ``tanh(lx/2)`` equals ``_from_mult(exp(lx))`` for finite ``lx``
            # but is saturation-safe (no ``inf/inf = NaN`` on overflow), so it
            # serves both the nonlinear and the former ``_from_mult(exp)``
            # branch.
            out = torch.tanh(lx / 2)
            return out
        # Inline inner-reverse: log-domain multiplicative AND fold inverse.
        self.layer._current_gate = gate
        try:
            W_inv = self.layer.compute_Winverse_current()
            y = y.to(W_inv.device)
            if self.nonlinear:
                l = self._log_mult(y)
            else:
                # See the butterfly branch above: ``nonlinear=False`` reverse
                # expects ``y`` in the positive mult-domain the forward emits.
                # Clamp to the log domain so a signed reconstruction seed
                # stays finite, while NaN/Inf still propagate (fail-loud
                # preserved -- the clamp does not swallow non-finite input).
                l = torch.log(y.clamp(min=self._eps))
            b = self.layer._effective_bias()
            lx = (l - b) @ W_inv
            # ``tanh(lx/2)`` == ``_from_mult(exp(lx))`` but saturation-safe.
            out = torch.tanh(lx / 2)
            if self.layer.ergodic:
                self.resample_noise()
        finally:
            self.layer._current_gate = None
        return out

    def factorize_over_set(self, y, M, gate=None):
        r"""π-FACTORIZE a fold into M EQUAL factors -- the log-domain DUAL of
        :meth:`SigmaLayer.generate`'s balanced split (doc/specs/mereological-
        order-raising.md "Ramsification with the towers"; the π-analyse split's
        property-source). The π forward folds factors MULTIPLICATIVELY (their
        log-memberships SUM through ``W``); this recovers the summed
        log-membership ``lx = (log(_to_mult(y)) - b) @ W^-1`` exactly as
        :meth:`reverse`, then SPLITS IT EQUALLY by ``M`` and exits, returning ONE
        representative factor ``[..., nInput]`` in ``[-1, 1]`` (the M factors are
        equal, exactly as ``σ.generate`` returns equal halves). ``M == 1``
        reduces to :meth:`reverse`. Where σ splits a SUM by M in the atanh
        domain, π splits a PRODUCT by M in the log-mult domain. Requires
        ``invertible=True``; round-trips (re-folding M equal copies recovers
        ``y``)."""
        M = max(1, int(M))
        if self.butterfly:
            if self.nonlinear:
                l = self._log_mult(y)
            else:
                l = torch.log(y.clamp(min=self._eps))
            lx = self._butterfly_reverse(l)
            return torch.tanh((lx / float(M)) / 2.0)
        self.layer._current_gate = gate
        try:
            W_inv = self.layer.compute_Winverse_current()
            y = y.to(W_inv.device)
            if self.nonlinear:
                l = self._log_mult(y)
            else:
                l = torch.log(y.clamp(min=self._eps))
            b = self.layer._effective_bias()
            lx = (l - b) @ W_inv
            out = torch.tanh((lx / float(M)) / 2.0)
            if self.layer.ergodic:
                self.resample_noise()
        finally:
            self.layer._current_gate = None
        return out

    # -- Binary tensor ops (chart parser) -----------------------------
    #
    # ``forward(x: [..., D])`` is the unary feature-fold form. The
    # chart parser needs the *binary* form: combine two operand
    # vectors (one per child span) into one parent vector via the
    # same parameterization. For the AND-fold, the natural binary
    # semantics is multiplication in mult-domain == addition in
    # log-mult domain: log_mult(left) + log_mult(right) is then
    # passed through the same W + b + tanh-half pipeline as the
    # unary form. ``decompose`` closes the loop with a balanced
    # split so the chart can also push parent gradients back into
    # child cells.
    def compose(self, left, right, gate=None):
        """Binary AND fold: combine two ``[..., D]`` operands into one.

        Args:
            left, right: ``[..., D]`` in [-1, 1].
            gate: optional per-call ``[rank]`` multiplier on the inner
                LDU's diagonal (used by LowerLayer for low-rank slicing).

        Returns:
            ``[..., nOutput]`` in [-1, 1].
        """
        if not self.layer.ergodic or torch.compiler.is_compiling():
            # ``PiLayer(invertible=False)`` owns a plain LinearLayer, which
            # has ``W`` but no LDU diagonal ``d``.  Composition is valid for
            # both variants; choose the device from the registered parameters
            # instead of assuming the invertible implementation.
            device = next(self.layer.parameters()).device
            left = left.to(device)
            right = right.to(device)
            if self.nonlinear:
                l_l = self._log_mult(left)
                l_r = self._log_mult(right)
            else:
                l_l = torch.log(left)
                l_r = torch.log(right)
            l_sum = l_l + l_r
            if hasattr(self.layer, "functional_forward"):
                wl = self.layer.functional_forward(l_sum, gate=gate)
            else:
                # Plain LinearLayer (the non-invertible Pi variant) has no
                # functional LDU helper; apply its current affine map directly.
                wl = (l_sum @ self.layer.compute_W_current()
                      + self.layer._effective_bias())
            return torch.tanh(wl / 2) if self.nonlinear else torch.exp(wl)
        self.layer._current_gate = gate
        try:
            if self.layer.ergodic:
                self.resample_noise()
            W = self.layer.compute_W_current()
            left = left.to(W.device)
            right = right.to(W.device)
            if self.nonlinear:
                l_l = self._log_mult(left)
                l_r = self._log_mult(right)
            else:
                l_l = torch.log(left)
                l_r = torch.log(right)
            l_sum = l_l + l_r
            wl = l_sum @ W
            b = self.layer._effective_bias()
            wl = wl + b
            if self.nonlinear:
                return torch.tanh(wl / 2)
            return torch.exp(wl)
        finally:
            self.layer._current_gate = None

    def generate_functional(self, parent, gate=None, W_inv=None, reference=None,
                            reference_side=None):
        """``generate`` without module mutation (compiled reverse loops):
        the same balanced split through the tied inverse; ``W_inv`` is the
        inner layer's precomputed inverse (optional)."""
        if not self.nonlinear:
            raise RuntimeError("generate_functional requires nonlinear pi")
        log_mult_y = self._log_mult(parent)
        b = self.layer._effective_bias()
        s = self.layer.functional_reverse(log_mult_y - b, gate=gate, W_inv=W_inv)
        op = torch.tanh(s * 0.25)
        if reference is None:
            return op, op
        right, known = reference_side
        remainder = torch.tanh((s - self._log_mult(reference)) * .5)
        left = torch.where(right[:, None], remainder, reference)
        right_value = torch.where(right[:, None], reference, remainder)
        return torch.where(known[:, None], left, op), torch.where(known[:, None], right_value, op)

    def generate(self, parent, gate=None):
        """Inverse of compose; balanced split.

        Given ``y = tanh((W @ (log_mult(left) + log_mult(right)) + b)
        / 2)`` recover the pre-transform sum
        ``s = log_mult(left) + log_mult(right)`` and assign
        ``left == right == _from_mult(exp(s/2))``. Round-trip
        ``compose(*generate(y)) == y`` when the inner layer is
        invertible.

        Args:
            parent: ``[..., nOutput]`` in [-1, 1].
            gate: same gate passed to ``compose``.

        Returns:
            ``(left, right)``: each ``[..., nInput]`` in [-1, 1].

        Requires ``invertible=True``.
        """
        self.layer._current_gate = gate
        try:
            W_inv = self.layer.compute_Winverse_current()
            parent = parent.to(W_inv.device)
            if self.nonlinear:
                log_mult_y = self._log_mult(parent)
            else:
                log_mult_y = torch.log(parent)
            b = self.layer._effective_bias()
            s = (log_mult_y - b) @ W_inv
            half = s * 0.5
            if self.nonlinear:
                op = self._from_mult(torch.exp(half))
            else:
                op = torch.exp(half)
            if self.layer.ergodic:
                self.resample_noise()
            return op, op
        finally:
            self.layer._current_gate = None

    @staticmethod
    def test():
        """Self-test; verifies the round-trip / invariant."""
        nBatch, nInput, nOutput = 5, 3, 4
        layer = PiLayer(nInput=nInput, nOutput=nOutput, nonlinear=True)
        device = next(layer.parameters()).device
        # Inputs in [-1, 1]
        x = torch.rand((nBatch, 6, nInput), device=device) * 2 - 1
        layer.set_sigma(0.999)
        y = layer(x)
        assert y.shape == (nBatch, 6, nOutput), f"shape mismatch: {y.shape}"
        assert torch.isfinite(y).all(), "PiLayer forward produced non-finite values"
        assert torch.all(y >= -1) and torch.all(y <= 1), "PiLayer output must be in [-1, 1]"
        print(f"PiLayer forward: input {x.shape} -> output {y.shape}")

        def check_roundtrip(desc, **kwargs):
            """Check roundtrip.

            See class docstring for the operation contract.
            """
            kw = dict(nInput=3, nOutput=6, invertible=True, nonlinear=True)
            kw.update(kwargs)
            layer = PiLayer(**kw)
            device = next(layer.parameters()).device
            nI = kw['nInput']
            # Inputs in [-1, 1]
            inputs = [('3D [B,S,nIn]', torch.rand(16, 5, nI, device=device) * 2 - 1),
                      ('2D [B,nIn]',   torch.rand(16, nI,    device=device) * 2 - 1)]
            for tag, x in inputs:
                layer.set_sigma(0.0)
                y = layer.forward(x)
                x_recon = layer.reverse(y)
                error = torch.norm(x - x_recon) / torch.norm(x)
                assert error < 1e-4, f"{desc} {tag}: reconstruction error {error:.2e}"
            print(f"  {desc}: OK")

        def check_stability(desc, **kwargs):
            """Check stability.

            See class docstring for the operation contract.
            """
            kw = dict(nInput=3, nOutput=6, invertible=True, stable=True,
                      nonlinear=True)
            kw.update(kwargs)
            layer = PiLayer(**kw)
            device = next(layer.parameters()).device
            nI = kw['nInput']
            dtype = next(layer.parameters()).dtype
            layer.set_sigma(0.0)

            # Test boundary values in [-1, 1]
            x_edge = torch.tensor(
                [[-1.0] * nI,
                 [0.0] * nI,
                 [1.0] * nI,
                 [-0.5, 0.0, 0.5][:nI] if nI <= 3 else [-0.5, 0.0, 0.5] + [0.25] * (nI - 3)],
                device=device,
                dtype=dtype,
            )

            y = layer.forward(x_edge)
            assert torch.isfinite(y).all(), f"{desc}: forward produced non-finite values"
            assert torch.all(y >= -1) and torch.all(y <= 1), f"{desc}: output outside [-1, 1]"

            x_recon = layer.reverse(y)
            assert torch.isfinite(x_recon).all(), f"{desc}: reverse produced non-finite values"
            print(f"  {desc}: OK")

        print("Invertible PiLayer roundtrip variations:")
        check_roundtrip("naive=T hasBias=T", naive=True,  hasBias=True)
        check_roundtrip("naive=T hasBias=F", naive=True,  hasBias=False)
        check_roundtrip("naive=F hasBias=T", naive=False, hasBias=True)
        check_roundtrip("naive=F hasBias=F", naive=False, hasBias=False)
        check_roundtrip("square nIn=nOut=6", naive=True,  hasBias=False, nInput=6, nOutput=6)
        check_roundtrip("ergodic naive=T hasBias=F", naive=True,  hasBias=False, ergodic=True)
        check_roundtrip("ergodic naive=T hasBias=T", naive=True,  hasBias=True,  ergodic=True)
        check_roundtrip("ergodic naive=F hasBias=T", naive=False, hasBias=True,  ergodic=True)

        print("Stable PiLayer boundary variations:")
        check_stability("stable naive=T hasBias=T", naive=True, hasBias=True)
        check_stability("stable naive=T hasBias=F", naive=True, hasBias=False)
        check_stability("stable naive=F hasBias=T", naive=False, hasBias=True)
        check_stability("stable naive=F hasBias=F", naive=False, hasBias=False)
        check_stability("stable square nIn=nOut=6", naive=True, hasBias=False, nInput=6, nOutput=6)
        print("PiLayer tests passed.")


class PiLayer2(Layer):
    r"""Membership-domain analysis fold (MeronomySpec §4; MeronomyPlan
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
    r"""Membership-domain synthesis fold (MeronomySpec §4; MeronomyPlan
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


def membership_log(m):
    """``log(clamp(m, EPS_LOG, 1))`` whose derivative passes for
    ``EPS_LOG < m <= 1``, one included, and is zero outside."""
    inside = (m > EPS_LOG) & (m <= 1.0)
    return torch.log(torch.where(inside, m, m.clamp(EPS_LOG, 1.0)))


def signed_lanes(value, dim=-1):
    """A signed value as its two unsigned parts, for then against.

    ``.5`` is ``(.5, 0)`` and ``-.5`` is ``(0, .5)``; the two are never both
    above zero. At exactly zero the derivative reaches both lanes, so a
    value that starts at zero can be taught through either.
    """
    zero = torch.zeros((), dtype=value.dtype, device=value.device)
    return torch.stack((torch.where(value < 0, zero, value),
                        torch.where(value > 0, zero, -value)), dim)


class PiLayer3(Layer):
    r"""A Pi of unsigned rows on two lanes.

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
    r"""A Sigma of signed concepts: ``y = tanh(x U)``, one number in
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


class NotLayer(Layer):
    """Parameter-free evidence chart. The global setting selects the
    reduced pair or the two independently charted sums. Algebra on signed
    values uses the sign of the selected read to route contrary evidence.
    """

    def __init__(self, things, scale=None):
        super().__init__(int(things), 2 * int(things))
        self.things = int(things)
        policy = TheXMLConfig.get('architecture.collapseEveryOrder', default='yes')
        self.optional_collapse = scale is None and policy == 'optional'
        if scale is None:
            scale = int(policy == 'yes')
        self.scale = float(scale)
        if not 0. <= self.scale <= 1.:
            raise ValueError('the Not\'s scale is from 0 to 1')

    @staticmethod
    def difference(lanes):
        """Each thing's value, for less against, from its two lanes ``[..., 2]``."""
        return clamp_activation(lanes[..., 0] - lanes[..., 1], -1., 1.)

    def forward(self, values):
        """The value and the not-value of each thing, ``[P, ..., 2]``, from
        the values ``[P, ...]``."""
        return torch.stack((values, -self.scale * values), -1)

    def from_sums(self, sums, *, nonlinear=True):
        """Chart the Sigma's nonnegative for and against sums, on the last axis."""
        if self.scale:
            value = sums[..., 0] - sums[..., 1]
            return signed_lanes(torch.tanh(value) if nonlinear else clamp_activation(value, -1., 1.))
        return torch.tanh(sums)

    def unchart(self, lanes, *, nonlinear=True):
        """Recover the signed sum for the inverse LDU from charted evidence."""
        if not self.scale:
            lanes = bounded_atanh(lanes, EPS_LOG)
            return lanes[..., 0] - lanes[..., 1]
        value = lanes[..., 0] - lanes[..., 1]
        return bounded_atanh(value, EPS_LOG) if nonlinear else value

    def factor(self, negated, like):
        """What each read multiplies its source by, ``[E]``: one on a value,
        ``-scale`` on a not-value (``negated``)."""
        negated = negated.to(like.device)
        return torch.where(negated, like.new_full((), -(self.scale or 1.)), like.new_ones(()))

    @staticmethod
    def exchange(lanes, sign):
        """Two lanes ``[E, ..., 2]`` carried through signs ``sign`` ``[E]``
        (one or minus one, the sign of the effective weight that read them)
        on the way down, in one operation: as they are at one, exchanged at
        minus one, so that for less against is the sign times the pair's."""
        n = sign.to(lanes).reshape(-1, *([1] * (lanes.ndim - 1)))
        return (1. + n) * .5 * lanes + (1. - n) * .5 * lanes.flip(-1)


def lane_coefficients(value, adjustment):
    """Signed coefficients of the for and against inputs to one Sigma entry."""
    return torch.stack((value, adjustment - value), -1)


def counted_lanes(lanes, weights):
    """Assign each scalar lane to the pile named by its own coefficient."""
    positive = weights >= 0
    amounts = lanes * weights
    return torch.stack((torch.where(positive, amounts, 0.).sum(-1),
                        torch.where(positive, 0., -amounts).sum(-1)), -1)


def weight_signs(weights):
    """Each weight's sign ``[E]``: one at or above zero, minus one below."""
    return torch.where(weights < 0, -weights.new_ones(()), weights.new_ones(()))


class _EntryIndex:
    """The entries of a sparse matrix grouped by one key (a concept, or a
    row read), on the device: a compressed part (``start`` ``[keys + 1]``
    and ``order``) over the first ``indexed`` entries, and the entries
    added since, kept by key on the host until there are as many of them as
    are indexed, when the compressed part is written again. So an addition
    costs a constant amortized, and the entries of a set of keys are found
    at the cost of those entries."""

    def __init__(self, keys, device):
        self.keys = int(keys)
        self.start = torch.zeros(self.keys + 1, dtype=torch.long, device=device)
        self.order = torch.zeros(0, dtype=torch.long, device=device)
        self.indexed = 0
        self.tail = {}
        self.pending = 0
        self._host = None

    def rebuild(self, key_of, n):
        key_of = key_of[:n]
        self.order = torch.argsort(key_of, stable=True)
        self.start = torch.cat((key_of.new_zeros(1),
                                torch.bincount(key_of, minlength=self.keys).cumsum(0)))
        self.indexed, self.tail, self.pending = int(n), {}, 0
        self._host = None

    def add(self, key, entry, key_of):
        self.tail.setdefault(int(key), []).append(int(entry))
        self.pending += 1
        if self.pending >= max(64, self.indexed):
            self.rebuild(key_of, entry + 1)

    def of(self, key):
        key = int(key)
        # Host consumers need topology, never the live entry weights. Copy
        # this immutable compressed prefix once per rebuild, not two scalar
        # reads and a transfer for every row at every look. Pending additions
        # already have a host index; device gathers still use start/order.
        if self._host is None:
            self._host = self.start.tolist(), self.order.tolist()
        start, order = self._host
        return order[start[key]:start[key + 1]] + self.tail.get(key, [])

    def gather(self, keys):
        """The entries of ``keys`` ``[K]`` (distinct) and the position in
        ``keys`` of each, ``([E], [E])``."""
        device = self.order.device
        begin, end = self.start[keys], self.start[keys + 1]
        lengths = end - begin
        slot = torch.repeat_interleave(torch.arange(len(keys), device=device), lengths)
        offset = torch.arange(int(lengths.sum()), device=device) - torch.repeat_interleave(
            lengths.cumsum(0) - lengths, lengths)
        entries = self.order[torch.repeat_interleave(begin, lengths) + offset]
        if self.tail:
            extra = [(k, e) for k, key in enumerate(keys.tolist()) for e in self.tail.get(key, ())]
            if extra:
                more = torch.tensor(extra, dtype=torch.long, device=device)
                slot, entries = torch.cat((slot, more[:, 0])), torch.cat((entries, more[:, 1]))
        return entries, slot


def sigma_fold(weights, concepts, inputs, values, size):
    """The read of a sparse Sigma of the concepts above order zero: ``size``
    concepts' signed values, ``[size, ...]``, from the entries' signed
    weights ``weights`` ``[E]`` of concepts ``concepts`` ``[E]`` on the
    values (for less against) ``values`` ``[P, ...]`` at ``inputs`` ``[E]``:
    ``tanh`` of each concept's sum (:func:`sigma_sums`)."""
    return torch.tanh(sigma_sums(weights, concepts, inputs, values, size))


def sigma_sums(weights, concepts, inputs, values, size):
    """Each concept's sum before the chart, ``[size, ...]``: the sum over its
    entries of the signed weight times the input's value."""
    terms = weights.to(values).reshape(-1, *([1] * (values.ndim - 1))) * values.index_select(0, inputs)
    return values.new_zeros(int(size), *values.shape[1:]).index_add(0, concepts, terms)


def unit_apply(x, source, target, value):
    """``x @ (I + N)`` along the first axis, ``N`` holding ``value`` at
    ``(source, target)``: each target gains its source's value times the
    entry. Scatters, no full matrix."""
    shape = (-1,) + (1,) * (x.ndim - 1)
    return x.index_add(0, target, x.index_select(0, source) * value.to(x).reshape(shape))


def unique_fixed(values, fill, size):
    """The distinct entries of ``values`` ``[n]`` in ascending order, then
    ``fill`` (at or above every entry) to ``size`` entries: a fixed shape
    whatever the count, ``size`` at least the count of distinct entries."""
    held = values.sort().values
    first = torch.ones_like(held, dtype=torch.bool)
    first[1:] = held[1:] != held[:-1]
    rank = first.cumsum(0) - 1
    return held.new_full((size,), fill).scatter(0, rank, held)


def first_held(mask, size):
    """The positions of the first ``size`` entries of ``mask`` ``[n]``
    that hold, in their order, padded by positions that do not, and
    whether each holds: a fixed count by a stable sort, no host read."""
    at = torch.argsort((~mask).to(torch.uint8), stable=True)[:size]
    return at, mask.index_select(0, at)


def _pow2_bound(count, cap, floor=64):
    """Round ``count`` up to a power-of-two capacity floor for stable compiled bounds."""
    n = int(count)
    if n <= 0:
        return 0
    target = max(int(floor), n)
    return min(int(cap), max(n, 1 << (target - 1).bit_length()))


def unit_solve(y, source, target, value, steps):
    """``x`` with ``x @ (I + N) = y``, ``N`` strict (its entries make no
    cycle): ``x <- y - x @ N``, ``steps`` times from ``x = y``. Since
    ``(I + N)^-1 = I - N + N^2 - ...`` ends after as many terms as the
    longest chain of entries, that many steps are exact."""
    shape = (-1,) + (1,) * (y.ndim - 1)
    x = y
    for _ in range(int(steps)):
        x = y.index_add(0, target, -(x.index_select(0, source) * value.reshape(shape)))
    return x


class SparseLDULayer(Layer):
    r"""A sparse LDU (rule 78, §19.122): ``W = L D U`` in
    :class:`InvertibleLinearLayer`'s row-vector form, ``x @ L @ D @ U``, with
    the strict triangles of L and U stored as entries and D a full vector.
    The learned numbers are the factors: D's diagonal and the entries of the
    two triangles, not the entries of W.

    *Slots.* The layer's own index is a slot. A slot holds at most one input
    and at most one output, and its diagonal is D's: an entry of output
    ``row`` on ``input`` whose two are held by one slot is that slot's
    diagonal; every other entry is an entry of U, or of L, from the input's
    slot to the output's slot. An entry is placed when it is added: an input
    and an output with no slot take a new slot together (the entry is its
    diagonal); one with no slot joins the other's slot where the other's
    slot has room for it (the entry is again its diagonal), or else takes a
    new slot of its own; two in different slots are joined by an entry of U.
    An entry at nothing makes no diagonal (D at nothing would pass nothing
    on through its slot): its input and its output take slots of their own.
    The slots are at most ``nInput + nOutput``: a slot that holds only an
    input or only an output has D at one and is the padding.

    *The triangles.* U's entries make no cycle, so they are a strict
    triangle in the order of their levels; the way back needs only that and
    the longest chain. An entry whose U entry would close a cycle (an output
    that reads, through other outputs' rows, the row of its own slot) goes
    in L: no output leaves its slot. Since an entry of L goes from a slot
    above to a slot below in U's order, L's entries make no cycle either
    (while entries are only added; an entry that would close a cycle of
    both after a removal is refused). The layer keeps each slot's level in
    each triangle on the host, raised along the chains below a new entry
    when it is added, and each triangle's longest chain with it.

    *The values.* Each entry is one learned number, ``value``: a diagonal is
    its slot's ``d``, an entry of U from slot ``a`` to ``b`` is ``U_ab``, an
    entry of L ``L_ab``. W is their product: at an entry of U it is
    ``d_a U_ab``, at an entry of L ``L_ab d_b``, and an entry of L from
    ``a`` to ``b`` with an entry of U from ``b`` to ``c`` gives W an entry
    ``L_ab d_b U_bc`` at the pair ``(a, c)``, as a full LDU has.
    :meth:`w` is W at each stored entry's own pair, the products that fall
    there included. An entry is written at a weight of W (:meth:`add`,
    :meth:`set_w`): its factor is that weight, less the products at its
    pair, over the ``d`` that scales it; and W at every other stored pair
    that the write changes (through a ``d`` that scales it or a product
    that falls there) is kept as it was, its factor solved again. So W at
    each stored pair is the weight written there, and a product of L and U
    adds to W only at a pair that holds no entry. Where the weights written
    make W singular on its slots, a ``d`` solves to nothing (the way back
    is then the pseudoinverse), and an entry that ``d`` scales can no
    longer be written exactly.

    *The way up* (:meth:`up`) is scatters: L, then D, then U. *The way back*
    (:meth:`back`) is exact where every slot has its output: U undone by
    :func:`unit_solve` as many times as U's longest chain, D divided out, L
    undone in its longest chain. It refuses nothing: an output not given (a
    slot with no output) is taken at nothing, and a ``d`` at nothing passes
    nothing back, which is the pseudoinverse that the padded D gives.

    Storage is allocated at construction and grown into: ``entries``
    entries and ``nInput + nOutput`` slots. The slots are not saved; they
    are placed again from the entries, in their order, when the layer is
    loaded.
    """

    DIAGONAL, UPPER, LOWER = 0, 1, 2

    def __init__(self, nInput, nOutput, entries):
        super().__init__(int(nInput), int(nOutput))
        entries = int(entries)
        if self.nInput < 1 or self.nOutput < 1 or entries < 1:
            raise ValueError('a sparse LDU needs room for inputs, outputs and entries')
        self.value = nn.Parameter(torch.zeros(entries))
        self.register_buffer('entry_row', torch.full((entries,), -1, dtype=torch.long))
        self.register_buffer('entry_input', torch.full((entries,), -1, dtype=torch.long))
        self.register_buffer('count', torch.zeros((), dtype=torch.long))
        # The learned numbers are the factors (a checkpoint without this
        # key holds W's entries, and is read as such when it is loaded).
        self.register_buffer('factored', torch.ones((), dtype=torch.long))
        # Each entry added at nothing, which made no diagonal; kept so that
        # the slots are placed again as they were.
        self.register_buffer('entry_apart', torch.zeros(entries, dtype=torch.bool))
        slots = self.nInput + self.nOutput
        for name, size in (('entry_source', entries), ('entry_target', entries), ('entry_kind', entries),
                           ('input_slot', self.nInput), ('output_slot', self.nOutput),
                           ('slot_input', slots), ('slot_output', slots), ('slot_diagonal', slots)):
            self.register_buffer(name, torch.full((size,), -1, dtype=torch.long), persistent=False)
        self._entry_of, self._n = {}, 0
        self._entry_pairs = []
        # Raised at every placement and removal: a reader of the entries
        # keeps what it built from them until this moves.
        self._topology = 0
        self._reset_slots()
        self._rows = _EntryIndex(self.nOutput, self.entry_row.device)
        self._columns = _EntryIndex(self.nInput, self.entry_row.device)

    # --- the host's record, kept where entries are added ---------------

    def _reset_slots(self):
        self._slots = 0
        self._in_slot, self._out_slot = {}, {}
        self._slot_in, self._slot_out, self._diagonal = [], [], []
        self._tri = {self.UPPER: self._triangle(), self.LOWER: self._triangle()}
        self._reset_products()
        self._returned = None

    def _reset_products(self):
        """The host's record of the products of L and U: for each slot, the
        entries of U that leave it and of L that enter it (``_from``,
        ``_into``), and each pair ``(l, u)`` of an entry of L into a slot
        and an entry of U out of it (``_triples``)."""
        self._from, self._into, self._triples = {}, {}, []
        self._version = getattr(self, '_version', 0) + 1
        self._product_cache = None

    @staticmethod
    def _triangle():
        return {'edges': {}, 'succ': {}, 'level': {}, 'depth': 0}

    def _apply(self, fn, *args, **kwargs):
        result = super()._apply(fn, *args, **kwargs)
        if 'count' in self._buffers:
            self._index_entries()
        return result

    @property
    def weight(self):
        """Each entry's weight, the size of W at it, at zero or above."""
        return self.w().abs()

    @property
    def capacity(self):
        return int(self.entry_row.shape[0])

    @property
    def nnz(self):
        return self._n

    @property
    def slots(self):
        """How many slots are held."""
        return self._slots

    @property
    def longest_chain(self):
        """The longest chain of U's entries: the steps of U's way back."""
        return self._tri[self.UPPER]['depth']

    @property
    def longest_chain_lower(self):
        """The longest chain of L's entries: the steps of L's way back."""
        return self._tri[self.LOWER]['depth']

    @property
    def lower_entries(self):
        """How many entries are in L."""
        return len(self._tri[self.LOWER]['edges'])

    def _index_entries(self):
        self._topology += 1
        n = self._n = int(self.count)
        self._rows = _EntryIndex(self.nOutput, self.entry_row.device)
        self._rows.rebuild(self.entry_row, n)
        self._columns = _EntryIndex(self.nInput, self.entry_input.device)
        self._columns.rebuild(self.entry_input, n)
        rows, inputs = self.entry_row[:n].tolist(), self.entry_input[:n].tolist()
        self._entry_pairs = list(zip(rows, inputs, strict=True))
        self._entry_of = {pair: e for e, pair in enumerate(self._entry_pairs)}
        self._product_cache = None
        return rows, inputs

    def _index(self):
        """The entries' indexes, and the slots placed again from the
        entries in their order."""
        rows, inputs = self._index_entries()
        self._reset_slots()
        apart = self.entry_apart[:self._n].tolist()
        for e, (r, i) in enumerate(zip(rows, inputs)):
            self._place(e, r, i, write=False, zero=apart[e])
        self._write_slots()

    def _write_slots(self):
        """The device's copy of the slots, written at once from the host's."""
        device = self.entry_row.device
        long = dict(dtype=torch.long, device=device)
        for name in ('entry_source', 'entry_target', 'entry_kind', 'input_slot', 'output_slot',
                     'slot_input', 'slot_output', 'slot_diagonal'):
            getattr(self, name).fill_(-1)
        for kind in (self.UPPER, self.LOWER):
            edges = self._tri[kind]['edges']
            if edges:
                entries = torch.tensor(list(edges), **long)
                self.entry_kind[entries] = kind
                self.entry_source[entries] = torch.tensor([a for a, _ in edges.values()], **long)
                self.entry_target[entries] = torch.tensor([b for _, b in edges.values()], **long)
        for buffer, held in ((self.input_slot, self._in_slot), (self.output_slot, self._out_slot)):
            if held:
                buffer[torch.tensor(list(held), **long)] = torch.tensor(list(held.values()), **long)
        S = self._slots
        if S:
            self.slot_input[:S] = torch.tensor(self._slot_in, **long)
            self.slot_output[:S] = torch.tensor(self._slot_out, **long)
            self.slot_diagonal[:S] = torch.tensor(self._diagonal, **long)
            diagonal = [(e, k) for k, e in enumerate(self._diagonal) if e >= 0]
            if diagonal:
                entries = torch.tensor([e for e, _ in diagonal], **long)
                slots = torch.tensor([k for _, k in diagonal], **long)
                self.entry_kind[entries] = self.DIAGONAL
                self.entry_source[entries], self.entry_target[entries] = slots, slots

    def _new_slot(self, input, output, write):
        k = self._slots
        if k >= int(self.slot_input.shape[0]):
            raise OverflowError('the sparse LDU has no room for another slot')
        self._slots += 1
        self._slot_in.append(-1)
        self._slot_out.append(-1)
        self._diagonal.append(-1)
        if input >= 0:
            self._hold_input(k, input, write)
        if output >= 0:
            self._hold_output(k, output, write)
        return k

    def _hold_input(self, k, input, write):
        self._slot_in[k], self._in_slot[input] = input, k
        if write:
            self.slot_input[k], self.input_slot[input] = input, k

    def _hold_output(self, k, output, write):
        self._slot_out[k], self._out_slot[output] = output, k
        if write:
            self.slot_output[k], self.output_slot[output] = output, k

    def _write_entry(self, entry, kind, source, target, write):
        if write:
            self.entry_kind[entry], self.entry_source[entry], self.entry_target[entry] = kind, source, target

    def _reaches(self, kind, start, goal):
        """Whether ``goal`` lies on a chain of the triangle's entries from ``start``."""
        succ = self._tri[kind]['succ']
        seen, stack = set(), [start]
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(succ.get(node, ()))
        return False

    def _link(self, kind, entry, a, b, write):
        """The entry of the triangle from slot ``a`` to slot ``b``: each
        slot's level (the longest chain ending at it) raised along the
        chains from ``b``."""
        tri = self._tri[kind]
        tri['edges'][entry] = (a, b)
        self._write_entry(entry, kind, a, b, write)
        if kind == self.UPPER:
            self._from.setdefault(a, []).append(entry)
            self._triples += [(l, entry) for l in self._into.get(a, ())]
        else:
            self._into.setdefault(b, []).append(entry)
            self._triples += [(entry, u) for u in self._from.get(b, ())]
        self._version += 1
        self._product_cache = None
        tri['succ'].setdefault(a, set()).add(b)
        level = tri['level']
        stack = [(b, level.get(a, 0) + 1)]
        while stack:
            node, height = stack.pop()
            if height <= level.get(node, 0):
                continue
            level[node] = height
            tri['depth'] = max(tri['depth'], height)
            stack.extend((after, height + 1) for after in tri['succ'].get(node, ()))

    def _relevel(self):
        """The levels and the longest chains set again from the entries."""
        edges = {kind: self._tri[kind]['edges'] for kind in (self.UPPER, self.LOWER)}
        self._reset_products()
        for kind in (self.UPPER, self.LOWER):
            self._tri[kind] = self._triangle()
            for entry, (a, b) in edges[kind].items():
                self._link(kind, entry, a, b, False)

    def _kind_of(self, entry):
        for kind in (self.UPPER, self.LOWER):
            if entry in self._tri[kind]['edges']:
                return kind
        return self.DIAGONAL

    def returned(self):
        """The inputs the way back returns exactly: each held by a slot with
        its own output, and reached by no chain of U and then of L from a
        slot whose output is not given. Kept on the host, and found again
        after an entry is added or removed."""
        if self._returned is None:
            lost = {k for k in range(self._slots) if self._slot_out[k] < 0}
            for kind in (self.UPPER, self.LOWER):
                succ, stack = self._tri[kind]['succ'], list(lost)
                while stack:
                    k = stack.pop()
                    for after in succ.get(k, ()):
                        if after not in lost:
                            lost.add(after)
                            stack.append(after)
            self._returned = {self._slot_in[k] for k in range(self._slots)
                              if self._slot_in[k] >= 0 and k not in lost}
        return self._returned

    def _place(self, entry, row, input, write=True, zero=False):
        """The entry's slots: its slot's diagonal, or an entry of U, or of L
        where U would close a cycle. An entry at nothing (``zero``) makes no
        diagonal."""
        self._returned = None
        self._topology += 1
        k, m = self._in_slot.get(input), self._out_slot.get(row)
        if k is None and m is None:
            if zero:
                k, m = self._new_slot(input, -1, write), self._new_slot(-1, row, write)
            else:
                k = m = self._new_slot(input, row, write)
        elif k is None:
            if self._slot_in[m] < 0 and not zero:
                self._hold_input(m, input, write)
                k = m
            else:
                k = self._new_slot(input, -1, write)
        elif m is None:
            if self._slot_out[k] < 0 and not zero:
                self._hold_output(k, row, write)
                m = k
            else:
                m = self._new_slot(-1, row, write)
        if k == m:
            if self._diagonal[k] >= 0:
                raise ValueError('a slot has one diagonal entry')
            self._diagonal[k] = entry
            if write:
                self.slot_diagonal[k] = entry
            self._write_entry(entry, self.DIAGONAL, k, k, write)
            return self.DIAGONAL
        for kind in (self.UPPER, self.LOWER):
            if not self._reaches(kind, m, k):
                self._link(kind, entry, k, m, write)
                return kind
        raise ValueError('the entry would close a cycle of U and of L')

    # --- the factors and W ----------------------------------------------

    def _slot_d(self, value=None):
        """D over the slots: each slot's diagonal, one where it has none."""
        value = self.value if value is None else value
        S = self.slot_diagonal.numel() if torch.compiler.is_compiling() else self._slots
        diagonal = self.slot_diagonal[:S].to(value.device)
        return torch.where(diagonal >= 0, value.index_select(0, diagonal.clamp_min(0)), value.new_ones(()))

    def w(self, *, occupied_only=False, held=None):
        """W at each entry's own pair, ``[capacity]``: a diagonal's ``d``,
        an entry of U from ``a`` ``d_a U``, an entry of L to ``b`` ``L d_b``
        (zero past the entries). Products of an entry of L with entries of
        U fall at other pairs (:meth:`up` has them). ``held`` (``[capacity]``
        bool) marks the factors read without a gradient."""
        n = self._n if occupied_only else self.value.numel()
        value = self.value[:n]
        if not torch.compiler.is_compiling() and not self._n:
            return value * 0
        # Online admission writes into this preallocated parameter even when
        # it only appends new entries. Backward needs the earlier multipliers.
        if torch.is_grad_enabled() and value.requires_grad:
            value = value.clone()
        if held is not None:
            value = torch.where(held[:n].to(value.device), value.detach(), value)
        d = torch.cat((self._slot_d(value), value.new_ones(1)))
        kind = self.entry_kind[:n].to(value.device)
        S = self.slot_diagonal.numel() if torch.compiler.is_compiling() else self._slots
        source = torch.where(self.entry_source[:n] >= 0, self.entry_source[:n], S).to(value.device)
        target = torch.where(self.entry_target[:n] >= 0, self.entry_target[:n], S).to(value.device)
        scale = torch.where(kind == self.UPPER, d.index_select(0, source),
                            torch.where(kind == self.LOWER, d.index_select(0, target), value.new_ones(())))
        w = torch.where(kind >= 0, value * scale, value.new_zeros(()))
        products = self._products_at_entries(value.device)
        if products is not None:
            l, u, j, at = products
            w = w.index_add(0, at, value.index_select(0, l) * d.index_select(0, j) * value.index_select(0, u))
        return w

    def _product_pairs(self):
        """Each product of an entry ``l`` of L into slot ``j`` and an entry
        ``u`` of U out of it, ``(l, u, j, a, c)``: it falls at the pair of
        slot ``a``'s input and slot ``c``'s output."""
        lower, upper = self._tri[self.LOWER]['edges'], self._tri[self.UPPER]['edges']
        for l, u in self._triples:
            a, j = lower[l]
            _, c = upper[u]
            yield l, u, j, a, c

    def _stored_products(self):
        """The products that fall at a stored entry's pair, ``{entry: [(l,
        u, j)]}``, and for each factor (an entry, or the slot ``j`` of a
        ``d``) the entries whose W such a product of it changes."""
        if self._product_cache is not None:
            return self._product_cache
        at, through = {}, {}
        for l, u, j, a, c in self._product_pairs():
            row, input = self._slot_out[c], self._slot_in[a]
            target = self._entry_of.get((row, input)) if row >= 0 and input >= 0 else None
            if target is None:
                continue
            at.setdefault(target, []).append((l, u, j))
            for factor in (('entry', l), ('entry', u), ('slot', j)):
                through.setdefault(factor, set()).add(target)
        self._product_cache = (at, through, None)
        return self._product_cache

    def _products_at_entries(self, device):
        """The products at stored pairs as tensors ``(l, u, j, entry)`` on
        ``device``, or None where there are none."""
        at, through, tensors = self._stored_products()
        if not at:
            return None
        if tensors is None or tensors[0].device != torch.device(device):
            rows = [(l, u, j, e) for e, items in at.items() for l, u, j in items]
            tensors = tuple(torch.tensor(column, dtype=torch.long, device=device) for column in zip(*rows))
            self._product_cache = (at, through, tensors)
        return tensors

    def _host_d(self, slot):
        diagonal = self._diagonal[slot]
        return 1. if diagonal < 0 else float(self.value[diagonal])

    def _scale_of(self, entry):
        """The ``d`` that the entry's factor is multiplied by in W."""
        kind = self._kind_of(entry)
        if kind == self.DIAGONAL:
            return 1.
        a, b = self._tri[kind]['edges'][entry]
        return self._host_d(a if kind == self.UPPER else b)

    def _host_products(self, entry):
        """The products at the entry's pair, on the host."""
        at = self._stored_products()[0]
        return sum(float(self.value[l]) * self._host_d(j) * float(self.value[u]) for l, u, j in at.get(entry, ()))

    def _host_w(self, entry):
        return float(self.value[entry]) * self._scale_of(entry) + self._host_products(entry)

    def _changed_by(self, entry):
        """The entries whose W the factor of ``entry`` enters, other than
        its own: those its ``d`` scales (a diagonal) and those at whose
        pairs a product of it falls."""
        through = self._stored_products()[1]
        changed = set(through.get(('entry', entry), ()))
        if self._kind_of(entry) == self.DIAGONAL:
            slot = self._diagonal.index(entry)
            changed |= set(self._from.get(slot, ())) | set(self._into.get(slot, ()))
            changed |= through.get(('slot', slot), set())
        changed.discard(entry)
        return changed

    @torch.no_grad()
    def _write(self, wanted):
        """Write W at each entry of ``wanted`` (``{entry: weight}``) and
        keep it at every stored pair the writes change: the factors of all
        of them solved together (each factor is its W, less the products at
        its pair, over its scale), until none moves."""
        wanted = dict(wanted)
        stack = list(wanted)
        while stack:
            for other in self._changed_by(stack.pop()):
                if other not in wanted:
                    wanted[other] = self._host_w(other)
                    stack.append(other)
        # A diagonal first: the entries it scales are solved on its new d.
        order = sorted(wanted, key=lambda e: self._kind_of(e) != self.DIAGONAL)
        for _ in range(64):
            moved = 0.
            for e in order:
                scale = self._scale_of(e)
                if scale == 0:
                    continue
                factor = (wanted[e] - self._host_products(e)) / scale
                moved = max(moved, abs(factor - float(self.value[e])))
                self.value[e] = factor
            if moved <= 1e-7 * max(1., max(abs(v) for v in wanted.values())):
                break

    @torch.no_grad()
    def set_w(self, entry, weight):
        """Write W at the entry to ``weight``, the products at its pair
        included, keeping W at every other stored pair (:meth:`_write`)."""
        self._write({int(entry): float(weight)})

    # --- entries ---------------------------------------------------------

    def find(self, row, input):
        """The entry of output ``row`` on ``input``, or ``None``."""
        return self._entry_of.get((int(row), int(input)))

    @torch.no_grad()
    def add(self, row, input, weight=1.0, *, negated=False):
        """Write the entry of output ``row`` on ``input`` with W at
        ``weight`` (zero or above), below nothing where ``negated``, and
        place it; on an entry
        already written, W's size there is raised by ``weight`` and its sign
        kept. Returns the entry's index."""
        row, input, weight = int(row), int(input), float(weight)
        if not (0 <= row < self.nOutput and 0 <= input < self.nInput):
            raise ValueError('a sparse LDU entry lies outside its outputs or its inputs')
        if weight < 0:
            raise ValueError('a Sigma weight is zero or above; the option is the Not\'s')
        entry = self._entry_of.get((row, input))
        if entry is None:
            entry = self._n
            if entry >= self.capacity:
                raise OverflowError('the sparse LDU has no room for another entry')
            isolated = input not in self._in_slot and row not in self._out_slot
            kind = self._place(entry, row, input, zero=weight == 0)
            self.entry_row[entry], self.entry_input[entry] = row, input
            self.entry_apart[entry] = weight == 0
            self._n = entry + 1
            self.count.fill_(self._n)
            pair = (row, input)
            self._entry_pairs.append(pair)
            self._entry_of[pair] = entry
            self._rows.add(row, entry, self.entry_row)
            self._columns.add(input, entry, self.entry_input)
            signed = -weight if negated else weight
            # Started where it changes nothing (a slot that held only one of
            # the two had ``d`` at one; an entry of U or L at nothing adds
            # nothing), then written, every other stored W kept.
            self._product_cache = None
            if isolated:
                # A fresh word and its fresh percept share no slot with an
                # older entry. W here is exactly its sole factor.
                self.value[entry] = signed
            else:
                self.value[entry] = 1. if kind == self.DIAGONAL else 0.
                self.set_w(entry, signed)
            return entry
        current = float(self.w()[entry])
        sign = -1. if current < 0 else 1.
        self.set_w(entry, sign * (abs(current) + weight))
        return entry

    @torch.no_grad()
    def remove(self, row, input):
        """Remove the entry of output ``row`` on ``input``; the last entry
        takes its index. A diagonal removed leaves its input in its slot
        and moves its output to a new slot, with the entries that reach it;
        W at every other entry is kept. Nothing is factored again."""
        self._remove_entry(self._entry_of[(int(row), int(input))])
        self._index_entries()
        self._relevel()

    @torch.no_grad()
    def remove_entries(self, entries):
        """Remove several entries at once (:meth:`remove`), the indexes made
        again once. Returns where each kept entry came from, ``[n]``: the
        entry now at ``k`` was at ``moved[k]``."""
        moved = list(range(self._n))
        for entry in sorted(set(map(int, entries)), reverse=True):
            if self._kind_of(entry) == self.DIAGONAL:
                # A diagonal's removal reads the products' record by entry.
                self._index_entries()
                self._relevel()
            self._remove_entry(entry)
            moved[entry] = moved[-1]
            moved.pop()
        self._index_entries()
        self._relevel()
        return moved

    def _remove_entry(self, entry):
        """The body of :meth:`remove`: the last entry takes ``entry``'s
        index; the indexes are not made again."""
        self._returned = None
        self._topology += 1
        kind = self._kind_of(entry)
        if kind != self.DIAGONAL:
            del self._tri[kind]['edges'][entry]
        else:
            k = self._diagonal.index(entry)
            old = float(self.value[entry])
            if old != 0:
                for e in set(self._from.get(k, ())) | set(self._into.get(k, ())):
                    self.value[e] *= old
            self._diagonal[k] = -1
            self.slot_diagonal[k] = -1
            output = self._slot_out[k]
            m = self._new_slot(-1, -1, True)
            self._slot_out[k] = -1
            self.slot_output[k] = -1
            self._hold_output(m, output, True)
            for tri_kind in (self.UPPER, self.LOWER):
                edges = self._tri[tri_kind]['edges']
                for e, (a, b) in list(edges.items()):
                    if b == k:
                        edges[e] = (a, m)
                        self._write_entry(e, tri_kind, a, m, True)
        last = self._n - 1
        buffers = (self.entry_row, self.entry_input, self.entry_source, self.entry_target, self.entry_kind,
                   self.entry_apart)
        if entry != last:
            for buffer in buffers:
                buffer[entry] = buffer[last]
            self.value[entry] = self.value[last]
            moved = self._kind_of(last)
            if moved != self.DIAGONAL:
                edges = self._tri[moved]['edges']
                edges[entry] = edges.pop(last)
            else:
                slot = self._diagonal.index(last)
                self._diagonal[slot] = entry
                self.slot_diagonal[slot] = entry
        for buffer in buffers[:-1]:
            buffer[last] = -1
        self.entry_apart[last] = False
        self.value[last] = 0.
        self.count.fill_(last)
        self._n = last

    @torch.no_grad()
    def clear(self):
        """Every entry and slot removed; the storage is kept."""
        self.value.zero_()
        self.entry_row.fill_(-1)
        self.entry_input.fill_(-1)
        self.entry_apart.zero_()
        self.count.zero_()
        self._index()

    @torch.no_grad()
    def entries(self, row):
        """An output's entries, ``[(input read, weight, negated)]``, W at
        each, by the compressed rows."""
        return self.entries_by_row((row,))[row]

    @torch.no_grad()
    def entries_by_row(self, rows):
        """Read the requested rows' current signed weights with one weight transfer."""
        groups = {row: self._rows.of(row) for row in dict.fromkeys(rows)}
        flat = [entry for group in groups.values() for entry in group]
        if not flat:
            return groups
        indices = self.entry_input.new_tensor(flat)
        inputs = (self._entry_pairs[e][1] for e in flat)
        weights = self.w(occupied_only=True).index_select(0, indices).tolist()
        edges = ((source, abs(weight), weight < 0)
                 for source, weight in zip(inputs, weights, strict=True))
        return {row: [next(edges) for _ in group]
                for row, group in groups.items()}

    @torch.no_grad()
    def pairs(self):
        """Every entry, ``(output, input, weight, negated)`` in stored order:
        W's size and its side of zero at each, with one weight transfer."""
        n = self._n
        if not n:
            return ()
        weights = self.w(occupied_only=True)[:n].tolist()
        return tuple((row, input, abs(weight), weight < 0)
                     for (row, input), weight in zip(self._entry_pairs[:n], weights, strict=True))

    def inputs_read(self, row):
        """Input identities in stored entry order, independent of weights."""
        return [self._entry_pairs[e][1] for e in self._rows.of(row)]

    def rows_reading(self, input):
        """The outputs with an entry on ``input``, by the index of columns."""
        return sorted(self._entry_pairs[e][0] for e in self._columns.of(input))

    def entry(self, rows, inputs):
        """W at the entry of each ``rows[k]`` on ``inputs[k]`` (its size the
        weight, its side of zero the option); zero where there is none."""
        device = self.value.device
        rows = torch.as_tensor(rows, dtype=torch.long, device=device)
        inputs = torch.as_tensor(inputs, dtype=torch.long, device=device).reshape_as(rows)
        if not self._n:
            return self.value[:0].sum().expand(rows.shape)
        # One key per occupied edge. Sorting the entry buffers preserves a
        # weight's physical address when removal has moved the last entry.
        stored = self.entry_row[:self._n].to(device=device, dtype=torch.long) * self.nInput
        stored = stored + self.entry_input[:self._n].to(device)
        keys, positions = stored.sort()
        live = (rows >= 0) & (rows < self.nOutput) & (inputs >= 0) & (inputs < self.nInput)
        query = torch.where(live, rows * self.nInput + inputs, -1)
        at = torch.searchsorted(keys, query.contiguous()).clamp_max(self._n - 1)
        found = live & (keys[at] == query)
        w = self.w(occupied_only=True)
        return w[torch.where(found, positions[at], 0)] * found.to(w)

    # --- the way up and the way back, over the slots ---------------------

    def _factors(self, dtype, device):
        """L's and U's entries (every entry read, at nothing where it is of
        the other kind, so no size depends on the data) and D, over the slots."""
        n = self.value.numel() if torch.compiler.is_compiling() else self._n
        value = self.value[:n].to(device=device, dtype=dtype)
        kind = self.entry_kind[:n].to(device)
        upper = torch.where(kind == self.UPPER, value, value.new_zeros(()))
        lower = torch.where(kind == self.LOWER, value, value.new_zeros(()))
        source = self.entry_source[:n].clamp_min(0).to(device)
        target = self.entry_target[:n].clamp_min(0).to(device)
        d = self._slot_d(self.value.to(device=device, dtype=dtype))
        return source, target, lower, upper, d

    def up(self, x):
        """``x @ L @ D @ U``, ``x`` ``[slots, ...]`` held by slot, by
        scatters and no division."""
        if not torch.compiler.is_compiling() and not self._n:
            return torch.zeros_like(x)
        source, target, lower, upper, d = self._factors(x.dtype, x.device)
        shape = (-1,) + (1,) * (x.ndim - 1)
        z = unit_apply(x, source, target, lower) if (torch.compiler.is_compiling() or self.lower_entries) else x
        return unit_apply(z * d.reshape(shape), source, target, upper)

    def back(self, y):
        """The way back, ``y`` ``[slots, ...]`` held by slot: U undone in its
        longest chain of steps (``x <- y - x @ N``), D divided out (nothing
        where D is nothing, as the pseudoinverse has it), then L undone in
        its longest chain. A slot with no output is given at nothing."""
        if not torch.compiler.is_compiling() and not self._n:
            return torch.zeros_like(y)
        source, target, lower, upper, d = self._factors(y.dtype, y.device)
        shape = (-1,) + (1,) * (y.ndim - 1)
        z = unit_solve(y, source, target, upper, self.longest_chain)
        d = d.reshape(shape)
        d_floor = 2.0 ** -22 if d.dtype != torch.float16 else 2.0 ** -3
        live = d.abs() > d_floor
        z = torch.where(live, z / torch.where(live, d, 1.), 0.)
        return unit_solve(z, source, target, lower, self.longest_chain_lower)

    #: Whether a record outside the module tree (the structural sidecar)
    #: saves and restores this layer, as the symbols' Pi is.
    _sidecar_owned = False

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if not self._sidecar_owned:
            super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self._sidecar_owned:
            # Restored by its record (:meth:`Symbols.SymbolTable.restore`).
            return
        if prefix + 'weight' in state_dict:
            raise ValueError(
                'the Sigma of this checkpoint reads the percept code (a dense matrix of the code\'s width '
                'by the concepts): what its columns learned has no reading on the rows of the first Pi, '
                'which are all a concept reads now; the members each concept was started from are in the '
                'allocator\'s record, from which a new model starts each concept on its own row')
        old = prefix + 'factored' not in state_dict
        if old:
            # A checkpoint of W's entries: each is read as W and written as
            # its factor once the slots are placed; none was placed apart.
            state_dict = dict(state_dict)
            state_dict[prefix + 'factored'] = torch.ones((), dtype=torch.long)
            state_dict[prefix + 'entry_apart'] = torch.zeros_like(self.entry_apart)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        if not old:
            self._index()
            return
        with torch.no_grad():
            w = self.value.detach().clone()
            self._index()
            self._write({e: float(w[e]) for e in range(self._n)})


class SparsePiLDU(SparseLDULayer):
    r"""A sparse Pi on the sparse LDU, in the log domain under
    :class:`PiLayer2`'s law: an output's value is the product of its
    inputs' memberships, each to the power of W's entry,

        z = exp( log(m) @ L @ D @ U ),

    over scalar lane addresses. Each triangular edge selects its input lane
    for each output product. The principal preserves both lanes. The law: a diagonal
    at one or more, every other entry at zero or more, no bias, so that no
    product of entries is below nothing and an output never exceeds the
    reading of what it holds. An output reads nothing where an input that
    reaches it, by an entry or a product, is absent or at the floor, or
    where it has no entry. Its way back is exact where every slot has its
    output: ``m = exp(back(log z))``. Learning holds every factor at or
    above zero (:func:`bound_weights`), so no learned W is below nothing.
    """

    def __init__(self, nInput, nOutput, entries):
        super().__init__(nInput, nOutput, entries)
        bound_weights(self.value, 0.)
        self.register_buffer('lane_sources', torch.arange(2).repeat(entries, 1))

    def _factors(self, dtype, device):
        # Expand each slot to its two scalar lanes. A triangular edge can
        # reach either output lane from either input lane, without cycles.
        source, target, lower, upper, diagonal = super()._factors(dtype, device)
        lanes = self.lane_sources[:len(source)].to(device)
        sources = (2 * source[:, None] + lanes).flatten()
        targets = (2 * target[:, None] + torch.arange(2, device=device)).flatten()
        return (sources, targets, lower.repeat_interleave(2), upper.repeat_interleave(2),
                diagonal.repeat_interleave(2))

    def up(self, x):
        flat = x.movedim(-1, 1).flatten(0, 1)
        return super().up(flat).unflatten(0, (x.shape[0], 2)).movedim(1, -1)

    def back(self, y):
        flat = y.movedim(-1, 1).flatten(0, 1)
        return super().back(flat).unflatten(0, (y.shape[0], 2)).movedim(1, -1)

    def transpose_logs(self, y):
        """Apply U-transpose, D, L-transpose to both log-membership lanes."""
        if not torch.compiler.is_compiling() and not self.nnz:
            return torch.zeros_like(y)
        flat = y.movedim(-1, 1).flatten(0, 1)
        source, target, lower, upper, diagonal = self._factors(y.dtype, y.device)
        through_u = unit_apply(flat, target, source, upper)
        scaled = through_u * diagonal.reshape(-1, *([1] * (flat.ndim - 1)))
        result = unit_apply(scaled, target, source, lower)
        return result.unflatten(0, (len(y), 2)).movedim(1, -1)

    def _remove_entry(self, entry):
        last = self._n - 1
        self.lane_sources[entry] = self.lane_sources[last].clone()
        super()._remove_entry(entry)

    def member_routes(self, entries):
        """Input lane for each product lane. A ladder passes both through."""
        return torch.where(entries[..., None] >= 0, self.lane_sources[entries.clamp_min(0)],
                           torch.arange(2, device=entries.device))

    def operands(self, operands, entries):
        """Gather each member's selected lane for each lane of the product."""
        routes = self.member_routes(entries).to(operands.device)
        routes = routes.reshape(*entries.shape, *([1] * (operands.ndim - entries.ndim - 1)), 2)
        return operands.gather(-1, routes.expand_as(operands))

    @torch.no_grad()
    def add(self, row, input, weight=1.0, *, negated=False):
        """Write the entry at ``weight`` of W under the Pi's law (a diagonal
        at one or more, any other at zero or more)."""
        if negated:
            raise ValueError('a Pi has no Not entry')
        entry = super().add(row, input, weight)
        self.lane_sources[entry] = torch.arange(2, device=self.value.device)
        kind, value = self._kind_of(entry), float(self.value[entry])
        if (kind == self.DIAGONAL and value < 1) or value < 0:
            raise ValueError('a Pi\'s diagonal is at one or more and its other entries at zero or more')
        return entry

    def _slots_of(self, inputs, device):
        ordered, by = torch.sort(inputs, stable=True)
        first = torch.ones_like(ordered, dtype=torch.bool)
        first[1:] = ordered[1:] != ordered[:-1]
        slot = self.input_slot.to(device).index_select(0, ordered.clamp(0, self.nInput - 1))
        held = first & (ordered >= 0) & (ordered < self.nInput) & (slot >= 0)
        return torch.where(held, slot, self._slots), by

    def forward(self, memberships, inputs, rows):
        """Each of ``rows``' two lanes, ``[R, ..., 2]``, from the
        memberships ``memberships`` ``[K, ..., 2]`` of inputs ``inputs``
        ``[K]`` (``-1`` is no input). A row of ``-1``, a row with no entry
        and a row an absent input reaches read nothing."""
        device = memberships.device
        inputs = torch.as_tensor(inputs, dtype=torch.long, device=device).reshape(-1)
        rows = torch.as_tensor(rows, dtype=torch.long, device=device).reshape(-1)
        shape = (len(rows), *memberships.shape[1:])
        if not self.nnz or not len(rows):
            return memberships.new_zeros(shape)
        S = self._slots
        trailing = memberships.shape[1:]
        at, by = self._slots_of(inputs, device)
        logs = membership_log(memberships).index_select(0, by)
        present = (memberships.index_select(0, by) > EPS_LOG).to(memberships.dtype)
        x = memberships.new_zeros(S + 1, *trailing).index_add(0, at, logs)[:S]
        given = memberships.new_zeros(S + 1, *trailing).index_add(0, at, present)[:S]
        # Every slot holding an input is absent unless that input is given
        # above the floor; an output that any absent slot reaches reads
        # nothing (the entries are at zero or above, so nothing cancels).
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

    def reverse(self, z, inputs):
        """The memberships of ``inputs`` ``[P]`` from every output's two
        lanes ``z`` ``[nOutput, ..., 2]``: ``exp(back(log z))``, in 0 to 1;
        an input no output reads, or one held by no slot, comes back at one,
        the empty product's."""
        tiny = torch.finfo(z.dtype).tiny
        logs = torch.log(torch.where(z > tiny, z, torch.full_like(z, tiny)).clamp(max=1.))
        return torch.exp(self.back_logs(logs, inputs)).clamp(0., 1.)

    def back_logs(self, y, inputs):
        """The way back in the log domain: the logs of the memberships of
        ``inputs`` ``[P]`` from every output's logs ``y`` ``[nOutput, ...,
        2]``, by :meth:`SparseLDULayer.back`; nothing (the empty product's
        log) for an input no slot holds."""
        inputs = torch.as_tensor(inputs, dtype=torch.long).reshape(-1)
        compiling = torch.compiler.is_compiling()
        S = self.slot_diagonal.numel() if compiling else self._slots
        at = self.output_slot.to(y.device)
        x = y.new_zeros(S + 1, *y.shape[1:]).index_add(0, torch.where(at >= 0, at, S), y)[:S]
        back = self.back(x) if compiling or self.nnz else torch.zeros_like(x)
        back = torch.cat((back, back.new_zeros(1, *back.shape[1:])))
        slot = self.input_slot.to(y.device).index_select(0, inputs.clamp(0, self.nInput - 1).to(y.device))
        held = (inputs.to(y.device) >= 0) & (slot >= 0)
        return back.index_select(0, torch.where(held, slot, S))

    def back_logs_at(self, out_rows, y_sub, *, transpose=False):
        """Compact way back in the log domain for sparse output rows ``out_rows``."""
        device = y_sub.device
        out_rows = torch.as_tensor(out_rows, dtype=torch.long, device=device).reshape(-1)
        compiling = torch.compiler.is_compiling()
        S = self.slot_diagonal.numel() if compiling else self._slots
        if not S or not out_rows.shape[0]:
            return torch.zeros(0, dtype=torch.long, device=device), y_sub.new_zeros(0, *y_sub.shape[1:])
        at = self.output_slot.to(device).index_select(0, out_rows.clamp(0, max(0, self.nOutput - 1)))
        live_out = (out_rows >= 0) & (out_rows < self.nOutput) & (at >= 0)
        x = y_sub.new_zeros(S + 1, *y_sub.shape[1:]).index_add(0, torch.where(live_out, at, S), y_sub)[:S]
        descend = self.transpose_logs if transpose else self.back
        back = descend(x) if compiling or self.nnz else torch.zeros_like(x)
        held_cache = self.__dict__.get('_back_logs_held_cache')
        key = (self._n, S, self.slot_input._version, device)
        if not compiling and held_cache is not None and held_cache[0] == key:
            held_slots, slots_in_held = held_cache[1]
        elif compiling:
            slots_in = self.slot_input[:S].to(device)
            live_in = slots_in >= 0
            return slots_in, torch.where(live_in.reshape(-1, *([1] * (back.ndim - 1))), back, 0.)
        else:
            slot_in_host = self.__dict__.get('_slot_in')
            if slot_in_host is not None and len(slot_in_host) == S:
                held_idx = [i for i, v in enumerate(slot_in_host) if v >= 0]
                if not held_idx:
                    return torch.zeros(0, dtype=torch.long, device=device), y_sub.new_zeros(0, *y_sub.shape[1:])
                held_slots = torch.tensor(held_idx, dtype=torch.long, device=device)
                slots_in_held = torch.tensor([slot_in_host[i] for i in held_idx], dtype=torch.long, device=device)
            else:
                slots_in = self.slot_input[:S].to(device)
                held_slots = (slots_in >= 0).nonzero().flatten()
                if not held_slots.shape[0]:
                    return torch.zeros(0, dtype=torch.long, device=device), y_sub.new_zeros(0, *y_sub.shape[1:])
                slots_in_held = slots_in.index_select(0, held_slots)
            self.__dict__['_back_logs_held_cache'] = (key, (held_slots, slots_in_held))
        return slots_in_held, back.index_select(0, held_slots)

    def _existing_candidate_inputs(self, row: int) -> set[int]:
        r = int(row)
        return {inp for r_key, inp in self._entry_of if r_key == r}

    def _admit_candidate_entry(self, row: int, inp: int, val: float, *, optimizer=None):
        is_isolated = inp not in self._in_slot and row not in self._out_slot
        promote_w = max(1.0, val) if is_isolated else val
        self.add(row, inp, promote_w, negated=False)
        return (inp, val)


class SelectedSigma(Layer):
    r"""A Sigma as an LDU: ``W = L D U`` in :class:`InvertibleLinearLayer`'s
    row-vector form, ``s @ L @ D @ U``, full on the symbols each concept (an
    output) reads,

        y_c = tanh( (s @ L @ D @ U)_c ),

    ``s_t`` the value of symbol ``t``. Each concept has a block of ``K``
    places, preallocated: the table ``[nOutput, K]`` of the symbols it reads
    (``-1``: none, written by :meth:`select`), and one learned number at
    each place, a factor of the LDU (``value``, held flat). There is no
    bias.

    *Slots.* A slot pairs a symbol (an input of the LDU) with a concept. A
    concept's first place reads the symbol its slot holds, where no other
    concept's slot holds it already: that place is its slot's diagonal,
    ``d``. Every other place, and a first place whose symbol another slot
    holds, is an entry from the slot of its symbol to the concept's slot. A
    symbol held by no concept has a slot of its own with ``d`` at one (the
    padding), and so does a concept whose slot holds none. The slots are in
    one order: the symbols' own slots first, then the concepts' in the order
    of their rows. An entry from a slot to a later one is an entry of U, to
    an earlier one an entry of L, so neither triangle has a cycle. W at an
    entry of U from slot ``a`` is ``d_a U``, at an entry of L into slot
    ``b`` ``L d_b``, and an entry of L into ``b`` with an entry of U out of
    ``b`` gives W the product ``L d_b U`` at their pair, as a full LDU has
    (:meth:`weights`).

    *Starts.* A diagonal begins at one plus the size of the random start
    (:meth:`_start`, ``architecture.sigmaStartScale``), every other entry at
    the size of the random start; a wiring draws the side of each read new
    to a list at even odds (:meth:`draw_sides`), so that no untaught concept
    is biased; the same at every order.
    When a list changes, a symbol a concept keeps keeps its number and its
    optimizer state, wherever its place; a symbol new to the concept begins
    anew; a place whose role changes (it becomes its slot's diagonal, or it
    stops being one) begins anew at its new role's start. The numbers of the
    entries a changed diagonal scales are kept.

    *The Not.* Every number is held at or above zero, a diagonal at or above
    one, as the Pi's law has it (:func:`bound_weights`, :meth:`floor`), at
    every order: W is ``L D U``, so its determinant is the product of the
    diagonals, and one held at nothing would leave no way back. Each place reads its symbol's value or its not-value
    (:class:`NotLayer`, ``negation``): the table holds a read ``t`` for the
    value of symbol ``t`` and ``t + nSymbols`` for its not-value, so a
    concept may read a thing's value, its not-value, or both, ``K`` reads in
    all. By linearity the LDU reads a place on a not-value through the Not's
    factor (:meth:`_factors`), so W (:meth:`w`) is the effective signed
    matrix, a weight on a value less ``prematureMeasuring`` times one on a not-value,
    and the way back is the LDU's on it. A diagonal is on its symbol's
    value. Every concept's value is from -1 to 1, below zero only where
    something present is read by its not-value. The inputs of order zero's
    Sigma are the basic percepts' values, each from 0 to 1 (and, with the
    unit delay, each one step back); above order zero each input's value is
    its column's for less against (:meth:`NotLayer.difference`).

    *The side of a read.* A weight cannot cross zero. A thing's value and
    its not-value are two candidates for a list: a wiring proposes a thing
    new to a list on a side drawn at even odds (:meth:`draw_sides`), and a
    read whose weight is at zero is let go when the list is selected again,
    at the sentence's boundary, as any input is, so that the thing may be
    proposed again on a side drawn anew (:meth:`release_zeros`). A list
    selected again keeps the read its row holds for each symbol it keeps
    (:meth:`select`).

    With ``symbols`` (a count)
    the symbols are floating: each points at the owner :attr:`owners` gives
    (a callable set by the holder, ``-1``: none); otherwise each symbol is
    its own input.

    *The way up* (:meth:`forward`, :meth:`_up_at`) is L, then D, then U (:func:`unit_apply`)
    over the slots a read of the rows asked for needs, by index
    (:meth:`_reach`): each row's own slot, the slots its entries of U read
    and, where L has entries, the slots the entries of L into those read.
    Each is gathered once from the values given, at its symbol's input
    (:meth:`_symbol_values_at`); nothing is laid over the whole tables of
    symbols or slots. Their count is fixed by the rows asked for and the
    entries the table holds, never by the values. *The way back*
    (:meth:`back_rows`) is the LDU's over the concepts' slots: U undone
    (:func:`unit_solve`, as many steps as U's longest chain), D divided out
    (nothing through a ``d`` at nothing), L undone, in one pass; each held
    symbol's value is then given to its owner, the owner's value the mean
    of its held symbols' (:meth:`to_inputs`). Exact where every slot that
    holds a symbol read has its concept: a symbol held by no concept, or
    one reached from such a symbol's slot, comes back at nothing.

    The index arrays of the table (each triangle's places, the places
    between concepts' slots) are built when the lists change
    (:meth:`_place`), not at a read.
    """

    NONE, DIAGONAL, UPPER, LOWER, TWIN = -1, 0, 1, 2, 3

    #: Rows whose kept and new indices are matched at once (:meth:`select`).
    CHUNK = 1 << 12

    #: Whether a record outside the module tree (the concept store's
    #: :meth:`ConceptStore.orders_state`) saves and restores this layer.
    _sidecar_owned = False

    #: Called with each read that keeps a gradient: ``(sigma, inputs'
    #: values, symbols' values, rows, sums)``, by the concept store for the
    #: wiring.
    _observer = None

    #: Each floating symbol's owner ``[nSymbols]``, a callable set by the
    #: holder of the symbols; ``None`` where each symbol is its own input.
    owners = None

    REFUSED = ('the Sigma of this checkpoint is not an LDU of weights at or above zero over selected values and '
               'not-values with the symbol each slot holds: teach the model again')

    def __init__(self, nInput, nOutput, inputs, *, nonlinear=True, symbols=None):
        super().__init__(int(nInput), int(nOutput))
        K = int(inputs)
        if self.nInput < 1 or self.nOutput < 1 or K < 1:
            raise ValueError('a Sigma needs room for inputs, outputs and the inputs each output reads')
        self.K = K
        self.nSymbols = self.nInput if symbols is None else int(symbols)
        self.floating = symbols is not None
        # The space's ``nonlinear``: the tanh of the sum and its chart on the
        # way back; else the sum kept within -1 to 1 (:func:`clamp_activation`).
        self.nonlinear = bool(nonlinear)
        # Each symbol's value and not-value.
        self.negation = NotLayer(self.nSymbols)
        E = self.nOutput * K
        # The symbol each concept's slot holds (``-1``: none).
        self.register_buffer('held', torch.full((self.nOutput,), -1, dtype=torch.long))
        self.register_buffer('table', torch.full((self.nOutput, K), -1, dtype=torch.long))
        self.value = nn.Parameter(torch.zeros(E))
        # Two nonnegative coordinates allow the contrary lane's coefficient
        # to move in either direction from the classical value, -W.
        self.contrary = nn.Parameter(torch.zeros(E, 2))
        bound_weights(self.contrary, 0.)
        import weakref
        bound_weights(self.value, functools.partial(SelectedSigma._held_floor, weakref.ref(self)))
        self.register_parameter('four_routes', None)
        # Whether each place reads a not-value, flat (from the table).
        self.register_buffer('place_negated', torch.zeros(E, dtype=torch.bool), persistent=False)
        # The concept of each place of the table, flat.
        self.register_buffer('entry_row', torch.arange(self.nOutput).repeat_interleave(K), persistent=False)
        long = dict(dtype=torch.long)
        # The slots, written by :meth:`_place`: the concept holding each
        # symbol (``-1``: none) and each symbol's slot; each place's role
        # and its two slots; each concept's diagonal place (``-1``: none).
        self.register_buffer('holder', torch.full((self.nSymbols,), -1, **long), persistent=False)
        self.register_buffer('symbol_slot', torch.arange(self.nSymbols), persistent=False)
        self.register_buffer('slot_diagonal', torch.full((self.nOutput,), -1, **long), persistent=False)
        for name in ('place_kind', 'place_source', 'place_target'):
            self.register_buffer(name, torch.zeros(E, **long), persistent=False)
        self.place_kind.fill_(self.NONE)
        # The places of U's entries and of L's; of U's entries from a
        # concept's slot, for the way back's solves; of every place that
        # reads a symbol.
        for name in ('upper_places', 'lower_places', 'upper_between', 'live_places'):
            self.register_buffer(name, torch.zeros(0, **long), persistent=False)
        #: The longest chains of U's and of L's entries: the steps of the way back.
        self.depth_upper = self.depth_lower = 0
        self._upper_bound = self._lower_bound = self._live_bound = 0
        # The products of L and U at a place's pair (``(l, u, slot, place)``).
        self._products = None
        #: Rows the selector leaves as they are and the gradient does not move.
        self.frozen_rows = frozenset()
        # Raised whenever the table, an owner or a slot changes: a reader of
        # the entries keeps what it built from them until this moves.
        self._topology = 0
        self._host = None
        self._compact = None
        self._pile_indices = None
        self._pile_unique_symbols = None
        self._pile_pairs_cpu = None
        self._back_lanes_cache = None
        self._stated_enabled = False
        self._hold_pivots = False
        self._draw_negated = False
        self.reading = False
        self.statement_drops = 0
        self._pending_rows = set()
        self._pending_drops = []
        self._place()

    # --- stated-input admission (order zero) --------------------------------

    def enable_stated(self, *, hold_pivots: bool = False, draw_negated: bool = False):
        """Enable direct stated-input admission without wiring or nearest-neighbor selection."""
        self._hold_pivots = bool(hold_pivots)
        self._draw_negated = bool(draw_negated)
        if self._stated_enabled:
            return self
        self.register_buffer(
            'stated',
            torch.full((self.nOutput, self.K), -1, dtype=torch.long, device=self.table.device),
        )
        self._stated_enabled = True
        self.reading = False
        self.statement_drops = 0
        self._pending_rows = set()
        self._pending_drops = []
        return self

    @torch.no_grad()
    def enable_four_route(self, *, init_existing: bool = True):
        """Enable pivot-free independent unsigned four-route weights ``[E, 2, 2]``.

        Removes slot pivots (``held = -1``, no random not-value side draws) and
        stores non-negative weights for ``(for->for, for->against;
        against->for, against->against)`` independently at each place.
        """
        self.enable_stated(hold_pivots=False, draw_negated=False)
        if self.four_routes is None:
            routes = nn.Parameter(torch.zeros(self.capacity, 2, 2, device=self.value.device, dtype=self.value.dtype))
            bound_weights(routes, 0.)
            self.register_parameter('four_routes', routes)
            if init_existing and self.live_places.numel():
                direct, _, _, _, _, group, *_ = self._pile_layout()
                if direct.shape[0]:
                    legacy_routes = signed_lanes(self._pile_coefficients())
                    d_grp = group[:direct.shape[0]]
                    self.four_routes.data.index_copy_(0, direct.to(routes.device), legacy_routes[d_grp].to(routes))
        self.held.fill_(-1)
        self._record_cpu_buf('held', torch.full_like(self.held, -1, device='cpu'))
        self._place()
        return self

    @torch.no_grad()
    def set_routes(self, place, routes):
        """Write independent non-negative ``[2, 2]`` routes ``[[w_ff, w_fa], [w_af, w_aa]]`` at ``place``."""
        place = int(place)
        mat = torch.as_tensor(routes, device=self.value.device, dtype=self.value.dtype).reshape(2, 2)
        if bool((mat < 0).any()):
            raise ValueError('a Sigma\'s four routes are all at or above zero')
        if self.four_routes is None:
            self.enable_four_route()
        self.four_routes.data[place] = mat
        self.value.data[place] = mat[0, 0]
        self._changed()
        return place

    @torch.no_grad()
    def state_input(self, row, inp, optimizer=None, *, own=False) -> bool:
        """Admit ``inp`` into ``row``'s stated list (first when ``own=True``) and write it."""
        if not self._stated_enabled:
            self.enable_stated()
        row, inp = int(row), int(inp)
        stated_cpu = self._cpu_buf('stated')
        held = stated_cpu[row].tolist()
        if inp in held:
            return True
        if -1 not in held:
            self.statement_drops += 1
            return False
        held.remove(-1)
        live = [s for s in held if s >= 0]
        order = [inp, *live] if own else [*live, inp]
        held = order + [-1] * (self.K - len(order))
        new_row = torch.tensor(held, dtype=torch.long, device='cpu')
        if stated_cpu.data_ptr() != self.stated.data_ptr():
            stated_cpu[row] = new_row
        self.stated[row] = new_row.to(self.stated.device)
        self._record_cpu_buf('stated', stated_cpu)
        self.select_stated([row], optimizer)
        return True

    @torch.no_grad()
    def drop_input(self, row, inp) -> int:
        """Remove ``inp`` from ``row``'s stated inputs and zero its Sigma read."""
        if not self._stated_enabled:
            return 0
        row, inp = int(row), int(inp)
        stated_cpu = self._cpu_buf('stated').clone()
        stated_cpu[row][stated_cpu[row] == inp] = -1
        held = self.stated[row]
        held[held == inp] = -1
        self._record_cpu_buf('stated', stated_cpu)
        if self.reading:
            self._pending_drops.append((row, inp))
            return 0
        return self.remove(row, inp)

    @torch.no_grad()
    def select_stated(self, rows=None, optimizer=None) -> None:
        """Write each row's stated inputs alone (no unstated nearest-neighbor selection)."""
        if not self._stated_enabled:
            return
        stated_cpu = self._cpu_buf('stated')
        if self.reading:
            target = (stated_cpu >= 0).any(1).nonzero().flatten().tolist() if rows is None else (int(r) for r in rows)
            self._pending_rows.update(target)
            return
        if rows is None:
            rows = (stated_cpu >= 0).any(1).nonzero().flatten().tolist()
        rows = sorted({int(r) for r in rows if 0 <= int(r) < self.nOutput and int(r) not in self.frozen_rows})
        if not rows:
            return
        for lo in range(0, len(rows), self.CHUNK):
            mine = rows[lo:lo + self.CHUNK]
            table = stated_cpu.index_select(0, torch.tensor(mine, dtype=torch.long, device='cpu'))
            self.release_zeros(mine)
            self.select(mine, self.draw_sides(mine, table), optimizer)

    @torch.no_grad()
    def admit_pending(self, optimizer=None) -> None:
        """Close sentence reading and apply deferred drops and stated admissions."""
        if not self._stated_enabled:
            self.reading = False
            return
        self.reading = False
        drops, self._pending_drops = self._pending_drops, []
        for row, inp in drops:
            self.remove(row, inp)
        rows, self._pending_rows = self._pending_rows, set()
        if rows:
            self.select_stated(rows, optimizer)

    # --- starts, factors and the slots ----------------------------------------

    def _start(self, shape, *, diagonal, device=None, dtype=None):
        """A number's start (:meth:`Layer.random_start`): one plus the start
        for a diagonal; otherwise the start. One rule at every order."""
        drawn = Layer.random_start(shape, inputs=self.K, device=device, dtype=dtype).abs().clamp_min(2.0 ** -9)
        if diagonal:
            return 1. + drawn
        return drawn

    def floor(self):
        """Each number's least, flat: one at a diagonal, else nothing."""
        return (self.place_kind == self.DIAGONAL).to(self.value)

    @staticmethod
    def _held_floor(ref):
        return ref().floor()

    def _factors(self, unsigned=False):
        """The numbers as they are read, flat: each at or above its floor
        (:meth:`floor`), times the Not's factor of its read (``unsigned``:
        without it)."""
        v = weight_read(self.value, self.floor() if CLAMPS['weights'] == 'forward' else 0.)
        if unsigned:
            return v
        return v * self.negation.factor(self.place_negated, v)

    def symbol_list(self):
        """The symbol each place reads, ``[nOutput, K]`` (``-1``: none),
        whichever of its value and not-value."""
        return torch.where(self.table >= 0, self.table % self.nSymbols, -1)

    def twin_of(self, read):
        """The other read of a read's symbol: its not-value for its value,
        and its value for its not-value."""
        return torch.where(read >= self.nSymbols, read - self.nSymbols, read + self.nSymbols)

    @property
    def nSlots(self):
        """The slots: one for each symbol, then one for each concept."""
        return self.nSymbols + self.nOutput

    def _cpu_buf(self, name):
        buf = getattr(self, name)
        cache = self.__dict__.setdefault('_cpu_buf_cache', {})
        can_cache = not torch.compiler.is_compiling() and not buf.is_inference()
        entry = cache.get(name)
        if can_cache and entry is not None and entry[0] is buf and entry[1] == buf._version:
            return entry[2]
        cpu_t = buf.detach() if buf.device.type == 'cpu' else buf.detach().to('cpu')
        if can_cache:
            cache[name] = (buf, buf._version, cpu_t)
        return cpu_t

    def _record_cpu_buf(self, name, cpu_t):
        buf = getattr(self, name)
        if not torch.compiler.is_compiling() and not buf.is_inference():
            self.__dict__.setdefault('_cpu_buf_cache', {})[name] = (buf, buf._version, cpu_t)

    def _owners_cpu(self):
        if not self.floating:
            return torch.arange(self.nSymbols, dtype=torch.long, device='cpu')
        owners_fn = getattr(self, 'owners', None)
        if owners_fn is None:
            return torch.full((self.nSymbols,), -1, dtype=torch.long, device='cpu')
        args = getattr(owners_fn, 'args', ())
        if (getattr(owners_fn, 'func', None) is getattr and len(args) == 2
                and args[1] == 'owners' and hasattr(args[0], '_cpu_buf')
                and hasattr(args[0], 'owners')):
            return args[0]._cpu_buf('owners')
        try:
            o = owners_fn()
            return o.detach() if o.device.type == 'cpu' else o.detach().to('cpu')
        except AttributeError:
            return torch.full((self.nSymbols,), -1, dtype=torch.long, device='cpu')

    @torch.no_grad()
    def _place(self):
        """The slots from the table and the symbol each concept holds: each
        symbol's slot, each place's role (its slot's diagonal, an entry of
        U, of L, or nothing) and its two slots, each concept's diagonal,
        the longest chain of each triangle, and the products of L and U
        that fall at a place's pair. Run when a list or a slot changes, never
        in a read; each is written as a new tensor of the same shape, so that
        a read whose gradient is still to be taken keeps the slots it read."""
        device = self.held.device
        nS, nO, K = self.nSymbols, self.nOutput, self.K
        held = self._cpu_buf('held')
        table = self._cpu_buf('table')
        rows = torch.arange(nO, device='cpu')
        mine = held >= 0
        holder = torch.full((nS,), -1, dtype=torch.long, device='cpu')
        holder[held[mine]] = rows[mine]
        symbol_slot = torch.where(holder >= 0, nS + holder, torch.arange(nS, device='cpu'))
        live = table >= 0
        place_negated = (table >= nS).reshape(-1)
        source = symbol_slot.index_select(0, (table.clamp_min(0) % nS).reshape(-1)).reshape(nO, K)
        target = (nS + rows)[:, None].expand(nO, K)
        first = torch.zeros(nO, K, dtype=torch.bool, device='cpu')
        first[:, 0] = True
        diagonal = live & first & (held[:, None] == table) & mine[:, None]
        # A read of the not-value of the symbol its own slot holds (TWIN)
        # falls on the slot's diagonal pair: it is folded into ``d``.
        twin = (table >= nS) & (source == target)
        kind = torch.where(diagonal, self.DIAGONAL,
                           torch.where(source < target, self.UPPER,
                                       torch.where(source > target, self.LOWER,
                                                   torch.where(twin, self.TWIN, self.NONE))))
        kind = torch.where(live, kind, self.NONE)
        place_kind = kind.reshape(-1)
        # Whether any place is a TWIN or held slot, kept on the host for fullgraph reads/reverse.
        self._any_held = bool(mine.any())
        self._twins = bool((kind == self.TWIN).any())
        place_source = torch.where(kind == self.NONE, 0, source).reshape(-1)
        place_target = torch.where(kind == self.NONE, 0, target).reshape(-1)
        upper_places = (place_kind == self.UPPER).nonzero().flatten()
        lower_places = (place_kind == self.LOWER).nonzero().flatten()
        upper_between = upper_places[place_source.index_select(0, upper_places) >= nS]
        live_places = live.reshape(-1).nonzero().flatten()
        slot_diagonal = torch.where(diagonal[:, 0], rows * K, -1)
        topo_cpu = dict(
            held=held, table=table, holder=holder, symbol_slot=symbol_slot,
            place_negated=place_negated, place_kind=place_kind,
            place_source=place_source, place_target=place_target,
            upper_places=upper_places, lower_places=lower_places,
            upper_between=upper_between, live_places=live_places,
            slot_diagonal=slot_diagonal,
        )
        self.__dict__['_topo_cpu'] = topo_cpu
        self.holder = holder.to(device)
        self.symbol_slot = symbol_slot.to(device)
        self.place_negated = place_negated.to(device)
        self.place_kind = place_kind.to(device)
        self.place_source = place_source.to(device)
        self.place_target = place_target.to(device)
        self.upper_places = upper_places.to(device)
        self.lower_places = lower_places.to(device)
        self.upper_between = upper_between.to(device)
        self.live_places = live_places.to(device)
        self.slot_diagonal = slot_diagonal.to(device)
        self._record_cpu_buf('entry_row', torch.arange(nO, device='cpu').repeat_interleave(K))
        for buf_name in ('holder', 'symbol_slot', 'place_negated', 'place_kind', 'place_source',
                         'place_target', 'upper_places', 'lower_places', 'upper_between',
                         'live_places', 'slot_diagonal'):
            self._record_cpu_buf(buf_name, topo_cpu[buf_name])
        self.depth_upper = self._depth(self.UPPER)
        self.depth_lower = self._depth(self.LOWER)
        cap = self.nOutput * self.K
        self._upper_bound = _pow2_bound(upper_places.shape[0], cap)
        self._lower_bound = _pow2_bound(lower_places.shape[0], cap)
        self._live_bound = _pow2_bound(live_places.shape[0], cap)
        self._products = None
        self._pile_indices = None
        self._pile_unique_symbols = None
        self._pile_pairs_cpu = None
        self._back_lanes_cache = None
        self._changed()
        if not torch.compiler.is_compiling() and live_places.numel():
            self._pile_layout()

    def _depth(self, kind):
        """The longest chain of the triangle's entries: each slot's level
        raised along its entries until none moves."""
        topo = self.__dict__.get('_topo_cpu')
        if topo is not None and topo['place_kind'] is self._cpu_buf('place_kind'):
            place_kind, place_source, place_target = topo['place_kind'], topo['place_source'], topo['place_target']
        else:
            place_kind = self._cpu_buf('place_kind')
            place_source = self._cpu_buf('place_source')
            place_target = self._cpu_buf('place_target')
        at = (place_kind == kind).nonzero().flatten()
        if not len(at):
            return 0
        source, target = place_source[at], place_target[at]
        level = torch.zeros(self.nSlots, dtype=torch.long, device='cpu')
        for _ in range(self.nSlots):
            raised = level.scatter_reduce(0, target, level.index_select(0, source) + 1, 'amax', include_self=True)
            if torch.equal(raised, level):
                break
            level = raised
        return int(level.max())

    def _concept_d(self, rows, factors, signed=True):
        """D at the slots of concepts ``rows`` ``[n]`` (``-1``: a slot that is
        not a concept's, whose D is one, as at every symbol's own slot):
        each concept's diagonal, with what a read of its held symbol's
        not-value adds at that pair (a TWIN place), added place by place in
        the row's order. ``factors(places)`` gives the numbers at
        ``places`` (``signed``: through the Not's factor, else bare)."""
        device = rows.device
        concept = rows >= 0
        row = rows.clamp_min(0)
        at = torch.where(concept, self.slot_diagonal.to(device).index_select(0, row), -1)
        v = factors(at.clamp_min(0))
        d = torch.where(at >= 0, v, v.new_ones(()))
        if not torch.compiler.is_compiling() and not self._twins:
            return d
        K = self.K
        places = (row[:, None] * K + torch.arange(K, device=device)).reshape(-1)
        v = factors(places)
        twin = (self.place_kind.to(device).index_select(0, places) == self.TWIN) & concept.repeat_interleave(K)
        twin = torch.where(twin, v if signed else -(self.negation.scale or 1.) * v, v.new_zeros(())).reshape(-1, K)
        for k in range(K):
            d = d + twin[:, k]
        return d

    def _every_d(self, v, signed=True):
        """D at every concept's slot ``[nOutput]`` from the numbers ``v``
        ``[nOutput * K]`` of every place."""
        return self._concept_d(torch.arange(self.nOutput, device=v.device),
                               functools.partial(torch.index_select, v, 0), signed)

    def _d_at_slots(self, d, slots):
        """``d`` ``[nOutput]`` at ``slots``: one at a symbol's own slot."""
        concept = slots >= self.nSymbols
        return torch.where(concept, d.index_select(0, (slots - self.nSymbols).clamp_min(0)), d.new_ones(()))

    def _products_at(self, device):
        """The products of an entry ``l`` of L into slot ``b`` and an entry
        ``u`` of U out of it that fall at a place's pair, ``(l, u, b,
        place)`` on ``device``; ``None`` where there are none."""
        if not self.depth_lower:
            return None
        held = self._products
        if held is False:
            return None
        if held is None:
            _cpu = getattr(self, '_cpu_buf', None)
            if _cpu is not None:
                table_cpu = _cpu('table')
                sym_flat = torch.where(table_cpu >= 0, table_cpu % self.nSymbols, -1).reshape(-1)
                kind = _cpu('place_kind').tolist()
                source, target = _cpu('place_source').tolist(), _cpu('place_target').tolist()
                table, symbols = sym_flat.tolist(), _cpu('held').tolist()
            else:
                kind = self.place_kind.tolist()
                source, target = self.place_source.tolist(), self.place_target.tolist()
                table, symbols = self.symbol_list().reshape(-1).tolist(), self.held.tolist()
            nS, K = self.nSymbols, self.K
            leaving = {}
            for u, k in enumerate(kind):
                if k == self.UPPER and source[u] >= nS:
                    leaving.setdefault(source[u], []).append(u)
            place_of = {(e // K, s): e for e, s in enumerate(table) if s >= 0}
            found = []
            for l, k in enumerate(kind):
                if k != self.LOWER:
                    continue
                a, b = source[l], target[l]
                symbol = a if a < nS else symbols[a - nS]
                for u in leaving.get(b, ()):
                    place = place_of.get((target[u] - nS, symbol))
                    if place is not None:
                        found.append((l, u, b, place))
            held = self._products = (torch.tensor(found, dtype=torch.long).reshape(-1, 4).T
                                     if found else False)
        if not torch.is_tensor(held):
            return None
        if held.device != torch.device(device):
            held = self._products = held.to(device)
        return held

    def _scales(self, v, signed=True):
        """The ``d`` that scales each place's number in W, flat: one at a
        diagonal, at a TWIN place and at a symbol held by no concept, the
        input's slot's at an entry of U, the concept's slot's at an entry of
        L; written at the triangles' places alone."""
        d = self._every_d(v, signed)
        device = v.device
        kind = self.place_kind.to(device)
        upper_val = self._d_at_slots(d, self.place_source.to(device))
        lower_val = d.index_select(0, (self.place_target.to(device) - self.nSymbols).clamp(0, self.nOutput - 1))
        return torch.where(kind == self.UPPER, upper_val,
                           torch.where(kind == self.LOWER, lower_val, v.new_ones(v.shape[0])))

    def _changed(self):
        self._topology += 1
        self._host = None
        self._compact = None

    def _apply(self, fn, *args, **kwargs):
        prev_cache = self.__dict__.pop('_cpu_buf_cache', None)
        result = super()._apply(fn, *args, **kwargs)
        if prev_cache:
            rebuilt = {}
            for name, (_old_buf, _ver, cpu_t) in prev_cache.items():
                new_buf = getattr(self, name, None)
                if (torch.is_tensor(new_buf) and not new_buf.is_floating_point()
                        and new_buf.shape == cpu_t.shape and new_buf.dtype == cpu_t.dtype):
                    rebuilt[name] = (new_buf, new_buf._version, cpu_t)
            if rebuilt:
                self.__dict__['_cpu_buf_cache'] = rebuilt
        self._products = None
        self._pile_indices = None
        self._pile_unique_symbols = None
        self._pile_pairs_cpu = None
        self._back_lanes_cache = None
        self._changed()
        if not torch.compiler.is_compiling() and self.live_places.numel():
            self._pile_layout()
        return result

    # --- the table and the entries ------------------------------------------

    def owner_table(self):
        """The input each place of the table reads, ``[nOutput, K]``
        (``-1``: none)."""
        symbols = self.symbol_list()
        if not self.floating:
            return symbols
        owners = self.owners().to(self.table.device)
        read = owners.index_select(0, symbols.clamp_min(0).reshape(-1)).reshape(self.table.shape)
        return torch.where(symbols >= 0, read, -1)

    def _symbol_owners(self, device):
        """Each symbol's input ``[nSymbols]`` (``-1``: none)."""
        if self.floating:
            return self.owners().to(device)
        return torch.arange(self.nSymbols, device=device)

    def _owner_table_cpu(self):
        table_cpu = self._cpu_buf('table')
        symbols = torch.where(table_cpu >= 0, table_cpu % self.nSymbols, -1)
        if not self.floating:
            return symbols
        owners = self._owners_cpu()
        read = owners.index_select(0, symbols.clamp_min(0).reshape(-1)).reshape(table_cpu.shape)
        return torch.where(symbols >= 0, read, -1)

    def _host_view(self):
        """``(stamp, live places, (row, input) of each, {pair: place},
        places on the device, {(row, input, on the not-value): place})``,
        kept until the table or an owner changes."""
        held = self._host
        if held is None or held[0] != self._topology:
            flat = self._owner_table_cpu().reshape(-1).tolist()
            negated = self._cpu_buf('place_negated').reshape(-1).bool().tolist()
            K = self.K
            live = [e for e, i in enumerate(flat) if i >= 0]
            pairs = [(e // K, flat[e]) for e in live]
            index, lanes = {}, {}
            for pair, e in zip(pairs, live):
                index.setdefault(pair, e)
                lanes.setdefault((*pair, negated[e]), e)
            places = torch.tensor(live, dtype=torch.long, device=self.table.device)
            held = self._host = (self._topology, live, pairs, index, places, lanes)
        return held

    @property
    def entry_input(self):
        """The input of each place of the table, flat (``-1``: none)."""
        return self.owner_table().reshape(-1)

    @property
    def capacity(self):
        return self.nOutput * self.K

    @property
    def nnz(self):
        """How many places of the table read an input."""
        return len(self._host_view()[1])

    def live_entries(self):
        """The places of the table that read an input, flat, in order."""
        return self._host_view()[1]

    def entry_pairs(self):
        """``(row, input)`` of each place that reads an input, in order."""
        return self._host_view()[2]

    def w(self, *, occupied_only=False, unsigned=False):
        """W at each place of the table, flat: each place's number times
        the ``d`` that scales it, with the products of L and U that fall at
        its pair; nothing at a place that reads no input. ``occupied_only``,
        at the places that read an input (:meth:`live_entries`) alone. The
        effective signed W, a place on a not-value through the Not's factor;
        ``unsigned``, each place's weight on its own read, at or above zero."""
        v = self._factors(unsigned)
        flat = v * self._scales(v, not unsigned)
        products = self._products_at(v.device)
        if products is not None:
            l, u, b, place = products
            flat = flat.index_add(0, place, v.index_select(0, l)
                                  * self._every_d(v, not unsigned).index_select(0, b - self.nSymbols)
                                  * v.index_select(0, u))
        flat = torch.where(self.owner_table().reshape(-1).to(v.device) >= 0, flat, flat.new_zeros(()))
        if not occupied_only:
            return flat
        return flat.index_select(0, self._host_view()[4].to(flat.device))

    def weights(self):
        """W, ``[nOutput, K]`` (:meth:`w`)."""
        return self.w().view(self.nOutput, self.K)

    @property
    def weight(self):
        """Each place's weight, the size of W at it."""
        return self.w().abs()

    def find(self, row, input, negated=None):
        """The place of the table at which output ``row`` reads ``input``
        (the first, where two of its symbols point at it), or ``None``;
        ``negated`` True or False, the place on its not-value or on its
        value alone."""
        row, input = int(row), int(input)
        if not (0 <= row < self.nOutput and 0 <= input < self.nInput):
            return None
        if negated is None:
            return self._host_view()[3].get((row, input))
        return self._host_view()[5].get((row, input, bool(negated)))

    def entry(self, rows, inputs):
        """W at the places of each ``rows[k]`` on ``inputs[k]``, summed where
        two symbols point at it; zero where there is none."""
        device = self.value.device
        rows = torch.as_tensor(rows, dtype=torch.long, device=device)
        inputs = torch.as_tensor(inputs, dtype=torch.long, device=device).reshape_as(rows)
        live = (rows >= 0) & (rows < self.nOutput) & (inputs >= 0) & (inputs < self.nInput)
        r = rows.clamp(0, self.nOutput - 1)
        W = self.weights()
        read = self.owner_table().to(device).index_select(0, r.reshape(-1)).reshape(*r.shape, self.K)
        match = read == inputs[..., None]
        return (W.index_select(0, r.reshape(-1)).reshape(*r.shape, self.K) * match).sum(-1) * live

    @torch.no_grad()
    def entries(self, row):
        """An output's entries, ``[(input read, W)]``."""
        return self.entries_by_row((row,))[int(row)]

    @torch.no_grad()
    def entries_by_row(self, rows):
        """Each requested row's ``[(input read, W)]``."""
        rows = list(dict.fromkeys(int(r) for r in rows))
        if not rows:
            return {}
        at = torch.tensor(rows, dtype=torch.long, device=self.held.device)
        inputs = self.owner_table().index_select(0, at).tolist()
        weights = self.weights().index_select(0, at).detach().tolist()
        return {row: [(i, w) for i, w in zip(held, weight) if i >= 0]
                for row, held, weight in zip(rows, inputs, weights)}

    @torch.no_grad()
    def pairs(self):
        """Every entry, ``(output, input, W)`` in the table's order."""
        owner_flat = self._owner_table_cpu().reshape(-1)
        nz = (owner_flat >= 0).nonzero().flatten()
        if not nz.numel():
            return ()
        w_flat = self.weights().detach().reshape(-1)
        w_live = w_flat.index_select(0, nz.to(w_flat.device)).cpu().tolist()
        i_live = owner_flat.index_select(0, nz).tolist()
        r_live = (nz // self.K).tolist()
        return tuple(zip(r_live, i_live, w_live))

    def inputs_read(self, row):
        """The inputs output ``row`` reads, in its list's order."""
        return [i for i in self._owner_table_cpu()[int(row)].tolist() if i >= 0]

    def symbols_read(self, row):
        """The symbols in output ``row``'s list, in its order."""
        row_t = self._cpu_buf('table')[int(row)]
        return [int(v % self.nSymbols) for v in row_t.tolist() if v >= 0]

    def reads(self, row):
        """Output ``row``'s list as it is held, in its order: ``t`` the value
        of symbol ``t``, ``t + nSymbols`` its not-value."""
        return [i for i in self._cpu_buf('table')[int(row)].tolist() if i >= 0]

    def rows_reading(self, input):
        """The outputs that read ``input``."""
        if not 0 <= int(input) < self.nInput:
            return []
        return (self._owner_table_cpu() == int(input)).any(1).nonzero().flatten().tolist()

    def entries_read(self):
        """Each place of the table, ``(rows, inputs, weights)``, flat: the
        input ``-1`` and the weight zero at a place that reads none."""
        w = self.w()
        return self.entry_row.to(w.device), self.entry_input.to(w.device), w

    def diagonal(self, row):
        """The place of output ``row``'s slot's diagonal, or ``None``."""
        at = int(self._cpu_buf('slot_diagonal')[int(row)])
        return None if at < 0 else at

    @torch.no_grad()
    def set_w(self, place, weight, *, bounded=False):
        """The weight at ``place`` on its own read (its value or its
        not-value) written to ``weight``, at or above zero: its number is
        the weight, less the products that fall at its pair, over the ``d``
        that scales it. Where it is a diagonal, the numbers it scales are
        written again so that W at their places is kept (the products of L
        and U that fall at a pair follow their factors). During bounded
        replay a target below the indirect contribution stops at the
        local floor, preserving the other paths through the layer."""
        place, weight = int(place), float(weight)
        if weight < 0:
            raise ValueError('a Sigma\'s weight is at or above zero: a denial is a weight on the not-value')
        v = self._factors(True)
        scales = self._scales(v, False)
        scale = float(scales[place])
        if scale == 0.:
            raise ValueError('W at that place is scaled by a diagonal at nothing and cannot be written')
        own = float(v[place]) * scale
        self.value[place] = (weight - (float(self.w(unsigned=True)[place]) - own)) / scale
        # One step more on what is left, so that the rounding of the
        # products falls below the float's last place.
        self.value[place] += (weight - float(self.w(unsigned=True)[place])) / scale
        if bounded:
            self.value[place].clamp_(min=self.floor()[place])
        elif float(self.value[place]) < 0:
            raise ValueError('the products at that place exceed the weight: it cannot be written at or above zero')
        if self.four_routes is not None:
            self.four_routes.data[place, 0, 0] = self.value.data[place]
        after = self._scales(self._factors(True), False)
        moved = (after != scales) & (after != 0)
        moved[place] = False
        if bool(moved.any()):
            self.value[moved] = self.value[moved] * scales[moved] / after[moved]
        return place

    # --- the selection ------------------------------------------------------

    @torch.no_grad()
    def select(self, rows, table, optimizer=None):
        """The lists of output ``rows`` ``[N]`` written from ``table``
        ``[N, K]`` of reads (``-1``: none; ``t`` the value of symbol ``t``,
        ``t + nSymbols`` its not-value): a read a row keeps keeps its number
        and its optimizer state, wherever its place in the list; a read whose
        row held the other read of its symbol and not it, and that the table
        does not give too, is that other read, kept (the row keeps the side
        it drew, :meth:`draw_sides`); a read new to the row
        begins anew, with no state; a place with no read holds nothing. A
        row whose first read changes lets its slot's symbol go and holds the
        new one where it is a value and no other slot holds it; a place
        whose role changes begins anew (:meth:`_roles`). Returns how many
        reads are new."""
        device = self.table.device
        rows_cpu = torch.as_tensor(rows, dtype=torch.long, device='cpu').reshape(-1)
        table_cpu = torch.as_tensor(table, dtype=torch.long, device='cpu').reshape(len(rows_cpu), self.K)
        if not len(rows_cpu):
            return 0
        K, value = self.K, self.value.data
        vdev = value.device
        positions = torch.arange(K, device='cpu')
        table_buf_cpu = self._cpu_buf('table').clone()
        before_cpu = self._cpu_buf('held').clone()
        new = 0
        fresh_cpu = torch.zeros(self.capacity, dtype=torch.bool, device='cpu')
        for lo in range(0, len(rows_cpu), self.CHUNK):
            r = rows_cpu[lo:lo + self.CHUNK]
            given = table_cpu[lo:lo + self.CHUNK]
            old = table_buf_cpu.index_select(0, r)
            # The side each row holds for a symbol it keeps.
            twin = torch.where(given >= 0, self.twin_of(given), -2)
            had = (given[:, :, None] == old[:, None, :]).any(-1)
            other = (twin[:, :, None] == old[:, None, :]).any(-1)
            asked = (twin[:, :, None] == given[:, None, :]).any(-1)
            given = torch.where((given >= 0) & ~had & other & ~asked, twin, given)
            given = self._both_kept(old, given)
            same = (given[:, :, None] == old[:, None, :]) & (given[:, :, None] >= 0)
            kept = same.any(-1)
            base = r[:, None] * K
            source = torch.where(kept, base + same.to(torch.int8).argmax(-1), -1).reshape(-1)
            places = (base + positions).reshape(-1)
            start = self._start(given.shape, diagonal=False, device=vdev, dtype=value.dtype)
            places_dev = places.to(vdev)
            source_dev = source.to(vdev)
            kept_dev = kept.to(vdev)
            given_pos_dev = (given >= 0).to(vdev)
            moved = torch.where(kept_dev, value[source_dev.clamp_min(0)].reshape(given.shape),
                                torch.where(given_pos_dev, start, value.new_zeros(())))
            value[places_dev] = moved.reshape(-1)
            r_dev = r.to(device)
            self.table[r_dev] = given.to(device)
            table_buf_cpu[r] = given
            self._carry_state(optimizer, places_dev, source_dev)
            is_fresh = (~kept & (given >= 0)).reshape(-1)
            fresh_cpu[places] = is_fresh
            new += int(is_fresh.sum())
        self._record_cpu_buf('table', table_buf_cpu)
        self._hold(rows_cpu)
        self._roles(before_cpu, fresh_cpu, optimizer)
        return new

    def _both_kept(self, old, given):
        """A row that read both reads of a symbol it keeps keeps both: an
        old read whose other read the table gives, and that it does not
        give, takes a place of the row's list that holds nothing, where
        there is one."""
        twin = torch.where(old >= 0, self.twin_of(old), -2)
        lost = (old >= 0) & (twin[:, :, None] == given[:, None, :]).any(-1) & ~(old[:, :, None] == given[:, None, :]).any(-1)
        if not bool(lost.any()):
            return given
        given = given.clone()
        for row, k in lost.nonzero().tolist():
            free = (given[row] < 0).nonzero().flatten()
            if len(free):
                given[row, int(free[0])] = old[row, k]
        return given

    @torch.no_grad()
    def add_read(self, row, read, optimizer=None):
        """Output ``row`` reads ``read`` too (``t`` the value of symbol
        ``t``, ``t + nSymbols`` its not-value), at the first place of its
        list that holds nothing, its number at zero. Returns the place."""
        row, read = int(row), int(read)
        table_cpu = self._cpu_buf('table').clone()
        free = (table_cpu[row] < 0).nonzero().flatten()
        if not len(free):
            raise ValueError(f'output {row} has no place for another read')
        place = row * self.K + int(free[0])
        table_cpu.view(-1)[place] = read
        self.table.view(-1)[place] = read
        self._record_cpu_buf('table', table_cpu)
        self.value.data[place] = 0.
        self._carry_state(optimizer, torch.tensor([place], device=self.table.device),
                          torch.tensor([-1], device=self.table.device))
        self._place()
        return place

    @torch.no_grad()
    def _hold(self, rows):
        """Each of ``rows`` (sparse) holds its first symbol where it held
        another or none, and no other slot holds it; a row whose first
        symbol changed lets the one it held go."""
        if getattr(self, '_stated_enabled', False) and not getattr(self, '_hold_pivots', True):
            return
        rows_cpu = torch.as_tensor(rows, dtype=torch.long, device='cpu').reshape(-1)
        table_cpu = self._cpu_buf('table')
        held_cpu = self._cpu_buf('held').clone()
        first = table_cpu[rows_cpu, 0]
        changed = held_cpu[rows_cpu] != first
        held_cpu[rows_cpu[changed]] = -1
        taken = set(held_cpu[held_cpu >= 0].tolist())
        for row, symbol in zip(rows_cpu[changed].tolist(), first[changed].tolist()):
            # A slot holds a symbol's value, never its not-value.
            if 0 <= symbol < self.nSymbols and symbol not in taken:
                held_cpu[row] = symbol
                taken.add(symbol)
        self.held.copy_(held_cpu.to(self.held.device))
        self._record_cpu_buf('held', held_cpu)

    def _diagonal_places_cpu(self):
        """Whether each place is its slot's diagonal, flat, on CPU."""
        at = torch.zeros(self.capacity, dtype=torch.bool, device='cpu')
        slot_diag = self._cpu_buf('slot_diagonal')
        mine = slot_diag >= 0
        at[slot_diag[mine]] = True
        return at

    @torch.no_grad()
    def _roles(self, before, fresh, optimizer):
        """The slots placed again (:meth:`_place`); then each place that is
        new (``fresh``) or whose role changed begins anew at its role's
        start, with no optimizer state. ``before``: the symbol each slot
        held before (``[nOutput]``), so that a place was a diagonal where it
        holds that symbol and was not new."""
        self._place()
        table_cpu = self._cpu_buf('table').reshape(-1)
        before_cpu = before.detach() if before.device.type == 'cpu' else before.detach().to('cpu')
        fresh_cpu = fresh.detach() if fresh.device.type == 'cpu' else fresh.detach().to('cpu')
        entry_row_cpu = self._cpu_buf('entry_row')
        old = before_cpu.index_select(0, entry_row_cpu)
        was = (old >= 0) & (table_cpu == old) & ~fresh_cpu
        now = self._diagonal_places_cpu()
        renewed = (table_cpu >= 0) & (fresh_cpu | (was != now))
        places_cpu = renewed.nonzero().flatten()
        if len(places_cpu):
            value = self.value.data
            places_dev = places_cpu.to(value.device)
            on = now[places_cpu].to(value.device)
            value[places_dev] = torch.where(
                on, self._start((len(places_cpu),), diagonal=True, device=value.device, dtype=value.dtype),
                self._start((len(places_cpu),), diagonal=False, device=value.device, dtype=value.dtype))
            self._carry_state(optimizer, places_dev, torch.full_like(places_dev, -1))

    @torch.no_grad()
    def draw_sides(self, rows, table):
        """A wiring's lists ``table`` ``[N, K]`` for ``rows`` with each read
        new to its row (its symbol read on neither side), past the first
        place, on its symbol's value or its not-value, drawn at even odds:
        a start is a size on a side, so that it is signed in effect as the
        random start is and biases no untaught concept. The first place, a
        concept's own, reads the value."""
        device = self.table.device
        rows = torch.as_tensor(rows, dtype=torch.long, device=device).reshape(-1)
        table = torch.as_tensor(table, dtype=torch.long, device=device).reshape(len(rows), self.K)
        if getattr(self, '_stated_enabled', False) and not getattr(self, '_draw_negated', True):
            return table
        old = self.table.index_select(0, rows)
        symbol = torch.where(table >= 0, table % self.nSymbols, -2)
        listed = torch.where(old >= 0, old % self.nSymbols, -3)
        new = (table >= 0) & ~(symbol[:, :, None] == listed[:, None, :]).any(-1)
        new[:, 0] = False
        drawn = new & (torch.rand(table.shape, device=device) < .5)
        return torch.where(drawn, self.twin_of(table), table)

    @torch.no_grad()
    def renew(self, symbols, optimizer=None):
        """Every place whose symbol is marked in ``symbols`` (``[nSymbols]``
        bool: its owner changed, so what it reads changed) begins anew at
        its role's start, with no optimizer state."""
        table_cpu = self._cpu_buf('table')
        listed = torch.where(table_cpu >= 0, table_cpu % self.nSymbols, -1)
        sym_cpu = symbols.detach() if symbols.device.type == 'cpu' else symbols.detach().to('cpu')
        held = (listed >= 0) & sym_cpu[listed.clamp_min(0)]
        places_cpu = held.reshape(-1).nonzero().flatten()
        if len(places_cpu):
            value = self.value.data
            places_dev = places_cpu.to(value.device)
            diagonal = self._diagonal_places_cpu()[places_cpu].to(value.device)
            value[places_dev] = torch.where(
                diagonal, self._start((len(places_cpu),), diagonal=True, device=value.device, dtype=value.dtype),
                self._start((len(places_cpu),), diagonal=False, device=value.device, dtype=value.dtype))
            self._carry_state(optimizer, places_dev, torch.full_like(places_dev, -1))
        self._changed()
        return len(places_cpu)

    def _existing_candidate_inputs(self, row: int) -> set[int]:
        return set(self.reads(int(row)))

    def _admit_candidate_entry(self, row: int, inp: int, val: float, *, optimizer=None):
        try:
            place = self.add_read(row, inp, optimizer=optimizer)
        except ValueError:
            return None
        self.set_w(place, val)
        return (inp, val)

    @torch.no_grad()
    def twin(self, place, optimizer=None):
        """The place ``place`` reads the other read of its symbol (the
        not-value for the value, the value for the not-value), its number at
        zero and its optimizer state anew; a diagonal (on its slot's value)
        is not exchanged. Returns the place."""
        place = int(place)
        if self._cpu_buf('place_kind')[place] == self.DIAGONAL:
            raise ValueError('a diagonal reads its symbol\'s value')
        table_cpu = self._cpu_buf('table').clone()
        flat_cpu = table_cpu.view(-1)
        val_i = int(flat_cpu[place])
        if val_i < 0:
            raise ValueError('that place reads nothing')
        new_i = val_i - self.nSymbols if val_i >= self.nSymbols else val_i + self.nSymbols
        flat_cpu[place] = new_i
        flat = self.table.view(-1)
        flat[place] = new_i
        self._record_cpu_buf('table', table_cpu)
        self.value.data[place] = 0.
        self._carry_state(optimizer, torch.tensor([place], device=flat.device),
                          torch.tensor([-1], device=flat.device))
        self._place()
        return place

    @torch.no_grad()
    def release_zeros(self, rows):
        """Each of ``rows``' reads past the first place (a concept's own)
        whose weight is at zero holds nothing: at the boundary a list lets
        go of an input the learning brought to nothing, as of any input, so
        that the wiring may propose it again on a side drawn anew. Returns
        how many."""
        device = self.table.device
        rows = torch.as_tensor(rows, dtype=torch.long, device=device).reshape(-1)
        if self.frozen_rows:
            rows = rows[~torch.isin(rows, torch.tensor(sorted(self.frozen_rows), dtype=torch.long, device=device))]
        if not len(rows):
            return 0
        places = (rows[:, None] * self.K + torch.arange(self.K, device=device)[None]).reshape(-1)
        if self.four_routes is not None:
            zero_entry = self.four_routes.detach().to(device)[places].amax(dim=(-2, -1)) <= 0
        else:
            zero_entry = ((self.value.detach().to(device)[places] <= 0)
                          & (self.contrary_adjustment().detach()[places] == 0))
        at = places[(self.table.view(-1)[places] >= 0) & zero_entry & (places % self.K > 0)]
        if not len(at):
            return 0
        at_cpu = at.detach().to('cpu')
        table_cpu = self._cpu_buf('table').clone()
        table_cpu.view(-1)[at_cpu] = -1
        self.table.view(-1)[at] = -1
        self._record_cpu_buf('table', table_cpu)
        self.value.data[at.to(self.value.device)] = 0.
        if self.four_routes is not None:
            self.four_routes.data[at.to(self.four_routes.device)] = 0.
        self._place()
        return len(at)

    @torch.no_grad()
    def remove(self, row, input):
        """Output ``row`` no longer reads ``input``: each place of its list
        that reads it holds nothing, and a slot that held it lets it go.
        Returns how many."""
        if not 0 <= int(row) < self.nOutput:
            return 0
        table_cpu = self._cpu_buf('table').clone()
        held_cpu = self._cpu_buf('held').clone()
        row = int(row)
        owner_row = self._owner_table_cpu()[row] == int(input)
        count = int(owner_row.sum())
        if count:
            table_cpu[row][owner_row] = -1
            self.table[row][owner_row.to(self.table.device)] = -1
            self._record_cpu_buf('table', table_cpu)
            self.value.data.view(self.nOutput, self.K)[row][owner_row.to(self.value.device)] = 0.
            if bool(owner_row[0]):
                held_cpu[row] = -1
                self.held[row] = -1
                self._record_cpu_buf('held', held_cpu)
            self._place()
        return count

    @torch.no_grad()
    def clear(self):
        """Every list emptied and every slot let go."""
        self.table.fill_(-1)
        self.contrary.zero_()
        self.value.data.zero_()
        if self.four_routes is not None:
            self.four_routes.data.zero_()
        self.held.fill_(-1)
        self._record_cpu_buf('table', torch.full_like(self.table, -1, device='cpu'))
        self._record_cpu_buf('held', torch.full_like(self.held, -1, device='cpu'))
        self._place()

    def _carry_state(self, optimizer, places, source):
        """The optimizer's state of each written place follows its index:
        the place ``places[k]`` takes what was kept for ``source[k]``, or
        begins empty where ``source[k]`` is ``-1``; so does the gradient. A
        state not kept by place (L-BFGS's history over every parameter)
        starts again."""
        params = (self.value, self.contrary, self.four_routes) if self.four_routes is not None else (self.value, self.contrary)
        for parameter in params:
            state = optimizer.state.get(parameter, {}) if optimizer is not None else {}
            tensors = [t for t in state.values() if torch.is_tensor(t) and t.shape == parameter.shape]
            if parameter.grad is not None:
                tensors.append(parameter.grad)
            if parameter is not self.value:
                tensors.append(parameter)
            for t in tensors:
                at, src = places.to(t.device), source.to(t.device)
                keep = (src >= 0).reshape(len(src), *([1] * (t.ndim - 1)))
                t[at] = torch.where(keep, t[src.clamp_min(0)], t.new_zeros(()))
        if self.four_routes is not None:
            fresh_mask = places.to(self.four_routes.device)[source.to(self.four_routes.device) < 0]
            if fresh_mask.numel():
                self.four_routes.data[fresh_mask, 0, 0] = self.value.data[fresh_mask]
        if isinstance(optimizer, torch.optim.LBFGS):
            optimizer.state[optimizer._params[0]].clear()

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if not self._sidecar_owned:
            super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self._sidecar_owned:
            # Restored by the concept store's record (:meth:`ConceptStore.load_orders_state`).
            return
        if any(k.endswith(('wiring.symbols', 'wiring.concepts')) or 'order_zero_wiring.' in k for k in state_dict):
            raise ValueError('this checkpoint contains a wiring space and predates item 1.35')
        if (prefix + 'count' in state_dict or prefix + 'entry_input' in state_dict or prefix + 'weight' in state_dict
                or prefix + 'held' not in state_dict):
            raise ValueError(self.REFUSED)
        if prefix + 'common' in state_dict:
            if bool((state_dict[prefix + 'common'] != 0).any()):
                raise ValueError('this checkpoint contains retired SelectedSigma.common evidence and predates item 1.35')
            state_dict = dict(state_dict)
            state_dict.pop(prefix + 'common')
        state_dict.setdefault(prefix + 'contrary', torch.zeros_like(self.contrary))
        if bool((state_dict[prefix + 'contrary'] < 0).any()) or bool((state_dict.get(prefix + 'value', torch.zeros(())) < 0).any()):
            raise ValueError(self.REFUSED)
        if prefix + 'four_routes' in state_dict:
            if bool((state_dict[prefix + 'four_routes'] < 0).any()):
                raise ValueError(self.REFUSED)
            if self.four_routes is None:
                self.enable_four_route(init_existing=False)
        elif self.four_routes is not None:
            state_dict = dict(state_dict)
            state_dict[prefix + 'four_routes'] = torch.zeros_like(self.four_routes)
        if getattr(self, '_stated_enabled', False) and prefix + 'stated' not in state_dict:
            state_dict = dict(state_dict)
            state_dict[prefix + 'stated'] = self.stated.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        self.__dict__.get('_cpu_buf_cache', {}).pop('stated', None)
        self._place()

    @torch.no_grad()
    def load_lists(self, table, value, held, contrary=None, four_routes=None):
        """The lists, the numbers and the symbol each slot holds, as
        :meth:`ConceptStore.orders_state` keeps them."""
        for target, saved in ((self.table, table), (self.value, value), (self.held, held)):
            if target.shape != saved.shape:
                raise ValueError('the concept store was saved at another construction')
        if bool((value < 0).any()):
            raise ValueError(self.REFUSED)
        self.contrary.copy_(torch.zeros_like(self.contrary) if contrary is None else contrary)
        self.table.copy_(table.to(self.table))
        self.value.copy_(value.to(self.value))
        self.held.copy_(held.to(self.held))
        if four_routes is not None:
            if bool((four_routes < 0).any()):
                raise ValueError(self.REFUSED)
            if self.four_routes is None:
                self.enable_four_route(init_existing=False)
            self.four_routes.data.copy_(four_routes.to(self.four_routes))
        elif self.four_routes is not None:
            self.four_routes.data.zero_()
        self._record_cpu_buf('table', table.detach().to('cpu', dtype=self.table.dtype).clone())
        self._record_cpu_buf('held', held.detach().to('cpu', dtype=self.held.dtype).clone())
        self._place()

    # --- the way up and the way back ------------------------------------------

    def _factors_at(self, places, dtype=None):
        """:meth:`_factors` at ``places`` alone (``dtype``: converted to it)."""
        places = places.to(self.value.device)
        value = self.value.index_select(0, places)
        floor = ((self.place_kind.to(value.device).index_select(0, places) == self.DIAGONAL).to(value)
                 if CLAMPS['weights'] == 'forward' else 0.)
        v = weight_read(value, floor)
        negated = self.place_negated.index_select(0, places)
        v = v * self.negation.factor(negated, v)
        return v if dtype is None else v.to(dtype)

    def _contrary_at(self, places):
        """:meth:`contrary_adjustment` at ``places`` alone."""
        coordinates = weight_read(self.contrary.index_select(0, places.to(self.contrary.device)), 0.)
        return coordinates[:, 0] - coordinates[:, 1]

    def _owners_of(self, symbols):
        """The input each of ``symbols`` points at (``-1``: none, or no
        symbol)."""
        if not self.floating:
            return torch.where(symbols >= 0, symbols, -1)
        owners = self.owners().to(symbols.device)
        read = owners.index_select(0, symbols.clamp(0, self.nSymbols - 1))
        return torch.where(symbols >= 0, read, -1)

    def _input_places(self, inputs, wanted):
        """The first place in ``inputs`` ``[P]`` of each of ``wanted``
        ``[N]``, and whether it is there: a stable sort of the inputs and a
        search, so that nothing as long as the inputs' range is made. An
        input outside ``0`` to ``nInput`` is not there."""
        P = inputs.shape[0]
        key = torch.where((inputs >= 0) & (inputs < self.nInput), inputs, self.nInput)
        held, order = torch.sort(key, stable=True)
        at = torch.searchsorted(held, wanted).clamp(max=P - 1)
        found = (held.index_select(0, at) == wanted) & (wanted >= 0) & (wanted < self.nInput)
        return order.index_select(0, at), found

    def _reach(self, rows):
        """The slots a read of concepts ``rows`` ``[R]`` (each within the
        table) needs, by index, each once in ascending order and ``nSlots``
        (none) after them (:func:`unique_fixed`): each row's own slot, the
        slots its entries of U read and, where L has entries, the slots the
        entries of L into those read. With the rows, each once (``nOutput``
        after them), and the slots L's entries reach (``None`` where L has
        none). The counts are fixed by ``R``, ``K`` and the shapes of the
        table's index arrays: a slot read is a concept's or one an entry of U
        reads, and one more stands for none."""
        nS, nO, K, none = self.nSymbols, self.nOutput, self.K, self.nSlots
        device = rows.device
        kind = self.place_kind.to(device).view(nO, K)
        source = self.place_source.to(device).view(nO, K)
        ub = self.__dict__.get('_upper_bound')
        if ub is None:
            ub = len(self.upper_places)
        bound = nO + ub + 1
        unique = unique_fixed(rows, nO, min(len(rows), nO))
        row = unique.clamp(max=nO - 1)
        upper = (kind.index_select(0, row) == self.UPPER) & (unique < nO)[:, None]
        first = torch.cat((torch.where(unique < nO, nS + unique, none),
                           torch.where(upper, source.index_select(0, row), none).reshape(-1),
                           unique.new_full((1,), none)))
        reached = unique_fixed(first, none, min(len(first), bound))
        if not self.depth_lower:
            return reached, unique, None
        concept = (reached >= nS) & (reached < none)
        at = (reached - nS).clamp(0, nO - 1)
        lower = (kind.index_select(0, at) == self.LOWER) & concept[:, None]
        needed = torch.cat((reached, torch.where(lower, source.index_select(0, at), none).reshape(-1)))
        return unique_fixed(needed, none, min(len(needed), bound)), unique, reached

    def _slot_symbols(self, slots):
        """The symbol each of ``slots`` holds (``-1``: none)."""
        nS, nO = self.nSymbols, self.nOutput
        device = slots.device
        holder = self.holder.to(device).index_select(0, slots.clamp(max=nS - 1))
        held = self.held.to(device).index_select(0, (slots - nS).clamp(0, nO - 1))
        return torch.where(slots < nS, torch.where(holder < 0, slots, -1),
                           torch.where(slots < self.nSlots, held, -1))

    def up(self, s):
        """``s @ L @ D @ U``: every concept's sum ``[nOutput, F]`` from
        every symbol's value ``s`` ``[nSymbols, F]`` (:meth:`_up_at` at
        every row)."""
        rows = torch.arange(self.nOutput, device=s.device)
        slots, unique, reached = self._reach(rows)
        symbol = self._slot_symbols(slots)
        x = torch.where((symbol >= 0)[:, None], s.index_select(0, symbol.clamp_min(0)), s.new_zeros(()))
        return self._up_at(x, slots, unique, reached).index_select(0, torch.searchsorted(slots, self.nSymbols + rows))

    def _symbol_values_at(self, values, inputs, slots):
        """The value of the symbol each of ``slots`` ``[N]`` holds,
        ``[N, ...]``, from the values ``values`` ``[P, ...]`` of inputs
        ``inputs`` ``[P]``: its input's, at the input's first place; nothing
        at a slot that holds no symbol, for a symbol that points at nothing,
        or for an input not given. Gathered in the symbols' order, so that
        what reaches each value on the way back is summed in the order the
        symbols run."""
        nS = self.nSymbols
        device = values.device
        inputs = inputs.to(device)
        symbol = self._slot_symbols(slots)
        place, found = self._input_places(inputs, self._owners_of(symbol))
        order = torch.argsort(torch.where(found, symbol, nS), stable=True)
        x = values.index_select(0, place.index_select(0, order))
        x = torch.where(found.index_select(0, order).reshape(-1, *([1] * (values.ndim - 1))), x, x.new_zeros(()))
        back = torch.empty_like(order).scatter_(0, order, torch.arange(len(order), device=device))
        return x.index_select(0, back)

    def _row_places(self, rows):
        """The places of each of ``rows`` ``[n]`` (``nOutput`` or more: none),
        flat ``[n * K]``, and whether each is one of a row."""
        nO, K = self.nOutput, self.K
        device = rows.device
        places = (rows.clamp(max=nO - 1)[:, None] * K + torch.arange(K, device=device)).reshape(-1)
        return places, (rows < nO).repeat_interleave(K)

    def _up_at(self, s, slots, unique, reached):
        """``s @ L @ D @ U`` at the slots of a read (:meth:`_reach`): each
        slot's sum ``[N, F]`` from each slot's symbol's value ``s`` ``[N,
        F]``, whole at the rows asked for (``unique``): each entry of L into
        a slot L reaches, then each entry of U into a row asked for, added
        in the order of its place, as the whole table's scatters add them."""
        nS, nO, none = self.nSymbols, self.nOutput, self.nSlots
        device = s.device
        kind = self.place_kind.to(device)
        source = self.place_source.to(device)
        nowhere = torch.searchsorted(slots, slots.new_full((1,), none))
        factors = functools.partial(self._factors_at, dtype=s.dtype)
        x = s
        if self.depth_lower:
            concept = (reached >= nS) & (reached < none)
            places, mine = self._row_places(torch.where(concept, reached - nS, nO))
            lower = (kind.index_select(0, places) == self.LOWER) & mine
            lb = self.__dict__.get('_lower_bound')
            if lb is None:
                lb = len(self.lower_places)
            at, lower = first_held(lower, min(len(lower), lb))
            places = places.index_select(0, at)
            target = torch.searchsorted(slots, reached.repeat_interleave(self.K).index_select(0, at))
            read = torch.where(lower, torch.searchsorted(slots, source.index_select(0, places)), nowhere)
            x = unit_apply(x, read, target, torch.where(lower, factors(places), 0.))
        concept = (slots >= nS) & (slots < none)
        x = x * self._concept_d(torch.where(concept, slots - nS, -1), factors)[:, None]
        places, mine = self._row_places(unique)
        upper = (kind.index_select(0, places) == self.UPPER) & mine
        ub = self.__dict__.get('_upper_bound')
        if ub is None:
            ub = len(self.upper_places)
        at, upper = first_held(upper, min(len(upper), ub))
        places = places.index_select(0, at)
        target = torch.searchsorted(slots, torch.where(unique < nO, nS + unique, none)
                                    .repeat_interleave(self.K).index_select(0, at))
        read = torch.where(upper, torch.searchsorted(slots, source.index_select(0, places)), nowhere)
        return unit_apply(x, read, target, torch.where(upper, factors(places), 0.))

    @torch.no_grad()
    def _build_compact_layout(self):
        """Compact active places, slots, symbols, and outputs for sparse up evaluation."""
        device = self.table.device
        nS, nO = self.nSymbols, self.nOutput
        topo = self.__dict__.get('_topo_cpu')
        if topo is not None and topo['table'] is self._cpu_buf('table') and topo['held'] is self._cpu_buf('held'):
            flat_table = topo['table'].reshape(-1)
            held_cpu = topo['held']
            kind_all = topo['place_kind']
            place_source_cpu = topo['place_source']
            place_target_cpu = topo['place_target']
            entry_row_cpu = self._cpu_buf('entry_row')
            symbol_slot_cpu = topo['symbol_slot']
            place_negated_cpu = topo['place_negated']
            slot_diagonal_cpu = topo['slot_diagonal']
            holder_cpu = topo['holder']
        else:
            flat_table = self._cpu_buf('table').reshape(-1)
            held_cpu = self._cpu_buf('held')
            kind_all = self._cpu_buf('place_kind')
            place_source_cpu = self._cpu_buf('place_source')
            place_target_cpu = self._cpu_buf('place_target')
            entry_row_cpu = self._cpu_buf('entry_row')
            symbol_slot_cpu = self._cpu_buf('symbol_slot')
            place_negated_cpu = self._cpu_buf('place_negated')
            slot_diagonal_cpu = self._cpu_buf('slot_diagonal')
            holder_cpu = self._cpu_buf('holder')
        active_places = (flat_table >= 0).nonzero().flatten()
        held_rows = (held_cpu >= 0).nonzero().flatten()

        kind_act = kind_all.index_select(0, active_places)
        kind_places = active_places[kind_act != self.NONE]
        slot_parts = [nS + held_rows]
        if kind_places.shape[0]:
            slot_parts.append(place_source_cpu.index_select(0, kind_places))
            slot_parts.append(place_target_cpu.index_select(0, kind_places))
        if active_places.shape[0]:
            slot_parts.append(nS + entry_row_cpu.index_select(0, active_places))
        active_slots = (torch.unique(torch.cat(slot_parts), sorted=True)
                        if any(p.shape[0] for p in slot_parts)
                        else torch.zeros(0, dtype=torch.long))

        sym_parts = []
        if active_places.shape[0]:
            sym_parts.append(flat_table.index_select(0, active_places) % nS)
        if active_slots.shape[0]:
            sym_slots_u = active_slots[active_slots < nS]
            if sym_slots_u.shape[0]:
                sym_parts.append(sym_slots_u)
            row_slots_u = active_slots[active_slots >= nS] - nS
            if row_slots_u.shape[0]:
                h_u = held_cpu.index_select(0, row_slots_u)
                sym_parts.append(h_u[h_u >= 0])
        active_syms = (torch.unique(torch.cat(sym_parts), sorted=True)
                       if any(p.shape[0] for p in sym_parts)
                       else torch.zeros(0, dtype=torch.long))

        out_slots = active_slots[active_slots >= nS]
        act_out_rows = out_slots - nS
        n_outs = int(act_out_rows.shape[0])
        out_row_to_compact = torch.full((nO + 1,), n_outs, dtype=torch.long)
        if n_outs:
            out_row_to_compact[act_out_rows] = torch.arange(n_outs, dtype=torch.long)

        if active_syms.shape[0] and active_slots.shape[0]:
            sym_slots = symbol_slot_cpu.index_select(0, active_syms)
            pos = torch.searchsorted(active_slots, sym_slots)
            valid = ((pos < active_slots.shape[0])
                     & (active_slots[pos.clamp(max=active_slots.shape[0] - 1)] == sym_slots))
            sym_slot_src = valid.nonzero().flatten()
            sym_slot_tgt = pos.index_select(0, sym_slot_src)
        else:
            sym_slot_src = sym_slot_tgt = torch.zeros(0, dtype=torch.long)

        if active_places.shape[0]:
            place_neg_act = place_negated_cpu.index_select(0, active_places)
            place_sym_idx = torch.searchsorted(active_syms, flat_table.index_select(0, active_places) % nS)
            place_out_idx = torch.searchsorted(act_out_rows, entry_row_cpu.index_select(0, active_places))
            lower_pos = (kind_act == self.LOWER).nonzero().flatten()
            upper_pos = (kind_act == self.UPPER).nonzero().flatten()
            lower_places = active_places.index_select(0, lower_pos)
            upper_places = active_places.index_select(0, upper_pos)
            lower_src = torch.searchsorted(active_slots, place_source_cpu.index_select(0, lower_places))
            lower_tgt = torch.searchsorted(active_slots, place_target_cpu.index_select(0, lower_places))
            upper_src = torch.searchsorted(active_slots, place_source_cpu.index_select(0, upper_places))
            upper_tgt = torch.searchsorted(active_slots, place_target_cpu.index_select(0, upper_places))
            twin_pos = (kind_act == self.TWIN).nonzero().flatten()
            twin_slot = torch.searchsorted(
                active_slots, nS + entry_row_cpu.index_select(0, active_places.index_select(0, twin_pos)))
        else:
            empty = torch.zeros(0, dtype=torch.long)
            place_neg_act = torch.zeros(0, dtype=torch.bool)
            place_sym_idx = place_out_idx = empty
            lower_pos = upper_pos = lower_src = lower_tgt = upper_src = upper_tgt = empty
            twin_pos = twin_slot = empty

        out_slot_idx = (torch.searchsorted(active_slots, out_slots)
                        if n_outs else torch.zeros(0, dtype=torch.long))
        if n_outs:
            diag_global = slot_diagonal_cpu.index_select(0, act_out_rows)
            has_diag = diag_global >= 0
            diag_slot = out_slot_idx[has_diag]
            diag_pos = torch.searchsorted(active_places, diag_global[has_diag])
        else:
            diag_slot = diag_pos = torch.zeros(0, dtype=torch.long)

        if active_syms.shape[0] and active_slots.shape[0]:
            held_mask = holder_cpu.index_select(0, active_syms) >= 0
            held_syms = active_syms[held_mask]
            held_sym_slot_idx = (torch.searchsorted(active_slots, symbol_slot_cpu.index_select(0, held_syms))
                                 if held_syms.shape[0] else torch.zeros(0, dtype=torch.long))
        else:
            held_syms = held_sym_slot_idx = torch.zeros(0, dtype=torch.long)

        sym_owners = self._owners_cpu()

        if active_syms.shape[0]:
            act_own = sym_owners.index_select(0, active_syms)
            act_own_valid = (act_own >= 0) & (act_own < self.nInput)
            act_valid_own = act_own[act_own_valid]
            act_uniq_owners = (torch.unique(act_valid_own, sorted=True)
                               if act_valid_own.shape[0]
                               else torch.zeros(0, dtype=torch.long))
        else:
            act_own = torch.zeros(0, dtype=torch.long)
            act_own_valid = torch.zeros(0, dtype=torch.bool)
            act_uniq_owners = torch.zeros(0, dtype=torch.long)
        n_act_owners = int(act_uniq_owners.shape[0])
        act_sym_to_owner = (
            torch.searchsorted(act_uniq_owners, act_own.clamp_min(0)).clamp(max=n_act_owners - 1)
            if (active_syms.shape[0] and n_act_owners)
            else torch.zeros(active_syms.shape[0], dtype=torch.long)
        )
        bias_col = getattr(self, '_bias_column', None)
        if bias_col is not None and n_act_owners:
            act_max_owner = int(act_uniq_owners[-1].item())
            act_has_delayed = act_max_owner > bias_col
        else:
            act_max_owner = -1
            act_has_delayed = False

        held_live_idx = (
            ((sym_owners.index_select(0, held_syms) >= 0)
             & (sym_owners.index_select(0, held_syms) < self.nInput)).nonzero().flatten()
            if held_syms.shape[0]
            else torch.zeros(0, dtype=torch.long)
        )
        if held_live_idx.shape[0]:
            held_live_own = sym_owners.index_select(0, held_syms.index_select(0, held_live_idx))
            held_uniq_owners, held_owner_inv = torch.unique(
                held_live_own, sorted=True, return_inverse=True)
            n_held_owners = int(held_uniq_owners.shape[0])
            held_owner_counts = torch.zeros(
                n_held_owners, dtype=torch.float32, device=held_owner_inv.device).index_add(
                    0, held_owner_inv, torch.ones(held_owner_inv.shape[0], dtype=torch.float32, device=held_owner_inv.device))
        else:
            held_uniq_owners = held_owner_inv = torch.zeros(0, dtype=torch.long, device='cpu')
            n_held_owners = 0
            held_owner_counts = torch.zeros(0, dtype=torch.float32, device='cpu')

        cpu_layout = dict(
            n_slots=int(active_slots.shape[0]),
            n_syms=int(active_syms.shape[0]),
            n_outs=n_outs,
            active_places=active_places,
            active_slots=active_slots,
            active_syms=active_syms,
            act_out_rows=act_out_rows,
            out_row_to_compact=out_row_to_compact,
            out_slot_idx=out_slot_idx,
            sym_slot_src=sym_slot_src,
            sym_slot_tgt=sym_slot_tgt,
            place_kind_act=kind_act,
            place_neg_act=place_neg_act,
            place_sym_idx=place_sym_idx,
            place_out_idx=place_out_idx,
            lower_pos=lower_pos,
            lower_src=lower_src,
            lower_tgt=lower_tgt,
            upper_pos=upper_pos,
            upper_src=upper_src,
            upper_tgt=upper_tgt,
            diag_slot=diag_slot,
            diag_pos=diag_pos,
            twin_slot=twin_slot,
            twin_pos=twin_pos,
            held_syms=held_syms,
            held_sym_slot_idx=held_sym_slot_idx,
            act_own_valid=act_own_valid,
            act_uniq_owners=act_uniq_owners,
            n_act_owners=n_act_owners,
            act_sym_to_owner=act_sym_to_owner,
            act_max_owner=act_max_owner,
            act_has_delayed=act_has_delayed,
            held_live_idx=held_live_idx,
            held_uniq_owners=held_uniq_owners,
            held_owner_inv=held_owner_inv,
            n_held_owners=n_held_owners,
            held_owner_counts=held_owner_counts,
        )
        layout = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cpu_layout.items()}
        layout['device'] = device
        self.__dict__['_compact_act_uniq_owners_cpu'] = act_uniq_owners
        return layout

    @torch.no_grad()
    def _attach_compact_pile(self, layout):
        """Attach compact pile indices for two-pile accumulation to ``layout``."""
        device = layout['device']
        active_places = layout['active_places']
        active_slots = layout['active_slots']
        active_syms = layout['active_syms']
        act_out_rows = layout['act_out_rows']
        direct, lower, upper, diagonal, pairs, group, *_ = self._pile_layout()
        direct_d = direct.to(device)
        layout.update(
            pile_direct_pos=(torch.searchsorted(active_places, direct_d)
                             if direct_d.shape[0] else direct_d),
            pile_lower_pos=(torch.searchsorted(active_places, lower.to(device))
                            if lower.shape[0] else lower.to(device)),
            pile_upper_pos=(torch.searchsorted(active_places, upper.to(device))
                            if upper.shape[0] else upper.to(device)),
            pile_diag_slot=(torch.searchsorted(active_slots, diagonal.to(device))
                            if diagonal.shape[0] else diagonal.to(device)),
            pile_pair_sym=(torch.searchsorted(active_syms, pairs[:, 0].to(device).contiguous())
                           if pairs.shape[0] else pairs[:, 0].to(device)),
            pile_pair_out=(torch.searchsorted(act_out_rows, pairs[:, 1].to(device).contiguous())
                           if pairs.shape[0] else pairs[:, 1].to(device)),
            pile_group=group.to(device),
            pile_dir_kind=(self.place_kind.to(device).index_select(0, direct_d)
                           if direct_d.shape[0] else direct_d),
            pile_dir_src=(torch.searchsorted(active_slots, self.place_source.to(device).index_select(0, direct_d))
                          if direct_d.shape[0] else direct_d),
            pile_dir_tgt=(torch.searchsorted(active_slots, self.place_target.to(device).index_select(0, direct_d))
                          if direct_d.shape[0] else direct_d),
        )

    def _compact_layout(self, device=None):
        cached = getattr(self, '_compact', None)
        if cached is None:
            cached = self._compact = self._build_compact_layout()
        if device is not None:
            target = torch.device(device)
            cdev = cached['device']
            if (cdev.type, 0 if cdev.index is None else cdev.index) != (
                    target.type, 0 if target.index is None else target.index):
                moved = {k: (v.to(target) if torch.is_tensor(v) else v) for k, v in cached.items()}
                moved['device'] = target
                if not torch.compiler.is_compiling():
                    self._compact = moved
                return moved
        return cached

    def _factors_act(self, layout, unsigned=False):
        ap = layout['active_places']
        val = self.value.index_select(0, ap)
        fl = (layout['place_kind_act'] == self.DIAGONAL).to(val) if CLAMPS['weights'] == 'forward' else 0.
        v = weight_read(val, fl)
        if unsigned:
            return v
        return v * self.negation.factor(layout['place_neg_act'], v)

    def _compact_slot_d(self, v_act, layout):
        d = v_act.new_ones(layout['active_slots'].shape[0])
        if layout['diag_slot'].shape[0]:
            d = d.index_put((layout['diag_slot'],), v_act.index_select(0, layout['diag_pos']))
        if layout['twin_slot'].shape[0]:
            d = d.index_add(0, layout['twin_slot'], v_act.index_select(0, layout['twin_pos']))
        return d

    def _compact_up(self, s_act, layout):
        """Compact ``s @ L @ D @ U`` over active symbols and slots only."""
        v = self._factors_act(layout).to(s_act)
        x = s_act.new_zeros(layout['active_slots'].shape[0], s_act.shape[1])
        if layout['sym_slot_src'].shape[0]:
            x = x.index_add(0, layout['sym_slot_tgt'], s_act.index_select(0, layout['sym_slot_src']))
        if self.depth_lower and layout['lower_pos'].shape[0]:
            x = unit_apply(x, layout['lower_src'], layout['lower_tgt'], v.index_select(0, layout['lower_pos']))
        x = x * self._compact_slot_d(v, layout)[:, None]
        if layout['upper_pos'].shape[0]:
            x = unit_apply(x, layout['upper_src'], layout['upper_tgt'], v.index_select(0, layout['upper_pos']))
        return x.index_select(0, layout['out_slot_idx'])

    def _pile_layout(self):
        """Group all LDU terms by (source symbol, output), including fill-in;
        with the pairs of each output, in their order (``start``, ``order``),
        and the most an output has."""
        cached = self._pile_indices
        if cached is not None and cached[0].device == self.value.device:
            return cached
        place_kind_cpu = self._cpu_buf('place_kind')
        nz_tensor = (place_kind_cpu != self.NONE).nonzero().flatten()
        direct, lower, upper, diagonal, pairs = [], [], [], [], []
        if nz_tensor.shape[0]:
            sym_t = self._cpu_buf('table').reshape(-1).index_select(0, nz_tensor) % self.nSymbols
            kind_t = place_kind_cpu.index_select(0, nz_tensor)
            src_t = self._cpu_buf('place_source').index_select(0, nz_tensor)
            tgt_t = self._cpu_buf('place_target').index_select(0, nz_tensor)
            rows_cpu = torch.stack((nz_tensor, sym_t, kind_t, src_t, tgt_t), dim=1).tolist()
            leaving = {}
            for i, sym, kind, src, _tgt in rows_cpu:
                direct.append(i)
                pairs.append((sym, i // self.K))
                if kind == self.UPPER:
                    leaving.setdefault(src, []).append(i)
            for i, sym, kind, _src, tgt in rows_cpu:
                if kind == self.LOWER:
                    for j in leaving.get(tgt, ()):
                        lower.append(i)
                        upper.append(j)
                        diagonal.append(tgt)
                        pairs.append((sym, j // self.K))
        device = self.value.device
        indices = torch.tensor(pairs, dtype=torch.long, device='cpu').reshape(-1, 2)
        unique, group = indices.unique(dim=0, return_inverse=True) if pairs else (indices, indices[:, 0])
        order = torch.argsort(unique[:, 1], stable=True)
        counts = torch.bincount(unique[:, 1], minlength=self.nOutput)
        start = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        most = _pow2_bound(int(counts.max()), self.nOutput * self.K, floor=8) if len(unique) else 0
        lengths = (len(direct), len(lower), len(upper), len(diagonal))
        packed_cpu = torch.tensor(direct + lower + upper + diagonal, dtype=torch.long, device='cpu')
        packed_dev = packed_cpu.to(device)
        # One host transfer; each table its own storage, since a captured
        # loop (torch.while_loop) refuses inputs that alias one another.
        direct_t, lower_t, upper_t, diagonal_t = (t.clone() for t in packed_dev.split(lengths))
        self._pile_indices = (
            direct_t, lower_t, upper_t, diagonal_t,
            unique.to(device), group.to(device), start.to(device), order.to(device), most,
        )
        self._pile_pairs_cpu = unique
        unique_syms, sym_at = (unique[:, 0].unique(return_inverse=True)
                               if len(unique) else (unique[:, 0], unique[:, 0]))
        self._pile_unique_symbols = (unique_syms.to(device), sym_at.to(device))
        self._back_lanes_cache = None
        return self._pile_indices

    def _back_lanes_layout(self, device):
        """Cached CPU-precomputed deduplicated lane routing tables for :meth:`back_lanes`."""
        self._pile_layout()
        if torch.compiler.is_compiling() and self._back_lanes_cache is not None:
            cached = self._back_lanes_cache
            if cached[0][-1] == device:
                return cached[1]
        owners_key = None
        if self.floating:
            owners_fn = getattr(self, 'owners', None)
            args = getattr(owners_fn, 'args', ())
            if (getattr(owners_fn, 'func', None) is getattr and len(args) == 2
                    and args[1] == 'owners' and hasattr(args[0], 'owners')):
                o_buf = getattr(args[0], 'owners')
                owners_key = (id(o_buf), getattr(o_buf, '_version', None))
            elif callable(owners_fn):
                o = owners_fn()
                owners_key = (id(o), getattr(o, '_version', None)) if torch.is_tensor(o) else None
        key = (self._topology, id(self._pile_indices), owners_key, device)
        cached = self._back_lanes_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        pairs_cpu = self._pile_pairs_cpu
        if not len(pairs_cpu):
            empty = torch.zeros(0, dtype=torch.long, device=device)
            empty_b = torch.zeros(0, dtype=torch.bool, device=device)
            packed = (empty_b, empty, empty, empty, empty, 0)
        else:
            owners_cpu = self._owners_cpu() if self.floating else torch.arange(self.nSymbols, dtype=torch.long, device='cpu')
            pair_owners = owners_cpu[pairs_cpu[:, 0]]
            valid_cpu = pair_owners >= 0
            edges_cpu, edge_cpu = torch.stack((pair_owners.clamp_min(0), pairs_cpu[:, 1]), -1).unique(
                dim=0, return_inverse=True)
            cols_cpu, row_cpu = edges_cpu.unbind(-1)
            unique_cols_cpu, compact_cpu = cols_cpu.unique(return_inverse=True)
            packed = (valid_cpu.to(device), edge_cpu.to(device), row_cpu.to(device),
                      unique_cols_cpu.to(device), compact_cpu.to(device), int(len(edges_cpu)))
        if not torch.compiler.is_compiling():
            self._back_lanes_cache = (key, packed)
        return packed

    def contrary_adjustment(self):
        coordinates = weight_read(self.contrary, 0.)
        return coordinates[:, 0] - coordinates[:, 1]

    def _pile_coefficients(self):
        """The two effective input coefficients at every selected symbol/output pair."""
        direct, lower, upper, diagonal, pairs, group, *_ = self._pile_layout()
        v = self._factors()
        terms = torch.cat(((v * self._scales(v))[direct],
                           v[lower] * self._every_d(v)[diagonal - self.nSymbols] * v[upper]))
        zero = v.new_zeros(len(pairs))
        positive = zero.index_add(0, group, terms)
        adjustment = zero.index_add(0, group[:len(direct)], self.contrary_adjustment()[direct])
        return lane_coefficients(positive, adjustment)

    def _pile_routes(self):
        if self.four_routes is not None:
            direct, _, _, _, pairs, group, *_ = self._pile_layout()
            routes = weight_read(self.four_routes, 0.)
            zero = routes.new_zeros(len(pairs), 2, 2)
            if not direct.shape[0]:
                return zero
            return zero.index_add(0, group[:direct.shape[0]], routes.index_select(0, direct.to(routes.device)))
        return signed_lanes(self._pile_coefficients())

    def _pile_sums(self, symbols, slots, unique, *, filtered_presence=False):
        """Read both piles at each requested output slot."""
        _, _, _, _, pairs, _, start, order, most = self._pile_layout()
        nS, nO, none = self.nSymbols, self.nOutput, self.nSlots
        weights = self._pile_routes()
        device = symbols.device
        row = unique.clamp(max=nO - 1)
        begin = start.index_select(0, row)
        count = torch.where(unique < nO, start.index_select(0, row + 1) - begin, 0)
        step = torch.arange(most, device=device)
        held = (step < count[:, None]).reshape(-1)
        pair = order.index_select(0, (begin[:, None] + step).reshape(-1).clamp(max=len(pairs) - 1))
        slot = torch.where(held, self.symbol_slot.to(device).index_select(0, pairs[:, 0].index_select(0, pair)), none)
        read = symbols.index_select(0, torch.searchsorted(slots, slot))
        coefficients = weights.to(read).index_select(0, pair).reshape(len(pair), *([1] * (read.ndim - 2)), 2, 2)
        target = torch.searchsorted(slots, torch.where(held, nS + unique.repeat_interleave(most), none))
        terms = (read * coefficients[..., 0, :] if filtered_presence
                 else (read[..., None] * coefficients).sum(-2))
        return symbols.new_zeros(len(slots), *symbols.shape[1:]).index_add(0, target, terms)

    def back_lanes(self, sums, active_rows, known=None):
        """Transpose a concept's two residuals onto the lower-order input lanes.

        Multiple floating symbols with the same owner read the same input.
        Combine their weights before computing the squared row norm.
        """
        valid, edge, row, cols, compact, n_edges = self._back_lanes_layout(sums.device)
        if n_edges == 0:
            return cols, sums.new_zeros(0, *sums.shape[1:])
        routes = self._pile_routes().to(sums)  # [pair, input lane, output lane]
        routes = torch.where(valid[:, None, None], routes, 0.)
        weights = routes.new_zeros(n_edges, 2, 2).index_add(0, edge, routes)
        dense = sums.new_zeros(self.nOutput, *sums.shape[1:]).index_copy(0, active_rows, sums)
        if known is not None and len(known[0]):
            k_vals, k_at = known
            k_at = torch.as_tensor(k_at, dtype=torch.long, device=sums.device).reshape(-1)
            if k_at.shape[0]:
                k_lanes = k_vals.to(sums)
                if k_lanes.ndim == dense.ndim - 1:
                    k_lanes = signed_lanes(k_lanes)
                contrib = self.sums(k_lanes, k_at, active_rows, piles=True).to(sums)
                dense = dense.index_add(0, active_rows, -contrib)
                edge_cols = cols.index_select(0, compact)
                blocked = (edge_cols[:, None] == k_at[None, :]).any(-1)
                weights = torch.where(blocked[:, None, None], weights.new_zeros(()), weights)
        norm = sums.new_zeros(self.nOutput, 2).index_add(0, row, weights.square().sum(1))
        norm_floor = 2.0 ** -44 if sums.dtype != torch.float16 else 2.0 ** -6
        normalized = dense.reshape(self.nOutput, -1, 2) / torch.where(norm > norm_floor, norm, 1.)[:, None]
        demand = torch.einsum('ebo,eio->ebi', normalized[row], weights)
        result = demand.new_zeros(len(cols), *demand.shape[1:]).index_add(0, compact, demand)
        return cols, result.reshape(len(cols), *sums.shape[1:])

    def back_presence(self, sums, inputs, known=None, *, measured=False):
        """Order-zero transpose from both output piles to percept presence.

        A known (delayed) percept contributes to the forward sums but is
        excluded from the unknown columns and their row normalization.
        Work on selected symbol/concept pairs, including factor products.
        """
        if self.floating:
            raise ValueError('percept presence requires one symbol per input')
        pairs = self._pile_layout()[4]
        asked = torch.as_tensor(inputs, dtype=torch.long, device=sums.device).flatten()
        if not len(pairs):
            return sums.new_zeros(len(asked), *sums.shape[1:-1])
        routes = self._pile_routes()[:, 0].to(sums)
        if measured:
            routes = (routes[:, 0] - routes[:, 1])[:, None]
        rows = pairs[:, 1]
        symbols, at = self._pile_unique_symbols
        if symbols.device != sums.device:
            symbols, at = symbols.to(sums.device), at.to(sums.device)
        routes = routes[:, None, :]
        target = sums.reshape(self.nOutput, -1, routes.shape[-1])
        if known is not None and len(known[0]):
            given, ids = known
            ids, order = torch.as_tensor(ids, device=sums.device).sort()
            pos = torch.searchsorted(ids, symbols).clamp_max(len(ids) - 1)
            held = (ids[pos] == symbols)[at, None, None]
            contribution = given.to(sums)[order[pos][at]].reshape(len(at), -1, 1) * routes
            target = target.index_add(0, rows, -torch.where(held, contribution, 0.))
            routes = torch.where(held, 0., routes)
        norms = sums.new_zeros(self.nOutput, 1, routes.shape[-1]).index_add(0, rows, routes.square())
        norm_floor = 2.0 ** -44 if sums.dtype != torch.float16 else 2.0 ** -6
        normalized = target / torch.where(norms > norm_floor, norms, 1.)
        sent = (normalized[rows] * routes).sum(-1)
        recovered = sums.new_zeros(len(symbols), sent.shape[1]).index_add(0, at, sent)
        pos = torch.searchsorted(symbols, asked).clamp_max(len(symbols) - 1)
        found = torch.where((symbols[pos] == asked)[:, None], recovered[pos], 0.)
        return found.reshape(len(asked), *sums.shape[1:-1])

    def _signed_read(self, signed, against, slots, unique, reached):
        """Each slot's sum ``[N, ...]`` of a read from the signed values
        ``signed`` and the contrary values ``against`` at its slots
        (:meth:`_reach`): the LDU's (:meth:`_up_at`), then, at each row asked
        for, each place's contrary coefficient times its symbol's against,
        added in the order of the places."""
        nS, nO, none = self.nSymbols, self.nOutput, self.nSlots
        device = signed.device
        N = signed.shape[0]
        reduced = self._up_at(signed.reshape(N, -1), slots, unique, reached).reshape(signed.shape)
        places, mine = self._row_places(unique)
        table = self.table.to(device).reshape(-1).index_select(0, places)
        live = (table >= 0) & mine
        lv = self.__dict__.get('_live_bound')
        if lv is None:
            lv = len(self.live_places)
        at, live = first_held(live, min(len(live), lv))
        places = places.index_select(0, at)
        symbol = table.index_select(0, at).clamp_min(0) % nS
        slot = torch.where(live, self.symbol_slot.to(device).index_select(0, symbol), none)
        contrary = against.index_select(0, torch.searchsorted(slots, slot))
        weight = torch.where(live, self._contrary_at(places).to(device), 0.).to(against)
        change = contrary * weight.reshape(-1, *([1] * (contrary.ndim - 1)))
        target = torch.searchsorted(slots, torch.where(unique < nO, nS + unique, none)
                                    .repeat_interleave(self.K).index_select(0, at))
        return reduced.index_add(0, target, change)

    @torch.no_grad()
    def _detached_column_magnitudes(self, values, found, batch_size, *, reduce_lanes=False):
        B = int(batch_size)
        P = values.shape[0]
        v = NotLayer.difference(values.detach()) if reduce_lanes else values.detach()
        mag = v.abs().reshape(P, B, -1).sum(-1)
        col = mag.index_select(0, found.clamp(max=P - 1))
        return torch.where((found < P)[:, None], col, col.new_zeros(()))

    def read_lanes(self, lanes, inputs, rows, *, stream_rows=False, presence=False,
                   filtered_presence=False, observer_values=None):
        """Read both input lanes and optionally reduce their piles before charting."""
        if filtered_presence:
            sums = self._sums(lanes, inputs, rows, stream_rows, piles=True, filtered_presence=True)
            if sums is None:
                return lanes.new_zeros(self._read_shape(lanes, rows, stream_rows))
            observe = self._observer is not None and sums.requires_grad and not torch.compiler.is_compiling()
            if self.negation.scale:
                net = sums[..., 0] - sums[..., 1]
                if observe:
                    if observer_values is not None:
                        self._observer(self, observer_values, None, rows, net)
                    else:
                        values, symbols = self._observed(lanes, inputs)
                        self._observer(self, values[..., 0], symbols[..., 0], rows, net)
                return signed_lanes(torch.tanh(net) if self.nonlinear else clamp_activation(net, -1., 1.))
            if observe:
                if observer_values is not None:
                    self._observer(self, observer_values, None, rows, sums)
                else:
                    self._observer(self, *self._observed(lanes, inputs), rows, sums)
            return self.negation.from_sums(sums, nonlinear=self.nonlinear)
        if presence and self.negation.scale:
            return signed_lanes(self._forward_signed(
                lanes[..., 0], inputs, rows, stream_rows, presence=True, observer_values=observer_values))
        if presence:
            lanes = torch.stack((lanes[..., 0], torch.zeros_like(lanes[..., 0])), -1)
        sums = self._sums(lanes, inputs, rows, stream_rows, piles=not self.negation.scale,
                          reduce_lanes=bool(self.negation.scale))
        if sums is None:
            return lanes.new_zeros(self._read_shape(lanes, rows, stream_rows))
        observe = self._observer is not None and sums.requires_grad and not torch.compiler.is_compiling()
        if self.negation.scale:
            if observe:
                if observer_values is not None:
                    self._observer(self, observer_values, None, rows, sums)
                else:
                    values, symbols = self._observed(lanes, inputs)
                    self._observer(self, NotLayer.difference(values), NotLayer.difference(symbols), rows, sums)
            return signed_lanes(torch.tanh(sums) if self.nonlinear else clamp_activation(sums, -1., 1.))
        if observe:
            if observer_values is not None:
                self._observer(self, observer_values, None, rows, sums)
            else:
                self._observer(self, *self._observed(lanes, inputs), rows, sums)
        return self.negation.from_sums(sums, nonlinear=self.nonlinear)

    def back(self, a):
        """The LDU's way back of each concept's sum ``a`` ``[nOutput, F]`` to
        what each concept's slot holds ``[nOutput, F]``: U undone, D divided
        out (nothing where ``d`` is nothing), L undone. No entry reaches a
        symbol's own slot, which takes nothing on the way back, so the
        solves run over the concepts' slots and the entries between them."""
        nS = self.nSymbols
        device = a.device
        source, target = self.place_source.to(device), self.place_target.to(device)
        factors = functools.partial(self._factors_at, dtype=a.dtype)
        # Each solve reads only its own triangle's places, so each step's
        # products are as many as that triangle's entries.
        upper = self.upper_between.to(device)
        z = unit_solve(a, source.index_select(0, upper) - nS, target.index_select(0, upper) - nS,
                       factors(upper), self.depth_upper)
        d = self._concept_d(torch.arange(self.nOutput, device=device), factors)[:, None]
        d_floor = 2.0 ** -22 if d.dtype != torch.float16 else 2.0 ** -3
        live_d = d.abs() > d_floor
        z = torch.where(live_d, z / torch.where(live_d, d, 1.), 0.)
        if self.depth_lower:
            lower = self.lower_places.to(device)
            z = unit_solve(z, source.index_select(0, lower) - nS, target.index_select(0, lower) - nS,
                           factors(lower), self.depth_lower)
        return z

    def to_inputs(self, z, inputs):
        """Each of ``inputs``' value ``[P, F]`` from what each concept's slot
        holds ``z`` ``[nOutput, F]``: the mean of the values of the symbols
        the slots hold that point at it (the least-squares inverse of
        reading one owner by several symbols); nothing for an input no held
        symbol points at, or one outside the inputs. The slots are grouped
        by their symbols' input by a sort over the concepts' slots, each
        group summed in its symbols' order; nothing as long as the inputs'
        range is made."""
        nO, nI = self.nOutput, self.nInput
        device = z.device
        held = self.held.to(device)
        owner = self._owners_of(held)
        live = owner >= 0
        key = torch.where(live, owner, nI)
        order = torch.argsort(key * (self.nSymbols + 1) + torch.where(live, held, self.nSymbols), stable=True)
        key = key.index_select(0, order)
        first = torch.ones_like(key, dtype=torch.bool)
        first[1:] = key[1:] != key[:-1]
        group = first.cumsum(0) - 1
        n = live.index_select(0, order).to(z)
        num = z.new_zeros(nO, z.shape[1]).index_add(0, group, z.index_select(0, order) * n[:, None])
        den = z.new_zeros(nO).index_add(0, group, n.square())
        mean = torch.where(den[:, None] > 0, num / torch.where(den > 0, den, 1.)[:, None], 0.)
        owners = key.new_full((nO,), nI).scatter(0, group, key)
        at = torch.searchsorted(owners, inputs).clamp(max=nO - 1)
        there = (inputs >= 0) & (inputs < nI) & (owners.index_select(0, at) == inputs)
        out = mean.index_select(0, at)
        return torch.where(there[:, None], out, out.new_zeros(()))

    def _read(self, values, inputs, rows):
        """The way up's sums ``[R, F]`` at concepts ``rows`` ``[R]`` from the
        values ``values`` ``[P, F]`` of ``inputs`` ``[P]``."""
        slots, unique, reached = self._reach(rows)
        s = self._symbol_values_at(values, inputs, slots)
        y = self._up_at(s.reshape(len(slots), -1), slots, unique, reached)
        return y.index_select(0, torch.searchsorted(slots, self.nSymbols + rows))

    @torch.no_grad()
    def _observed(self, values, inputs):
        """Each input's value ``[nInput, ...]`` and each symbol's
        ``[nSymbols, ...]`` of a read, over the whole tables, for the
        observer, which ranks every input; no gradient is kept."""
        values = values.detach()
        device = values.device
        inputs = torch.as_tensor(inputs, dtype=torch.long, device=device).reshape(-1)
        P = values.shape[0]
        at = torch.where((inputs >= 0) & (inputs < self.nInput), inputs, self.nInput)
        found = inputs.new_full((self.nInput + 1,), P).scatter_reduce(
            0, at, torch.arange(P, device=device), 'amin')[:self.nInput]
        x = values.index_select(0, found.clamp(max=P - 1))
        x = torch.where((found < P).reshape(-1, *([1] * (values.ndim - 1))), x, x.new_zeros(()))
        if not self.floating:
            return x, x
        owners = self.owners().to(device)
        s = x.index_select(0, owners.clamp(0, self.nInput - 1))
        return x, torch.where((owners >= 0).reshape(-1, *([1] * (x.ndim - 1))), s, s.new_zeros(()))

    def _sums(self, values, inputs, rows, stream_rows, *, piles=False, reduce_lanes=False,
              signed_input=False, filtered_presence=False):
        """The sums of the way up at ``rows``, or ``None`` where nothing is
        read: each at the slots its read needs alone (:meth:`_reach`)."""
        device = values.device
        inputs = torch.as_tensor(inputs, dtype=torch.long, device=device).reshape(-1)
        rows = torch.as_tensor(rows, dtype=torch.long, device=device)
        if stream_rows:
            if values.ndim < 2 or rows.ndim != 2 or rows.shape[1] != values.shape[1]:
                raise ValueError('per-stream Sigma seats require rows[R,B] and values[P,B,...]')
        else:
            rows = rows.reshape(-1)
        if not rows.shape[0] or not len(inputs):
            return None
        live = (rows >= 0) & (rows < self.nOutput)
        r = rows.clamp(0, self.nOutput - 1)
        slots, unique, reached = self._reach(r.reshape(-1))
        s = self._symbol_values_at(values, inputs, slots)                   # [N, *T]
        if reduce_lanes:
            y = self._signed_read(NotLayer.difference(s), s[..., 1], slots, unique, reached)
        elif signed_input:
            y = self._signed_read(s, (-s).clamp_min(0), slots, unique, reached)
        elif piles:
            y = self._pile_sums(s, slots, unique, filtered_presence=filtered_presence)
        else:
            y = self._up_at(s.reshape(len(slots), -1), slots, unique, reached).reshape(s.shape)
        at = torch.searchsorted(slots, self.nSymbols + r)
        if stream_rows:
            total = y[at, torch.arange(rows.shape[1], device=device)[None]]
        else:
            total = y.index_select(0, at)
        return torch.where(live.reshape(*live.shape, *([1] * (total.ndim - live.ndim))), total, total.new_zeros(()))

    def forward(self, values, inputs, rows, *, stream_rows=False, paired=False, presence=False,
                filtered_presence=False, observer_values=None):
        """With paired inputs return both output lanes. With scalar inputs return
        each of ``rows``' value (``-1`` reads zero), ``[R, ...]``, from the
        values ``values`` ``[P, ...]`` of inputs ``inputs`` ``[P]`` (each
        for less against :meth:`NotLayer.difference`, or at order zero
        each presence), each read by its value or its not-value. An input
        not among ``inputs`` reads zero, and each input is read once, at its
        first place. With ``stream_rows``, ``rows`` ``[R, B]`` gives each
        stream's own output seats. Each value is from -1 to 1."""
        if paired:
            return self.read_lanes(values, inputs, rows, stream_rows=stream_rows, presence=presence,
                                   filtered_presence=filtered_presence, observer_values=observer_values)
        if not self.negation.scale:
            return self.read_lanes(signed_lanes(values), inputs, rows, stream_rows=stream_rows,
                                   observer_values=observer_values)[..., 0]
        return self._forward_signed(values, inputs, rows, stream_rows, observer_values=observer_values)

    def _forward_signed(self, values, inputs, rows, stream_rows, *, presence=False, observer_values=None):
        total = self._sums(values, inputs, rows, stream_rows, signed_input=not presence)
        if total is None:
            return values.new_zeros(self._read_shape(values, rows, stream_rows))
        if self._observer is not None and total.requires_grad and not torch.compiler.is_compiling():
            if observer_values is not None:
                self._observer(self, observer_values, None, rows, total)
            else:
                self._observer(self, *self._observed(values, inputs), rows, total)
        return torch.tanh(total) if self.nonlinear else clamp_activation(total, -1., 1.)

    def sums(self, values, inputs, rows, *, piles=False, reduce_lanes=False, presence=False):
        """Read the signed sum, or both raw sums from paired inputs with ``piles``."""
        found = self._sums(values, inputs, rows, False, piles=piles, reduce_lanes=reduce_lanes,
                           signed_input=not (presence or piles or reduce_lanes))
        if found is None:
            shape = self._read_shape(values, rows, False)
            return values.new_zeros(shape[:-1] if reduce_lanes else shape)
        return found

    def _read_shape(self, values, rows, stream_rows):
        rows = torch.as_tensor(rows)
        return (len(rows) if stream_rows else rows.numel(), *values.shape[1:])

    def reverse(self, y, inputs, known=None):
        """The signed values of ``inputs`` ``[P, ...]`` from every concept's
        value ``y`` ``[nOutput, ...]``: the chart undone, then
        :meth:`back_rows` (``known``: the inputs whose values are given)."""
        # A value at the bound still passes its derivative.
        return self.back_rows(bounded_atanh(y, EPS_LOG) if self.nonlinear else y, inputs, known)

    def _compact_back(self, a_act, layout):
        """Compact LDU way back of active rows ``a_act`` ``[n_outs, F]`` to held symbols ``[H, F]``."""
        v = self._factors_act(layout).to(a_act)
        y = a_act.new_zeros(layout['active_slots'].shape[0], a_act.shape[1])
        if layout['out_slot_idx'].shape[0]:
            y = y.index_add(0, layout['out_slot_idx'], a_act)
        upper_pos = layout['upper_pos']
        z = (unit_solve(y, layout['upper_src'], layout['upper_tgt'], v.index_select(0, upper_pos), self.depth_upper)
             if self.depth_upper and upper_pos.shape[0] else y)
        d = self._compact_slot_d(v, layout)[:, None]
        d_floor = 2.0 ** -22 if d.dtype != torch.float16 else 2.0 ** -3
        live_d = d.abs() > d_floor
        z = torch.where(live_d, z / torch.where(live_d, d, 1.), 0.)
        lower_pos = layout['lower_pos']
        if self.depth_lower and lower_pos.shape[0]:
            z = unit_solve(z, layout['lower_src'], layout['lower_tgt'], v.index_select(0, lower_pos), self.depth_lower)
        return z.index_select(0, layout['held_sym_slot_idx'])

    def back_sparse(self, a_act, known=None):
        """Compact way back from active output rows ``a_act`` ``[n_outs, ...]``
        to unique owned inputs ``(owners [U], values [U, ...])``."""
        device = a_act.device
        layout = self._compact_layout(device)
        u = layout['held_uniq_owners'].shape[0]
        if not u:
            return torch.zeros(0, dtype=torch.long, device=device), a_act.new_zeros(0, *a_act.shape[1:])
        A_act = a_act.flatten(1) if a_act.ndim > 1 else a_act[:, None]
        if known is not None:
            values, at = known
            at = torch.as_tensor(at, dtype=torch.long, device=device).reshape(-1)
            n_need = layout['act_uniq_owners'].shape[0]
            if n_need and at.shape[0]:
                need = layout['act_uniq_owners']
                P = at.shape[0]
                live_at = (at >= 0) & (at < self.nInput)
                at_safe = torch.where(live_at, at, 0)
                pos = torch.searchsorted(need, at_safe)
                pos_clamped = pos.clamp(max=n_need - 1)
                hit = live_at & (pos < n_need) & (need.index_select(0, pos_clamped) == at_safe)
                places = torch.arange(P, device=device)
                first = at.new_full((n_need + 1,), P).scatter_reduce(
                    0, torch.where(hit, pos_clamped, n_need), places, 'amin')[:n_need]
                vals_f = values.reshape(P, -1).to(A_act)
                found = first < P
                given_need = torch.where(
                    found[:, None],
                    vals_f.index_select(0, first.clamp(max=P - 1)),
                    A_act.new_zeros(()),
                )
                s_known_act = torch.where(
                    layout['act_own_valid'][:, None],
                    given_need.index_select(0, layout['act_sym_to_owner']),
                    A_act.new_zeros(()),
                )
                A_act = A_act - self._compact_up(s_known_act, layout)
        s_held = self._compact_back(A_act, layout)
        live_s = s_held.index_select(0, layout['held_live_idx'])
        num = live_s.new_zeros(u, live_s.shape[1]).index_add(0, layout['held_owner_inv'], live_s)
        own_vals = (num / layout['held_owner_counts'].to(live_s)[:, None]).reshape(u, *a_act.shape[1:])
        return layout['held_uniq_owners'], own_vals

    def back_rows(self, a, inputs, known=None):
        """The way back of ``a`` ``[nOutput, ...]`` (each concept's sum,
        before the chart) to ``inputs`` ``[P]``, ``[P, ...]``: the LDU's
        (:meth:`back`), then each held symbol's value to its owner
        (:meth:`to_inputs`). An input outside the inputs, or one no held
        symbol reads, takes nothing. ``known``, ``(values [Q, ...], inputs
        [Q])``: inputs whose values are given, each once (order zero's
        inputs one step back): what they add on the way up is taken out of
        each sum before the solves, and they are not reconstructed."""
        if not self.floating and not self._any_held:
            return self.back_presence(a[..., None], inputs, known, measured=True)
        device = a.device
        inputs = torch.as_tensor(inputs, dtype=torch.long, device=device).reshape(-1)
        if not inputs.shape[0]:
            return a.new_zeros(0, *a.shape[1:])
        layout = self._compact_layout(device)
        u = layout['held_uniq_owners'].shape[0]
        if not u:
            # Pivot-free higher-order Sigma: invert via normalized four-route transpose.
            act_rows = layout['act_out_rows']
            if not act_rows.shape[0]:
                return a.new_zeros(inputs.shape[0], *a.shape[1:])
            paired_in = (a.ndim >= 2 and a.shape[-1] == 2
                         and (not self.negation.scale or self.four_routes is not None))
            a_act = a.index_select(0, act_rows)
            a_lanes = a_act if paired_in else signed_lanes(a_act)
            cols, vals = self.back_lanes(a_lanes, act_rows, known=known)
            if not cols.shape[0]:
                return a.new_zeros(inputs.shape[0], *a.shape[1:])
            out_vals = vals if paired_in else (vals[..., 0] - vals[..., 1])
            flat = out_vals.reshape(cols.shape[0], -1)
            pad = torch.cat((flat, flat.new_zeros(1, flat.shape[1])), dim=0)
            pos = torch.searchsorted(cols, inputs.clamp_min(0))
            hit = (inputs >= 0) & (pos < cols.shape[0]) & (cols.index_select(0, pos.clamp(max=cols.shape[0] - 1)) == inputs)
            out = pad.index_select(0, torch.where(hit, pos, cols.shape[0]))
            return out.reshape(inputs.shape[0], *a.shape[1:])
        u_out = layout['act_out_rows'].shape[0]
        a_act = a.reshape(self.nOutput, -1).index_select(0, layout['act_out_rows']).reshape(
            u_out, *a.shape[1:])
        uniq_owners, own_vals = self.back_sparse(a_act, known=known)
        own_flat = own_vals.flatten(1) if own_vals.ndim > 1 else own_vals[:, None]
        own_pad = torch.cat((own_flat, a.new_zeros(1, own_flat.shape[1])), dim=0)
        pos = torch.searchsorted(uniq_owners, inputs.clamp_min(0))
        hit = (inputs >= 0) & (pos < u) & (uniq_owners.index_select(0, pos.clamp(max=u - 1)) == inputs)
        out = own_pad.index_select(0, torch.where(hit, pos, u))
        return out.reshape(inputs.shape[0], *a.shape[1:])


class SigmaPiLayer(Layer):
    r"""A Pi and then a Sigma, fused, with no way back.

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


class SparseLayer(Layer):
    """COO sparse linear substrate: forward tanh(W @ x), reverse tanh(W^T @ y).

    A generic sparse-linear autoencoder pair. Edges are appended host-side
    (add_edge, idempotent) and removed by remove_edges; values are ONE
    learnable Parameter grown tail-preserving so trained weights survive
    growth. No LDU inverse: the reverse is the transpose. No atanh entry:
    inputs are presences [0,1) / activations (-1,1), not logit-domain codes.
    Kernel "scatter" (index_select + index_add_) is export-safe (MLX /
    executorch); "spmm" (torch.sparse.mm, COO kept on MPS) is the opt-in
    fast path. Empty layer -> zeros (both directions). Optional role-tagged
    column blocks partition the input columns (role_slice); forbid_self_edges
    rejects the r == c diagonal. Carries NO concept vocabulary -- the concept
    relation store lives on :class:`ConceptStore`.
    """

    def __init__(self, nInput, nOutput, nonlinear=True, kernel="scatter",
                 device=None, roles=None, forbid_self_edges=False):
        super().__init__(nInput, nOutput)
        if kernel not in ("scatter", "spmm"):
            raise ValueError(f"SparseLayer: unknown kernel {kernel!r}")
        self.nonlinear = nonlinear
        self.kernel = kernel
        self._target_device = device
        self._forbid_self_edges = bool(forbid_self_edges)
        self._rows = []            # host COO row (output) indices
        self._cols = []            # host COO col (input) indices
        self._init_vals = []       # host init weights (growth tail source)
        self._index = {}           # (row, col) -> position in values
        self._edge_ids = []        # allocation identities survive growth, not recycling
        self._next_edge_id = 0
        self._optimizer = None
        self.values = None         # nn.Parameter [nnz]
        self._dev_cache = None     # (device, rows_t, cols_t), dirty on edit
        # Role-tagged column blocks: ordered (name, width) pairs partitioning
        # the input columns; the bias is its OWN trailing 1-wide block.
        self.roles = tuple(roles) if roles else None
        self._role_off = {}
        if self.roles:
            off = 0
            for (name, width) in self.roles:
                self._role_off[str(name)] = off
                off += int(width)
            if off != self.nInput:
                raise ValueError(
                    f"SparseLayer: role widths sum {off} != nInput "
                    f"{self.nInput}")

    @property
    def nnz(self):
        return len(self._rows)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if getattr(self, '_sidecar_owned', False):
            destination.pop(prefix + 'values', None)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                             strict, missing_keys, unexpected_keys, error_msgs):
        if getattr(self, '_sidecar_owned', False):
            # Topology and values are restored together, once, by the sidecar.
            state_dict = dict(state_dict)
            state_dict.pop(prefix + 'values', None)
            if self.values is not None:
                state_dict[prefix + 'values'] = self.values.detach()
        super()._load_from_state_dict(state_dict, prefix, local_metadata,
                                     strict, missing_keys, unexpected_keys, error_msgs)

    def _device(self):
        if self.values is not None:
            return self.values.device
        return self._target_device or torch.device("cpu")

    def _apply(self, fn, *args, **kwargs):
        # A layer with no entries yet holds no tensor that a move carries;
        # its target device follows the move, so that what it makes later
        # (a bound view, its first entries) is made where the module lives.
        result = super()._apply(fn, *args, **kwargs)
        probe = fn(torch.empty(0, device=self._device()))
        if torch.is_tensor(probe):
            self._target_device = probe.device
        return result

    def _grow_values(self):
        # Tail-preserving: keep trained prefix, init the new tail.
        n = self.nnz
        if n == 0:
            return
        prev = self.values
        if prev is not None and int(prev.shape[0]) == n:
            return
        dev = self._device()
        dtype = torch.get_default_dtype() if prev is None else prev.dtype
        new = torch.tensor(self._init_vals, dtype=dtype, device=dev)
        if prev is not None:
            keep = min(int(prev.shape[0]), n)
            if keep > 0:
                with torch.no_grad():
                    new[:keep] = prev.detach()[:keep].to(dev)
        self._replace_values(nn.Parameter(new), list(range(0 if prev is None else len(prev))))
        self._dev_cache = None

    def _replace_values(self, new, old_positions):
        """Migrate moments and pending gradients by surviving COO position.

        Boundary edits can precede backward. A hook on the old leaf relays
        that pending gradient to surviving allocation identities only.
        Recycled edges have fresh identities and cannot inherit old credit.
        """
        old = self.values
        old_ids = tuple(getattr(self, '_parameter_edge_ids', ()))
        self.values = new
        self._parameter_edge_ids = tuple(self._edge_ids)
        optimizer = self._optimizer
        if optimizer is not None:
            from Layers import RadixLayer
            leaves = list(RadixLayer._optimizer_leaves(optimizer))
            owned = False
            for leaf in leaves:
                for group in leaf.param_groups:
                    if old is not None and any(p is old for p in group['params']):
                        group['params'] = [new if p is old else p for p in group['params'] if p is not old or new is not None]
                        owned = True
                if old is not None and old in leaf.state:
                    state = leaf.state.pop(old)
                    if new is not None:
                        migrated = {}
                        for name, value in state.items():
                            if torch.is_tensor(value) and value.shape == old.shape and name != 'step':
                                target = torch.zeros_like(new)
                                if old_positions:
                                    target[:len(old_positions)] = value[old_positions]
                                migrated[name] = target
                            else:
                                migrated[name] = value
                        leaf.state[new] = migrated
            if not owned and new is not None:
                # A first edge has the same objective owner as an edge
                # present at construction. MultiOptimizer routes it to
                # that owner's family, rather than the first (Adam) child.
                optimizer.add_param_group({'params': [new]})
        if old is not None and old.requires_grad:
            # The hook holds this layer weakly (owner_hook), so a graph that
            # reaches the retired parameter does not keep the layer alive.
            def relay(layer, gradient):
                live = layer.values
                if live is None:
                    return gradient.new_zeros(gradient.shape)
                positions = {key: i for i, key in enumerate(layer._edge_ids)}
                pairs = [(i, positions[key]) for i, key in enumerate(old_ids) if key in positions]
                if pairs:
                    old_i, new_i = zip(*pairs)
                    credit = torch.zeros_like(live)
                    credit[list(new_i)] = gradient[list(old_i)].to(credit)
                    live.grad = credit if live.grad is None else live.grad + credit
                return gradient.new_zeros(gradient.shape)
            old.register_hook(owner_hook(relay, self))
            if old.grad is not None:
                relay(self, old.grad)

    def role_slice(self, name):
        """The ``(start, end)`` input-column range of role block ``name``."""
        off = self._role_off.get(str(name))
        if off is None:
            raise KeyError(f"SparseLayer: unknown role {name!r}")
        width = dict((str(n), int(w)) for (n, w) in self.roles)[str(name)]
        return off, off + width

    def add_edge(self, row, col, weight=0.0, role=None):
        """Append edge output[row] <- weight * input[col]; idempotent. With
        ``role``, ``col`` is block-local and offsets into that role block."""
        if role is not None:
            start, end = self.role_slice(role)
            c = int(col)
            if not (0 <= c < end - start):
                raise IndexError(
                    f"SparseLayer.add_edge: col {c} beyond role "
                    f"{role!r} width {end - start}")
            col = start + c
        r, c = int(row), int(col)
        if not (0 <= r < self.nOutput and 0 <= c < self.nInput):
            raise IndexError(
                f"SparseLayer.add_edge out of range: ({r},{c}) for "
                f"[{self.nOutput},{self.nInput}]")
        if self._forbid_self_edges and r in self._edge_sources(c):
            raise ValueError(
                f"SparseLayer: self-edge ({r}, {c}) forbidden")
        pos = self._index.get((r, c))
        if pos is not None:
            return pos
        pos = self.nnz
        self._rows.append(r)
        self._cols.append(c)
        self._init_vals.append(float(weight))
        self._edge_ids.append(self._next_edge_id)
        self._next_edge_id += 1
        self._index[(r, c)] = pos
        self._grow_values()
        return pos

    def _edge_sources(self, column):
        """The rows that input column ``column`` reads: itself, here."""
        return (int(column),)

    def remove_edges(self, pairs):
        """Drop (row, col) edges (pruning rounds); compact values, keep survivors."""
        drop = {(int(r), int(c)) for (r, c) in pairs} & set(self._index)
        if not drop:
            return 0
        keep = [i for i in range(self.nnz)
                if (self._rows[i], self._cols[i]) not in drop]
        old_vals = self.values
        self._rows = [self._rows[i] for i in keep]
        self._cols = [self._cols[i] for i in keep]
        self._init_vals = [self._init_vals[i] for i in keep]
        self._edge_ids = [self._edge_ids[i] for i in keep]
        self._index = {(r, c): i
                       for i, (r, c) in enumerate(zip(self._rows, self._cols))}
        if not keep:
            self._replace_values(None, [])
        else:
            with torch.no_grad():
                kept = old_vals.detach()[torch.tensor(keep, device=old_vals.device)].clone()
            self._replace_values(nn.Parameter(kept), keep)
        self._dev_cache = None
        return len(drop)

    def _indices(self, device):
        # Cached long index tensors per device; rebuilt when edited.
        cache = self._dev_cache
        if cache is not None and cache[0] == device:
            return cache[1], cache[2]
        rows_t = torch.tensor(self._rows, dtype=torch.long, device=device)
        cols_t = torch.tensor(self._cols, dtype=torch.long, device=device)
        self._dev_cache = (device, rows_t, cols_t)
        return rows_t, cols_t

    def _matmul(self, x, transpose=False, abs_weights=False):
        # Sparse matmul core; x is [n_in, B]; returns [n_out, B].
        # abs_weights: |W| x (the relevance-priority spread; sec C).
        n_from = self.nInput if not transpose else self.nOutput
        n_to = self.nOutput if not transpose else self.nInput
        if int(x.shape[0]) != n_from:
            raise ValueError(
                f"SparseLayer: input rows {int(x.shape[0])} != {n_from}")
        if self.nnz == 0 or self.values is None:
            return x.new_zeros((n_to, int(x.shape[-1])))
        rows_t, cols_t = self._indices(x.device)
        take, put = (cols_t, rows_t) if not transpose else (rows_t, cols_t)
        vals = self.values.to(x.device)
        if abs_weights:
            vals = vals.abs()
        if self.kernel == "spmm":
            idx = torch.stack([put, take])
            W = torch.sparse_coo_tensor(
                idx, vals, (n_to, n_from)).coalesce()
            if x.device.type != "mps":       # MPS has no COO->CSR kernel
                W = W.to_sparse_csr()
            return torch.sparse.mm(W, x)
        contrib = x.index_select(0, take) * vals.unsqueeze(-1)
        out = x.new_zeros((n_to, int(x.shape[-1])))
        return out.index_add_(0, put, contrib)

    def _apply_shape(self, x, transpose):
        squeeze = x.dim() == 1
        out = self._matmul(x.unsqueeze(-1) if squeeze else x, transpose)
        if self.nonlinear:
            out = torch.tanh(out)
        return out.squeeze(-1) if squeeze else out

    def forward_linear_abs(self, x):
        """``|W| @ x`` -- the relevance-priority spread (edge MAGNITUDES
        carry priority up the pyramid; Architecture sec C)."""
        return self._apply_shape_linear_abs(x)

    def _apply_shape_linear_abs(self, x):
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(-1)
        out = self._matmul(x, abs_weights=True)
        return out.squeeze(-1) if squeeze else out

    def forward_linear(self, x):
        """W @ x with NO nonlinearity (for pre-tanh summation of families)."""
        squeeze = x.dim() == 1
        out = self._matmul(x.unsqueeze(-1) if squeeze else x, False)
        return out.squeeze(-1) if squeeze else out

    def forward(self, x):
        return self._apply_shape(x, transpose=False)

    def reverse(self, y):
        """Transpose decode: tanh(W^T @ y) (the sparse autoencoder pair)."""
        return self._apply_shape(y, transpose=True)


    def bind(self, inventory_rows):
        """Gather a differentiable sparse view of the rows in
        ``inventory_rows``, each at its seat, with the columns as they are.
        (The concept store's view over its things is
        :meth:`ConceptStore.bind`.)
        """
        device = self._device()
        addresses = torch.as_tensor(inventory_rows, dtype=torch.long, device=device)
        size = len(addresses)
        view = SparseLayer(self.nInput, size, nonlinear=False, device=device)
        # If an inventory repeats a row, the address map takes its last seat.
        lookup = addresses.new_full((self.nOutput,), -1)
        valid = (addresses >= 0) & (addresses < self.nOutput)
        seats = torch.arange(size, device=device)
        lookup.scatter_reduce_(0, addresses[valid], seats[valid], reduce='amax')
        parent_rows, parent_cols = self._indices(device)
        local = lookup[parent_rows]
        selected = (local >= 0).nonzero().flatten()
        rows, cols = local[selected], parent_cols[selected]
        missing = torch.zeros_like(rows, dtype=torch.bool)
        # Sparse topology readers still inspect the host index; transfer it once.
        host = torch.stack((rows, cols, selected), dim=1).tolist()
        view._rows = [row for row, _, _ in host]
        view._cols = [col for _, col, _ in host]
        view._index = {(row, col): i for i, (row, col, _) in enumerate(host)}
        view._dev_cache = (rows.device, rows, cols)
        if self.values is not None:
            object.__setattr__(view, 'values', self.values.index_select(0, selected))
        view._inventory_edges = selected
        view._missing_sources = missing
        return view


def owner_hook(function, owner):
    """A gradient hook that returns ``function(owner, grad)`` while ``owner``
    lives. The hook holds ``owner`` by a weak reference. A graph held past
    a sentence that reaches the hooked parameter keeps that parameter alive
    from inside autograd, where the garbage collector does not look; a hook
    holding its owner strongly would keep the owner, and the model around
    it, alive with it."""
    ref = weakref.ref(owner)

    def hook(grad):
        live = ref()
        return grad if live is None else function(live, grad)
    return hook


def _zero_frozen_rows(sigma, grad):
    """No gradient on the entries of a Sigma's frozen rows."""
    if grad is None or not sigma.frozen_rows:
        return grad
    frozen = torch.tensor(sorted(sigma.frozen_rows), dtype=torch.long, device=sigma.entry_row.device)
    held = torch.isin(sigma.entry_row, frozen).to(grad.device)
    return torch.where(held.reshape(-1, *([1] * (grad.ndim - 1))), torch.zeros_like(grad), grad)


class OrderFieldPi(Layer):
    """One source order. Only promoted rows supersede stated symbol reads.

    Candidate and permanent entries both index coordinates. Permanent rows
    are fixed-size sparse products, so no room-by-space matrix is stored.
    """
    def __init__(self, width, room, candidates, device=None):
        super().__init__(width, room)
        shape = (room, min(4, width))
        self.register_buffer('coordinates', torch.full(shape, -1, dtype=torch.long, device=device))
        self.exponents = nn.Parameter(torch.zeros(shape, device=device))
        if candidates:
            self.enable_candidates(candidates)

    def _existing_candidate_inputs(self, row):
        return set(self.coordinates[row].tolist()) - {-1}

    def _admit_candidate_entry(self, row, inp, val, *, optimizer=None):
        free = (self.coordinates[row] < 0).nonzero()
        if not len(free):
            return None
        k = int(free[0, 0])
        self.coordinates[row, k] = inp
        self.exponents[row, k] = val
        if optimizer is not None:
            for state in optimizer.state.get(self.exponents, {}).values():
                if torch.is_tensor(state) and state.shape == self.exponents.shape:
                    state[row, k] = 0
        return row, k

    def forward(self, field, stated):
        """Return permanent symbols and temporary products separately."""
        from Symbols import FieldPi
        indices = self.coordinates
        values = field[..., indices.clamp_min(0)]
        weights = self.exponents.to(field).clamp_min(0) * (indices >= 0)
        logs = values.clamp_min(torch.finfo(field.dtype).tiny).log()
        product = (logs * weights).sum(-1).exp()
        missing = ((values == 0) & (weights > 0)).any(-1) | ~weights.any(-1)
        permanent = product.masked_fill(missing, 0).movedim(-1, 0)
        active = (indices[:, 0] >= 0).view(-1, *([1] * (stated.ndim - 1)))
        dense = FieldPi.product(field, self.candidate_weight) if self.n_candidates else None
        return torch.where(active, permanent, stated), dense

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Pre-field checkpoints contain no coordinate weights. Start with
        # stated reads intact and zero feedback, even at coincident widths.
        if not any(key.startswith(prefix) for key in state_dict):
            state_dict = dict(state_dict)
            state_dict.update(self.state_dict(prefix=prefix))
        super()._load_from_state_dict(state_dict, prefix, *args)


class ConceptStore(Layer):
    """The concepts above order zero: one :class:`SelectedSigma` for each
    order, its outputs the concept rows of that order's block; the columns
    of the store (the pass-through symbols, one for each row the store
    holds, a ladder's rung and a tied concept included, each made with its
    row (:meth:`_hold_row`) and reading that row; their rows are of every
    order; the bias; and with the unit delay each concept
    one step back); and the records and the row map of the concepts.

    A concept of order ``n`` holds a list of at most ``sigmaInputs`` admitted
    symbols mapped 1-to-1 to columns of order ``n - 1`` (:meth:`state`).
    There is no wiring space, no nearest-neighbor selection, and no periodic
    re-selection. Each order's Sigma is an LDU (or ``SparseSigma4`` with
    competing candidates) over its concepts' lists (:class:`SelectedSigma`),
    each number at or above zero, begun at the size of the random start (a
    diagonal at one plus it). Each column's two lanes are its value, for
    less against (:meth:`NotLayer.difference`, ``negation``), and each order's
    Sigma reads it by its value or its not-value (its Not): a weight on the
    not-value reads its column denied.

    *Ladders.* A concept present at more than one order is a ladder: a row
    at each order it has reached, each rung above the first one whose list
    is its slot's diagonal alone, the pass-through of the rung one order
    below (:meth:`raise_ladder`). Its first row keeps the concept's key in
    the row map; a rung's key is ``(LADDER, (first row, order))``. Each
    rung has its own symbol, a pass-through of that rung alone; it names
    no concept, its ladder's concept being the first row's symbol's name
    (:meth:`concept_of_row` reads the ladder's concept). A statement is
    raised before it is read (:meth:`state`): a member of an order below
    ``n - 1`` is raised to ``n - 1`` a rung at a time and read there; a
    concept that would read something of its own order or above is raised to
    one order above it, and its rung there reads it. Nothing reads within its
    own order.

    *Tied concepts.* A concept whose list is full of stated symbols is
    extended by a second concept of its order, ``(TIED, (row, k))`` in the
    row map (:meth:`tied_for`): the statement goes to it, and the two are
    tied, each reading the other through its ladder: the second's rung one
    order up reads the first, and the first's rung one order up reads the
    second. At the top order there is no rung above, so a statement on a
    full list there is refused and counted (``statement_drops``). A tied
    concept has its own symbol, a pass-through of its row alone, which
    names no concept: nothing addresses it by a concept's name, and the
    concept it extends keeps its own symbol and name. Two concepts that
    read each other are listed by :meth:`tied_pairs`.

    The way up reads each order through its own Sigma
    (:meth:`SelectedSigma.forward`, over :meth:`column_lanes`). Other readers
    see the orders joined as one sparse matrix over the store's rows and
    columns: ``_rows``, ``_cols``, ``_index`` and ``values``. A view may
    stand its own in its ``__dict__``.
    """

    #: The mark of a checkpoint whose store this class reads.
    COLUMNS = 'selected sigmas'
    #: The first part of the row-map key of a ladder's rung above its first
    #: (:meth:`raise_ladder`): the ladder's concept, at another order.
    LADDER = 'ladder'
    #: The first part of the row-map key of a concept made to extend a full
    #: concept (:meth:`tied_for`): a concept with no name of its own.
    TIED = 'tied'
    REFUSED = ('the concept store of this checkpoint is not a table of selected inputs for each order with '
               'their weights and the wiring space\'s positions: teach the model again')

    def __init__(self, nInput, nOutput, *, blocks=None, device=None):
        super().__init__(int(nInput), int(nOutput))
        self._target_device = device
        # Discrete relation store: ordered role-tagged constituent records
        # per row key (GLOBAL concept id), plus the capacity-bounded
        # tensor-row map. Host-side (no tensor shape dependence).
        self._constituents = {}    # key -> [(role, ref), ...] insertion order
        self._tensor_rows = {}     # key -> GLOBAL tensor row
        self._tensor_row_keys = {} # derived reverse map; updated at allocation/load
        self._row_next = {}        # region base -> next unallocated local row
        # A square store's columns are things: see :meth:`square`.
        self._thing_columns = False
        self._room = None
        self._optimizer = None
        # A definition's entries on rows of the first Pi, basic percepts'
        # rows: ``{(concept row, basic percept row): signed number}``, each
        # reading that row's presence by the signed number, with no Not
        # (``FieldProjection.close``); order zero's Sigma reads a presence by
        # its value or its not-value instead.
        # Written explicitly; nothing makes one by itself.
        self.percept_entries = {}
        # The rows of each order: order zero's are read in the order-zero
        # Sigma, so it has none here.
        blocks = (0, self.nOutput) if blocks is None else tuple(int(b) for b in blocks)
        if sum(blocks) != self.nOutput:
            raise ValueError('the order blocks do not cover the concept rows')
        self.K = int(TheXMLConfig.get('architecture.sigmaInputs'))
        self.nSymbols = self.nInput
        sigmas, starts, at = [], [], 0
        self._order_of_sigma = []
        self._blocks = blocks
        # Each column's value from its two lanes (:meth:`NotLayer.difference`);
        # each order's Sigma reads it and its not-value.
        self.negation = NotLayer(self.nInput)
        _sp_ver = int(TheXMLConfig.get('architecture.sigmaPiVersion', default=4))
        _naive = bool(TheXMLConfig.get('architecture.naive', default=False))
        _n_cand = int(TheXMLConfig.get('architecture.candidateNodes', default=8))
        for order, width in enumerate(blocks):
            if order and width:
                if _sp_ver >= 4:
                    from SigmaPi4 import SparseSigma4
                    sigma = SparseSigma4(self.nInput, width, self.K, symbols=self.nSymbols, naive=_naive,
                                         n_candidates=_n_cand)
                else:
                    sigma = SelectedSigma(self.nInput, width, self.K, symbols=self.nSymbols)
                # Saved and restored with the records (:meth:`orders_state`).
                sigma._sidecar_owned = True
                sigma.owners = functools.partial(getattr, self, 'owners')
                # A frozen concept learns nothing.
                sigma.value.register_hook(owner_hook(_zero_frozen_rows, sigma))
                sigma.contrary.register_hook(owner_hook(_zero_frozen_rows, sigma))
                if not self.negation.scale:
                    sigma.enable_four_route(init_existing=False)
                    sigma.four_routes.register_hook(owner_hook(_zero_frozen_rows, sigma))
                sigmas.append(sigma.to(device) if device is not None else sigma)
                starts.append(at)
                self._order_of_sigma.append(order)
            at += width
        self.orders = nn.ModuleList(sigmas)
        self._starts = tuple(starts)
        self._ends = tuple(s + int(sigma.nOutput) for s, sigma in zip(starts, sigmas))
        long = dict(dtype=torch.long, device=device)
        for name, value in (
                # Each concept row's admitted/stated symbols (``-1``: none).
                ('stated', torch.full((self.nOutput, self.K), -1, **long)),
                # Each symbol's column (identity map ``0..nSymbols-1``).
                ('owners', torch.arange(self.nSymbols, **long)),):
            self.register_buffer(name, value, persistent=False)
        self._stated_pairs = None
        for name, value in (
                ('assigned', torch.zeros(nOutput, dtype=torch.bool)),
                ('witnessed', torch.zeros(nOutput, dtype=torch.bool)),
                ('refinement_best', torch.full((nOutput,), float('inf'))),
                ('refinement_stale', torch.zeros(nOutput, dtype=torch.long)),
                ('refinement_step', torch.full((nOutput,), -1, dtype=torch.long)),
                ('observation', torch.zeros((), dtype=torch.long))):
            # The structural sidecar owns these row-aligned values.
            self.register_buffer(name, value, persistent=False)
        #: Statements refused: a full list at the top order (:meth:`state`).
        self.statement_drops = 0
        #: Whether a sentence's read is open: no list changes until its end
        #: (:meth:`admit_pending`), so no concept gains or loses an input
        #: between a read and its backward pass.
        self.reading = False
        self._pending_rows, self._pending_removed = set(), []

    def _cpu_buf(self, name):
        buf = getattr(self, name)
        cache = self.__dict__.setdefault('_cpu_buf_cache', {})
        can_cache = not torch.compiler.is_compiling() and not buf.is_inference()
        entry = cache.get(name)
        if can_cache and entry is not None and entry[0] is buf and entry[1] == buf._version:
            return entry[2]
        cpu_t = buf.detach() if buf.device.type == 'cpu' else buf.detach().to('cpu')
        if can_cache:
            cache[name] = (buf, buf._version, cpu_t)
        return cpu_t

    def _record_cpu_buf(self, name, cpu_t):
        buf = getattr(self, name)
        if not torch.compiler.is_compiling() and not buf.is_inference():
            self.__dict__.setdefault('_cpu_buf_cache', {})[name] = (buf, buf._version, cpu_t)

    # -- the orders joined: one sparse matrix over the store's rows --------

    def _joined(self):
        """``(stamp, rows, cols, index, device cache)`` of the orders' entries."""
        stamp = tuple(sigma._topology for sigma in self.orders)
        held = self.__dict__.get('_joined_entries')
        if held is None or held[0] != stamp:
            rows, cols = [], []
            for start, sigma in zip(self._starts, self.orders):
                pairs = sigma.entry_pairs()
                rows.extend(start + row for row, _ in pairs)
                cols.extend(col for _, col in pairs)
            # Where two symbols of a list point at one column, the first.
            index = {}
            for i, pair in enumerate(zip(rows, cols)):
                index.setdefault(pair, i)
            held = self.__dict__['_joined_entries'] = (stamp, rows, cols, index, {})
        return held

    _JOINED = {'_rows': 1, '_cols': 2, '_index': 3}

    def __getattr__(self, name):
        at = ConceptStore._JOINED.get(name)
        if at is not None:
            return self._joined()[at]
        if name == 'values':
            return self._weights()
        if name == 'contrary_adjustments':
            return self._weights(contrary_adjustment=True)
        return super().__getattr__(name)

    def _weights(self, *, contrary_adjustment=False):
        """W at every entry, order by order (``None`` where there is none):
        where a list reads one column by more than one place (its value and
        its not-value, or two symbols of one owner), the first place holds
        their sum, the effective weight on the column, and the others
        nothing, so that a reader by the pair (``_index``) and a reader of
        every entry read the same."""
        parts = []
        for sigma in self.orders:
            if not sigma.nnz:
                continue
            w = (sigma.contrary_adjustment()[sigma._host_view()[4]] if contrary_adjustment
                 else sigma.w(occupied_only=True))
            stamp, _, pairs, *_ = sigma._host_view()
            held = sigma.__dict__.get('_first_of_pair')
            if held is None or held[0] != stamp:
                first = {}
                at = [first.setdefault(pair, k) for k, pair in enumerate(pairs)]
                held = (stamp, None if at == list(range(len(at))) else torch.tensor(at, dtype=torch.long))
                sigma.__dict__['_first_of_pair'] = held
            if held[1] is not None:
                w = w.new_zeros(w.shape).index_add(0, held[1].to(w.device), w)
            parts.append(w)
        return torch.cat(parts) if parts else None

    @torch.no_grad()
    def denials(self, order_zero=None):
        """The not-values the concepts read, ``[(order, concept, input,
        weight)]``: each entry on a not-value whose weight is above zero,
        order by order, each in its table's order: the concept its store
        row, the input its column (with ``order_zero``, the order-zero
        Sigma, too: the concept its row there, the input the row of the
        first Pi it reads), the weight its own, at or above zero."""
        sigmas = [(0, 0, order_zero)] if order_zero is not None else []
        sigmas += list(zip(self._order_of_sigma, self._starts, self.orders))
        found = []
        for order, start, sigma in sigmas:
            W = sigma.w(unsigned=True).detach().view(sigma.nOutput, sigma.K)
            at = ((W > 0) & sigma.place_negated.view(sigma.nOutput, sigma.K).to(W.device)).nonzero()
            if not len(at):
                continue
            rows, places = at[:, 0], at[:, 1]
            inputs = sigma.owner_table().to(W.device)[rows, places]
            found.extend((order, start + row, read, weight) for row, read, weight in
                         zip(rows.tolist(), inputs.tolist(), W[rows, places].tolist()))
        return found

    @torch.no_grad()
    def tied_pairs(self, words=()):
        """The tied concepts: each pair of concepts of one order each of
        which reads the other, through its ladder, among the entries the
        wiring holds, ``[(row a, row b, order, weight by which a reads b,
        weight by which b reads a, kind)]``, ``a < b`` their first rows, in
        the order of ``a`` then ``b``. A weight is the entry's W, the
        largest in size where a ladder reads the other's at several rungs.
        The kind is ``'word-object'`` where either concept is among
        ``words`` (concept ids), else ``'extension'``: a concept whose list
        was extended by another."""
        if not self._thing_columns:
            return []
        weights = self._weights()
        weights = [] if weights is None else weights.detach().tolist()
        read = {}
        for (row, col), weight in zip(zip(self._rows, self._cols), weights):
            source = self.pass_through_row(col)
            if source is None:
                continue
            pair = self.ladder_origin(row), self.ladder_origin(source)
            if pair[0] != pair[1] and abs(weight) >= abs(read.get(pair, 0.)):
                read[pair] = weight
        words = set(int(w) for w in words)
        found = []
        for (a, b), ab in sorted(read.items()):
            ba = read.get((b, a))
            if a > b or ba is None or self.row_order(a) != self.row_order(b):
                continue
            kind = ('word-object' if {self.concept_of_row(a), self.concept_of_row(b)} & words
                    else 'extension')
            found.append((a, b, self.row_order(a), ab, ba, kind))
        return found

    def entry_place(self, position):
        """``(Sigma, place in its table)`` of the store's entry at
        ``position``: the orders' entries are joined in order."""
        position = int(position)
        for sigma in self.orders:
            live = sigma.live_entries()
            if position < len(live):
                return sigma, live[position]
            position -= len(live)
        raise IndexError('no such entry in the store')

    @property
    def nnz(self):
        view = self.__dict__.get('_rows')
        return len(view) if view is not None else sum(sigma.nnz for sigma in self.orders)

    def _device(self):
        for sigma in self.orders:
            return sigma.value.device
        return self._target_device or torch.device('cpu')

    def _apply(self, fn, *args, **kwargs):
        result = super()._apply(fn, *args, **kwargs)
        probe = fn(torch.empty(0, device=self._device()))
        if torch.is_tensor(probe):
            self._target_device = probe.device
        self.__dict__.pop('_joined_entries', None)
        self.__dict__.pop('_cpu_buf_cache', None)
        self.__dict__.pop('_active_owner_cols_cache', None)
        self._stated_pairs = None
        return result

    def _indices(self, device):
        """The entries' rows and columns as long tensors on ``device``, kept
        until the entries change."""
        view = self.__dict__.get('_rows')
        if view is not None:
            cache = self.__dict__.get('_dev_cache')
            if cache is not None and cache[0] == device:
                return cache[1], cache[2]
            rows_t = torch.tensor(view, dtype=torch.long, device=device)
            cols_t = torch.tensor(self._cols, dtype=torch.long, device=device)
            self.__dict__['_dev_cache'] = (device, rows_t, cols_t)
            return rows_t, cols_t
        joined = self._joined()
        found = joined[4].get(torch.device(device))
        if found is None:
            found = joined[4][torch.device(device)] = (
                torch.tensor(joined[1], dtype=torch.long, device=device),
                torch.tensor(joined[2], dtype=torch.long, device=device))
        return found

    def sigma_of(self, row):
        """``(order, Sigma, local row)`` of store row ``row``; ``None`` for a
        row of order zero, which the order-zero Sigma reads."""
        row = int(row)
        for order, start, end, sigma in zip(self._order_of_sigma, self._starts, self._ends, self.orders):
            if start <= row < end:
                return order, sigma, row - start
        return None

    def order_sigma(self, order):
        """The Sigma of ``order``, or ``None``."""
        for at, sigma in zip(self._order_of_sigma, self.orders):
            if at == int(order):
                return sigma
        return None

    def order_start(self, order):
        """The first store row of ``order``'s Sigma."""
        return self._starts[self._order_of_sigma.index(int(order))]

    def row_order(self, row):
        """The order of store row ``row``: the order of its block."""
        row, at = int(row), 0
        for order, width in enumerate(self._blocks):
            if at <= row < at + width:
                return order
            at += width
        raise IndexError(f'the concept store has no row {row}')

    def _checked(self, row, col):
        row, col = int(row), int(col)
        if not (0 <= row < self.nOutput and 0 <= col < self.nInput):
            raise IndexError(f'the concept store has no entry ({row}, {col}) in [{self.nOutput}, {self.nInput}]')
        if self._thing_columns:
            thing = self.thing_of_column(col)
            if thing is not None and thing[0] == 'sym' and not self.symbol_table.is_made(thing[1]):
                raise ValueError(f'column {col} reads symbol {thing[1]}, whose row is not made')
            if row in self.column_rows(col):
                raise ValueError(f'self-edge ({row}, {col}) forbidden')

    def _reader(self, row):
        """``(order, Sigma, local row)`` of a reader once raised."""
        found = self.sigma_of(row)
        if found is None:
            raise ValueError('a concept of order zero reads basic percepts in the order-zero Sigma')
        return found

    # -- stated pairs, owners and the selection -----------------------------

    def _owners_changed(self):
        """Every reader of an owner reads it again."""
        for sigma in self.orders:
            if self._room is not None:
                sigma._bias_column = self._room
            sigma._changed()
        self.__dict__.pop('_active_owner_cols_cache', None)
        self._stated_pairs = None

    @torch.no_grad()
    def state(self, row, col):
        """A stated/admitted relation: concept ``row`` reads column ``col``,
        raised first (:meth:`_raised`). Each symbol maps 1-to-1 to its column.
        A full row extends onto its tied concept (:meth:`tied_for`); full at the
        top order increments ``statement_drops`` and returns ``None``."""
        self._checked(row, col)
        row, col = self._raised(int(row), int(col))
        self._reader(row)
        stated_cpu = self._cpu_buf('stated').clone()
        held = stated_cpu[row].tolist()
        symbol = int(col)
        if symbol in held:
            _, sigma, local = self.sigma_of(row)
            if sigma.find(local, col) is None:
                self.select([row])
            return self._index.get((row, col), -1)
        if -1 not in held:
            tied = self.tied_for(row)
            if tied is None:
                self.statement_drops += 1
                return None
            return self.state(tied, col)
        free_slot = held.index(-1)
        stated_cpu[row, free_slot] = symbol
        self.stated[row, free_slot] = symbol
        self._record_cpu_buf('stated', stated_cpu)
        self._owners_changed()
        self.select([row])
        return self._index.get((row, col), -1)

    def _raised(self, row, col):
        """``(reader, column)`` of a statement of ``row`` on ``col`` once both
        raising rules are applied: a column of a concept's row of an order
        below ``row``'s less one is taken to its rung at that order
        (:meth:`raise_ladder`); where the column's row is of ``row``'s order
        or above, the reader is ``row``'s rung at one order above it. A
        column that is no concept's row (the bias, a concept one step back,
        a store whose columns are not things) is read as it is."""
        if not self._thing_columns:
            return row, col
        source = self.column_row(col)
        if source is None:
            return row, col
        order, below = self.row_order(row), self.row_order(source)
        if below < order - 1:
            return row, self.column_of_row(self.raise_ladder(source, order - 1))
        if below >= order:
            return self.raise_ladder(row, below + 1), col
        return row, col

    def column_row(self, col):
        """The store row whose pass-through ``col`` is (symbol ``r`` is row
        ``r``'s), or ``None``: the bias, a concept one step back, a symbol
        not made, or one whose Pi reads more than its row."""
        if not self._thing_columns:
            return None
        thing = self.thing_of_column(col)
        if thing is None or thing[0] != 'sym':
            return None
        rows = self.thing_rows(thing)
        return int(rows[0]) if len(rows) == 1 and int(rows[0]) == int(thing[1]) else None

    def column_of_row(self, row):
        """The pass-through column of store row ``row`` (its symbol's)."""
        return self.column_of_thing(('sym', int(row)))

    def continuation(self, row):
        """Whether row ``row`` carries another row's concept on: a ladder's
        rung (its ladder's concept at another order) or a tied concept (the
        list of the concept it extends). Its symbol is a pass-through of
        that row alone, as every row's is; it names no concept and holds no
        form of its own."""
        key = self._tensor_row_keys.get(int(row))
        return isinstance(key, tuple) and key[0] in (self.LADDER, self.TIED)

    def ladder_origin(self, row):
        """The first row of the ladder of store row ``row``."""
        key = self._tensor_row_keys.get(int(row))
        if isinstance(key, tuple) and key[0] == self.LADDER:
            return int(key[1][0])
        return int(row)

    def ladders(self):
        """Each ladder with a rung above its first row: ``{first row:
        {order: row}}``, the first row included. Kept until the row map
        changes."""
        stamp = (id(self._tensor_rows), len(self._tensor_rows), getattr(self, '_record_revision', 0))
        held = self.__dict__.get('_ladders_held')
        if held is None or held[0] != stamp:
            found = {}
            for key, row in self._tensor_rows.items():
                if isinstance(key, tuple) and key[0] == self.LADDER:
                    origin, order = int(key[1][0]), int(key[1][1])
                    found.setdefault(origin, {self.row_order(origin): origin})[order] = int(row)
            held = self.__dict__['_ladders_held'] = (stamp, found)
        return held[1]

    def ladder_rows_of(self, row):
        """The rungs of store row ``row``'s ladder, ``{order: row}``."""
        origin = self.ladder_origin(row)
        return dict(self.ladders().get(origin, {self.row_order(origin): origin}))

    def concept_of_row(self, row):
        """The concept that store row ``row`` holds: its key's concept, a
        rung its ladder's; ``None`` for a row of no named concept (a tied
        concept, or no key)."""
        key = self._tensor_row_keys.get(self.ladder_origin(row))
        if key is None or (isinstance(key, tuple) and key[0] in (self.LADDER, self.TIED)):
            return None
        return key[1] if isinstance(key, tuple) else key

    def pass_through_row(self, col):
        """The store row whose pass-through ``col`` is, the principal of a
        symbol that covers others too; ``None`` for the bias, a concept one
        step back and a symbol with no row."""
        thing = self.thing_of_column(col)
        if thing is None or thing[0] != 'sym':
            return None
        rows = self.thing_rows(thing)
        return int(thing[1]) if rows and int(rows[0]) == int(thing[1]) else None

    def ladder_reads(self):
        """Which ladders read which, ``{first row: {first row, ...}}``: a
        ladder reads another where a rung of it has an entry on the
        pass-through of a rung of the other. Kept until an entry or a row
        changes."""
        key = (tuple((id(sigma), sigma._topology) for sigma in self.orders), self._column_key())
        held = self.__dict__.get('_ladder_reads')
        if held is not None and held[0] == key:
            return held[1]
        found = {}
        if self._thing_columns:
            for row, col in self._index:
                source = self.pass_through_row(col)
                if source is None:
                    continue
                reader, read = self.ladder_origin(row), self.ladder_origin(source)
                if reader != read:
                    found.setdefault(reader, set()).add(read)
        self.__dict__['_ladder_reads'] = key, found
        return found

    def mutual(self, row):
        """The first rows of the ladders that store row ``row``'s ladder
        reads and that read it: tied concepts, each through its ladder."""
        reads, origin = self.ladder_reads(), self.ladder_origin(row)
        return tuple(sorted(other for other in reads.get(origin, ()) if origin in reads.get(other, ())))

    def _allocate(self, key, order):
        """A row of ``order`` not yet held, recorded under ``key``; the
        capacity error where the order has none."""
        from Spaces import ConceptRowCapacityError
        order = int(order)
        if not 0 <= order < len(self._blocks):
            raise ConceptRowCapacityError(f'concept order {order} has no constructed block')
        start, width = sum(self._blocks[:order]), self._blocks[order]
        held = self._row_holds()
        new = next((r for r in range(start, start + width) if r not in held), None)
        if new is None:
            raise ConceptRowCapacityError(f'concept order {order} capacity exhausted')
        self._hold_row(key, new)
        self._row_next[start] = max(int(self._row_next.get(start, 0)), new - start + 1)
        self._record_revision = getattr(self, '_record_revision', 0) + 1
        return new

    @torch.no_grad()
    def raise_ladder(self, row, order):
        """The rung at ``order`` of store row ``row``'s ladder, made where it
        has none: a rung at each order between its highest and ``order``,
        each reading the pass-through of the rung one order below, which is
        its slot's diagonal, and no other entry. Raises the capacity error
        where an order has no free row."""
        order = int(order)
        rows = self.ladder_rows_of(row)
        if order in rows:
            return rows[order]
        origin = self.ladder_origin(row)
        top = max(rows)
        if order < top:
            raise ValueError(f'the ladder of row {row} has no rung of order {order}')
        for at in range(top + 1, order + 1):
            new = self._allocate((self.LADDER, (origin, at)), at)
            self.state(new, self.column_of_row(rows[at - 1]))
            rows[at] = new
        return rows[order]

    def tied(self, row):
        """The concepts made to extend store row ``row``, in order."""
        found = [(key[1][1], r) for key, r in self._tensor_rows.items()
                 if isinstance(key, tuple) and key[0] == self.TIED and int(key[1][0]) == int(row)]
        return [r for _, r in sorted(found)]

    def _free_rows(self, order):
        """How many rows of ``order`` hold nothing."""
        start, width = sum(self._blocks[:order]), self._blocks[order]
        held = self._row_holds()
        return sum(1 for r in range(start, start + width) if r not in held)

    @torch.no_grad()
    def tied_for(self, row):
        """A concept of ``row``'s order that extends the full concept of
        ``row``: the first made for it whose list has room, or else a new
        one, ``(TIED, (row, k))`` in the row map. A new one is tied to
        ``row`` (where the store's columns are things): the new concept
        states ``row``'s column and ``row`` states the new one's, each by
        :meth:`state`, so that the new concept's rung one order up reads
        ``row`` and ``row``'s rung one order up reads the new concept.
        Nothing gives the joining entries a value. ``None``, with nothing
        allocated, where there is no order above to hold the rungs (the top
        order); the capacity error where an order has no free row."""
        from Spaces import ConceptRowCapacityError
        row = int(row)
        stated_cpu = self._cpu_buf('stated')
        for tied in self.tied(row):
            if bool((stated_cpu[tied] < 0).any()):
                return tied
        order = self.row_order(row)
        if self._thing_columns:
            above = order + 1
            if above >= len(self._blocks) or not self._blocks[above]:
                return None
            # The rungs the tie needs one order up, checked before any row is made.
            needed = 1 + int(above not in self.ladder_rows_of(row))
            if self._free_rows(above) < needed or not self._free_rows(order):
                raise ConceptRowCapacityError(f'concept order {above} capacity exhausted')
        new = self._allocate((self.TIED, (row, len(self.tied(row)))), order)
        if self._thing_columns:
            self.state(new, self.column_of_row(row))
            self.state(row, self.column_of_row(new))
        return new

    def stated_columns(self, row):
        """The columns concept ``row`` states (its stated symbols' owners)."""
        owners_cpu = self._cpu_buf('owners')
        return [int(owners_cpu[s]) for s in self._cpu_buf('stated')[int(row)].tolist() if s >= 0]

    def _stated(self):
        """The stated pairs ``(rows [M], floating symbols [M])`` on the
        device, kept until one is stated or removed."""
        if self._stated_pairs is None:
            stated_cpu = self._cpu_buf('stated')
            rows_cpu, slots_cpu = (stated_cpu >= 0).nonzero(as_tuple=True)
            dev = self.stated.device
            self._stated_pairs = (rows_cpu.to(dev), stated_cpu[rows_cpu, slots_cpu].to(dev))
        return self._stated_pairs

    def _row_holds(self):
        """The rows that hold a concept, continue one, or state a column."""
        rows = set(self._tensor_row_keys)
        stated_cpu = self._cpu_buf('stated')
        rows.update(int(r) for r in (stated_cpu >= 0).any(1).nonzero().flatten().tolist())
        return rows

    def _column_key(self):
        return (self.symbol_table.revision if self._thing_columns else None, len(self._tensor_rows),
                len(self._tensor_row_keys), getattr(self, '_record_revision', 0))

    def _column_orders_cpu(self):
        key = self._column_key()
        held = self.__dict__.get('_column_orders_cpu_cache')
        if held is not None and held[0] == key:
            return held[1]
        if not self._thing_columns:
            orders = torch.zeros(self.nInput, dtype=torch.long)
        else:
            orders = torch.full((self.nInput,), -1, dtype=torch.long)
            for col in self.symbol_table.made():
                rows = self.thing_rows(('sym', col))
                if rows:
                    orders[col] = max(self.row_order(r) for r in rows)
        self.__dict__['_column_orders_cpu_cache'] = (key, orders)
        return orders

    def column_orders(self):
        """The order of each column ``[nInput]`` as the selector reads it: a
        pass-through symbol's, the greatest order of the rows its Pi
        weighs; ``-1``, never read by a symbol the selector chooses, for the
        bias, a concept one step back (each is read by a statement alone)
        and a symbol not made. The columns of a store whose columns are not things are
        all of order zero."""
        held = self.__dict__.get('_column_orders')
        device = self.owners.device
        if held is not None and torch.compiler.is_compiling():
            return held[1].to(device)
        key = self._column_key()
        if held is not None and held[0] == key and held[1].device == device:
            return held[1]
        result = self._column_orders_cpu().to(device)
        self.__dict__['_column_orders'] = (key, result)
        return result

    def column_concepts(self):
        """The concept row whose value each column takes ``[nInput]``, whose
        position in the wiring space is the column's as an owner: a
        pass-through symbol's principal, a concept one step back's own row;
        ``-1`` for the bias, a symbol not made, and every column of a store
        whose columns are not things."""
        key = self._column_key()
        held = self.__dict__.get('_column_concepts')
        device = self.owners.device
        if held is not None and held[0] == key and held[1].device == device:
            return held[1]
        rows = torch.full((self.nInput,), -1, dtype=torch.long)
        if self._thing_columns:
            delayed = bool(self.__dict__.get('_delayed_columns'))
            for col in self.symbol_table.made():
                found = self.thing_rows(('sym', col))
                if found:
                    rows[col] = int(found[0])
                if delayed:
                    rows[self._room + 1 + col] = col
        result = rows.to(device)
        self.__dict__['_column_concepts'] = (key, result)
        return result

    def _symbol_orders_cpu(self):
        owners = self._cpu_buf('owners')
        orders = self._column_orders_cpu().index_select(0, owners.clamp_min(0))
        return torch.where(owners >= 0, orders, -1)

    def symbol_orders(self):
        """The order of each floating symbol's owner ``[nSymbols]`` (``-1``:
        no owner, or one the selector never reads)."""
        return self._symbol_orders_cpu().to(self.owners.device)

    @torch.no_grad()
    def select(self, rows=None, optimizer=None):
        """Write each row's stated/admitted symbols alone (zero unstated neighbors)."""
        optimizer = self._optimizer if optimizer is None else optimizer
        if self.reading:
            self._pending_rows.update(self._row_holds() if rows is None else (int(r) for r in rows))
            return
        if rows is None:
            rows = sorted(r for r in self._row_holds()
                          if not any(r - s in sigma.frozen_rows
                                     for s, e, sigma in zip(self._starts, self._ends, self.orders) if s <= r < e))
        rows = sorted({int(r) for r in rows})
        if not rows:
            return
        stated_cpu = self._cpu_buf('stated')
        for order, start, end, sigma in zip(self._order_of_sigma, self._starts, self._ends, self.orders):
            mine = [r for r in rows if start <= r < end]
            if not mine:
                continue
            at_cpu = torch.tensor(mine, dtype=torch.long, device='cpu')
            stated_slice_cpu = stated_cpu.index_select(0, at_cpu)
            table = stated_slice_cpu.gather(1, (stated_slice_cpu < 0).to(torch.int8).argsort(dim=1, stable=True))
            local = [r - start for r in mine]
            sigma.release_zeros(local)
            sigma.select(local, sigma.draw_sides(local, table.to(sigma.table.device)), optimizer)

    @torch.no_grad()
    def admit_pending(self, optimizer=None):
        """Close sentence reading and apply deferred removals and selections."""
        optimizer = self._optimizer if optimizer is None else optimizer
        self.reading = False
        removed, self._pending_removed = self._pending_removed, []
        for sigma, local, col in removed:
            sigma.remove(local, col)
        rows, self._pending_rows = self._pending_rows, set()
        if rows:
            self.select(rows, optimizer)
        for sigma in self.orders:
            if hasattr(sigma, 'consolidate_svd'):
                sigma.consolidate_svd()
        table = getattr(self, 'symbol_table', None)
        if table is not None and hasattr(getattr(table, 'pi', None), 'consolidate_svd'):
            table.pi.consolidate_svd()

    @torch.no_grad()
    def remove_edges(self, pairs):
        """Remove ``(row, col)`` pairs from stated lists and Sigma tables."""
        count = 0
        stated_cpu = self._cpu_buf('stated').clone()
        owners_cpu = self._cpu_buf('owners')
        stated_changed = False
        for row, col in pairs:
            found = self.sigma_of(row)
            if found is None:
                continue
            _, sigma, local = found
            held_cpu = stated_cpu[int(row)]
            mine_cpu = (held_cpu >= 0) & (owners_cpu[held_cpu.clamp_min(0)] == int(col))
            if bool(mine_cpu.any()):
                held_cpu[mine_cpu] = -1
                self.stated[int(row)][mine_cpu.to(self.stated.device)] = -1
                stated_changed = True
                self._stated_pairs = None
            if self.reading:
                self._pending_removed.append((sigma, local, int(col)))
                continue
            count += sigma.remove(local, int(col))
        if stated_changed:
            self._record_cpu_buf('stated', stated_cpu)
        return count

    def freeze_rows(self, rows):
        """Each order's Sigma learns nothing, and is selected nothing, on
        the store rows ``rows``."""
        rows = {int(r) for r in rows}
        for start, end, sigma in zip(self._starts, self._ends, self.orders):
            sigma.frozen_rows = frozenset(r - start for r in rows if start <= r < end)

    @torch.no_grad()
    def enable_four_route(self):
        """Enable pivot-free unsigned four-route matrices across all higher-order Sigmas."""
        for sigma in self.orders:
            had_four = sigma.four_routes is not None
            sigma.enable_four_route()
            if not had_four and sigma.four_routes is not None:
                sigma.four_routes.register_hook(owner_hook(_zero_frozen_rows, sigma))
        self._owners_changed()
        return self

    #: The store's own tensors a checkpoint keeps besides each order's.
    _KEPT = ('stated',)

    def orders_state(self):
        """Each order's table, numbers, held slots (and candidates if present), and ``stated``."""
        orders = {}
        for order, sigma in zip(self._order_of_sigma, self.orders):
            entry = dict(table=sigma.table.detach().cpu().clone(),
                         value=sigma.value.detach().cpu().clone(),
                         contrary=sigma.contrary.detach().cpu().clone(),
                         held=sigma.held.detach().cpu().clone())
            if sigma.four_routes is not None:
                entry['four_routes'] = sigma.four_routes.detach().cpu().clone()
            if getattr(sigma, 'n_candidates', 0) > 0 and getattr(sigma, 'candidate_weight', None) is not None:
                entry['candidate_weight'] = sigma.candidate_weight.detach().cpu().clone()
                entry['candidate_gain'] = sigma.candidate_gain.detach().cpu().clone()
            orders[int(order)] = entry
        return dict(orders=orders, store={name: getattr(self, name).detach().cpu().clone() for name in self._KEPT})

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if any(k.endswith(('wiring.symbols', 'wiring.concepts')) or 'order_zero_wiring.' in k for k in state_dict):
            raise ValueError('this checkpoint contains a wiring space and predates item 1.35')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    @torch.no_grad()
    def load_orders_state(self, saved):
        if not isinstance(saved, dict):
            raise ValueError(self.REFUSED)
        if ('wiring' in saved or 'steps' in saved or
                (isinstance(saved.get('store'), dict) and set(saved['store']) & {'owners', 'pinned', 'candidates', 'evidence'})):
            raise ValueError('this checkpoint contains a wiring space and predates item 1.35')
        if set(saved) != {'orders', 'store'}:
            raise ValueError(self.REFUSED)
        targets = [(getattr(self, name), saved['store'][name]) for name in self._KEPT]
        lists = []
        cand_updates = []
        for order, sigma in zip(self._order_of_sigma, self.orders):
            held = saved['orders'].get(int(order))
            if held is None:
                sigma.clear()
                continue
            if set(held) - {'contrary', 'common', 'candidate_weight', 'candidate_gain', 'four_routes'} != {'table', 'value', 'held'}:
                raise ValueError(self.REFUSED)
            if 'four_routes' in held and (held['four_routes'] < 0).any():
                raise ValueError(self.REFUSED)
            if 'common' in held and bool((held['common'] != 0).any()):
                raise ValueError('this checkpoint contains retired SelectedSigma.common evidence and predates item 1.35')
            if 'contrary' in held and (held['contrary'].shape != sigma.contrary.shape or (held['contrary'] < 0).any()):
                raise ValueError(self.REFUSED)
            if 'candidate_weight' in held and getattr(sigma, 'candidate_weight', None) is not None:
                if held['candidate_weight'].shape != sigma.candidate_weight.shape:
                    raise ValueError('the concept store was saved at another construction')
                gain = held.get('candidate_gain', torch.zeros_like(sigma.candidate_gain))
                if gain.shape != sigma.candidate_gain.shape:
                    raise ValueError(self.REFUSED)
                cand_updates.extend(((sigma.candidate_weight, held['candidate_weight']), (sigma.candidate_gain, gain)))
            targets += [(sigma.table, held['table']), (sigma.value, held['value']), (sigma.held, held['held'])]
            lists.append((sigma, held))
        for target, value in targets:
            if target.shape != value.shape:
                raise ValueError('the concept store was saved at another construction')
        for target, value in targets[:len(targets) - 3 * len(lists)]:
            target.copy_(value.to(target))
        for cw_param, cw_val in cand_updates:
            cw_param.data.copy_(cw_val.to(cw_param))
        self.__dict__.pop('_cpu_buf_cache', None)
        for sigma, held in lists:
            had_four = sigma.four_routes is not None
            sigma.load_lists(held['table'], held['value'], held['held'], held.get('contrary'), held.get('four_routes'))
            if not had_four and sigma.four_routes is not None:
                sigma.four_routes.register_hook(owner_hook(_zero_frozen_rows, sigma))
        self._owners_changed()

    def definition_matrices(self):
        return (self,)

    @classmethod
    def square(cls, n_concepts, device=None, *, symbols=None, delayed=False, blocks=None, field_width=0):
        """``n_concepts`` concept rows read things: the rows of the symbols'
        Pi (room for ``symbols``, by default one for each concept row) and
        the bias (EVERYTHING, whose value is one), one column each; neither
        is a concept's row. A concept may not read a symbol that holds it.
        With ``delayed`` (the unit delay, item 1.4), each concept row has a
        further column after the bias: that concept one step back
        (:meth:`delayed_column`). ``blocks`` gives the rows of each order
        (by default every row is of order one).
        """
        n = int(n_concepts)
        symbols = n if symbols is None else int(symbols)
        if symbols < 1:
            raise ValueError('the concept store needs room for its symbols')
        layer = cls(symbols + 1 + (n if delayed else 0), n, blocks=blocks, device=device)
        layer._thing_columns = True
        layer._room = symbols
        layer._delayed_columns = bool(delayed)
        for sigma in layer.orders:
            sigma._bias_column = symbols
        # Every row has its symbol: symbol r is row r, made with the row
        # (:meth:`_hold_row`), and made again from the rows on a restore. Its Pi
        # is a module of the store, so its weights are parameters.
        from Symbols import SymbolTable
        table = layer.__dict__['_symbol_table'] = SymbolTable(symbols, field_rows=bool(field_width))
        if field_width:
            count = int(TheXMLConfig.get('architecture.candidateNodes', default=8))
            layer.field_pi = nn.ModuleList(
                OrderFieldPi(field_width, room, count if room and order < len(layer._blocks)-1 else 0, device)
                for order, room in enumerate(layer._blocks))
        # The structural sidecar saves it with the table (its record).
        table.pi._sidecar_owned = True
        layer.add_module('symbol_pi', table.pi.to(device) if device is not None else table.pi)
        return layer

    def delayed_column(self, row):
        """The column of the concept of row ``row`` one step back: after the
        symbols and the bias, one for each concept row. Its value is the
        concept's greatest activation in the step before (item 1.4)."""
        if not self.__dict__.get('_delayed_columns') or not 0 <= int(row) < self.nOutput:
            raise ValueError('this store has no input one step back for that row')
        return self._room + 1 + int(row)

    def delayed_of_column(self, column):
        """The concept row whose input one step back ``column`` is, or
        ``None`` for a symbol or the bias."""
        column = int(column)
        return column - self._room - 1 if column > self._room and self.__dict__.get('_delayed_columns') else None

    def delayed_entries(self, device):
        """The entries on concepts one step back: ``(rows, sources,
        positions)``, each ``[D]``: the row holding the entry, the row of
        the concept it reads one step back, and the entry's place among the
        store's values. Empty where the store has no such columns."""
        rows, cols = self._indices(device)
        if not self.__dict__.get('_delayed_columns'):
            return rows[:0], rows[:0], rows[:0]
        held = self.__dict__.get('_delayed_entries')
        if held is not None and held[0] is rows:
            return held[1]
        positions = (cols > self._room).nonzero().flatten()
        result = rows.index_select(0, positions), cols.index_select(0, positions) - self._room - 1, positions
        self.__dict__['_delayed_entries'] = rows, result
        return result

    # -- the columns are things: one column for each concept row's symbol
    # (:class:`Symbols.SymbolTable`, symbol r for row r), one for the bias
    # and, with the unit delay, one for each symbol one step back. A thing
    # is ``('sym', s)``, ``('delayed', r)``; the bias is ``None``. Every
    # reader and writer of a column goes through the functions below. ----

    @property
    def symbol_table(self):
        """The symbols above order zero, whose rows are this store's
        columns: one for each concept row (a store that is not square has
        room for one symbol for each of its rows, and reads none)."""
        table = self.__dict__.get('_symbol_table')
        if table is None:
            from Symbols import SymbolTable
            room = self._room if self._room is not None else self.nOutput
            table = self.__dict__['_symbol_table'] = SymbolTable(room)
        return table

    def symbol_powers(self, topology):
        """The weight of each member of each symbol of ``topology`` (the
        store's :meth:`inventory_indices`), ``[T, K]``: the exponent of the
        member's lanes in the symbol's product, one at a principal; ``None``
        where no symbol's Pi covers another concept, so that every weight is
        one and the read is the plain product."""
        table = self.symbol_table
        if not table.covered:
            return None
        held = self.__dict__.get('_inventory_entries')
        if held is None or held[0] is not topology[0]:
            raise ValueError('the symbols\' entries are read with the topology that bound them')
        entries = held[1].to(topology[0].device)
        weights = table.weights().to(entries.device)
        return torch.where(entries >= 0, weights[entries.clamp_min(0)], weights.new_ones(()))

    @torch.no_grad()
    def _symbol_members(self, device):
        """Each symbol's entries read off its Pi: the rows they are on
        ``[room, K]`` (the principal, the symbol's own row, first; ``-1``
        past them), the Pi's entry on each (``-1``: none) and whether every
        row read is a row made ``[room]``. Kept until a symbol or a row
        changes."""
        held = self.__dict__.get('_symbol_members_held')
        if held is not None and torch.compiler.is_compiling():
            return held[1]
        table = self.symbol_table
        key = (id(table), table.revision, len(self._tensor_rows), getattr(self, '_record_revision', 0),
               self._room, torch.device(device))
        if held is not None and held[0] == key:
            self.__dict__['_symbol_covered'] = table.covered
            return held[1]
        room, K = int(self._room), table.ENTRIES_PER_ROW
        rows = torch.full((room, K), -1, dtype=torch.long)
        entries = torch.full((room, K), -1, dtype=torch.long)
        complete = torch.zeros(room, dtype=torch.bool)
        pi = table.pi
        members = {}
        for entry, (symbol, member) in enumerate(pi._entry_pairs[:pi.nnz]):
            members.setdefault(symbol, []).append((symbol != member, entry, member))
        for symbol, raw in members.items():
            if not (0 <= symbol < room):
                continue
            found = sorted(raw)
            if not found or found[0][0]:
                continue
            # A member of the Pi is a row: input i is row i.
            complete[symbol] = all(table.is_made(member) for _, _, member in found)
            for k, (_, entry, member) in enumerate(found[:K]):
                rows[symbol, k] = int(member)
                entries[symbol, k] = entry
        result = (rows.to(device), entries.to(device), complete.to(device))
        self.__dict__['_symbol_members_held'] = key, result
        self.__dict__['_symbol_covered'] = table.covered
        return result

    def column_lanes(self, lanes, delayed=None):
        """Each column's two lanes ``[nInput, ..., 2]`` from each concept
        row's ``lanes`` ``[nOutput, ..., 2]``: a symbol's by the symbols' Pi,
        the product of its members' lanes, each raised to its weight (a
        symbol with a member that has no row reads nothing); the bias's, one
        for and nothing against; with the unit delay, each concept's one
        step back, ``delayed`` ``[nOutput, B, 2]`` (nothing where not given),
        the same at every place after ``B``."""
        rows, entries, complete = self._symbol_members(lanes.device)
        room, K = rows.shape
        trailing = lanes.shape[1:]
        ones = (1,) * len(trailing)
        covered = (self.__dict__['_symbol_covered']
                   if torch.compiler.is_compiling() and '_symbol_covered' in self.__dict__
                   else self.symbol_table.covered)
        if covered:
            made = complete.nonzero().flatten()
            if made.shape[0] < room:
                symbols = lanes.new_zeros(room, *trailing)
                if made.shape[0]:
                    weights = self.symbol_table.weights().to(lanes)
                    sub_rows = rows.index_select(0, made)
                    sub_entries = entries.index_select(0, made)
                    powers = torch.where(sub_entries >= 0, weights[sub_entries.clamp_min(0)], weights.new_ones(()))
                    operands = lanes.index_select(0, sub_rows.clamp_min(0).flatten()).reshape(
                        made.shape[0], K, *trailing)
                    operands = self.symbol_table.pi.operands(operands, sub_entries)
                    operands = torch.where((sub_rows >= 0).reshape(made.shape[0], K, *ones), operands, 1.)
                    symbols = symbols.index_add(0, made, operands.pow(powers.reshape(made.shape[0], K, *ones)).prod(1))
            else:
                weights = self.symbol_table.weights().to(lanes)
                powers = torch.where(entries >= 0, weights[entries.clamp_min(0)], weights.new_ones(()))
                operands = lanes.index_select(0, rows.clamp_min(0).flatten()).reshape(room, K, *trailing)
                operands = self.symbol_table.pi.operands(operands, entries)
                operands = torch.where((rows >= 0).reshape(room, K, *ones), operands, 1.)
                symbols = operands.pow(powers.reshape(room, K, *ones)).prod(1)
        else:
            symbols = lanes.index_select(0, rows[:, 0].clamp_min(0)) * complete.reshape(room, *ones).to(lanes)
        bias = torch.zeros_like(lanes[:1])
        bias[..., 0] = 1.
        parts = [symbols, bias]
        if self.__dict__.get('_delayed_columns'):
            before = torch.zeros_like(lanes)
            if delayed is not None:
                before = before + delayed.to(lanes).reshape(
                    *delayed.shape[:2], *((1,) * (len(trailing) - 2)), 2)
            parts.append(before)
        return torch.cat(parts)

    @staticmethod
    def _gather_field_rows(field, addresses, row_ids, room):
        """Gather only ``row_ids`` from ``field`` at its last seats in ``addresses``."""
        S, B = field.shape[:2]
        if not S or not row_ids.shape[0]:
            return field.new_zeros(row_ids.shape[0], *field.shape[1:])
        addresses = addresses.to(field.device)
        if addresses.ndim == 1:
            addresses = addresses[:, None].expand(-1, B)
        ids = addresses[:S].T
        seats = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
        inverse = ids.new_full((B, room + 1), -1).scatter_reduce(
            1, torch.where((ids >= 0) & (ids < room), ids, room), seats, 'amax')[:, :room]
        inv_sub = inverse.index_select(1, row_ids.to(ids.device))
        pages = torch.arange(B, device=field.device)[:, None]
        taken = field.transpose(0, 1)[pages, inv_sub.clamp_min(0)]
        return (taken * (inv_sub >= 0)[..., None, None].to(taken)).transpose(0, 1)

    def _active_owner_cols(self, device):
        """Cached sorted unique active owner columns and whether any delayed column is read."""
        dev = torch.device(device)
        dev_key = (dev.type, 0 if dev.index is None else dev.index)
        ver = tuple(s._topology for s in self.orders)
        cache = self.__dict__.get('_active_owner_cols_cache')
        if cache is not None and cache[0] == ver and cache[1] == dev_key:
            return cache[2], cache[3]
        parts = []
        n_inp = self.nInput
        for s in self.orders:
            u = s._compact_layout(dev)['act_uniq_owners']
            u_cpu = s.__dict__.get('_compact_act_uniq_owners_cpu')
            if u_cpu is None or u_cpu.shape[0] != u.shape[0]:
                u_cpu = u.detach() if u.device.type == 'cpu' else u.detach().to('cpu')
            if u_cpu.shape[0]:
                parts.append(u_cpu[u_cpu < n_inp])
        if parts:
            cols_cpu = torch.unique(torch.cat(parts), sorted=True)
            bias_col = self.bias_column()
            has_delayed = bool(cols_cpu.shape[0] and bias_col is not None and int(cols_cpu[-1].item()) > bias_col)
            cols = cols_cpu.to(dev)
        else:
            cols = torch.zeros(0, dtype=torch.long, device=dev)
            has_delayed = False
        if not torch.compiler.is_compiling():
            self.__dict__['_active_owner_cols_cache'] = (ver, dev_key, cols, has_delayed)
        return cols, has_delayed

    def _columns_from_rows(self, cols, like, fetch_rows, delayed=None):
        """Compute exact column lanes ``[len(cols), *like.shape[1:]]`` using ``fetch_rows(uniq_rows, room)``."""
        device = like.device
        cols = torch.as_tensor(cols, dtype=torch.long, device=device).reshape(-1)
        trailing = like.shape[1:]
        ones = (1,) * len(trailing)
        if not cols.shape[0]:
            return like.new_zeros(0, *trailing)
        rows_tbl, entries_tbl, complete_tbl = self._symbol_members(device)
        room, K = rows_tbl.shape
        out = like.new_zeros(cols.shape[0], *trailing)
        if room:
            is_sym = (cols >= 0) & (cols < room)
            safe_sym = cols.clamp(0, room - 1)
            sub_rows = rows_tbl.index_select(0, safe_sym)
            sub_comp = complete_tbl.index_select(0, safe_sym)
            covered = (self.__dict__['_symbol_covered']
                       if torch.compiler.is_compiling() and '_symbol_covered' in self.__dict__
                       else self.symbol_table.covered)
            if covered:
                sub_entries = entries_tbl.index_select(0, safe_sym)
                flat_rows = sub_rows.clamp_min(0).reshape(-1)
                gathered = fetch_rows(flat_rows, room)
                operands = gathered.reshape(cols.shape[0], K, *trailing)
                weights = self.symbol_table.weights().to(like)
                powers = (torch.where(sub_entries >= 0, weights[sub_entries.clamp_min(0)], weights.new_ones(()))
                          if weights.shape[0] else weights.new_ones(sub_entries.shape))
                operands = self.symbol_table.pi.operands(operands, sub_entries)
                operands = torch.where((sub_rows >= 0).reshape(cols.shape[0], K, *ones), operands, 1.)
                has_valid = (sub_rows >= 0).any(dim=1)
                sym_vals = (operands.pow(powers.reshape(cols.shape[0], K, *ones)).prod(1)
                            * (sub_comp & has_valid).reshape(cols.shape[0], *ones).to(like))
            else:
                prin_rows = sub_rows[:, 0].clamp_min(0)
                gathered = fetch_rows(prin_rows, room)
                sym_vals = gathered * sub_comp.reshape(cols.shape[0], *ones).to(like)
            out = torch.where(is_sym.reshape(cols.shape[0], *ones), sym_vals, out)
        is_bias = (cols == room)
        bias_val = like.new_zeros(cols.shape[0], *trailing)
        bias_val[..., 0] = 1.
        out = torch.where(is_bias.reshape(cols.shape[0], *ones), bias_val, out)
        if self.__dict__.get('_delayed_columns') and delayed is not None and delayed.shape[0]:
            is_del = (cols > room)
            del_rows = cols - (room + 1)
            valid = is_del & (del_rows >= 0) & (del_rows < delayed.shape[0])
            d_val = delayed.to(like).index_select(0, del_rows.clamp(0, delayed.shape[0] - 1))
            d_val = d_val.reshape(
                cols.shape[0], delayed.shape[1], *((1,) * (len(trailing) - 2)), 2).expand(
                cols.shape[0], *trailing)
            out = torch.where(valid.reshape(cols.shape[0], *ones), d_val, out)
        return out

    def column_lanes_at(self, cols, field, addresses, delayed=None):
        """Compute exact column lanes ``[len(cols), B, L, 2]`` only for ``cols``."""
        return self._columns_from_rows(
            cols, field, lambda uniq, room: self._gather_field_rows(field, addresses, uniq, room), delayed)

    def column_lanes_of(self, cols, lanes, delayed=None):
        """Compute exact column lanes ``[len(cols), *lanes.shape[1:]]`` from row-indexed ``lanes``."""
        return self._columns_from_rows(
            cols, lanes, lambda uniq, room: lanes.index_select(0, uniq), delayed)

    @torch.no_grad()
    def column_magnitudes(self, field, addresses, delayed=None, *, reduce_lanes=False):
        """Detached per-stream magnitude ``[nInput, B]`` of every column without materializing dense ``column_lanes``."""
        f = field.detach()
        S, B, L, _ = f.shape
        rows_tbl, entries_tbl, complete_tbl = self._symbol_members(f.device)
        room = int(rows_tbl.shape[0])
        out = f.new_zeros(self.nInput, B)
        covered = (self.__dict__['_symbol_covered']
                   if torch.compiler.is_compiling() and '_symbol_covered' in self.__dict__
                   else self.symbol_table.covered)
        if not covered:
            if S:
                f_red = NotLayer.difference(f) if reduce_lanes else f
                f_mag = f_red.abs().reshape(S, B, -1).sum(-1)
                addr = addresses.to(f.device)
                if addr.ndim == 1:
                    addr = addr[:, None].expand(-1, B)
                ids = addr[:S].T
                seats = torch.arange(S, device=ids.device).expand_as(ids)
                inverse = ids.new_full((B, room + 1), -1).scatter_reduce(
                    1, torch.where((ids >= 0) & (ids < room), ids, room), seats, 'amax')[:, :room]
                pages = torch.arange(B, device=f.device)[:, None]
                row_mag = (f_mag.T[pages, inverse.clamp_min(0)] * (inverse >= 0).to(f_mag)).T
                out[:room] = row_mag.index_select(0, rows_tbl[:, 0].clamp_min(0)) * complete_tbl[:, None].to(out)
        else:
            made = complete_tbl.nonzero().flatten()
            for lo in range(0, made.shape[0], 256):
                chunk = made[lo:lo + 256]
                vals = self.column_lanes_at(chunk, f, addresses, None)
                v = NotLayer.difference(vals) if reduce_lanes else vals
                out[chunk] = v.abs().reshape(chunk.shape[0], B, -1).sum(-1)
        out[room] = float(L)
        if self.__dict__.get('_delayed_columns') and delayed is not None:
            d = delayed.detach().to(f)
            d_red = NotLayer.difference(d) if reduce_lanes else d
            d_mag = d_red.abs().reshape(d.shape[0], B, -1).sum(-1) * float(L)
            out[room + 1:room + 1 + d.shape[0]] = d_mag
        return out

    def column_of_thing(self, thing):
        """The column of ``thing`` (``None``: the bias; ``('delayed', r)``:
        the concept of row ``r`` one step back)."""
        if thing is None:
            return self._room
        if thing[0] == 'sym' and 0 <= int(thing[1]) < self._room:
            return int(thing[1])
        if thing[0] == 'delayed':
            return self.delayed_column(thing[1])
        raise ValueError(f'{thing!r} is no thing of this store')

    def thing_of_column(self, column):
        """The thing that ``column`` reads, ``None`` for the bias."""
        delayed = self.delayed_of_column(column)
        if delayed is not None:
            return ('delayed', delayed)
        return None if int(column) == self._room else ('sym', int(column))

    def bias_column(self):
        return self._room

    def thing_rows(self, thing):
        """The store rows a symbol's Pi reads, its principal (its own row)
        first, read off the Pi (:meth:`Symbols.SymbolTable.member_rows`); a
        member whose row is not made is left out."""
        if thing is None or thing[0] != 'sym':
            # A concept one step back is no symbol: it holds no concept now.
            return ()
        table = self.symbol_table
        return tuple(row for row in table.member_rows(int(thing[1])) if table.is_made(row))

    def column_rows(self, column):
        """:meth:`thing_rows` of the thing ``column`` reads."""
        return self.thing_rows(self.thing_of_column(column))

    def _thing_spec(self, position):
        """``(thing, member rows, complete)`` of a column: ``complete`` is
        false where a member of a symbol has no row."""
        key = (id(self.symbol_table), self.symbol_table.revision,
               self._tensor_rows, len(self._tensor_rows),
               getattr(self, '_record_revision', 0), self._room)
        cache = self.__dict__.get('_thing_specs')
        if cache is None or cache[0] != key:
            cache = self.__dict__['_thing_specs'] = (key, {})
        found = cache[1].get(position)
        if found is None:
            thing = self.thing_of_column(position)
            rows = self.thing_rows(thing)
            complete = thing is None or (thing[0] == 'sym' and
                                         len(rows) == len(self.symbol_table.member_rows(thing[1])) > 0)
            # The Pi's entry of the symbol on each member: its weight.
            entries = (() if thing is None or thing[0] != 'sym'
                       else tuple(self.symbol_table.entries_on(thing[1], rows)))
            found = cache[1][position] = (thing, rows, complete, entries)
        return found

    def inventory_indices(self, size, device):
        """Structural addresses of the complete bound inventory, without its weights."""
        held = self.__dict__.get('_inventory_indices')
        if torch.compiler.is_compiling() and held is not None:
            return held[4]
        parent_rows, _ = self._indices(device)
        stamp = (self.symbol_table.revision, len(self._tensor_rows),
                 getattr(self, '_record_revision', 0), self._room, size)
        if (held is not None and held[0] is parent_rows and held[1] is self.symbol_table
                and held[2] is self._tensor_rows and held[3] == stamp):
            return held[4]
        with torch.no_grad():
            view = self.bind(range(size))
            targets, columns = view._indices(device)
            # The view's addresses share one storage; a compiled loop takes
            # no two inputs that alias, so each is held apart.
            result = tuple(t.to(device).clone() for t in (
                view._inventory_edges, targets, columns, view._thing_seats, view._thing_complete))
        self.__dict__['_inventory_indices'] = parent_rows, self.symbol_table, self._tensor_rows, stamp, result
        self.__dict__['_inventory_entries'] = result[0], view._thing_entries.to(device)
        self.__dict__.pop('_spread_indices', None)
        self.__dict__.pop('_definition_depth', None)
        return result

    def spread_indices(self, size, device):
        """The sparse inventory addresses for expectation, shared across its looks."""
        cached = self.__dict__.get('_spread_indices')
        if torch.compiler.is_compiling() and cached is not None:
            return cached[1]
        topology = self.inventory_indices(size, device)
        if cached is None or cached[0] is not topology[0]:
            edges, rows, sources, seats, complete = topology
            count = seats.shape[0]
            flat = ((seats >= 0) & complete[:, None]).reshape(-1).nonzero().flatten()
            width = seats.shape[1]
            columns = torch.div(flat, width, rounding_mode='floor')
            members = flat % width
            live = F.pad(complete, (0, 1))[sources].nonzero().flatten()
            result = (count, size + columns, seats[columns, members], edges.index_select(0, live),
                      rows.index_select(0, live), size + sources.index_select(0, live),
                      self._inventory_entries[1][columns, members])
            cached = self.__dict__['_spread_indices'] = topology[0], result
        return cached[1]

    def priority_spread(self, inventory_rows, seat_priority, size):
        """``|W| @ thing priority`` at the seats of each column of
        ``inventory_rows`` (``[S, N]``, ``-1`` for none), as
        :meth:`bind` of that column followed by :func:`thing_priorities`
        and ``forward_linear_abs`` would give it: a thing's priority is its
        member seats' greatest, nothing where its principal is not seated,
        and an entry reads only where its row is seated (a repeated row at
        its last seat). Read off the bound inventory of ``size`` rows
        (:meth:`inventory_indices`) by tensor operations alone."""
        S, N = seat_priority.shape
        compiling = torch.compiler.is_compiling()
        if (not self._thing_columns or self.values is None
                or not (self.values.numel() if compiling else self.nnz)):
            return seat_priority.new_zeros(S, N)
        device = seat_priority.device
        edges, rows, columns, members, complete = self.inventory_indices(size, device)
        addresses = inventory_rows.to(device)
        if addresses.ndim == 1:
            addresses = addresses[:, None].expand(-1, N)
        # Each row's seat in each column; row ``size`` stands for none.
        valid = (addresses >= 0) & (addresses < size)
        seats = torch.arange(S, device=device)[:, None].expand(-1, N)
        seat_of_row = addresses.new_full((size + 1, N), -1).scatter_reduce(
            0, torch.where(valid, addresses, size), torch.where(valid, seats, -1), reduce='amax')
        T, K = members.shape
        member_seats = seat_of_row.index_select(
            0, torch.where(members >= 0, members, size).reshape(-1)).reshape(T, K, N)
        padded = torch.cat((seat_priority, seat_priority.new_zeros(1, N)))
        read = padded.gather(0, torch.where(member_seats >= 0, member_seats, S).reshape(T * K, N))
        # A thing is read where it is whole and its principal is seated;
        # the last column (the bias, or a concept one step back) reads none.
        seated = complete[:, None] & (member_seats[:, 0] >= 0)
        pole = torch.cat((read.reshape(T, K, N).amax(1) * seated.to(read), read.new_zeros(1, N)))
        entry_seats = seat_of_row.index_select(0, rows)
        weight = self.values.to(device).index_select(0, edges).abs().to(pole)
        contrib = weight[:, None] * pole.index_select(0, columns) * (entry_seats >= 0).to(pole)
        return seat_priority.new_zeros(S + 1, N).scatter_add(
            0, torch.where(entry_seats >= 0, entry_seats, S), contrib)[:S]


    def bind(self, inventory_rows):
        """A differentiable view of the entries whose rows are seated in
        ``inventory_rows``, over the symbols they read.

        The view's rows are the seats; its columns are the symbols read
        (``view._things``) and the bias, last. ``view._thing_seats``
        (``[T, K]``, ``-1`` for none) gives the seats of each symbol's
        member concepts. An entry whose symbol has a member that is not
        seated is missing: it contributes no evidence, as a source outside
        the field.
        """
        if not self._thing_columns:
            return SparseLayer.bind(self, inventory_rows)
        device = self._device()
        if torch.is_tensor(inventory_rows) and not self._rows:
            # An empty definition matrix only needs the shape of the field.
            addresses = ()
            size = inventory_rows.numel()
        elif isinstance(inventory_rows, range) or (
                isinstance(inventory_rows, (list, tuple)) and all(type(row) is int for row in inventory_rows)):
            addresses = inventory_rows
            size = len(addresses)
        else:
            addresses = torch.as_tensor(inventory_rows).reshape(-1).tolist()
            size = len(addresses)
        lookup = {}
        for seat, row in enumerate(addresses):
            if 0 <= row < self.nOutput:
                lookup[row] = seat
        rows_host = self._rows
        selected = [i for i, row in enumerate(rows_host) if row in lookup]
        if self.__dict__.get('_delayed_columns'):
            # An entry on a concept one step back reads no seat of the
            # field; it is read apart (:meth:`delayed_entries`).
            selected = [i for i in selected if self._cols[i] <= self._room]
        slots, specs = {}, []
        for i in selected:
            position = self._cols[i]
            if position not in slots and position != self._room:
                slots[position] = len(specs)
                specs.append(self._thing_spec(position))
        T = len(specs)
        view = SparseLayer(T + 1, size, nonlinear=False, device=device)
        members = max([1] + [len(rows) for _, rows, _, _ in specs])
        seats, entries = [], []
        complete = []
        for _, rows, whole, held in specs:
            seated = [lookup.get(row, -1) for row in rows]
            seats.extend(seated)
            seats.extend([-1] * (members - len(seated)))
            entries.extend(held or [-1] * len(rows))
            entries.extend([-1] * (members - len(rows)))
            # A symbol is read where its principal is seated; a concept it
            # covers that is not seated reads nothing, raised to its weight.
            complete.append(whole and bool(seated) and seated[0] >= 0)
        host_rows, host_cols, missing = [], [], []
        for i in selected:
            slot = slots.get(self._cols[i], T)
            host_rows.append(lookup[rows_host[i]])
            host_cols.append(slot)
            missing.append(slot < T and not complete[slot])
        # The structural writer already has these addresses. Transfer its
        # columns together and let the bound view refer to their storage.
        count = len(selected)
        addresses = torch.tensor(selected + host_rows + host_cols + seats, dtype=torch.long, device=device)
        selected_t, rows_t, cols_t, member_seats = addresses.split((count, count, count, len(seats)))
        flags = torch.tensor(missing + complete, dtype=torch.bool, device=device)
        view._rows, view._cols = host_rows, host_cols
        view._index = {(row, col): i for i, (row, col) in enumerate(zip(host_rows, host_cols))}
        view._dev_cache = (rows_t.device, rows_t, cols_t)
        if self.values is not None:
            object.__setattr__(view, 'values', self.values.index_select(0, selected_t))
            view.contrary_adjustments = self.contrary_adjustments.index_select(0, selected_t)
        view._inventory_edges = selected_t
        view._missing_sources, view._thing_complete = flags.split((count, T))
        view._thing_columns = True
        view._things = [thing for thing, _, _, _ in specs]
        view._thing_seats = member_seats.view(T, members)
        # The Pi's entry of each symbol on each member (``-1``: none), whose
        # weight is the member's exponent in the symbol's product.
        view._thing_entries = torch.tensor(entries, dtype=torch.long, device=device).view(T, members)
        view._symbol_table = self.symbol_table
        view._has_member_seats = any(seat >= 0 for seat in seats)
        return view

    def seated_symbols(self, inventory_rows):
        """A view of the symbols whose principal's row is seated in
        ``inventory_rows`` (symbol ``r`` is row ``r``'s), whether or not an
        entry reads them, for the symbols' publication
        (:func:`thing_lanes`): ``_things``, ``_thing_seats``,
        ``_thing_entries``, ``_thing_complete`` as :meth:`bind` gives them."""
        import types
        device = self._device()
        addresses = torch.as_tensor(inventory_rows).reshape(-1).tolist()
        lookup = {}
        for seat, row in enumerate(addresses):
            if 0 <= row < self.nOutput:
                lookup.setdefault(row, seat)
        specs = [self._thing_spec(self.column_of_thing(('sym', symbol)))
                 for symbol in self.symbol_table.made() if symbol in lookup and symbol < self._room]
        members = max([1] + [len(rows) for _, rows, _, _ in specs])
        seats, entries, complete = [], [], []
        for _, rows, whole, held in specs:
            seated = [lookup.get(row, -1) for row in rows]
            seats.extend(seated + [-1] * (members - len(seated)))
            entries.extend(list(held or [-1] * len(rows)) + [-1] * (members - len(rows)))
            complete.append(whole and bool(seated) and seated[0] >= 0)
        T = len(specs)
        return types.SimpleNamespace(
            _things=[thing for thing, _, _, _ in specs],
            _thing_seats=torch.tensor(seats, dtype=torch.long, device=device).view(T, members),
            _thing_entries=torch.tensor(entries, dtype=torch.long, device=device).view(T, members),
            _thing_complete=torch.tensor(complete, dtype=torch.bool, device=device),
            _symbol_table=self.symbol_table)

    def forward(self, values):
        """Every concept's signed value from the values ``[nInput, ...]`` of
        the things (each for less against), by :func:`sigma_fold`."""
        return sigma_read(self, values)

    def reverse(self, request):
        """The request ``[nOutput, ..., 2]`` carried to the things' lanes
        through each entry's sign (:func:`sigma_transpose`)."""
        return sigma_transpose(self, request)

    def parts_extras(self):
        """Checkpoint the row-aligned discovery state."""
        return dict(version=7, buffers={name: value.detach().cpu().clone()
                                        for name, value in self.named_buffers(recurse=False)})

    def load_parts_extras(self, saved, *, old_size=None):
        if saved is None:
            return
        if any(blob.get('locations') for blob in saved.get('matrices', {}).values()):
            raise ValueError('positional concept definitions predate item 9b; re-teach exact conjunctions as native fused percepts')
        if saved.get('version') not in (1, 2, 3, 4, 5, 6, 7):
            raise ValueError('unsupported conceptual parts checkpoint')
        if saved.get('matrices', {}).get('conjunctive', {}).get('rows'):
            raise ValueError('conjunctive concept definitions over order zero are gone; '
                             'a conjunction of percepts is a basic percept nominated by MTM')
        for name, value in saved['buffers'].items():
            if name not in self._buffers:
                continue  # Pre-familiar checkpoints may carry retired pool state.
            target = getattr(self, name)
            if target.shape == value.shape:
                target.copy_(value.to(target))
            elif old_size is not None and value.ndim == 1 and len(value) == old_size:
                target[:old_size].copy_(value.to(target))
            else:
                raise ValueError(f'conceptual buffer shape mismatch: {name}')

    # -- discrete relation store: the ordered role-tagged relation records.
    # Row keys are GLOBAL concept ids; the local tensor row of a key is a
    # separate capacity-bounded allocation. --------------------------------

    def ensure_row_key(self, key):
        """Register ``key`` in the record store (empty record list)."""
        self._constituents.setdefault(int(key), [])


    def constituents(self, key):
        """The ordered ``[(role, ref), ...]`` records of ``key`` (copy)."""
        return list(self._constituents.get(int(key), ()))

    def iter_constituents(self, key):
        """Read records without copying an unbounded list at a query boundary.

        Consumers must bound their iteration and own any retained snapshot.
        This iterator supplies no new record or tensor row.
        """
        return iter(self._constituents.get(int(key), ()))

    def constituent_count(self, key):
        """Constant-time record count for bounded readers; no list materialization."""
        return len(self._constituents.get(int(key), ()))

    def add_constituent(self, key, role, ref):
        """Append a role-tagged constituent record; idempotent per record."""
        recs = self._constituents.setdefault(int(key), [])
        if (role, ref) not in recs:
            recs.append((role, ref))
            self._record_revision = getattr(self, '_record_revision', 0) + 1

    def remove_constituent(self, key, role, ref):
        """Discard one role-tagged record (silent when absent)."""
        recs = self._constituents.get(int(key))
        if recs is not None and (role, ref) in recs:
            recs.remove((role, ref))
            self._record_revision = getattr(self, '_record_revision', 0) + 1

    def set_role_constituents(self, key, role, refs):
        """Replace ALL of ``role``'s records for ``key`` (other roles kept)."""
        recs = self._constituents.setdefault(int(key), [])
        kept = [(r, x) for (r, x) in recs if r != role]
        self._constituents[int(key)] = kept + [(role, x) for x in refs]
        self._record_revision = getattr(self, '_record_revision', 0) + 1

    def clear_constituents(self, key):
        """Empty ``key``'s records but KEEP the key registered."""
        self._constituents[int(key)] = []
        self._record_revision = getattr(self, '_record_revision', 0) + 1

    def count_role(self, key, role):
        """Number of ``role``-tagged records on ``key``."""
        return sum(1 for (r, _x) in self._constituents.get(int(key), ())
                   if r == role)

    def row_is_identity(self, key):
        """Exactly one part-role + one whole-role record: the 1:1 tie."""
        return (self.count_role(key, "part") == 1
                and self.count_role(key, "whole") == 1)

    def embed_pair(self, key, whole_ref, part_ref, weight=1.0):
        """EXACT embedding of the ordered pair, sec-4c storage order
        ``[whole, part]`` (whole first). Records the ordered constituents;
        the weighted role-tagged COO edges are written by the population
        pass (P2 wires them here once the symbol columns split by role)."""
        self.ensure_row_key(key)
        self.add_constituent(key, "whole", whole_ref)
        self.add_constituent(key, "part", part_ref)
        return int(key)

    def discretize_row(self, key):
        """The ``(whole_ref, part_ref)`` pair when ``key`` holds EXACTLY one
        whole-role and one part-role record; ``None`` otherwise (the discrete
        reading is defined only on the binary-ordered subset)."""
        if not self.row_is_identity(key):
            return None
        recs = self._constituents.get(int(key), ())
        whole = next(x for (r, x) in recs if r == "whole")
        part = next(x for (r, x) in recs if r == "part")
        return whole, part

    def assign_row(self, key, capacity=None, base=0, *, seat=None):
        """First-seen GLOBAL tensor row of ``key`` within the row region
        starting at ``base``; ``None`` when that region is full. ``capacity``
        bounds the region (defaults to the rows past ``base``). Namespaced
        tuple keys pass through; plain keys coerce to int (back-compat)."""
        k = key if isinstance(key, tuple) else int(key)
        r = self._tensor_rows.get(k)
        if r is None:
            b = int(base)
            cap = int(self.nOutput - b if capacity is None else capacity)
            nxt = int(self._row_next.get(b, 0))
            if seat is None:
                while nxt < cap and b + nxt in self._tensor_row_keys:
                    nxt += 1
                if nxt >= cap:
                    return None
                r = b + nxt
            else:
                r = int(seat)
                if not b + nxt <= r < b + cap or r in self._tensor_row_keys:
                    raise ValueError('nominated concept seat is unavailable')
            self._row_next[b] = r - b + 1
            self._hold_row(k, r)
        return int(r)

    def _hold_row(self, key, row):
        """Record ``row`` under ``key`` in the row map and, where the
        store's columns are things, make the row's symbol with it: symbol
        ``row``, a pass-through of that row at one, named by the concept of
        a ``('concept', id)`` key (a ladder's rung and a tied concept name
        none)."""
        self._tensor_rows[key] = row
        self._tensor_row_keys[row] = key
        if self._thing_columns and 0 <= row < self.symbol_table.capacity:
            named = isinstance(key, tuple) and key[0] == 'concept'
            self.symbol_table.principal(row, key[1] if named else -1)

    def symbol_rows(self):
        """Each row the store holds with the concept it names, ``{row:
        concept}`` (``-1``: a ladder's rung, a tied concept), the rows the
        symbol table makes its symbols from."""
        return {row: (key[1] if isinstance(key, tuple) and key[0] == 'concept' else -1)
                for row, key in self._tensor_row_keys.items()}

    def row_of(self, key):
        """The GLOBAL tensor row of ``key`` (plain or namespaced tuple), or
        ``None`` if unallocated."""
        k = key if isinstance(key, tuple) else int(key)
        return self._tensor_rows.get(k)

    def concept_rows(self, ids):
        """Resolve a tensor of concept names in the occupied inventory."""
        # Admission appends assignments. Checkpoint restore replaces the map.
        cached = self.__dict__.get('_concept_row_lookup')
        if torch.compiler.is_compiling() and cached is not None:
            names, seats = cached[3:]
            if names.device != ids.device:
                names, seats = names.to(ids.device), seats.to(ids.device)
        else:
            rows = self._tensor_rows
            rev = getattr(self, '_record_revision', 0)
            if (cached is None or cached[0] is not rows or cached[1] != len(rows)
                    or cached[2] != rev or cached[3].device != ids.device):
                ordered = sorted((key[1], row) for key, row in rows.items()
                                 if isinstance(key, tuple) and key[:1] == ('concept',))
                # The extra row absorbs absent names, including an empty inventory.
                table = ids.new_tensor(ordered + [(-1, -1)], dtype=torch.long)
                cached = rows, len(rows), rev, table[:, 0].contiguous(), table[:, 1].contiguous()
                self.__dict__['_concept_row_lookup'] = cached
            names, seats = cached[3:]
        at = torch.searchsorted(names[:-1], ids.contiguous())
        return torch.where((ids >= 0) & (names[at] == ids), seats[at], -1)


def thing_lanes(view, seat_values):
    """The two lanes of each symbol of a bound ``view``, ``[T, N, 2]``, from
    the seats' lanes ``seat_values`` (``[S, N, 2]``): the product of its
    members' lanes on each lane, each raised to its weight in the symbols'
    Pi (one at a principal; with every weight at one the plain product, the
    same fold as a basic percept's over its parts). A symbol of one member
    is a gather of that member's lanes. A symbol that cannot be read is
    nothing.
    """
    seats = view._thing_seats
    T, K = seats.shape
    S, N = seat_values.shape[:2]
    if not T:
        return seat_values.new_zeros(0, N, 2)
    table = getattr(view, '_symbol_table', None)
    if table is not None and table.covered:
        # The Pi read by its weights: each member's lanes raised to its
        # weight (a member not seated reads nothing, so it contributes
        # nothing at weight zero), then their product.
        entries = view._thing_entries.to(seat_values.device)
        weights = table.weights().to(seat_values)
        power = torch.where(entries >= 0, weights[entries.clamp_min(0)], weights.new_ones(()))
        padded = torch.cat((seat_values, seat_values.new_zeros(1, N, 2)))
        index = torch.where(seats >= 0, seats, S).reshape(-1)
        operands = padded.index_select(0, index).reshape(T, K, N, 2)
        operands = table.pi.operands(operands, entries)
        operands = torch.where(((entries >= 0) | (seats >= 0))[:, :, None, None], operands, 1.)
        lanes = operands.pow(power[:, :, None, None]).prod(1)
    elif K == 1:
        lanes = seat_values.index_select(0, seats[:, 0].clamp_min(0))
    else:
        padded = torch.cat((seat_values, seat_values.new_ones(1, N, 2)))
        index = torch.where(seats >= 0, seats, S).reshape(-1)
        lanes = padded.index_select(0, index).reshape(T, K, N, 2).prod(1)
    return lanes * view._thing_complete[:, None, None].to(lanes)


def thing_values(view, seat_values):
    """Each column of a bound ``view``, ``[T + 1, N]``: each symbol's for
    less against from its two lanes (:func:`thing_lanes`), and the bias's,
    one (:meth:`NotLayer.difference`); each entry reads its column by its signed
    weight (:func:`sigma_read`)."""
    lanes = thing_lanes(view, seat_values)
    bias = lanes.new_zeros(1, lanes.shape[1], 2)
    bias[..., 0] = 1.
    return NotLayer.difference(torch.cat((lanes, bias)))


def _entry_range(matrix, start, end, device):
    """The positions of ``matrix``'s entries on rows ``start:end`` that
    are read: a source of the field (not missing)."""
    rows, cols = matrix._indices(device)
    keep = (rows >= int(start)) & (rows < int(end))
    missing = getattr(matrix, '_missing_sources', None)
    if missing is not None and len(missing):
        keep &= ~missing.to(device)
    return keep.nonzero().flatten(), rows, cols


def sigma_read(matrix, values, start=0, end=None):
    """The concepts ``start:end`` of a store or a bound view, signed,
    ``[end - start, N]``, from the values ``values`` ``[nInput, N]`` of its
    columns (each for less against): :func:`sigma_fold` over its entries,
    each by its signed weight, an entry outside the rows or whose source is missing read at nothing
    (by a mask, so the read has no size that depends on the data)."""
    end = matrix.nOutput if end is None else int(end)
    size = end - int(start)
    if matrix.values is None or not matrix.nnz or size <= 0:
        return values.new_zeros(max(size, 0), *values.shape[1:])
    rows, cols = matrix._indices(values.device)
    keep = (rows >= int(start)) & (rows < end)
    missing = getattr(matrix, '_missing_sources', None)
    if missing is not None and len(missing):
        keep = keep & ~missing.to(values.device)
    weight = matrix.values.to(values) * keep.to(values)
    return sigma_fold(weight, (rows - int(start)).clamp(0, size - 1), cols, values, size)


def _reader_weights(matrix):
    positive = matrix.values.detach()
    adjustment = getattr(matrix, 'contrary_adjustments', None)
    return signed_lanes(lane_coefficients(positive, 0. if adjustment is None else adjustment.detach()))


def _requested_inputs(request, routes):
    """Each connected input lane receives the greatest request it serves."""
    routes = routes.reshape(len(routes), *([1] * (request.ndim - 2)), 2, 2)
    return torch.where(routes > 0, request[..., None, :], 0.).amax(-1)


def sigma_transpose(matrix, request, *, observed=None, start=0, end=None):
    """The Sigma's transpose: a request on the concepts ``request``
    (``[nOutput, N, 2]``, two lanes each) carried to the columns,
    ``[nInput, N, 2]``. Each entry of weight not at nothing on rows
    ``start:end`` carries its concept's two lanes to its column through its
    weight's sign (:meth:`NotLayer.exchange`). With ``observed`` (``[nInput, N,
    2]``) each is the lesser of the request and what was observed; with
    none, a concept's request goes to its strongest entry alone (its
    case, the first written among equals). The greatest where several
    reach one column."""
    end = matrix.nOutput if end is None else int(end)
    result = request.new_zeros(matrix.nInput + 1, *request.shape[1:])
    if matrix.values is None or not matrix.nnz:
        return result[:matrix.nInput]
    rows, cols = matrix._indices(request.device)
    active = (rows >= int(start)) & (rows < end)
    missing = getattr(matrix, '_missing_sources', None)
    if missing is not None and len(missing):
        active = active & ~missing.to(request.device)
    weights = _reader_weights(matrix).to(request)
    live = active & weights.ne(0).any((-1, -2))
    safe_rows = rows.clamp(0, max(request.shape[0] - 1, 0))
    lanes = _requested_inputs(request.index_select(0, safe_rows), weights)
    if observed is not None:
        lanes = torch.minimum(lanes, observed.index_select(0, cols))
        chosen = live
    else:
        size = torch.where(live, weights.amax((-1, -2)), -1.)
        # Invalid requests share one discard bucket after the output rows.
        discard = matrix.nOutput
        buckets = (discard + 1,)
        row_target = torch.where(live, safe_rows, discard)
        strongest = size.new_full(buckets, -1.).scatter_reduce(
            0, row_target, size, reduce='amax', include_self=True)[:matrix.nOutput]
        first = torch.arange(len(rows), device=rows.device)
        top = live & (size == strongest.index_select(0, safe_rows))
        top_row = torch.where(top, safe_rows, discard)
        chosen_at = torch.full(buckets, len(rows), dtype=torch.long, device=rows.device)
        chosen_at = chosen_at.scatter_reduce(
            0, top_row, first, reduce='amin', include_self=True)[:matrix.nOutput]
        chosen = live & (chosen_at.index_select(0, safe_rows) == first)
    lanes = torch.where(chosen.reshape(-1, *([1] * (lanes.ndim - 1))), lanes, 0.)
    target_cols = torch.where(chosen, cols, matrix.nInput)
    index = target_cols.reshape(-1, *([1] * (lanes.ndim - 1))).expand_as(lanes)
    return result.scatter_reduce(0, index, lanes, reduce='amax', include_self=True)[:matrix.nInput]


def _member_requests(request, seats, routes):
    """Return each product request to the input lanes used by that member."""
    source = request[:, None].expand(-1, seats.shape[1], -1, -1)
    if routes is None:
        return source
    index = routes[:, :, None].expand_as(source)
    return torch.zeros_like(source).scatter_reduce(-1, index, source, reduce='amax', include_self=False)


def _member_routes(view):
    table = getattr(view, '_symbol_table', None)
    if table is not None and table.covered:
        return table.pi.member_routes(view._thing_entries)
    return None


def seat_lanes(view, things, size):
    """The lanes of a bound view's things (``[T, N, 2]``, or with the bias
    after them) carried to the seats, ``[size, N, 2]``: each symbol's two
    lanes reach the seats of the concepts it holds (the symbols' Pi read
    back), the greatest where several reach one seat."""
    seats = view._thing_seats
    if not view._has_member_seats:
        return things.new_zeros(size, *things.shape[1:])
    # Padded entries reduce to a discarded seat. They never share a tie
    # (or its derivative) with a real seat, even when all evidence is zero.
    source = _member_requests(things[:len(seats)], seats, _member_routes(view)).flatten(0, 1)
    target = torch.where(seats >= 0, seats, size).reshape(-1, *([1] * (source.ndim - 1)))
    result = things.new_zeros(size + 1, *things.shape[1:])
    return result.scatter_reduce(0, target.expand_as(source), source, reduce='amax', include_self=True)[:size]


def observed_case_closure(view, field, observed_things, higher):
    """The bounded reverse read for an observed, detached field, with fixed-size edges."""
    size, batch, extent, _ = field.shape
    if not size:
        return field.clone()
    if view.values is None or not view.nnz or not view._has_member_seats:
        return field.clamp_min(0)
    rows, cols = view._indices(field.device)
    seats = view._thing_seats
    # The final column is the bias. It has no member seat to receive a request.
    by_thing = torch.cat((seats, seats.new_full((1, seats.shape[1]), -1)))
    targets = by_thing.index_select(0, cols)
    routes = _member_routes(view)
    if routes is not None:
        bias = torch.arange(2, device=cols.device).expand(1, seats.shape[1], 2)
        routes = torch.cat((routes, bias)).index_select(0, cols)
    weights = _reader_weights(view).to(field)
    live = weights.ne(0).any((-1, -2)) & ~view._missing_sources
    targets = torch.where(live[:, None] & (targets >= 0), targets, size)
    source = observed_things.index_select(0, cols)
    result = field.reshape(size, batch * extent, 2)
    sink = result.new_zeros(1, batch * extent, 2)
    # Each simple path can visit either lane of each source row once. Returning
    # to the same row and lane cannot increase a min along that path. The
    # released reader also caps the number of descents at the inventory size.
    rounds = min(size, 2 * len(set(view._rows)) + 1)
    for _ in range(rounds):
        request = (result * higher[:, None, None]).index_select(0, rows)
        request = torch.minimum(_requested_inputs(request, weights), source)
        lanes = _member_requests(request, targets, routes).flatten(0, 1)
        index = targets.reshape(-1, 1, 1).expand_as(lanes)
        result = torch.cat((result.clamp_min(0), sink)).scatter_reduce(
            0, index, lanes, reduce='amax', include_self=True)[:size]
    return result.reshape_as(field)


def thing_priorities(view, seat_priority):
    """Each thing's priority from its seats', ``[T, N]``: the greatest of
    its members' (nothing for a thing that cannot be read)."""
    seats = view._thing_seats
    T, K = seats.shape
    S, N = seat_priority.shape
    if not T:
        return seat_priority.new_zeros(0, N)
    padded = torch.cat((seat_priority, seat_priority.new_zeros(1, N)))
    index = torch.where(seats >= 0, seats, S).reshape(-1)
    value = padded.index_select(0, index).reshape(T, K, N).amax(1)
    return value * view._thing_complete[:, None].to(value)


class ConceptAllocator:
    """Thin shared owner of GLOBAL concept structure for one ConceptualSpace
    (2026-07-02 two-phase/consolidation plan P1; v3 single-layer collapse,
    doc/plans/2026-07-02-iterated-symbolic-loop.md): id allocation, ramsified
    order derivation (bookkeeping only), raise/retire bookkeeping, the
    resolved-identity map, and the global idempotency caches. ALL concept
    records and tensor rows live on ONE shared store
    (``self.layer()``, a :class:`ConceptStore`); rows are
    permanent -- nothing migrates by order."""

    def __init__(self, layer_sizer=None, order_cap=None, *, member_capacity=8192, member_width=0, relation_capacity=8192):
        self.next_id = 1                 # 0 reserved
        self.reserved_word_symbols = set()  # names available to MTM, not concepts yet
        self.reclaimed_seats = 0         # capacity credits, never recycled handles
        self.concepts = {}               # the live concept ids, insertion-ordered; no stored order
        self.singletons = set()          # unit-set rows (min-support exempt)
        self.singleton_members = {}     # shared side and seat -> member, token, snapshot
        self.singleton_rows = {}        # evidence endpoints, including a minted member's origin
        self.retired = set()
        self.identity = {}               # cid -> (part, whole) 1:1 ties
        self.relate_idx = {}             # (part, whole) / ("raise", fs) -> cid
        self.word_forms = {}             # surface -> set of persistent concept ids
        self.operator_concepts = {}
        self.formal_arguments = {}       # declared argument -> ordinary higher-order concept
        self.brought = {}                # basic percept -> the order-zero concept its nomination brought
        self.order_from_row = None       # construction-owned physical block read
        self.order_blocks = None         # () -> the rows of each order, the store's Sigmas
        self.testimony_seen = {}         # object id -> first two distinct occurrences
        self.testimony_current = {}      # deduplication within this observation boundary
        from Memory import LTM1
        self.parts = LTM1(relation_capacity)  # LTM1 and the symbol taxonomy, one owner
        self.parts.allocate = self._allocate_part_symbol
        self.parts.handle_reserved = self._part_handle_reserved
        # Admitted witnesses require durable LTM1 evidence. A shared
        # side may be an occurrence/token outside the codebook, so the
        # relation capacity bounds this slab, not the symbol-vector inventory.
        # Each row holds one native concept vector; the slab never grows.
        capacity = 8192 if member_capacity is None else int(member_capacity)
        if capacity < 1:
            raise ValueError("equality witness capacity must be positive")
        self.singleton_values = torch.zeros(capacity, int(member_width))
        self.symbol_types = {}           # types of bank arguments, never edge kinds
        self.word_descriptions = {}      # native form definitions, keyed by word symbol
        self.individuals = set()         # native concept seats holding occurrence folds
        self.form_regions = {}          # native form -> native learned-region concept
        self._layers = {}                # {0: THE shared square layer}
        # A word's objects: the concepts that read it and that it reads.
        from Definitions import DefinitionIndex
        self.definitions = DefinitionIndex(self)
        self._layer_sizer = layer_sizer  # order -> (nInput, nOutput, device)
        self._order_cap = order_cap      # () -> max ramsified order S
        self.reference_order = None     # native occurrence/relation lookup, owned by CS

    def remember_singleton(self, right, member, token, value, *, replace=False):
        if right in self.singleton_members and not replace:
            return self.singleton_members[right]
        if right in self.singleton_members:
            # A forgotten equality can renew its witness in the same seat.
            snapshot = self.singleton_members[right][2]
        else:
            seat = len(self.singleton_members)
            if seat >= len(self.singleton_values):
                raise OverflowError('equality witnesses exceed the constructed relation capacity')
            snapshot = self.singleton_values[seat]
        if value.shape != snapshot.shape:
            raise ValueError('equality witness differs from the constructed concept width')
        snapshot.copy_(value.detach().to(snapshot))
        self.singleton_members[right] = (member, token, snapshot)
        return self.singleton_members[right]

    def layer(self, order=0):
        """THE shared store (every order gets the same object, a
        :class:`ConceptStore` holding one Sigma for each order). A square
        sizer (one input column more than rows, or with the unit delay one
        more than twice the rows) builds the square store over things, its
        order blocks from ``order_blocks``; no sizer keeps the host-sized
        1x1 record-container stub."""
        got = self._layers.get(0)
        if got is None:
            n_in, n_out, dev, roles = (self._layer_sizer(0)
                                       if self._layer_sizer
                                       else (1, 1, None, None))
            blocks = None if self.order_blocks is None else tuple(self.order_blocks())
            if roles is None and int(n_in) == int(n_out) + 1:
                got = ConceptStore.square(int(n_out), device=dev, blocks=blocks, field_width=getattr(self, "field_width", 0))
            elif roles is None and int(n_in) == 2 * int(n_out) + 1:
                # The unit delay (item 1.4): each row one step back as well.
                got = ConceptStore.square(int(n_out), device=dev, delayed=True, blocks=blocks, field_width=getattr(self, "field_width", 0))
            else:
                got = ConceptStore(max(1, int(n_in)), max(1, int(n_out)), device=dev)
            self._layers[0] = got
        return got

    def symbol_table(self):
        """The symbols above order zero (:class:`Symbols.SymbolTable`): the
        store's own, whose rows are its symbol columns."""
        return self.layer(0).symbol_table

    def _part_handle_reserved(self, cid):
        """An expired relation handle can still name an independent symbol."""
        if cid in self.reserved_word_symbols:
            return True
        if self.seated_order(cid) is not None or self.symbol_types.get(cid) or self.store_of(cid).constituents(cid):
            return True
        for layer in self._layers.values():
            if any(key == cid or isinstance(key, tuple) and key[-1] == cid for key in layer._tensor_rows):
                return True
        def names(ref):
            return ref == cid or ref in (('sym', cid), (self.parts.SYMBOL, cid))
        for key, value in self.relate_idx.items():
            if names(value):
                return True
            if key[0] == 'part-kind':
                if names(key[1]):
                    return True
            elif key[0] == 'raise':
                if any(names(ref) for ref in key[1]):
                    return True
            elif any(names(ref) for ref in key):
                return True
        return False

    def _allocate_part_symbol(self):
        if self.next_id >= self.parts.capacity:
            raise OverflowError('LTM2 symbol capacity exhausted before allocation')
        return self.new_concept()

    def new_concept(self):
        """Allocate a fresh global concept id (stable handle, no vector)."""
        cid = int(self.next_id)
        self.next_id = cid + 1
        self.concepts[cid] = None
        self.layer(0).ensure_row_key(cid)
        return cid

    def reserve_word_symbols(self, count):
        """Reserve names for MTM without installing any concept or tensor row."""
        end = self.next_id + count
        if count < 0 or end > self.parts.capacity:
            raise OverflowError('LTM2 symbol capacity exhausted before word reservation')
        names = tuple(range(self.next_id, end))
        self.reserved_word_symbols.update(names)
        self.next_id = end
        return names

    def claim_word_symbol(self, symbol):
        """Install the name selected by MTM's word pool in this sentence."""
        self.reserved_word_symbols.remove(symbol)
        return self.touch(symbol)

    def touch(self, cid):
        """Register an externally-supplied cid (first-touch, order 0)."""
        from Memory import NULL_CONCEPT
        cid = int(cid)
        if cid == NULL_CONCEPT:
            raise ValueError('the null-concept is outside the definition inventory')
        if cid not in self.concepts:
            self.concepts[cid] = None
            self.layer(0).ensure_row_key(cid)
        return cid

    def store_of(self, cid):
        """The layer currently holding ``cid``'s records."""
        return self.layer()

    def class_member(self, member, whole):
        """Read a class membership from tagged referents and their recorded
        orders: a class reads members of every order below its own."""
        from Memory import NULL_CONCEPT
        member, whole = self.parts.reference(member), self.parts.reference(whole)
        if (self.parts.SYMBOL, NULL_CONCEPT) in (member, whole):
            return False
        if member[0] != self.parts.SYMBOL or whole[0] != self.parts.SYMBOL:
            return True
        lower, upper = (self.seated_order(ref[1]) for ref in (member, whole))
        return lower is None or upper is None or lower < upper

    def seated_order(self, cid):
        """The physical block's order, or None before a concept has a row."""
        return None if cid is None or self.order_from_row is None else self.order_from_row(int(cid))

    def structural_pair(self, part, whole, edge):
        """Whether a Part row could supply a constituent when its positive lane is set."""
        return (part != whole and self.class_member(part, whole)
                and 'definition' not in self.parts.readings(edge,
                    lambda ref: self.symbol_types.get(ref[1], ()) if ref[0] == self.parts.SYMBOL else ()))

    def symbolic_part_edges(self):
        """The live symbolic (whole, member) edges in ascending whole order."""
        from Memory import SYMBOL
        edges = {(whole, ref[1]): -1
                 for whole, records in self.layer()._constituents.items()
                 for role, ref in records
                 if role == 'part' and isinstance(ref, tuple) and ref[0] == 'sym'}
        self.parts._index()
        for (part, whole), row in self.parts._pairs.items():
            key = (whole[1], part[1])
            if (part[0] == whole[0] == SYMBOL and key not in edges
                    and self.structural_pair(part, whole, row)):
                edges[key] = row
        # Typing and seating can change in place. Reuse device addresses only
        # while their actual projection agrees, and read truth from LTM1.
        entries = tuple((whole, member, edges[whole, member]) for whole, member in sorted(edges))
        table = getattr(self, '_symbolic_part_table', None)
        if table is None or table[0] != entries or table[1].device != self.parts.refs.device:
            indices = self.parts.refs.new_tensor(entries).reshape(-1, 3).T.contiguous()
            self._symbolic_part_table = table = (entries, indices)
        parents, children, evidence = table[1]
        if not entries:
            return parents, children
        live = (evidence < 0) | (self.parts.truth_plus[evidence.clamp_min(0)] > 0)
        positions = live.nonzero().flatten()
        return parents[positions], children[positions]

    def records(self, cid):
        from Memory import NULL_CONCEPT
        if cid == NULL_CONCEPT:
            return []
        raw = self.store_of(cid).constituents(cid)
        def structural(part, whole):
            # A reflexive Part proposition does not create a constituent.
            # Keep its evidence in LTM1 without defining a recursive member.
            # The physical owner is shared, but a name is not a taxonomic
            # parent and a word's objects are not its composing constituents.
            # An unasserted or negative-only Part row records a proposition,
            # not a member of the whole's implicit definition.
            member, parent = self.parts.reference(part), self.parts.reference(whole)
            edge = self.parts.find(part, whole)
            # These records establish order and construction, before a seat
            # can have a radius; they are not an authority read.
            return self.structural_pair(member, parent, edge) and bool(self.parts.truth_plus[edge] > 0)
        from Memory import SYMBOL, OCCURRENCE, RELATION
        tags = {SYMBOL: 'sym', OCCURRENCE: 'occ', RELATION: 'rel'}
        return list(dict.fromkeys((*raw,
                *(('part', (tags[kind], part)) for kind, part in self.parts.parts((SYMBOL, cid))
                  if structural((kind, part), cid)),
                *(('whole', ('sym', whole)) for whole in self.parts.wholes(cid)
                  if structural(cid, whole)))))

    def refs(self, cid, role):
        """``role``-tagged refs of ``cid`` in record (insertion) order."""
        return [x for (r, x) in self.records(cid) if r == role]

    def cap(self):
        return int(self._order_cap()) if self._order_cap else 0

    def _part_order(self, cid, seen):
        """An implicit definition is one order above its referenced members."""
        from Memory import OCCURRENCE, RELATION
        subs, percept = [], False
        # A word's native form is its definition. A chain may reference the
        # same bare word as an operand; that semantic relation is not an
        # additional boundary-pair constituent of the word's form.
        refs = ([ref for role, ref in self.store_of(cid).constituents(cid) if role == 'part']
                if 'word' in self.symbol_types.get(cid, ()) else self.refs(cid, 'part'))
        for ref in refs:
            if isinstance(ref, tuple) and len(ref) == 2 and ref[0] in ('sym', 'occ', 'rel'):
                if ref[0] == 'sym':
                    order = self.order_of(ref[1], seen)
                else:
                    reference = (OCCURRENCE if ref[0] == 'occ' else RELATION, ref[1])
                    order = -1 if self.reference_order is None else self.reference_order(reference, seen)
                subs.append(order)
            else:
                percept = True
        if subs:
            return (-1 if min(subs) < 0 else 1 + max(subs)), True
        return (0 if percept else -1), False

    def order_of(self, cid, _seen=None):
        """A witnessed order, or -1 when neither record nor definition exists."""
        from Memory import NULL_CONCEPT
        cid = int(cid)
        if cid == NULL_CONCEPT:
            raise ValueError('the null-concept has no order')
        if cid <= 0:
            return -1  # Padding and unavailable references have no witness.
        seated = self.seated_order(cid)
        if seated is not None:
            return seated
        _seen = set() if _seen is None else set(_seen)
        if cid in _seen:
            return -1  # A cycle supplies no finite order witness.
        _seen.add(cid)
        order, structural = self._part_order(cid, _seen)
        if structural or order >= 0:
            return order
        # A concept a percept brought is of order zero.
        if self.layer().row_of(('concept', cid)) in self.brought.values():
            return 0
        return 0 if cid in self.identity else -1

    def settle(self, cid):
        """Re-derive ``cid``'s order (BOOKKEEPING ONLY, v3: records and rows
        are permanent in the single shared layer -- no migration)."""
        from Memory import NULL_CONCEPT
        if cid == NULL_CONCEPT:
            return None
        cid = self.touch(cid)
        expected, structural = self._part_order(cid, {cid})
        seated = self.seated_order(cid)
        if structural and seated is not None and seated != expected:
            raise ValueError('recorded concept order disagrees with its parts')
        new = self.order_of(cid)
        return new

    def add(self, cid, role, ref):
        cid = self.touch(cid)
        if role in ('part', 'whole') and isinstance(ref, tuple) and ref[0] == 'sym':
            part, whole = (int(ref[1]), cid) if role == 'part' else (cid, int(ref[1]))
            self.parts.add(part, whole, truth_plus=1.)
        else:
            self.store_of(cid).add_constituent(cid, role, ref)
        self.settle(cid)

    def remove(self, cid, role, ref):
        cid = self.touch(cid)
        if role in ('part', 'whole') and isinstance(ref, tuple) and ref[0] == 'sym':
            part, whole = (int(ref[1]), cid) if role == 'part' else (cid, int(ref[1]))
            self.parts.remove(part, whole)
        else:
            self.store_of(cid).remove_constituent(cid, role, ref)
        self.settle(cid)

    def set_role(self, cid, role, refs):
        cid = self.touch(cid)
        for ref in tuple(self.refs(cid, role)):
            self.remove(cid, role, ref)
        for ref in refs:
            self.add(cid, role, ref)
        self.settle(cid)

    def clear(self, cid):
        cid = self.touch(cid)
        self.store_of(cid).clear_constituents(cid)
        self.parts.remove_symbol(cid)
        self.settle(cid)


class MeronymicFoldAdapter(Layer):
    """Membership-native adapter for a meronymic sigma/pi slot
    (MeronomyPlan Stage 9 cutover; MeronomySpec §2, §4).

    The PS/WS wire carries membership directly: ``m in [0, 1]``. Sigma
    and pi therefore consume and return membership coordinates without a
    signed evaluation chart. The learned unary fold is invertible with a
    closed-form bounded-domain inverse; the M-to-1 union used to
    assemble a word is intentionally not invertible and is reversed from
    retained constituent and fold-provenance records.

    At near-identity init the membership kernel is approximately the
    identity on memberships (bounded shear/curve coefficients are near 0), so the adapter
    starts close to a pass-through: cutover begins from a benign
    operating point and training shapes the fold from there.

    ``kind``: ``'sigma'`` (PS slot — synthesis/whole-maker) or ``'pi'``
    (WS slot — analysis/part-maker). ``binary=`` is accepted for
    call-surface parity with the legacy folds and ignored (operand
    selection belongs to the binary ``blocks=2`` form, not the unary
    slot). Non-meronymic consumers keep the odds-kernel layers (plan §4
    item 4 — those operators are NOT legacy; only this slot rebinds).

    **Butterfly mode.** ``butterfly=True`` composes gather-free 2x2
    monotone coupling nodes across one vector's feature lanes; leading batch
    and word/location axes never mix. Each node uses two bounded extensive
    shears around an endpoint-fixing diagonal curve. Sigma runs that flow;
    pi is its complement conjugate. Every constituent map preserves
    ``[0,1]``, fixes 0 and 1, is order-preserving, and has a closed-form
    reverse. The coefficient budget splits ``log(d_max)`` across levels, so
    inverse gain remains bounded end-to-end. This replaces the former
    log-power LDU, whose values were finite but whose cross-derivatives
    diverged near a membership corner when an exponent lay between 0 and 1.
    Near-identity raw initialization still yields taps near 0.0025 with useful
    gradients. ``gate`` is not honoured in butterfly mode (same contract as
    the legacy cascade).

    Repeated extensive/contractive application can still migrate sigma/pi
    toward a lattice corner; that semantic pressure is tested and is distinct
    from a one-step numerical singularity. If the geometry proves too
    restrictive, the contingency remains an explicit part-whole tree over
    code atoms rather than weakening the range or invertibility contracts.
    """
    invertible = True
    # Legacy slot-surface attributes: consumers of the slot layers read
    # these (e.g. the WS parallel-fold dispatch reads ``fold.N`` to
    # match the construction-time flat total; ``butterfly`` is probed
    # with getattr). In unary mode the adapter is a per-slot membership
    # fold and carries the legacy total for dispatch only; in butterfly
    # mode the cascade is real and ``butterfly`` flips True per
    # instance.
    butterfly = False
    nonlinear = False
    monotonic = True

    def __init__(self, kind, nInput, nOutput, stable=True, ergodic=False,
                 naive=False, legacy_N=None, butterfly=False, d_max=None):
        super().__init__(nInput, nOutput)
        if kind not in ('sigma', 'pi'):
            raise ValueError(
                f"MeronymicFoldAdapter: kind must be 'sigma' or 'pi'; "
                f"got {kind!r}")
        self.kind = kind
        self.N = int(legacy_N) if legacy_N is not None else int(nInput)
        self.butterfly = bool(butterfly)
        if self.butterfly:
            # PER-VECTOR cascade (Alec 2026-07-07: mereological order-raising
            # raises EACH vector's order over its own features independently
            # -- it never mixes across word slots). The cascade is therefore
            # sized at ``nInput`` (one vector's width), NOT the legacy
            # whole-slab total ``legacy_N`` -- sizing at N*D made every
            # per-word call pad one D-vector up to the slab width and fold
            # mostly zeros (the O(N^2) serial-loop wall), and mis-pinned the
            # pad-identity mask when the per-vector flatten landed data in
            # lanes < D but the mask only pinned lanes >= legacy_N (leaked
            # mass broke the exact roundtrip). ``legacy_N`` is retained on
            # ``self.N`` for callers' bookkeeping only.
            _vec_width = int(nInput)
            M = 1
            while M < max(2, _vec_width):
                M *= 2
            self.M_total = M
            self.n_levels = int(math.log2(M))
            self.d_max = float(d_max) if d_max is not None \
                else float(meronomy_d_max_stable())
            pair_count = M // 2
            # SQUARE reparam (tap = raw², d = 1 + raw_d²), NOT the
            # unary kernel's softplus: softplus locks the gradient
            # scale to the tap size (both ~ e^raw near identity), so a
            # depth-compensated benign start would strangle learning —
            # the signed cascade trains precisely because its raws are
            # linear (taps init 0, gradient 1). Squares decouple them:
            # at raw = 0.05 the taps are ~0.0025 (near-identity across
            # a 7-level stack: the benign-start contract) while the
            # gradient scale is 2·raw ~ 0.10. Non-negativity is
            # guaranteed, exact identity stays reachable (raw → 0), and
            # the sign symmetry leaves no dead zone.
            self.raw_bfly_L = nn.Parameter(
                torch.full((self.n_levels, pair_count), 0.05))
            self.raw_bfly_d = nn.Parameter(
                torch.full((self.n_levels, pair_count, 2), 0.05))
            self.raw_bfly_U = nn.Parameter(
                torch.full((self.n_levels, pair_count), 0.05))
            self.register_buffer(
                'butterfly_perms',
                GrammarLayer._build_butterfly_perms(M, self.n_levels))
            # Pad hygiene (exact-invertibility requirement the signed
            # cascade lacks): when N is not a power of two, pairs that
            # touch a pad lane are pinned to the IDENTITY law. Pads
            # then stay exactly 𝟘 (log-mass 0) through every level —
            # they never absorb real mass that the unflatten would
            # discard — so the cascade restricted to the N real lanes
            # is a bijection and the reverse is exact. Real↔real pairs
            # are unaffected (full law, full reach).
            mask = torch.ones(self.n_levels, pair_count)
            for k in range(self.n_levels):
                perm = self.butterfly_perms[k]
                for p in range(pair_count):
                    # Pads start at the VECTOR width (the per-vector flatten
                    # fills lanes [0, nInput)), not at the legacy slab total.
                    if (int(perm[2 * p]) >= _vec_width
                            or int(perm[2 * p + 1]) >= _vec_width):
                        mask[k, p] = 0.0
            self.register_buffer('_bfly_pair_mask', mask)
            self.fold = None
        elif kind == 'sigma':
            self.fold = SigmaLayer2(nInput, nOutput, stable=stable,
                                    ergodic=ergodic, naive=naive)
        else:
            self.fold = PiLayer2(nInput, nOutput, stable=stable,
                                 ergodic=ergodic, naive=naive)
        if self.fold is not None:
            self.layers.append(self.fold)
        self.activation = torch.zeros(1, nOutput, 1)
        # MPS Inductor can compile the per-vector membership cascade, but not
        # the entire stateful serial word cell within a practical cold-start
        # budget.  This is deliberately an opt-in installed by BasicModel's
        # MPS compilation boundary; ordinary layer use and all uncompiled
        # paths keep calling ``_mem_cascade`` directly.
        object.__setattr__(self, "_compiled_mem_cascade", None)

    # -- membership cascade (butterfly mode) ---------------------------
    # PER-VECTOR flatten (differs from GrammarLayer's whole-slab flatten):
    # mereological order-raising raises ONE vector's order over its own
    # ``percept_dim`` features and does NOT mix across word slots, so every
    # leading dim -- batch AND word-slot -- collapses into the row axis and
    # the cascade never pairs lanes from different vectors. ``M_total ==
    # next_pow2(percept_dim)`` (independent of the word count), so the fold is
    # O(rows * D * logD) -- linear in words, not the O((N*D)^2) the old
    # whole-slab flatten produced when replayed per word.
    def _bfly_flatten(self, x):
        """Flatten to ``[rows, M_total]`` folding each length-``D`` vector
        independently (``rows == prod(x.shape[:-1])``); returns
        ``(flat, original_shape)``."""
        original_shape = tuple(x.shape)
        D = original_shape[-1]
        flat = x.reshape(-1, D)
        if D < self.M_total:
            pad = torch.zeros(flat.shape[0], self.M_total - D,
                              device=flat.device, dtype=flat.dtype)
            flat = torch.cat([flat, pad], dim=1)
        elif D > self.M_total:
            raise RuntimeError(
                f"MeronymicFoldAdapter._bfly_flatten: vector width {D} "
                f"exceeds cascade M_total={self.M_total} (percept_dim "
                f"mismatch -- the fold is sized to one vector, not the slab).")
        return flat, original_shape

    def _bfly_unflatten(self, flat, original_shape):
        """Inverse of :meth:`_bfly_flatten`: strip pad, restore shape."""
        D = original_shape[-1]
        return flat[:, :D].reshape(original_shape)

    def _mem_law(self):
        """Return bounded coefficients for the monotone coupling flow.

        Each level has three possible inverse-gain factors (upper shear,
        diagonal curve, lower shear).  Splitting ``log(d_max)`` over those
        factors and every level bounds the complete cascade's inverse gain by
        ``d_max``.  ``cap*tanh(raw/sqrt(cap))²`` is ``raw²`` near identity,
        stays non-negative, and approaches the cap smoothly. Pad-touching
        pairs receive exact-zero coefficients and are identities.
        """
        mask = self._bfly_pair_mask
        if not math.isfinite(self.d_max) or self.d_max < 1.0:
            raise RuntimeError(
                "meronymic d_max must be finite and >= 1 for a stable inverse; "
                f"got {self.d_max}")
        # An inverse exponential shear has both a direct derivative and a
        # cross derivative. Conservatively, for coefficient b, each shear's
        # induced 1/inf-norm gain is <= exp(2b); the scalar curve contributes
        # <= exp(b). Two shears plus one curve over L levels are therefore
        # bounded by exp(5bL). Splitting log(d_max) by 5L makes d_max a true
        # whole-cascade inverse-gain ceiling, not merely a diagonal budget.
        budget = math.log(max(1.0, self.d_max)) / (
            5.0 * max(1, self.n_levels))
        tap_cap = budget
        diagonal_cap = 1.0 - math.exp(-budget)

        def _bounded_square(raw, cap):
            if cap <= 0.0:
                return torch.zeros_like(raw)
            return cap * torch.tanh(raw / math.sqrt(cap)).square()

        L = _bounded_square(self.raw_bfly_L, tap_cap) * mask
        d = (_bounded_square(self.raw_bfly_d, diagonal_cap)
             * mask.unsqueeze(-1))
        U = _bounded_square(self.raw_bfly_U, tap_cap) * mask
        return L, d, U

    @staticmethod
    def _membership_curve(x, coefficient, inverse=False, contractive=False):
        """Bounded scalar curve and its closed-form inverse.

        ``h_c(x) = x + c*x*(1-x)`` fixes 0 and 1, is monotone for
        ``0 <= c < 1``, and has inverse derivative at most ``1/(1-c)``.
        ``contractive=True`` uses its complement conjugate
        ``k_c(x) = x - c*x*(1-x)`` for the pi flow.
        """
        if contractive:
            if not inverse:
                return x - coefficient * x * (1.0 - x)
            one_minus = 1.0 - coefficient
            # The discriminant floor keeps d/dx sqrt finite at the
            # degenerate point (x = 0 with c -> 1: a unit whose memberships
            # are all zero, e.g. a whitespace unit); sqrt(0) has an
            # infinite derivative and the packed-row backward overflowed
            # to NaN (2026-09-11, packed FineWeb rows).
            floor = 1e-6
            discriminant = (one_minus.square()
                            + 4.0 * coefficient * x).clamp_min(floor)
            denominator = one_minus + torch.sqrt(discriminant)
            return (2.0 * x / denominator.clamp_min(floor)).clamp(0.0, 1.0)
        if not inverse:
            return x + coefficient * x * (1.0 - x)
        one_plus = 1.0 + coefficient
        floor = 1e-6
        discriminant = (one_plus.square()
                        - 4.0 * coefficient * x).clamp_min(floor)
        denominator = one_plus + torch.sqrt(discriminant)
        return (2.0 * x / denominator.clamp_min(floor)).clamp(0.0, 1.0)

    def _mem_cascade(self, membership, inverse=False, contractive=False):
        """Run an invertible monotone sigma/pi flow over memberships.

        GATHER-FREE pairing (MPS-compile requirement): bounds-checked
        index ops each demand an error-report buffer argument in the
        generated Metal kernels, and an Inductor fusion holding the
        cascade's ``2·n_levels`` permutation gathers exhausts Metal's
        31-buffer limit ("no 'buffer' resource location available for
        'error_buf'"). At stride ``s = 2^k`` the XOR-partners
        ``(i, i+s)`` sit at positions ``(off, s+off)`` of each
        contiguous ``2s`` block, so a ``[B, M/2s, 2, s]`` VIEW
        separates the pair members on pure reshapes — no advanced
        indexing anywhere on the compute path. The per-pair math and
        the parameter layout are identical to the permuted form
        (pair ``p = blk·s + off`` — the legacy perm order;
        ``butterfly_perms`` stays registered for the pad-mask
        construction and lane-pair lookups in tests).

        One node is an upper extensive shear, two independent bounded
        diagonal curves, then a lower extensive shear::

            a = 1 - (1-x0) exp(-U*x1)
            a, b = h_d0(a), h_d1(x1)
            y = 1 - (1-b) exp(-L*a)

        Sigma uses the displayed extensive flow. Pi uses its complement
        conjugate directly (multiplicative contractive shears and contractive
        scalar curves), avoiding a numerical ``1-(1-x)`` round trip at the
        poles. Every operation preserves the cube, is order-preserving, and
        has a closed-form reverse executed in the opposite order. Unlike the
        old log-power mixing, no derivative contains ``q**(w-1)``; forward
        and reverse adjoints stay bounded at the membership corners.
        """
        flat, original_shape = self._bfly_flatten(membership)
        B = flat.shape[0]
        L, d, U = self._mem_law()
        levels = range(self.n_levels)
        if inverse:
            levels = reversed(levels)
        for level in levels:
            s = 1 << level
            blocks = flat.reshape(B, -1, 2, s)
            x0 = blocks[..., 0, :]
            x1 = blocks[..., 1, :]
            # Per-pair scalars at [nblocks, s]; flat pair index
            # blk·s + off matches the legacy perm-ordered layout.
            Lk = L[level].reshape(-1, s)
            d0 = d[level, :, 0].reshape(-1, s)
            d1 = d[level, :, 1].reshape(-1, s)
            Uk = U[level].reshape(-1, s)
            if inverse:
                # Undo lower shear, the two scalar curves, then upper.
                if contractive:
                    b = x1 * torch.exp(Lk * (1.0 - x0))
                else:
                    b = x1 - (1.0 - x1) * torch.expm1(Lk * x0)
                a = self._membership_curve(
                    x0, d0, inverse=True, contractive=contractive)
                b = self._membership_curve(
                    b, d1, inverse=True, contractive=contractive)
                if contractive:
                    original0 = a * torch.exp(Uk * (1.0 - b))
                else:
                    original0 = a - (1.0 - a) * torch.expm1(Uk * b)
                flat = torch.stack(
                    [original0.clamp(0.0, 1.0), b.clamp(0.0, 1.0)],
                    dim=-2).reshape(B, -1)
            else:
                if contractive:
                    a = x0 * torch.exp(-Uk * (1.0 - x1))
                else:
                    a = x0 - (1.0 - x0) * torch.expm1(-Uk * x1)
                a = self._membership_curve(
                    a, d0, contractive=contractive)
                b = self._membership_curve(
                    x1, d1, contractive=contractive)
                if contractive:
                    y1 = b * torch.exp(-Lk * (1.0 - a))
                else:
                    y1 = b - (1.0 - b) * torch.expm1(-Lk * a)
                flat = torch.stack([a, y1], dim=-2).reshape(B, -1)
        return self._bfly_unflatten(flat, original_shape)

    def enable_compiled_mem_cascade(self):
        """Install a narrow compiled forward kernel for the butterfly flow.

        The stateful sentence/STM/grammar driver must stay eager on MPS: an
        AOT graph spanning even two word ticks creates a huge backward graph
        and spends minutes lowering before its first batch.  The membership
        cascade is the hot, pure tensor portion of that driver.  Compiling it
        separately gives Inductor a stable 136-wide graph whose parameters
        remain normal differentiable inputs, so each PS/WS fold retains its
        own gradients without tracing the Python recurrence.

        ``util.compile`` also installs the MPS fusion limits required by
        Metal's 31-buffer kernel-argument ceiling.  The wrapper is installed
        only when a caller has explicitly enabled model compilation.
        """
        if not self.butterfly:
            return False
        if util.TheCompileBackend == "none":
            return False
        if getattr(self, "_compiled_mem_cascade", None) is not None:
            return True
        compiled = util.compile(
            self._mem_cascade, fullgraph=True)
        object.__setattr__(self, "_compiled_mem_cascade", compiled)
        return True

    def compute_forward(self, x, binary=False, gate=None):
        """Apply one invertible learned fold directly to membership.

        Butterfly mode runs the bounded coupling flow for sigma and uses the
        complement involution for pi, one percept/property vector at a time.

        Unary mode: width-mismatched calls (the legacy cascade was
        width-agnostic; the per-slot membership fold is not) fall back
        to identity for the batch — the same convention the WS
        parallel-fold dispatch uses for mismatched totals.
        """
        if self.butterfly:
            m = x.clamp(0.0, 1.0)
            compiled = getattr(self, "_compiled_mem_cascade", None)
            # Do not nest a separately compiled fold inside an already traced
            # parent.  The canonical MPS driver is intentionally eager, while
            # legacy CPU/CUDA full-step tracing retains its original single
            # graph behavior.
            cascade = (compiled if compiled is not None
                       and not torch.compiler.is_compiling()
                       else self._mem_cascade)
            z = cascade(m, contractive=(self.kind == 'pi'))
            return z.clamp(0.0, 1.0)
        if x.shape[-1] != self.nInput:
            return x
        m = x.clamp(0.0, 1.0)
        return self.fold.forward(m, gate=gate).clamp(0.0, 1.0)

    def forward(self, x, binary=False, gate=None):
        """Owner/diagnostic wrapper around the pure fold computation."""
        out = self.compute_forward(x, binary=binary, gate=gate)
        self.activation = out.detach()
        return out

    def _set_union_membership(self, part_codes, mask=None):
        """Return the parameter-free De Morgan union of a constituent set.

        The serial word path needs two distinct operations: first, a base
        mereological M-to-1 aggregation which forms one percept from all of a
        word's residual parts; second, the learned unary sigma ladder which
        may raise that percept's order.  Keeping the set union here, before
        either learned kernel, prevents the first ladder layer from being
        applied once during word assembly and then a second time as fold 0.

        Returns ``(union_membership, valid_mask, complements)``.  Masked
        constituents are the sigma identity (membership zero, hence
        complement one).  The complements are retained so the legacy learned
        butterfly surface can preserve its pre-aggregation clamp semantics.
        """
        if self.kind != 'sigma':
            raise RuntimeError(
                "set union is defined only for sigma adapters")
        if part_codes.dim() < 2:
            raise RuntimeError(
                "set union expects a constituent axis")
        if mask is None:
            valid = torch.ones(
                part_codes.shape[:-1], dtype=torch.bool,
                device=part_codes.device)
        else:
            valid = mask.to(device=part_codes.device, dtype=torch.bool)
            if tuple(valid.shape) != tuple(part_codes.shape[:-1]):
                raise RuntimeError(
                    "meronymic set mask does not match constituent slab: "
                    f"codes={tuple(part_codes.shape)}, "
                    f"mask={tuple(valid.shape)}")

        membership = part_codes.clamp(0.0, 1.0)
        complement = torch.where(
            valid.unsqueeze(-1), 1.0 - membership,
            torch.ones_like(membership))
        return 1.0 - complement.prod(dim=-2), valid, complement

    def compute_aggregate_over_set(self, part_codes, mask=None):
        """Form the base M-to-1 whole without a learned feature fold.

        This is the serial word assembler.  It is the exact order-invariant
        De Morgan extension ``1 - product(1 - m_i)`` in membership space.
        It intentionally does not call
        ``self.fold`` or ``self._mem_cascade``; learned order-raising begins at
        the subsequent unary sigma ladder.  This computation has no diagnostic
        cache write and is therefore safe inside a higher-order recurrent op.
        """
        if getattr(self, "set_law", "union") == "max":
            # Meronomy fold ladder (contract 1): the join is the max over
            # parts per coordinate, the idempotent lattice join (a category
            # does not count its parts; multiplicity and order live on the
            # witness).  Masked constituents are the join identity (zero).
            if mask is None:
                valid = torch.ones(part_codes.shape[:-1], dtype=torch.bool,
                                   device=part_codes.device)
            else:
                valid = mask.to(device=part_codes.device, dtype=torch.bool)
            membership = part_codes.clamp(0.0, 1.0)
            membership = torch.where(valid.unsqueeze(-1), membership,
                                     torch.zeros_like(membership))
            out = membership.amax(dim=-2)
            any_valid = valid.any(dim=-1, keepdim=True)
            return torch.where(any_valid, out, torch.zeros_like(out))
        union_m, valid, _complement = self._set_union_membership(
            part_codes, mask=mask)
        out = union_m
        any_valid = valid.any(dim=-1, keepdim=True)
        out = torch.where(any_valid, out, torch.zeros_like(out))
        return out

    def aggregate_over_set(self, part_codes, mask=None):
        """Owner/diagnostic wrapper around :meth:`compute_aggregate_over_set`."""
        out = self.compute_aggregate_over_set(part_codes, mask=mask)
        self.activation = out.detach()
        return out

    def synthesize_over_set(self, part_codes, mask=None):
        """Synthesize ``[..., M, D]`` constituents through a learned fold.

        The ordinary slot ``forward`` raises one vector's order.  This method
        remains the learned M-to-1 surface for callers that explicitly want
        set aggregation and feature folding in one operation.  The serial
        word base uses :meth:`aggregate_over_set` instead, then invokes each
        advertised unary sigma rung exactly once.

        Both modes first form the exact order-invariant De Morgan union and
        then apply their configured membership fold once. Masked positions
        are identities, not vague ``a=0`` operands.
        """
        union_m, valid, complement = self._set_union_membership(
            part_codes, mask=mask)
        if self.butterfly:
            out_m = self._mem_cascade(union_m)
        else:
            out_m = self.fold.forward(union_m)
        out = out_m.clamp(0.0, 1.0)
        any_valid = valid.any(dim=-1, keepdim=True)
        out = torch.where(any_valid, out, torch.zeros_like(out))
        self.activation = out.detach()
        return out

    def reverse(self, y, gate=None):
        """Invert the learned membership fold (not M-to-1 set assembly).

        Width-mismatched unary calls remain identities. Butterfly mode
        reverses each bounded shear and scalar curve in the opposite order.
        """
        if self.butterfly:
            z = y.clamp(0.0, 1.0)
            m = self._mem_cascade(
                z, inverse=True,
                contractive=(self.kind == 'pi')).clamp(0.0, 1.0)
            x = m.clamp(0.0, 1.0)
            self.activation = x.detach()
            return x
        if y.shape[-1] != self.nOutput:
            self.activation = y.detach()
            return y
        z = y.clamp(0.0, 1.0)
        x = self.fold.reverse(z, gate=gate).clamp(0.0, 1.0)
        self.activation = x.detach()
        return x

    def getParameters(self):
        """Optimizable parameters of the wrapped kernel / cascade."""
        return [p for _, p in self.named_parameters()]

class MapppingLayer(InvertibleLinearLayer):
    """Bias-free, stable reversible linear layer for mapping between row/column spaces.

    Thin wrapper that pins ``hasBias=False`` and ``stable=True`` on
    the parent ``InvertibleLinearLayer`` so reversibility is exact.
    Used by spaces that need a clean row<->column rotation without an
    additive offset.
    """
    def __init__(self, nInput, nOutput, init='orthogonal'):
        """Initialize MapppingLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(nInput, nOutput, naive=False, hasBias=False, stable=True)
class SortingLayer(Layer):
    """NeuralSort: differentiable O(1)-depth sorting (Grover et al. 2019).

    Learns a content-determined canonical ordering of vectors along dim 1.
    A direction vector ``w`` scores each vector: s_i = w^Tv_i + bias.
    Scores produce a soft permutation matrix via:

        P[i,j] = softmax((N+1-2i)*s / tau,  dim=j)

    Row i of P concentrates on the element with the i-th largest score.
    The sorted output is P @ V -- a single batched matmul, no loops.

    The scale of w controls effective temperature: small w -> soft
    (uniform P, near-identity), large w -> hard (crisp permutation).

    Forward caches the pre-sort tensor for exact restoration in reverse().
    """

    def __init__(self, symbol_dim, n_passes=None):
        """Initialize SortingLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(symbol_dim, symbol_dim)
        self.symbol_dim = symbol_dim
        # n_passes accepted for config compat but unused by NeuralSort
        self.w = nn.Parameter(torch.randn(symbol_dim) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))
        self._pre_sort = None

    def forward(self, act):
        """NeuralSort on [B, N, D] along dim 1 -> [B, N, D]."""
        self._pre_sort = act.clone()
        B, N, D = act.shape
        if N <= 1:
            return act
        # Score each vector: [B, N]
        scores = (act * self.w).sum(dim=-1) + self.bias
        # NeuralSort coefficients (1-indexed ranks)
        rank = torch.arange(1, N + 1, device=act.device, dtype=scores.dtype)
        coeff = (N + 1 - 2 * rank)                        # [N]
        # logits[b,i,j] = coeff[i] * scores[b,j]
        logits = coeff.unsqueeze(0).unsqueeze(-1) * scores.unsqueeze(1)
        P = torch.softmax(logits, dim=-1)                  # [B, N, N]
        return torch.bmm(P, act)                           # [B, N, D]

    def reverse(self, act):
        """Restore pre-sort tensor cached during forward."""
        if self._pre_sort is not None:
            return self._pre_sort
        return act

class AssociationLayer(Layer):
    """Cross-symbol associative memory for bidirectional pattern completion.

    Given a [B, N] activation vector over N symbol slots, computes an
    association matrix that measures how each symbol relates to every other.
    This implements the EQUALS rule: when symbol A is symbol B, they have a
    high cross-association score.

    type="symmetric"  -- Hopfield-like: scores = A(x)^T @ A(x), positive
                        semi-definite.  Associations are symmetric (A==B <-> B==A).
    type="hopfield"   -- Modern Hopfield / softmax retrieval: projects x into
                        queries and keys, softmax attention across symbols,
                        returns the retrieved pattern.

    Input:  [B, N] symbol activations.
    Output: [B, N] associated activations (cross-symbol pattern completion).
    """

    def __init__(self, nInput, nOutput=None, nHidden=None,
                 type="symmetric", beta=10.0):
        """Initialize AssociationLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        nOutput = nOutput or nInput
        super().__init__(nInput, nOutput)
        self.nHidden = nHidden or nInput
        self.type = type
        self.beta = beta

        if self.type == "symmetric":
            # Hopfield energy: E = -x^T W x, stored patterns in W = A^T A
            self.A = LinearLayer(self.nInput, self.nHidden)
        elif self.type == "hopfield":
            # Modern Hopfield: separate query/key projections
            self.Q = LinearLayer(self.nInput, self.nHidden)
            self.K = LinearLayer(self.nInput, self.nHidden)
        else:
            raise ValueError(f"AssociationLayer type must be 'symmetric' or 'hopfield', got '{type}'")

        if self.nHidden != self.nOutput:
            self.Out = LinearLayer(self.nHidden, self.nOutput)
        else:
            self.Out = None

        self.layers = [self.A] if self.type == "symmetric" else [self.Q, self.K]
        if self.Out is not None:
            self.layers.append(self.Out)

    def forward(self, x):
        """Compute cross-symbol associations.

        Args:
            x: [B, N] symbol activation vector.

        Returns:
            [B, N] associated activation -- pattern-completed via stored associations.
        """
        # Reshape to [B, N, 1] for matmul compatibility
        x3 = x.unsqueeze(-1)  # [B, N, 1]

        if self.type == "symmetric":
            # Project: [B, N, 1] -> [B, N, H] via broadcasting
            # A operates on the last dim, so reshape to [B, N, nInput]
            # For 1-dim symbols, we tile to nInput width
            a = self.A.forward(x)               # [B, nHidden]
            # Association scores: outer product in hidden space
            scores = torch.bmm(
                a.unsqueeze(-1),                # [B, nHidden, 1]
                a.unsqueeze(-2)                 # [B, 1, nHidden]
            )                                   # [B, nHidden, nHidden]
            # Apply to original activation via projection
            attn = F.softmax(self.beta * scores, dim=-1)  # [B, H, H]
            # Map back: use A to project x to hidden, attend, project back
            h = a.unsqueeze(-1)                 # [B, H, 1]
            out = torch.bmm(attn, h).squeeze(-1)  # [B, H]

        elif self.type == "hopfield":
            q = self.Q.forward(x)               # [B, nHidden]
            k = self.K.forward(x)               # [B, nHidden]
            # Similarity in hidden space -> association strength
            scores = q * k                      # [B, nHidden] element-wise
            out = F.softmax(self.beta * scores, dim=-1) * k  # [B, nHidden]

        if self.Out is not None:
            out = self.Out.forward(out)          # [B, nOutput]
        return out

class LiftingLayer(Layer):
    """Codebook of verb weight matrices for conceptual composition (lift).

    Each verb in the codebook is a learned [D, D] weight matrix that
    transforms concept vectors bidirectionally (invertible linear map).
    Verb selection is soft: cosine similarity between a query embedding
    and learned codebook keys produces blending weights.

    Transitive -- lift(C, C):
        VP_eff @ C1 -> attention added to C2 (forward)
        VP_eff^T @ C2 -> attention added to C1 (backward)

    Intransitive -- lift(C):
        VP_eff @ C1 -> self-attention added to C1
    """
    def __init__(self, nVerbs, nDim, ergodic=False):
        """Initialize LiftingLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(nDim, nDim)
        self.nVerbs = nVerbs
        self.nDim = nDim
        # Codebook keys for soft VERB selection [nVerbs, nDim]
        self.keys = nn.Parameter(torch.randn(nVerbs, nDim))
        # VERB weight matrices -- stack of [nDim, nDim] (initialized near-identity)
        self.vp_weights = nn.ParameterList([
            nn.Parameter(torch.eye(nDim) + 0.01 * torch.randn(nDim, nDim))
            for _ in range(nVerbs)
        ])

    def _select_vp(self, query):
        """Soft-select a blended VERB matrix via cosine similarity.

        Args:
            query: [B, D] embedding vector for VERB selection.
        Returns:
            [B, D, D] blended VERB weight matrix.
        """
        sim = F.cosine_similarity(
            query.unsqueeze(1),           # [B, 1, D]
            self.keys.unsqueeze(0),       # [1, V, D]
            dim=-1
        )                                 # [B, V]
        weights = F.softmax(sim * 10.0, dim=-1)  # sharp selection
        vp_stack = torch.stack(list(self.vp_weights))  # [V, D, D]
        vp_eff = torch.einsum('bv, vij -> bij', weights, vp_stack)  # [B, D, D]
        return vp_eff

    def forward_transitive(self, C1, C2, vp_query):
        """Transitive VERB: C1 VERB C2.

        VP_eff @ C1 -> attention added to C2 (forward)
        VP_eff^T @ C2 -> attention added to C1 (backward)

        Args:
            C1: [B, N, D] subject concepts.
            C2: [B, N, D] object concepts.
            vp_query: [B, D] VERB embedding for codebook lookup.
        Returns:
            (C1', C2') updated concept tensors.
        """
        vp_eff = self._select_vp(vp_query)              # [B, D, D]
        fwd = torch.bmm(C1, vp_eff)                     # [B, N, D]
        bwd = torch.bmm(C2, vp_eff.transpose(1, 2))     # [B, N, D]
        return C1 + bwd, C2 + fwd

    def forward_reflexive(self, C1, vp_query):
        """Intransitive VERB: C1 VERB (self-application).

        Applies VERB as self-attention on C1, producing the post-VERB state.
        Replaces C1 in-place for this iteration.

        # NOTE: In a stateful model, this produces a state-of-affairs at T2
        # which is distinct from the T1 input. The temporal distinction is
        # significant for learning over sequences of events but is not
        # represented in the current single-timestamp encoding.

        Args:
            C1: [B, N, D] concept vectors.
            vp_query: [B, D] VERB embedding for codebook lookup.
        Returns:
            C1': [B, N, D] self-attended concept vectors.
        """
        vp_eff = self._select_vp(vp_query)              # [B, D, D]
        attended = torch.bmm(C1, vp_eff)                 # [B, N, D]
        return C1 + attended

    def forward_transitive_svo(self, subject, verb, obj, symbolic_space):
        """Ternary LIFT: S V O.

        The object restricts the verb's lifting operation by intersecting
        verb symbols with object symbols in symbolic space, then mapping
        the restricted action back to conceptual space and applying it
        to the subject.

        PiLayer maps on the nDim axis: [B, N, concept_dim] -> [B, N, symbol_dim].
        Full concept vectors pass through directly.

        Args:
            subject: [B, N, D] subject concepts (S).
            verb: [B, N, D] verb concepts (V).
            obj: [B, N, D] object concepts (O).
            symbolic_space: WholeSpace for concept<->symbol projection.
        Returns:
            [B, N, D] lifted subject concepts.
        """
        ws = symbolic_space

        # 1. Project concept vectors to symbol space via WholeSpace.forward()
        ws.subspace.set_event(verb)
        verb_syms = ws.forward(ws.subspace).materialize()     # [B, N, symbol_dim]
        ws.subspace.set_event(obj)
        obj_syms = ws.forward(ws.subspace).materialize()      # [B, N, symbol_dim]

        # 2. Intersect: restrict verb by object (monotonic -> min)
        restricted_syms = torch.min(verb_syms, obj_syms)      # [B, N, symbol_dim]

        # 3. Symbols are already in concept-space coordinates
        # (symbol_dim == concept_dim is enforced in WholeSpace).
        restricted = restricted_syms                          # [B, N, D]

        # 4. Weight verb by restricted concept norms -> query
        rw = restricted.norm(dim=-1, keepdim=True)            # [B, N, 1]
        rw = rw / (rw.max(dim=1, keepdim=True).values + 1e-6)
        query = (verb * rw).mean(dim=1)                       # [B, D]

        # 5. Select verb matrix and apply to subject
        vp_eff = self._select_vp(query)                       # [B, D, D]
        fwd = torch.bmm(subject, vp_eff)                      # [B, N, D]
        return subject + fwd

    @staticmethod
    def test():
        """Self-test; verifies the round-trip / invariant."""
        device = TheDevice.get()
        B, N, D, V = 4, 8, 16, 6
        layer = LiftingLayer(nVerbs=V, nDim=D)

        C1 = torch.randn(B, N, D, device=device)
        C2 = torch.randn(B, N, D, device=device)
        query = torch.randn(B, D, device=device)

        # Soft selection shape
        vp = layer._select_vp(query)
        assert vp.shape == (B, D, D), f"select shape: {vp.shape}"

        # Transitive
        C1_out, C2_out = layer.forward_transitive(C1, C2, query)
        assert C1_out.shape == (B, N, D), f"transitive C1: {C1_out.shape}"
        assert C2_out.shape == (B, N, D), f"transitive C2: {C2_out.shape}"

        # Reflexive
        C1_refl = layer.forward_reflexive(C1, query)
        assert C1_refl.shape == (B, N, D), f"reflexive: {C1_refl.shape}"

        # Gradient flow
        C1_grad = C1.clone().requires_grad_(True)
        q_grad = query.clone().requires_grad_(True)
        out = layer.forward_reflexive(C1_grad, q_grad)
        out.sum().backward()
        assert C1_grad.grad is not None, "no gradient on C1"
        assert q_grad.grad is not None, "no gradient on query"

        # -- Ternary SVO ------------------------------------------
        # Mock symbolic space: PiLayer maps on nDim axis [B, N, D] -> [B, N, D]
        class _MockSubspace:
            """Test double for SubSpace; just stores the event tensor.

            Implements the minimal subset of SubSpace's API that
            LiftingLayer.test exercises (set_event / materialize).
            """
            def __init__(self):
                """Start with no event tensor."""
                self._event = None
                self.batch = 0
            def set_event(self, t, compute_activation=False):
                """Stash the event tensor."""
                self._event = t
            def materialize(self):
                """Return the stashed event tensor."""
                return self._event
        class _MockSymSpace:
            """Test double for WholeSpace bound to a PiLayer.

            Implements just enough of WholeSpace's API for
            LiftingLayer.test to exercise the ternary SVO lift path.
            """
            def __init__(self, pi):
                """Hold the bound PiLayer and a fresh _MockSubspace."""
                self.layer = pi
                self.subspace = _MockSubspace()
            def forward(self, vspace):
                """Forward pass.

                See class docstring for the operation this layer applies.
                """
                act = vspace.materialize()
                act = self.layer.forward(act)
                vspace.set_event(act)
                return vspace
        mock_ss = _MockSymSpace(PiLayer(D, D, monotonic=True,
                                        invertible=True, nonlinear=True))
        S = torch.randn(B, N, D, device=device)
        V = torch.randn(B, N, D, device=device)
        O = torch.randn(B, N, D, device=device)
        result = layer.forward_transitive_svo(S, V, O, mock_ss)
        assert result.shape == (B, N, D), f"SVO shape: {result.shape}"

        # Gradient flow through SVO
        S_g = S.clone().requires_grad_(True)
        V_g = V.clone().requires_grad_(True)
        O_g = O.clone().requires_grad_(True)
        out_svo = layer.forward_transitive_svo(S_g, V_g, O_g, mock_ss)
        out_svo.sum().backward()
        assert S_g.grad is not None, "no gradient on subject"
        assert V_g.grad is not None, "no gradient on verb"
        assert O_g.grad is not None, "no gradient on object"

        print("LiftingLayer tests passed.")
class LoweringLayer(Layer):
    """Rank-reducing bottleneck for conceptual composition (lower).

    Compresses a concept vector through a smaller dimension then expands
    back: [D] -> [bottleneck] -> [D]. For binary lower(C, C), the second
    argument gates the bottleneck representation to select a specific
    instance from the set represented by the first argument.
    """
    def __init__(self, nDim, bottleneck=None):
        """Initialize LoweringLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        if bottleneck is None:
            bottleneck = max(4, nDim // 4)
        super().__init__(nDim, nDim)
        self.nDim = nDim
        self.bottleneck = bottleneck
        self.down = LinearLayer(nDim, bottleneck)
        self.up = LinearLayer(bottleneck, nDim)

    def forward(self, left, right=None):
        """Lower a concept through the bottleneck.

        Args:
            left: [B, N, D] or [B, D] concept vectors (the set/type).
            right: [B, N, D] or [B, D] optional selector concept.
                   When provided, gates the bottleneck to select an instance.
        Returns:
            Lowered concept, same shape as left.
        """
        compressed = self.down.forward(left)        # [..., bottleneck]
        if right is not None:
            gate = torch.sigmoid(self.down.forward(right))  # [..., bottleneck]
            compressed = compressed * gate
        return self.up.forward(compressed)           # [..., D]

class SparsityRegLayer(Layer):
    """Soft-threshold L1 proximal operator.

    Shared by PartSpace, ConceptualSpace, and WholeSpace so a
    single sparsity implementation is reused across space_roles. Extracted from
    ``WholeSpace.l1_proximal``.

    Acts as identity when disabled or when ``l1_lambda <= 0``. Otherwise
    applies ``sign(x) * max(|x| - l1_lambda, 0)``, which zeros activations
    below the threshold and shrinks survivors.
    """

    def __init__(self, l1_lambda: float = 0.0, enabled: bool = True):
        # nInput/nOutput are unused -- this is a pointwise op -- but the
        # Layer base contract requires both. Pass zeros; dim-agnostic.
        """Initialize SparsityRegLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(0, 0)
        self.l1_lambda = float(l1_lambda)
        self.enabled = bool(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        if not self.enabled or self.l1_lambda <= 0.0:
            return x
        return torch.sign(x) * torch.clamp(
            torch.abs(x) - self.l1_lambda, min=0.0
        )
class SmoothingRegLayer(Layer):
    """Total-variation penalty on consecutive concepts of a symbol vector.

    Complements ``SparsityRegLayer`` by pressuring the symbol vector toward
    a piecewise-flat profile in addition to an L1 sparsity norm. Penalises
    ``|S[..., k+1] - S[..., k]|`` and returns a scalar.

    In bivector mode (even last dim) the operand is reshaped to
    ``[..., K, 2]`` and collapsed along the pole axis with ``amax`` before
    differencing. This respects the paired-index convention from the
    bivector encoding: indices ``2k`` and ``2k+1`` are poles of the same
    concept -- penalising their difference would fight the 4-valued
    (quaternary) truth encoding, so we measure discontinuity between
    *distinct* concepts only. See basicmodel/doc/Philosophy.md
    for the tetralemma (catuskoti) mapping.

    Acts as identity (returns scalar zero) when disabled or ``lam <= 0``.
    """

    def __init__(self, lam: float = 0.0, enabled: bool = True):
        """Initialize SmoothingRegLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(0, 0)
        self.lam = float(lam)
        self.enabled = bool(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        if not self.enabled or self.lam <= 0.0:
            return x.new_tensor(0.0) if torch.is_tensor(x) else torch.tensor(0.0)
        if x.shape[-1] >= 2 and x.shape[-1] % 2 == 0:
            pair = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
            collapsed = pair.amax(dim=-1)
        else:
            collapsed = x
        if collapsed.shape[-1] < 2:
            return x.new_tensor(0.0)
        diff = collapsed[..., 1:] - collapsed[..., :-1]
        return self.lam * diff.abs().mean()
class ImpenetrableLayer(Layer):
    """Mereological separation regularizer over a symbol codebook.

    Measures each ordered pair (i, j) with ``Basis.part``: the shared
    two-lane size divided by the size of row i (scalar=True). Penalises
    overlap between rows whose EMA usage frequencies disagree.

    Five diagnostic bins are reported below; they are not a partition.
    A pair with one partial direction and one high or low direction is
    outside all five bins.

    Penalty: ``overlap_strength(i, j) * |trust(i) - trust(j)|``
    where ``overlap_strength = min(P[i,j], P[j,i]) * (1 - max(P[i,j], P[j,i])^k)``
    damps to zero as the pair approaches mutual identity (``equal``).

    Five relations (with thresholds τ and ε):
      disjoint:  P[i,j] < ε  and  P[j,i] < ε
      part_ij:   P[i,j] > τ  and  P[j,i] < ε
      part_ji:   P[i,j] < ε  and  P[j,i] > τ
      equal:     P[i,j] > τ  and  P[j,i] > τ
      overlap:   both partial (neither > τ nor < ε)

    Trust source: ``basis.vq.cluster_size`` EMA when a VectorQuantize is
    present; falls back to row norms when VQ is off.

    A separate variance floor guards against row-collapse (all rows
    converging to a single point).

    Returns a scalar. When ``enabled`` is false or all weights are zero,
    the layer short-circuits to zero without touching the codebook.

    See basicmodel/doc/Philosophy.md for the tetralemma (catuskoti)
    mapping of the 4-valued truth logic that the separated codebook carries.
    """

    def __init__(self, overlap_weight: float = 0.1,
                 variance_floor: float = 0.01,
                 enabled: bool = True,
                 full_part_threshold: float = 0.9,
                 disjoint_threshold: float = 0.1,
                 equal_suppression: float = 4.0):
        """Initialize ImpenetrableLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(0, 0)
        self.overlap_weight = float(overlap_weight)
        self.variance_floor = float(variance_floor)
        self.enabled = bool(enabled)
        self.tau = float(full_part_threshold)
        self.eps = float(disjoint_threshold)
        self.equal_k = float(equal_suppression)
        # Diagnostic slots populated on each forward pass.
        self.last_overlap_loss = None
        self.last_variance = None
        self.last_relation_counts = None

    def _pairwise_parthood(self, codebook: torch.Tensor,
                           basis) -> torch.Tensor:
        """Compute P[i, j] = part(cb[i], cb[j], scalar=True) for all K*K pairs."""
        K = codebook.shape[0]
        cb_i = codebook.unsqueeze(1).expand(K, K, -1)
        cb_j = codebook.unsqueeze(0).expand(K, K, -1)
        return basis.part(cb_i, cb_j, monotonic=True, scalar=True)

    def _trust(self, codebook: torch.Tensor, basis) -> torch.Tensor:
        """Trust per codebook row.

        Prefer VQ cluster_size EMA usage when the underlying basis has a
        live VectorQuantize; fall back to normalised row norms otherwise.
        Returns a [K] tensor on ``codebook.device``.
        """
        vq = getattr(basis, "vq", None)
        if vq is not None and hasattr(vq, "cluster_size"):
            counts = vq.cluster_size
            K = int(codebook.shape[0])
            if torch.is_tensor(counts) and counts.numel() >= K:
                # ``codebook`` may be the active prefix of a fixed-capacity
                # basis while the persistent EMA buffer retains physical
                # width. Prefix ids align, so slice trust to the same rows.
                counts = counts[:K].to(codebook.device).float()
                return counts / counts.sum().clamp(min=1.0)
        n = codebook.norm(dim=-1).float()
        return n / n.max().clamp(min=epsilon)

    def _classify(self, P: torch.Tensor) -> dict:
        """Classify each ordered off-diagonal (i, j) pair into one of five
        mereological relations. The diagonal is masked out so diagnostic
        counts sum to ``K * (K - 1)``."""
        high = P > self.tau
        low = P < self.eps
        high_T = high.transpose(0, 1)
        low_T = low.transpose(0, 1)
        eye = torch.eye(P.shape[0], device=P.device, dtype=torch.bool)
        off = ~eye
        return {
            "disjoint": (low & low_T) & off,
            "part_ij":  (high & low_T) & off,
            "part_ji":  (low & high_T) & off,
            "equal":    (high & high_T) & off,
            "overlap":  (~(high | low) & ~(high_T | low_T)) & off,
        }

    def forward(self, codebook: torch.Tensor, basis=None) -> torch.Tensor:
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        zero = (codebook.new_tensor(0.0) if isinstance(codebook, torch.Tensor)
                else torch.tensor(0.0))
        self.last_overlap_loss = None
        self.last_variance = None
        self.last_relation_counts = None
        if not self.enabled:
            return zero
        if codebook is None or not isinstance(codebook, torch.Tensor):
            return zero
        if codebook.ndim != 2 or codebook.shape[0] < 2:
            return zero
        want_overlap = self.overlap_weight > 0.0 and basis is not None
        want_var = self.variance_floor > 0.0
        if not (want_overlap or want_var):
            return zero

        K = codebook.shape[0]
        total = zero

        if want_overlap:
            P = self._pairwise_parthood(codebook, basis)
            trust = self._trust(codebook, basis)
            trust_diff = (trust.unsqueeze(0) - trust.unsqueeze(1)).abs()
            P_T = P.transpose(0, 1)
            min_P = torch.minimum(P, P_T)
            max_P = torch.maximum(P, P_T)
            # Damp overlap as the pair approaches mutual identity so that
            # two rows meant to encode the same concept (``equal``) do
            # not contribute to the overlap penalty.
            damp = (1.0 - max_P.clamp(0.0, 1.0) ** self.equal_k).clamp(min=0.0)
            eye = torch.eye(K, device=codebook.device, dtype=torch.bool)
            keep = (~eye).float()
            denom = keep.sum().clamp(min=1.0)
            overlap_loss = (min_P * damp * trust_diff * keep).sum() / denom
            self.last_overlap_loss = overlap_loss.detach()
            total = total + self.overlap_weight * overlap_loss
            # `last_relation_counts` is diagnostic only; the 5
            # `v.sum().item()` calls are host syncs (cudaMemcpyDtoH)
            # that break CUDA-graph capture. Gate behind MODEL_DEBUG
            # (bucket-2/3 pattern; `last_relation_counts` is already
            # None-initialised so consumers tolerate it). `_classify`
            # is only needed for these counts, so skip it too.
            if util.MODEL_DEBUG:
                rels = self._classify(P)
                self.last_relation_counts = {
                    k: int(v.sum().item()) for k, v in rels.items()
                }

        if want_var:
            std = codebook.std(dim=0, unbiased=False).mean()
            var_pen = torch.relu(codebook.new_tensor(self.variance_floor) - std)
            self.last_variance = var_pen.detach()
            total = total + var_pen

        return total


# Default Gaussian region width for Phase 1b introspective grammar layers.
# `area` and `luminosity` use this when the slot has no calibrated extent
# attached.
_DEFAULT_SUBSYMBOLIC_SIGMA = 0.1


def _gaussian_kernel_overlap(X, Y, sigma_x, sigma_y, eps=1e-8):
    """Gaussian kernel overlap: ``exp(-d^2 / 2(sigma_x^2 + sigma_y^2))``.

    Reference implementation for the contiguity / overlap kernel reused by
    `Mereology.Area`, `Mereology.Luminosity`, and the existing
    `Ops.corner_overlap` / `Ops.epsilon_delta` measures.

    Args:
        X: ``[N, D]`` left points.
        Y: ``[M, D]`` right points.
        sigma_x: scalar or ``[N]`` per-row sigma for X.
        sigma_y: scalar or ``[M]`` per-row sigma for Y.

    Returns:
        ``[N, M]`` overlap matrix with values in ``[0, 1]``; zero includes
        floating-point underflow of the positive mathematical kernel.
    """
    d2 = torch.cdist(X.unsqueeze(0), Y.unsqueeze(0)).squeeze(0) ** 2  # [N, M]
    if torch.is_tensor(sigma_x):
        sx = sigma_x
    else:
        sx = torch.full((X.shape[0],), float(sigma_x),
                        device=X.device, dtype=X.dtype)
    if torch.is_tensor(sigma_y):
        sy = sigma_y
    else:
        sy = torch.full((Y.shape[0],), float(sigma_y),
                        device=Y.device, dtype=Y.dtype)
    denom = 2.0 * (sx.unsqueeze(1) ** 2 + sy.unsqueeze(0) ** 2) + eps
    return torch.exp(-d2 / denom)


def ste_answer(q, f):
    """Straight-through-estimator wrapper for non-differentiable lookups.

    Forward returns ``f`` (the discrete answer); backward routes the
    gradient through ``q`` (the differentiable query).  Used for
    Mereonomy / TruthLayer reads on questions so the question-formation
    path receives gradient.

    Args:
        q: differentiable query tensor.
        f: discrete answer tensor (same shape, no grad needed).

    Returns:
        Tensor that equals ``f`` in the forward pass and routes
        gradient to ``q`` on backward.
    """
    return q + (f - q).detach()


class TruthLayer(Layer):
    """A read view of the latest LTM0 claims whose signed trust is nonzero.

    ``sync_from_ltm`` projects each idea at its trust into ``truths``;
    ``_sources`` holds its occurrence and ``_trusts`` its signed authority.
    Contradictions compare the ideas' containment and those authorities'
    signs. They report a conflict without changing either stored claim.

    Standalone callers can also record conceptual givens directly. The
    luminosity, consistency, clarification and assessment readers share
    this flat view; LTM0 remains the persistent sentence/thought store.
    """

    def __init__(self, nDim: int, max_truths: int = 1024):
        """Initialize TruthLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(nDim, nDim)
        self.nDim = nDim
        self.max_truths = max_truths

        # Storage buffer: activation * degree (DoT baked in)
        self.register_buffer(
            'truths',
            torch.zeros(max_truths, nDim),
        )
        self.register_buffer(
            'count',
            torch.tensor(0, dtype=torch.long),
        )
        # Parallel metadata used by suggest_clarifications(). Indexed
        # alongside truths[:count]; missing entries fall back to a
        # generic "(truth #i)" reference.
        self._sources = []
        self._trusts = []

        # Per-tick pending buffer for record_batch() / compact().
        # Sized 4x the persistent store so a single tick can stage many
        # candidates before pruning. compact() filters by trust and
        # promotes survivors to the persistent buffer; lives outside the
        # compute brick to keep `forward + backward + step` sync-free.
        self.register_buffer(
            '_pending_truths',
            torch.zeros(max_truths * 4, nDim),
        )
        self.register_buffer(
            '_pending_trust',
            torch.zeros(max_truths * 4),
        )
        # Python int (not a tensor) — host-side cursor; reading / writing
        # it never touches the GPU. Reset to 0 after each compact().
        self._pending_count = 0

        # Host-side emptiness flag. ``len(self)`` reads ``count.item()``
        # (a GPU->host sync); the only in-brick consumer
        # (SymbolSpace.truth_modulated_loss) needs *emptiness*, not the
        # count. This bool mirrors ``count > 0`` and is maintained
        # co-located with every ``count`` write from an already-host-side
        # value, so it never adds a sync and cannot drift. Read via
        # ``is_empty()``.
        self._nonempty = False

        # LTM back-reference (see class docstring "LTM-BACKED MODE").
        # Plain attribute; ``attach_ltm`` re-binds it via
        # ``object.__setattr__`` so the store is NOT double-registered as
        # a submodule here (it already rides the state_dict on
        # SymbolSpace).
        self._ltm = None

    # -- Record / Query ------------------------------------------------

    @torch.no_grad()
    def record(self, activation: torch.Tensor, degree: float,
               basis=None) -> int:
        """Store a truth: activation scaled by its DegreeOfTruth.

        Bivector path (``basis`` provided and ``basis.monotonic`` and
        ``activation.shape[-1]`` is even): indices 2k / 2k+1 encode the
        positive / negative poles of concept k. For ``degree >= 0``,
        store ``activation * degree`` (positive poles already hot). For
        ``degree < 0``, paired-index flip via ``basis.negation(...,
        monotonic=True)`` lands the mass on the negative poles, then
        scale by ``|degree|``. This preserves 4-valued (quaternary)
        truth semantics: asserting A and asserting not(A) are
        orthogonal, not cancelling. See
        basicmodel/doc/Philosophy.md for the tetralemma mapping.

        Legacy path (no basis or odd last dim): the stored vector is
        ``activation * degree``, so the DoT is encoded in both the
        magnitude and (for negative degrees) the sign.

        Args:
            activation: (nDim,) symbolic activation from the model pipeline.
            degree: scalar in [-1, 1].  +1 = certainly true, -1 = certainly
                    false, 0 = unknown/inert.
            basis: optional Basis with negation(monotonic=True). When
                   provided and monotonic, enables bivector storage.

        Returns:
            Index of the stored entry.
        """
        if self.count >= self.max_truths:
            raise RuntimeError(
                f"Truth store full ({self.max_truths} entries). "
                "Increase max_truths or prune stale entries."
            )
        degree = max(-1.0, min(1.0, degree))
        idx = self.count.item()
        # Coerce to the persistent buffer's device. Callers (tests,
        # Models.py) sometimes construct activation tensors on the
        # default device while the truth_layer's buffers live on the
        # model's device; without this coercion the contradiction-check
        # matmul below trips a cross-device gather.
        vec = activation.detach().to(self.truths.device)

        bivector_mode = (
            basis is not None
            and getattr(basis, 'monotonic', False)
            and vec.shape[-1] % 2 == 0
        )

        if bivector_mode and degree < 0:
            vec = Ops._negation_kernel(vec, monotonic=True)
            stored_vec = vec * abs(degree)
        else:
            stored_vec = vec * degree
        self.truths[idx] = stored_vec
        self.count += 1
        self._nonempty = True  # record() only ever grows the store

        # Legacy contradiction warning: anti-parallel cosine only applies
        # to bitonic storage. Under bivector, A and not(A) land on
        # orthogonal paired indices (cosine 0, not -1), so this branch
        # is skipped.
        if not bivector_mode and idx > 0:
            existing = self.truths[:idx]
            s_norm = F.normalize(stored_vec.unsqueeze(0), dim=-1)
            e_norm = F.normalize(existing, dim=-1)
            sims = (s_norm @ e_norm.T).squeeze(0)
            worst = sims.min()
            if worst.item() < -0.7:
                j = sims.argmin().item()
                warnings.warn(
                    f"TruthLayer: new truth [{idx}] contradicts existing "
                    f"truth [{j}] (cosine similarity {worst.item():.3f})",
                    stacklevel=2,
                )

        return idx

    @torch.no_grad()
    def record_batch(self, activations: torch.Tensor, trust: torch.Tensor,
                     degree: float, basis=None) -> None:
        """Stage a batch of activations into the per-tick pending buffer.

        Unlike ``record()``, this method makes no per-cell storage decision
        inside the compute brick. Every entry in ``activations`` is staged
        with its associated ``trust`` value; ``compact()`` (called outside
        the brick) drops entries with trust below the threshold and
        promotes survivors to the persistent ``truths`` buffer.

        Args:
            activations: ``[N, nDim]`` activations to stage.
            trust: ``[N]`` per-entry trust scores in ``[0, 1]``. The caller
                computes these (typically magnitude-based, masked by
                ``valid_mask``).
            degree: scalar in ``[-1, 1]`` -- the DegreeOfTruth applied to
                every staged activation. Sign flips (negative degree)
                use the same bivector-aware path as ``record()``.
            basis: optional Basis with ``negation(monotonic=True)``. When
                provided and monotonic with even ``nDim``, enables the
                bivector-storage path for ``degree < 0``.

        No host syncs. The pending buffer's leading dim is bounded by
        ``4 * max_truths``; overflows are truncated (host-side bounds
        check on a Python int counter).
        """
        if activations.numel() == 0:
            return
        n = activations.shape[0]
        degree = max(-1.0, min(1.0, degree))
        # Pin to the buffer's device — same coercion as record() so
        # cross-device callers don't trip the in-place buffer write below.
        vec = activations.detach().to(self._pending_truths.device)

        bivector_mode = (
            basis is not None
            and getattr(basis, 'monotonic', False)
            and vec.shape[-1] % 2 == 0
        )

        if bivector_mode and degree < 0:
            vec = Ops._negation_kernel(vec, monotonic=True)
            stored = vec * abs(degree)
        else:
            stored = vec * degree

        # Bounds-check via Python int (no GPU sync).
        cap = self._pending_truths.shape[0] - self._pending_count
        n_take = min(n, cap)
        if n_take <= 0:
            return
        end = self._pending_count + n_take
        self._pending_truths[self._pending_count:end] = stored[:n_take]
        self._pending_trust[self._pending_count:end] = trust[:n_take].detach() \
            .to(self._pending_trust.device)
        self._pending_count = end

    @torch.no_grad()
    def compact(self, min_trust: float = 0.5) -> int:
        """Promote pending entries with trust >= ``min_trust`` to the
        persistent store. Resets the pending buffer.

        Intended call site: outer doc-streaming loop, AFTER the compute
        brick (forward + backward + optimizer.step). Lives outside the
        brick so the one host sync (``mask.sum().item()``) does not
        block CUDA-graph capture of the brick body.

        Returns the number of entries actually promoted.
        """
        if self._pending_count == 0:
            return 0
        pending = self._pending_truths[:self._pending_count]
        trust = self._pending_trust[:self._pending_count]
        mask = trust >= min_trust
        n_keep_t = mask.sum()
        n_keep = int(n_keep_t.item())  # one sync, outside the brick
        self._pending_count = 0
        if n_keep == 0:
            return 0
        survivors = pending[mask]
        cur = int(self.count.item())
        cap = self.max_truths - cur
        n_actual = min(n_keep, cap)
        if n_actual <= 0:
            return 0
        self.truths[cur:cur + n_actual] = survivors[:n_actual]
        self.count += n_actual
        self._nonempty = True  # n_actual >= 1 here (guarded above)
        return n_actual

    # -- LTM-backed view (see class docstring "LTM-BACKED MODE") --------

    def attach_ltm(self, store) -> None:
        """Bind the unified LTM store this layer mirrors. Bypasses
        nn.Module registration (the store already rides the state_dict on
        SymbolSpace; registering it here would duplicate its buffers)."""
        object.__setattr__(self, '_ltm', store)

    @property
    def ltm_backed(self):
        """The attached LTM store, or None (legacy standalone mode)."""
        return getattr(self, '_ltm', None)

    def _flatten_ltm_row(self, store, idx: int) -> torch.Tensor:
        """Read an idea's fused point, conformed to the content width."""
        cw = max(1, min(int(getattr(store, 'content_width', store.nDim)),
                        int(store.nDim)))
        vec = store.slots[idx, :cw]
        if cw == self.nDim:
            return vec
        out = vec.new_zeros(self.nDim)
        k = min(self.nDim, cw)
        out[:k] = vec[:k]
        return out

    @torch.no_grad()
    def sync_from_ltm(self) -> int:
        """The latest nonzero signed claims, each represented at its trust."""
        store = self.ltm_backed
        if store is None:
            return -1
        rows = store.trust[:len(store)].ne(0).nonzero().flatten().tolist()[-self.max_truths:]
        self.truths.zero_()
        self._sources, self._trusts = [], []
        for position,row in enumerate(rows):
            trust = float(store.trust[row])
            self.truths[position] = self._flatten_ltm_row(store,row).to(self.truths)*trust
            self._sources.append(store.occurrence_of(row))
            self._trusts.append(trust)
        self.count.fill_(len(rows))
        self._nonempty = bool(rows)
        self._pending_count = 0
        return len(rows)

    def query(self, activation: torch.Tensor, threshold: float = 0.9
              ) -> Optional[Tuple[int, float]]:
        """Find the closest stored truth to ``activation``.

        Compares against the *direction* of stored truths (normalised).
        The sign of the cosine similarity tells you consonance (+) vs
        dissonance (-) with the stored truth.

        Args:
            activation: (nDim,) or (B, nDim) query vector.
            threshold: minimum absolute cosine similarity to count as a match.

        Returns:
            (index, similarity) of the best match, or None if no match
            exceeds the threshold.  similarity > 0 means consonant with
            a positive truth or dissonant with a negative truth.
        """
        n = self.count.item()
        if n == 0:
            return None

        stored = self.truths[:n]                                 # (n, D)
        q = activation.detach()
        if q.ndim == 1:
            q = q.unsqueeze(0)                                   # (1, D)

        q_norm = torch.nn.functional.normalize(q, dim=-1)
        s_norm = torch.nn.functional.normalize(stored, dim=-1)
        sims = (q_norm @ s_norm.T).squeeze(0)                   # (n,)

        best_abs, best_idx = sims.abs().max(dim=0)
        if best_abs.item() < threshold:
            return None
        idx = best_idx.item()
        return (idx, sims[idx].item())

    # -- Truth Field ---------------------------------------------------

    def field(self, concepts: torch.Tensor, eps: float = 1e-8
              ) -> torch.Tensor:
        """Project stored truths into a scalar truth field over concepts.

        Because the DoT is baked into the stored vectors, the field
        naturally produces attractors for positive truths and dispersers
        for negative truths:

            field(c) = (1/n) Sigma_i  sim(c, truth_i)

        where ``truth_i = activation_i * degree_i``.

        Args:
            concepts: (B, N, D) concept vectors in ConceptualSpace.

        Returns:
            field: (B, N) scalar field in [-1, 1].
        """
        n = self.count.item()
        if n == 0:
            return torch.zeros(
                concepts.shape[0], concepts.shape[1],
                device=concepts.device, dtype=concepts.dtype,
            )

        stored = self.truths[:n]                                 # (n, D)

        c_norm = torch.nn.functional.normalize(
            concepts, dim=-1, eps=eps)                            # (B, N, D)
        # Don't normalize stored -- the magnitude carries the DoT
        # Use dot product: stronger DoT -> stronger field influence
        dots = torch.einsum('bnd,md->bnm', c_norm, stored)      # (B, N, n)
        truth_field = dots.sum(dim=-1) / (n + eps)               # (B, N)

        return truth_field.clamp(-1.0, 1.0)

    # -- Luminosity -----------------------------------------------------

    def _positive_poles(self, v: torch.Tensor) -> torch.Tensor:
        """Extract positive poles from a **paired-index** storage vector.

        Assumes ``v`` is laid out as repeated pairs
        ``[pos_0, neg_0, pos_1, neg_1, ...]`` over ``v.shape[-1] == 2K``.
        Even indices are positive poles; odd indices are negative poles.

        .. warning::
            This layout is **not** the current WholeSpace codebook layout,
            where each row is ``[pos_pole, neg_pole, where..., when...]``
            with a single leading bivector plus trailing positional data.
            Before calling ``luminosity``/``darkness``/
            ``tetralemma_balance_penalty`` with a symbol activation from the
            new codebook, **slice the leading bivector** via
            ``v[..., :2]`` at the call site. See basicmodel/doc/Spaces.md
            "Codebook shape" note for the mapping.
        """
        return v[..., 0::2]

    def _negative_poles(self, v: torch.Tensor) -> torch.Tensor:
        """Extract negative poles from a paired-index storage vector.

        See :meth:`_positive_poles` for the layout caveat regarding the
        new leading-bivector WholeSpace codebook.
        """
        return v[..., 1::2]

    # ``luminosity`` / ``area`` are now on the Mereology mixin
    # (bin/Mereology.py) -- callable as ``model.Luminosity()`` /
    # ``model.Area()`` on any concrete model.  TruthLayer no longer
    # carries its own luminosity surface; consumers either go through
    # the model or call ``Ops.hyperrectangle_volume`` directly.

    def darkness(self, pi_layer=None) -> torch.Tensor:
        """Diagnostic: ||relu(min(negative_poles(truths)))||.

        Mirror of ``luminosity`` on the negative-pole half of bivector
        storage. Elevated darkness means many truths have co-active
        negative poles (i.e. a shared "not-X" conjunction). Returns 0
        for non-bivector storage (odd last dim).
        """
        n = self.count.item()
        if n == 0:
            return torch.tensor(0.0, device=self.truths.device)

        stored = self.truths[:n]
        if pi_layer is not None:
            stored = pi_layer.reverse(stored)

        if stored.shape[-1] % 2 != 0:
            return torch.tensor(0.0, device=self.truths.device)

        neg = self._negative_poles(stored)
        conjunction = neg.min(dim=0).values
        return torch.relu(conjunction).norm()

    def tetralemma_balance_penalty(self, bivector_activation: torch.Tensor,
                               allow_excluded_middle: int = 1,
                               allow_contradiction: int = 1,
                               neither_threshold: float = 0.1) -> torch.Tensor:
        """Penalize forbidden corners of the quaternary truth lattice (tetralemma).

        ``bivector_activation`` is expected to be a `[..., 2K]` tensor in
        **paired-index** layout, where each consecutive pair ``(t+, t-)``
        encodes one concept's tetralemma corner:

            T = (1, 0)   F = (0, 1)
            N = (0, 0)   B = (1, 1)

        .. warning::
            The current WholeSpace codebook layout is
            ``[pos_pole, neg_pole, where..., when...]`` — a **single**
            leading bivector plus trailing positional template data, not
            repeated pairs. If passing a symbol activation from the new
            codebook, slice the leading bivector first
            (``sym_act[..., :2]``) to avoid applying tetralemma corner
            policy to positional-template dims. See
            basicmodel/doc/Spaces.md "Codebook shape" and
            basicmodel/doc/Philosophy.md.

        Flags control which corners are penalized:
            allow_excluded_middle == -1  =>  penalize N (force classical LEM)
            allow_excluded_middle ==  1  =>  permit N (Kleene default)
            allow_contradiction   ==  0  =>  penalize B (non-contradiction)
            allow_contradiction   ==  1  =>  permit B (paraconsistent / LP)

        ``neither_threshold`` is the activation level below which a concept
        is considered "dark" (no commitment). Scaled linearly so the penalty
        is well-behaved near the threshold.

        Returns a scalar tensor. Odd last dim -> returns 0 (non-bivector).
        """
        act = bivector_activation
        zero = act.new_tensor(0.0) if torch.is_tensor(act) else torch.tensor(0.0)
        if act is None or not torch.is_tensor(act):
            return zero
        if act.shape[-1] % 2 != 0:
            return zero

        pair = act.reshape(*act.shape[:-1], act.shape[-1] // 2, 2)
        t_pos = pair[..., 0]
        t_neg = pair[..., 1]

        total = zero
        if int(allow_excluded_middle) == -1:
            hottest = torch.maximum(t_pos, t_neg)
            total = total + torch.relu(
                act.new_tensor(float(neither_threshold)) - hottest
            ).mean()
        if int(allow_contradiction) == 0:
            total = total + (t_pos * t_neg).mean()
        return total

    # -- Mereological fusion -------------------------------------------

    def fusion(self, indices: torch.Tensor = None) -> torch.Tensor:
        """Mereological fusion (least upper bound) of stored truths.

        Returns the elementwise ``max`` across the stored truth set
        (or the rows selected by ``indices``) — the axis-aligned bounding
        hyperrectangle in bivector space. Every individual truth is
        componentwise dominated by the fusion: ``t_i <= fusion`` per dim.

        Under paired-index storage ``[2K]``, pairs ``(2k, 2k+1)`` encode
        concept k's ``(pos, neg)`` poles, so fusion tightens each pair to
        its per-truth maximum — the hyperrectangle's "top right" corner
        in the 2D ``(pos, neg)`` plane of every concept.

        Under the current WholeSpace codebook layout
        ``[pos_pole, neg_pole, where..., when...]``, fusion on raw stored
        rows also maxes the positional trailers; slice ``[..., :2]``
        at the call site for a pure bivector fusion.

        Returns a ``(D,)`` tensor in the same layout as stored truths, or
        a zero vector when no truths are stored.
        """
        n = int(self.count.item())
        if n == 0:
            return torch.zeros(self.truths.shape[-1], device=self.truths.device,
                               dtype=self.truths.dtype)
        stored = self.truths[:n] if indices is None else self.truths[indices]
        return stored.max(dim=0).values

    # -- Universality (Golden Rule) ------------------------------------

    def universality(self, subject, verb, obj, lifting_layer, symbolic_space,
                     model=None):
        """Golden rule: measure luminosity change from K(X,Y) + K(Y,X).

        1. Compute luminosity_before (baseline truth brightness).
        2. Apply SVO: lift(S, V, O) -> project -> temporarily store.
        3. Apply OVS: lift(O, V, S) -> project -> temporarily store.
        4. Compute luminosity_after.
        5. Return luminosity_after - luminosity_before.

        Positive = action preserves/increases illumination (kind).
        Negative = action diminishes illumination (unkind).

        Args:
            subject: [B, N, D] subject concepts.
            verb: [B, N, D] verb concepts.
            obj: [B, N, D] object concepts.
            lifting_layer: LiftingLayer for verb application.
            symbolic_space: WholeSpace for projection.
            model: ``Mereology``-mixed model providing
                ``Luminosity(truth_layer=...)``.  Required for the
                measure; when omitted (legacy callers) the method
                returns ``0.0`` so universality drops out of the
                training signal cleanly.

        Returns:
            Scalar universality score (Python float).
        """
        if model is None or not hasattr(model, 'Luminosity'):
            return 0.0
        ws = symbolic_space
        luminosity_before = float(model.Luminosity(truth_layer=self))

        # K(X, Y): original action SVO
        result_svo = lifting_layer.forward_transitive_svo(
            subject, verb, obj, ws)

        # K(Y, X): dual action OVS
        result_ovs = lifting_layer.forward_transitive_svo(
            obj, verb, subject, ws)

        # Project results to symbol space via WholeSpace.forward()
        ws.subspace.set_event(result_svo)
        svo_syms = ws.forward(ws.subspace).materialize()  # [B, N, symbol_dim]
        ws.subspace.set_event(result_ovs)
        ovs_syms = ws.forward(ws.subspace).materialize()  # [B, N, symbol_dim]

        # Temporarily extend truth store (average over batch and vectors)
        saved_count = self.count.item()
        basis = getattr(getattr(ws, 'subspace', None), 'basis', None)
        self.record(svo_syms.mean(dim=(0, 1)).detach(), degree=1.0, basis=basis)
        self.record(ovs_syms.mean(dim=(0, 1)).detach(), degree=1.0, basis=basis)

        luminosity_after = float(model.Luminosity(truth_layer=self))

        # Restore truth store
        self.count.fill_(saved_count)
        self._nonempty = saved_count > 0  # saved_count is host-side
        self.truths[saved_count:] = 0

        return luminosity_after - luminosity_before

    # -- Implication Derivation ----------------------------------------

    @torch.no_grad()
    def derive(self, part_fn, threshold: float = 0.7,
               attenuation: float = 0.8, basis=None) -> int:
        """Derive implied truths via pairwise mereological inference.

        For each pair of stored truths, checks if one is contained in
        the other (via ``part_fn``).  When the parthood score exceeds
        *threshold*, a new implied truth is recorded with attenuated DoT.

        Args:
            part_fn: callable(left, right) -> parthood score tensor.
                     Typically a ``PartLayer().compose`` from
                     ``GRAMMAR_LAYER_CLASSES['part']`` (post-2026-05-01
                     refactor; was ``SyntacticLayer.partForward``).
            threshold: minimum parthood score to derive an implication.
            attenuation: DoT scaling to prevent runaway chains.
            basis: optional Basis forwarded to record() for bivector storage.

        Returns:
            Number of new derived truths.
        """
        n = self.count.item()
        if n < 2:
            return 0

        stored = self.truths[:n]
        norms = stored.norm(dim=-1)
        derived = 0

        for i in range(n):
            if norms[i] < 1e-6:
                continue
            for j in range(n):
                if i == j or norms[j] < 1e-6:
                    continue
                if self.count >= self.max_truths:
                    return derived

                score = part_fn(
                    stored[i].unsqueeze(0), stored[j].unsqueeze(0), None)
                if isinstance(score, torch.Tensor):
                    score = score.mean().item()
                if score > threshold:
                    # Direction of truth_j, degree attenuated by score
                    direction = F.normalize(stored[j].unsqueeze(0), dim=-1).squeeze(0)
                    # Sign of truth_i's DoT (positive or negative truth)
                    sign_i = 1.0 if stored[i].mean().item() >= 0 else -1.0
                    degree = attenuation * score * sign_i
                    self.record(direction, degree, basis=basis)
                    derived += 1

        return derived

    # -- Consistency Scoring -------------------------------------------

    @torch.no_grad()
    def consistency(self, sim_threshold: float = 0.7,
                    pair_threshold: float = 0.3,
                    basis=None,
                    part_threshold: float = 0.3,
                    return_report: bool = False):
        """Detect logical contradictions within stored truths.

        Default (``return_report=False``) returns a scalar score for
        back-compat. With ``return_report=True`` returns
        ``(score, contradictions)`` where ``contradictions`` is a list
        of ``(idx_i, idx_j, description)`` tuples describing cross-truth
        part-of relations with opposite sign polarity.

        Bivector path (even last dim):
        - Scalar (default): 1 - (fraction of (truth, concept) slots that
          are BOTH-hot within a single truth). Anti-parallel cosine is
          NOT a contradiction; under bivector encoding A and not(A)
          land on orthogonal paired indices.
        - Report path: ignores within-truth BOTH (valid catuṣkoṭi) and
          instead emits one entry per cross-truth pair (i, j) where
          ``max(basis.part(i, j), basis.part(j, i)) >= part_threshold``
          and the two truths have opposite sign polarity (one mostly
          positive-pole, the other mostly negative-pole). When
          ``basis`` is omitted, a structural proxy via positive-pole
          overlap ratio is used so the caller still gets a report.

        Legacy path (odd last dim): two truths pointing in opposite
        directions (anti-parallel cosine) represent a contradiction;
        the report path simply emits those anti-parallel pairs.

        Args:
            sim_threshold: legacy cosine threshold for anti-parallel
                truths to count as conflicting.
            pair_threshold: bivector threshold above which both poles
                of a concept are considered co-active (BOTH).
            basis: optional Basis with a ``part(a, b, monotonic=True)``
                method. Used only by the report path; omit for the
                scalar default.
            part_threshold: minimum part-of score to count (i, j) as a
                containment relation under the report path.
            return_report: when True, return ``(score, contradictions)``.

        Returns:
            Scalar in [0, 1] where 1 = fully consistent, OR a tuple
            ``(score, contradictions)`` when ``return_report=True``.
        """
        n = self.count.item()
        if n < 1:
            score = torch.tensor(1.0, device=self.truths.device)
            return (score, []) if return_report else score

        stored = self.truths[:n]
        bivector = stored.shape[-1] % 2 == 0

        if return_report:
            contradictions = self._detect_contradictions(
                stored, basis, part_threshold, sim_threshold
            )
            n_pairs = max(1, (n * (n - 1)) // 2)
            score = torch.tensor(
                float(max(0.0, 1.0 - len(contradictions) / n_pairs)),
                device=self.truths.device,
            )
            return score, contradictions

        # Scalar back-compat path.
        if bivector:
            pos = self._positive_poles(stored)
            neg = self._negative_poles(stored)
            both_hot = (pos > pair_threshold) & (neg > pair_threshold)
            total = both_hot.numel()
            if total == 0:
                return torch.tensor(1.0, device=self.truths.device)
            frac = both_hot.float().mean()
            return (1.0 - frac).clamp(0.0, 1.0).to(self.truths.device)

        # Legacy pairwise anti-parallel check.
        if n < 2:
            return torch.tensor(1.0, device=self.truths.device)

        norms = stored.norm(dim=-1)
        valid = norms > 1e-6
        if valid.sum() < 2:
            return torch.tensor(1.0, device=self.truths.device)

        directions = F.normalize(stored[valid], dim=-1)
        sim_matrix = directions @ directions.T
        m = directions.shape[0]

        n_conflicts = 0
        n_pairs = 0
        for i in range(m):
            for j in range(i + 1, m):
                n_pairs += 1
                if sim_matrix[i, j] < -sim_threshold:
                    n_conflicts += 1

        if n_pairs == 0:
            return torch.tensor(1.0, device=self.truths.device)
        return torch.tensor(1.0 - n_conflicts / n_pairs,
                            device=self.truths.device)

    def _detect_contradictions(self, stored, basis, part_threshold,
                               sim_threshold):
        """Return List[(i, j, description)] of cross-truth contradictions.

        Bivector: pair (i, j) is a contradiction when one is a
        part-of the other (``max(part(i, j), part(j, i)) >=
        part_threshold``) and the two have opposite sign polarity.
        Legacy (odd last dim): pair is a contradiction when cosine
        similarity is below ``-sim_threshold``.
        """
        n = stored.shape[0]
        contradictions = []
        if n < 2:
            return contradictions

        if self.ltm_backed is not None:
            # The view scales the idea by signed trust. Recover its content
            # for the existing containment read, and take polarity from the
            # trust itself: coordinate parity cannot identify a claim's sign.
            for i in range(n):
                for j in range(i + 1, n):
                    left, right = self._trusts[i], self._trusts[j]
                    if left * right >= 0:
                        continue
                    a, b = stored[i] / left, stored[j] / right
                    score = max(self._part_score(a, b, basis),
                                self._part_score(b, a, basis))
                    if score >= part_threshold:
                        contradictions.append((i, j,
                            f'part-of (score={score:.2f}) with opposite trust'))
            return contradictions

        bivector = stored.shape[-1] % 2 == 0

        if bivector:
            for i in range(n):
                for j in range(i + 1, n):
                    p_ij = self._part_score(stored[i], stored[j], basis)
                    p_ji = self._part_score(stored[j], stored[i], basis)
                    score = max(p_ij, p_ji)
                    if score < part_threshold:
                        continue
                    if self._sign(stored[i]) == self._sign(stored[j]):
                        continue
                    contradictions.append(
                        (i, j,
                         f"part-of (score={score:.2f}) with opposite "
                         f"sign polarity")
                    )
            return contradictions

        # Legacy: anti-parallel pairs.
        norms = stored.norm(dim=-1)
        for i in range(n):
            if norms[i] < 1e-6:
                continue
            ni = F.normalize(stored[i].unsqueeze(0), dim=-1).squeeze(0)
            for j in range(i + 1, n):
                if norms[j] < 1e-6:
                    continue
                nj = F.normalize(stored[j].unsqueeze(0), dim=-1).squeeze(0)
                sim = float((ni * nj).sum().item())
                if sim < -sim_threshold:
                    contradictions.append(
                        (i, j, f"anti-parallel (cos={sim:.2f})")
                    )
        return contradictions

    def _part_score(self, a, b, basis):
        """Scalar part-of score for (a, b). Uses basis when provided,
        otherwise a positive-pole overlap proxy on bivector storage."""
        if basis is not None and hasattr(basis, "part"):
            score = basis.part(a, b, monotonic=True, scalar=True)
            if torch.is_tensor(score):
                return float(score.mean().item())
            return float(score)
        # Structural proxy: how much of b's positive-pole energy is
        # covered by a's positive-pole energy.
        if a.shape[-1] % 2 == 0:
            a_pos = self._positive_poles(a)
            b_pos = self._positive_poles(b)
            denom = float(b_pos.abs().sum().item()) + 1e-8
            return float(torch.minimum(a_pos, b_pos).sum().item()) / denom
        denom = float(b.abs().sum().item()) + 1e-8
        return float(torch.minimum(a, b).clamp_min(0).sum().item()) / denom

    def _sign(self, v):
        """Return +1 if v is predominantly positive-pole, -1 otherwise.

        Bivector: compare summed positive-pole mass to summed
        negative-pole mass. Legacy: use the sign of the mean activation.
        """
        if v.shape[-1] % 2 == 0:
            pos = self._positive_poles(v).abs().sum().item()
            neg = self._negative_poles(v).abs().sum().item()
            return 1 if pos >= neg else -1
        return 1 if v.mean().item() >= 0 else -1

    def suggest_clarifications(self, basis=None,
                               part_threshold: float = 0.3) -> list:
        """Report contradictory claims by generated wording and retained time."""
        _, contradictions = self.consistency(
            basis=basis, part_threshold=part_threshold, return_report=True)
        store = self.ltm_backed
        def label(index):
            reference = self._sources[index] if index < len(self._sources) else None
            if store is None or reference is None:
                return f'truth #{index}'
            row = store.location(reference)
            owner = store.owner()
            model = None if owner is None else owner.__dict__.get('_model')
            wording = ''
            if model is not None:
                wording = model._describe_claim(store, row)
            return (f'{wording} ' if wording else '') + f'(time {store.row_name(row)})'
        return [f'{label(i)} (trust={self._trusts[i]:g}) and '
                f'{label(j)} (trust={self._trusts[j]:g}) contradict.'
                for i,j,_ in contradictions]

    # -- Client-facing paraconsistent assessment ---------------------

    @torch.no_grad()
    def assess(self, basis=None):
        """Terminal paraconsistent read of the truth accumulator.

        Returns per-region ``support`` / ``conflict`` / ``ignorance``
        in ``[0, 1]`` (the only legitimate terminal bivector surface --
        every inter-component wire is a single signed scalar; this
        client-facing assessment recovers the catuskoti corners from
        the accumulated TruthSet)::

            support   = aP * (1 - aN)             net affirmation
            conflict  = aP * R_N + aN * R_P       the set both affirms
                                                  AND denies (contested)
            ignorance = (1 - max(aP, aN))
                        * (1 - max(R_P, R_N))     the set is silent

        ``aP`` / ``aN`` are the affirming / denying poles of the
        TruthSet's mean signed Degree-of-Truth; ``R_P`` / ``R_N`` are
        its strongest affirming / denying evidence. Keeping ``conflict``
        (a TruthSet that splits on a proposition) distinct from
        ``ignorance`` (a TruthSet silent on it) is exactly the
        degeneracy a scalar ``aP - aN`` collapse loses -- the reason
        the accumulator stays the paraconsistent surface while the
        wire is scalar. ``basis`` is accepted for signature parity with
        ``consistency`` / ``suggest_clarifications``; unused here.
        """
        n = self.count.item()
        if n == 0:
            return {"support": 0.0, "conflict": 0.0, "ignorance": 1.0}
        stored = self.truths[:n]
        # Per-truth signed Degree-of-Truth (mean activation; sign = the
        # belief direction baked in by record()).
        s = stored.mean(dim=-1)                          # [n]
        pos = torch.relu(s)                              # affirming
        neg = torch.relu(-s)                             # denying
        aP = float(pos.mean().item())                    # net affirmation
        aN = float(neg.mean().item())                    # net denial
        R_P = float(pos.max().item())                    # strongest affirm
        R_N = float(neg.max().item())                    # strongest deny
        support = aP * (1.0 - aN)
        conflict = aP * R_N + aN * R_P
        ignorance = (1.0 - max(aP, aN)) * (1.0 - max(R_P, R_N))
        clamp = lambda x: max(0.0, min(1.0, float(x)))
        return {
            "support": clamp(support),
            "conflict": clamp(conflict),
            "ignorance": clamp(ignorance),
        }

    # -- TruthLoss: incompatible evidence -----------------------------

    def falsity_penalty(self, symbol_states, basis):
        """Differentiable overlap with the TruthSet's opposite evidence.

        Stored affirmations and denials keep their separate maxima. An
        agreeing or unknown proposition has no opposite overlap; a denial
        of an affirmed coordinate has positive cost. The lattice union
        preserves both poles, so its norm cannot measure contradiction.
        ``basis`` names the symbolic carrier shared by both operands.
        """
        n = int(self.count)
        if n == 0:
            return symbol_states.new_tensor(0.)
        stored = self.truths[:n]
        positive = stored.relu().amax(0)
        negative = (-stored).relu().amax(0)
        propositions = symbol_states.reshape(-1, stored.shape[-1])
        conflict = (torch.minimum(positive, (-propositions).relu())
                    + torch.minimum(negative, propositions.relu()))
        return conflict.norm(dim=-1).mean()

    # -- Maintenance ---------------------------------------------------

    @torch.no_grad()
    def prune(self, min_norm: float = 1e-6):
        """Remove near-zero entries (truths with DoT ~= 0).

        Compacts the store in-place.
        """
        n = self.count.item()
        if n == 0:
            return
        norms = self.truths[:n].norm(dim=-1)
        keep = norms > min_norm
        kept = self.truths[:n][keep]
        new_n = kept.shape[0]
        self.truths[:new_n] = kept
        self.truths[new_n:] = 0
        self.count.fill_(new_n)
        self._nonempty = new_n > 0  # new_n is a host-side tensor shape

    @torch.no_grad()
    def orthogonalize(self, sim_threshold: float = 0.85):
        """Remove redundant truths using luminosity as the quality measure.

        For each pair with |cosine similarity| > sim_threshold, the truth
        contributing less to luminosity is removed.  Luminosity measures
        the norm of the positive conjunction across all truths -- dropping
        a redundant entry barely changes it, while dropping a unique entry
        reduces it.

        Args:
            sim_threshold: similarity above which two truths are considered
                near-duplicates.  Default 0.85.

        Returns:
            Number of truths removed.
        """
        n = self.count.item()
        if n < 2:
            return 0

        stored = self.truths[:n]
        norms = stored.norm(dim=-1)
        valid = norms > 1e-6
        if valid.sum() < 2:
            return 0

        directions = F.normalize(stored, dim=-1)
        sim_matrix = directions @ directions.T           # (n, n)

        # Find redundant pairs (|sim| > threshold, excluding diagonal)
        remove = set()
        for i in range(n):
            if i in remove or not valid[i]:
                continue
            for j in range(i + 1, n):
                if j in remove or not valid[j]:
                    continue
                if sim_matrix[i, j].abs().item() > sim_threshold:
                    # Drop whichever contributes less to luminosity
                    lum_without_i = self._luminosity_without(i)
                    lum_without_j = self._luminosity_without(j)
                    # Keep the one whose removal hurts luminosity more
                    if lum_without_i >= lum_without_j:
                        remove.add(i)
                    else:
                        remove.add(j)

        if not remove:
            return 0

        # Compact: keep non-removed entries
        keep_mask = torch.ones(n, dtype=torch.bool, device=stored.device)
        for idx in remove:
            keep_mask[idx] = False
        kept = stored[keep_mask]
        new_n = kept.shape[0]
        self.truths[:new_n] = kept
        self.truths[new_n:] = 0
        self.count.fill_(new_n)
        self._nonempty = new_n > 0  # new_n is a host-side tensor shape
        return len(remove)

    def _luminosity_without(self, exclude_idx: int) -> float:
        """Luminosity with one truth excluded (for orthogonalization)."""
        n = self.count.item()
        indices = [i for i in range(n) if i != exclude_idx]
        if not indices:
            return 0.0
        subset = self.truths[indices]
        if subset.shape[-1] % 2 == 0:
            subset = self._positive_poles(subset)
        conjunction = subset.min(dim=0).values
        return torch.relu(conjunction).norm().item()

    # -- Consolidated truth computation (Phase 1: bivector retirement) --
    # These four methods own the truth-store computation that previously
    # lived on the model (Mereology._luminosity_truth_fold,
    # Models.isConsistent/ground/extrapolate). The bivector poles stay
    # internal to this accumulator; callers delegate here.

    def luminosity(self, sym=None) -> float:
        """Catuṣkoṭi luminosity of the truth store, computed on the codes.

        MeronomySpec §3 (rev 2026-06-10b). Per conceptual dimension
        ``k``, the stored signed references split into the true/false
        pole bivector — coverage, not mass: pole strength is already baked
        into stored magnitudes, and duplicate truths must not inflate the
        area —

            T_k = max_i relu(+truths[i, k])
            F_k = max_i relu(-truths[i, k])

            luminosity = mean_k [ (T_k - F_k) - min(T_k, F_k) ]

        clamped to ``[-1, 1]``: total area weighted by sign, minus the
        regions where the sign differs (contradictory evidence — the
        catuṣkoṭi B corner). Per-dimension corners: T-only ⇒ ``+T``,
        F-only ⇒ ``-F``, both ⇒ ``-min(T, F)``, neither ⇒ ``0``.

        Computed directly over the stored codes — no pullback to the
        mereological ground: the §4 weight law puts the parthood
        geometry on the codes themselves, so code-space_role areas are a
        registration-maintained approximation of ground areas (§5;
        exact at mint, degrading conservatively under mixing). The
        previous implementation decoded every row through
        ``sym.decode_to_concept`` and folded sequentially (order-
        dependent, and effectively stubbed: it returned 0.0 whenever
        ``sym`` was absent); ``sym`` is retained for call-site
        compatibility and ignored.

        Paired-index bivector rows (``record`` with a monotonic basis)
        are outside this measure's domain: their poles are orthogonal
        by construction (no sign opposition arises), so such stores
        read as pure positive area; B-corner policy for that layout
        lives in ``tetralemma_balance_penalty``.
        """
        n = int(self.count.item())
        if n == 0:
            return 0.0
        stored = self.truths[:n]
        T = stored.clamp(min=0).max(dim=0).values
        F = (-stored).clamp(min=0).max(dim=0).values
        lum = ((T - F) - torch.minimum(T, F)).mean().item()
        return max(-1.0, min(1.0, lum))

    # -- The absolute corpus's duties (GrammarOpsPass §6; author
    # sign-off 2026-06-11) ----------------------------------------------
    #
    # The absolute truth set is a CONSISTENT CORPUS governing admission:
    # it (1) governs the admissibility of new truths/beliefs, (2) serves
    # as the basis for causal reasoning (relations between ideas live in
    # the relation rows in ``LTM0`` and NEVER enter this store or
    # its luminosity), and (3) provides user feedback on the truth of a
    # statement. The conflict region ``min(T_k, F_k)`` is MEASURED,
    # never stored; the preemption/admissibility statistic is its
    # per-dimension MAX — one sharply contested witness interrupts,
    # where a mean would dilute it away across nDim.

    def conflict_profile(self, extra=None):
        """Per-dimension contested mass ``min(T_k, F_k)`` over the
        absolute store, optionally with candidate row(s) ``extra``
        added (measured, never stored — the candidate is NOT recorded).
        Returns a ``[nDim]`` tensor; zeros when the store is empty and
        no candidate is given."""
        n = int(self.count.item())
        rows = [self.truths[:n]] if n else []
        if extra is not None:
            rows.append(
                extra.reshape(-1, self.nDim).to(self.truths))
        if not rows:
            return torch.zeros(self.nDim)
        stored = torch.cat(rows, dim=0)
        T = stored.clamp(min=0).max(dim=0).values
        F = (-stored).clamp(min=0).max(dim=0).values
        return torch.minimum(T, F)

    def conflict_mass(self, extra=None) -> float:
        """The preemption / admissibility statistic (§6): the
        per-dimension MAX of :meth:`conflict_profile`."""
        prof = self.conflict_profile(extra=extra)
        return float(prof.max().item()) if prof.numel() else 0.0

    def admissible(self, candidate, threshold=0.5) -> bool:
        """Admission governance (duty 1): a candidate truth/belief is
        admissible iff admitting it would keep the corpus's conflict
        mass at or below ``threshold``. A commit-point gate — the
        measure itself is soft and stored nowhere; callers that want
        legacy unconditional recording simply don't consult it."""
        return self.conflict_mass(extra=candidate) <= float(threshold)

    def preemption_signal(self, threshold=0.5, hysteresis=0.1,
                          extra=None):
        """Preattention trigger (§6): threshold + hysteresis on the
        absolute set's conflict mass. ``extra`` carries the percept
        stream's contested candidate(s) — conflict between incoming
        evidence and the parse's commitments captures the serial
        thread. Fires when the mass exceeds ``threshold``; once fired,
        stays fired until the mass falls below ``threshold -
        hysteresis`` (chatter guard). Returns ``(mass, fired)``.

        The latch (``_preempt_active``) is a plain transient attribute:
        measured-not-stored binds epistemic content; this is controller
        state, absent from ``state_dict``.
        """
        mass = self.conflict_mass(extra=extra)
        active = bool(getattr(self, '_preempt_active', False))
        th = float(threshold)
        if active:
            active = mass > th - float(hysteresis)
        else:
            active = mass > th
        self._preempt_active = active
        return mass, active

    def truth_of(self, statement, threshold=0.6):
        """User truth feedback (duty 3): the graded truth of one
        statement code against the corpus.

        Returns ``dict(truth, contested, grounded)``: ``truth`` in
        ``[-1, 1]`` is the signed cosine agreement of the
        best-matching stored truth (0.0 when nothing matches above
        ``threshold`` — unknown, not false); ``contested`` is the
        conflict mass the statement would join (duty 1's measure,
        reused); ``grounded`` says whether any stored truth spoke.
        """
        st = statement.reshape(-1)[: self.nDim].to(self.truths)
        n = int(self.count.item())
        contested = self.conflict_mass(extra=st)
        if n == 0 or float(st.norm()) == 0.0:
            return {'truth': 0.0, 'contested': contested,
                    'grounded': False}
        stored = self.truths[:n]
        sims = F.normalize(stored, dim=-1) @ (st / st.norm())
        best = sims[sims.abs().argmax()]
        grounded = bool(best.abs().item() > float(threshold))
        return {'truth': float(best.item()) if grounded else 0.0,
                'contested': contested,
                'grounded': grounded}

    def isConsistent(self):
        """Fold signed observations via the catalogue's mean for consistency.

        Consolidated from ``Models.BaseModel.isConsistent``. Conflicting
        +/- assertions cancel dimensions. Returns
        ``dict(consistent, score, sites, union_vector)``.
        """
        n = self.count.item()
        if n == 0:
            return {'consistent': True, 'score': 1.0,
                    'sites': torch.tensor([]), 'union_vector': torch.tensor([])}

        stored = self.truths[:n]
        from Language import SumLayer
        mean = SumLayer()
        union = stored[0].clone()
        for i in range(1, n):
            union = mean.compose(union, stored[i])

        score = union.abs().mean().item()
        threshold = 0.1
        weak_dims = (union.abs() < threshold).nonzero(as_tuple=True)[0]
        consistent = len(weak_dims) == 0 or score > 0.5

        return {
            'consistent': consistent,
            'score': score,
            'sites': weak_dims,
            'union_vector': union,
        }

    @torch.no_grad()
    def ground(self, activation, threshold=0.6, model=None):
        """Minimal-subset entailment of a query against stored truths.

        Consolidated from ``Models.BaseModel.ground``. Partition-aware
        filtering uses ``model._partitions`` / ``model._activation_order``
        when a model handle is supplied; otherwise it degrades to a
        plain cosine match. Returns
        ``dict(grounded, basis, trace, confidence)``.
        """
        n = self.count.item()
        if n == 0:
            return {'grounded': False, 'basis': [], 'trace': [], 'confidence': 0.0}

        stored = self.truths[:n]
        partitions = getattr(model, '_partitions', None) if model is not None else None

        query_order = None
        if partitions is not None and len(partitions) > 1:
            query_order = model._activation_order(activation, partitions)

        activation = activation.to(stored.device)

        a_norm = F.normalize(activation.unsqueeze(0), dim=-1)
        s_norm = F.normalize(stored, dim=-1)
        sims = (a_norm @ s_norm.T).squeeze(0)

        if query_order is not None and partitions is not None:
            for i in range(n):
                truth_order = model._activation_order(stored[i], partitions)
                if truth_order != query_order:
                    sims[i] = 0.0

        mask = sims.abs() > threshold
        basis_indices = mask.nonzero(as_tuple=True)[0].tolist()

        if not basis_indices:
            from Language import GRAMMAR_LAYER_CLASSES
            part_cls = GRAMMAR_LAYER_CLASSES.get('part')
            part_inst = part_cls() if part_cls is not None else None
            part_fn = (lambda left, right, _inst=part_inst, **kw:
                       _inst.compose(left, right)) if part_inst is not None else None
            max_depth = 3
            for depth in range(max_depth):
                if part_fn is None:
                    break
                derived = self.derive(part_fn, threshold=threshold)
                if derived == 0:
                    break
                n_new = self.count.item()
                stored_new = self.truths[:n_new]
                s_norm_new = F.normalize(stored_new, dim=-1)
                sims_new = (a_norm @ s_norm_new.T).squeeze(0)
                mask_new = sims_new.abs() > threshold
                basis_indices = mask_new.nonzero(as_tuple=True)[0].tolist()
                if basis_indices:
                    break

        if not basis_indices:
            return {'grounded': False, 'basis': [], 'trace': [], 'confidence': 0.0}

        basis_sims = sims[:self.count.item()][basis_indices] if basis_indices else torch.tensor([0.0])
        basis_norms = stored[:self.count.item()][basis_indices].norm(dim=-1)
        confidence = (basis_sims * basis_norms).sum().item() / max(len(basis_indices), 1)
        confidence = max(-1.0, min(1.0, confidence))

        trace = [{'index': idx, 'similarity': sims[idx].item() if idx < len(sims) else 0.0}
                 for idx in basis_indices]

        return {
            'grounded': True,
            'basis': basis_indices,
            'trace': trace,
            'confidence': confidence,
        }

    @torch.no_grad()
    def extrapolate(self, model=None, seed_indices=None, max_new=64,
                    attenuation=0.8):
        """Generalize ``derive()`` to all two-argument grammar methods.

        Consolidated from ``Models.BaseModel.extrapolate``. Requires a
        model handle for the WholeSpace/ConceptualSpace context, the
        luminosity non-decrease gate, partition-aware ordering and the
        basis. Returns ``dict(added, rejected)``.
        """
        n = self.count.item()
        if n < 2:
            return {'added': [], 'rejected': []}

        stored = self.truths[:n]
        partitions = getattr(model, '_partitions', None) if model is not None else None

        two_arg_rules = ['union', 'intersection', 'isEqual', 'part']

        indices = seed_indices if seed_indices is not None else list(range(n))
        added = []
        rejected = []

        ws = getattr(model, 'wholeSpace', None) if model is not None else None
        from Language import GRAMMAR_LAYER_CLASSES
        rule_kernels = {}
        for rule_name in two_arg_rules:
            cls = GRAMMAR_LAYER_CLASSES.get(rule_name)
            if cls is not None:
                try:
                    rule_kernels[rule_name] = cls()
                except TypeError:
                    pass

        basis = model._get_basis() if model is not None else None

        for i in indices:
            if stored[i].norm() < 1e-6:
                continue
            for j in indices:
                if i == j or stored[j].norm() < 1e-6:
                    continue
                if len(added) >= max_new:
                    return {'added': added, 'rejected': rejected}

                if partitions is not None and len(partitions) > 1:
                    order_i = model._activation_order(stored[i], partitions)
                    order_j = model._activation_order(stored[j], partitions)
                    if order_i != order_j:
                        continue

                for rule_name in two_arg_rules:
                    kernel = rule_kernels.get(rule_name)
                    if kernel is None:
                        continue
                    try:
                        candidate = kernel.compose(
                            stored[i].unsqueeze(0),
                            stored[j].unsqueeze(0))
                    except Exception:
                        continue
                    if candidate is None:
                        continue
                    candidate = candidate.squeeze(0)

                    if candidate.norm() < 1e-6:
                        continue

                    if ws is not None and model is not None:
                        lum_before = model.Luminosity(truth_layer=self)
                    else:
                        lum_before = 0.0
                    saved_count = self.count.item()

                    dot_i = stored[i].norm().item()
                    dot_j = stored[j].norm().item()
                    degree = attenuation * min(dot_i, dot_j)

                    direction = F.normalize(candidate.unsqueeze(0), dim=-1).squeeze(0)
                    self.record(direction, degree, basis=basis)
                    if ws is not None and model is not None:
                        lum_after = model.Luminosity(truth_layer=self)
                    else:
                        lum_after = lum_before

                    delta = float(lum_after) - float(lum_before)

                    if delta >= 0:
                        added.append(self.count.item() - 1)
                    else:
                        self.count.fill_(saved_count)
                        self.truths[saved_count:] = 0
                        rejected.append((i, j, rule_name, delta))

        return {'added': added, 'rejected': rejected}

    def is_empty(self) -> bool:
        """True iff no truths are stored -- sync-free.

        Mirror of ``len(self) == 0`` that reads the host-side
        ``_nonempty`` flag instead of ``count.item()``, so the in-brick
        consumer (``SymbolSpace.truth_modulated_loss``) does not force a
        GPU->host sync (CUDA-graph-capture contract; see
        doc/BrickHostSyncStatus.md residual F).
        """
        return not self._nonempty

    def clear(self) -> None:
        """Reset the store to empty (count, sources, trusts, flag).

        Single atomic reset so ``_nonempty`` cannot drift from
        ``count`` -- callers must not zero ``count`` directly.
        """
        self.count.zero_()
        self._sources = []
        self._trusts = []
        self._nonempty = False

    def __len__(self):
        """Number of stored elements."""
        return self.count.item()

    def __repr__(self):
        """Debug-friendly representation."""
        return (f"TruthLayer(nDim={self.nDim}, "
                f"truths={self.count.item()}/{self.max_truths})")

    # -- Test ----------------------------------------------------------

    @staticmethod
    def test():
        """Self-test; verifies the round-trip / invariant."""
        D = 32
        tl = TruthLayer(D, max_truths=64)
        assert len(tl) == 0

        # Record truths -- DoT is baked into the stored activation
        t1 = torch.randn(D)
        t2 = torch.randn(D)
        idx1 = tl.record(t1, degree=0.9)
        idx2 = tl.record(t2, degree=-0.7)
        assert len(tl) == 2

        # Stored vector = activation * degree
        assert torch.allclose(tl.truths[0], t1 * 0.9, atol=1e-6)
        assert torch.allclose(tl.truths[1], t2 * -0.7, atol=1e-6)

        # Query -- exact match (high similarity)
        result = tl.query(t1, threshold=0.8)
        assert result is not None
        assert result[0] == 0
        assert result[1] > 0  # consonant with positive truth

        # Query -- no match for random vector
        result = tl.query(torch.randn(D), threshold=0.99)
        assert result is None

        # Field projection
        concepts = torch.randn(2, 8, D)
        f = tl.field(concepts)
        assert f.shape == (2, 8)
        assert f.min() >= -1.0 and f.max() <= 1.0

        # Prune near-zero (DoT ~= 0 produces near-zero stored vector)
        tl.record(torch.randn(D), degree=0.0)
        assert len(tl) == 3
        tl.prune(min_norm=1e-6)
        assert len(tl) == 2

        # -- Luminosity --------------------------------------------
        # Luminosity is now a Mereology measure on the model itself
        # (see bin/Mereology.py); the standalone TruthLayer.luminosity
        # surface was removed when WholeSpace.luminosity migrated.
        # The new measure is exercised in test/test_mereology.py.

        # -- Consistency -------------------------------------------
        tl3 = TruthLayer(D, max_truths=64)
        # Two consistent truths (same direction, same sign)
        v = torch.randn(D)
        tl3.record(v, degree=0.9)
        tl3.record(v * 1.1, degree=0.8)
        assert tl3.consistency().item() == 1.0, "same-sign truths should be consistent"

        # Add contradictory truth (same direction, opposite sign)
        tl3.record(v, degree=-0.9)
        c = tl3.consistency().item()
        assert c < 1.0, f"contradictory truth should lower consistency: {c}"

        # Empty / single truth -> consistent
        tl4 = TruthLayer(D, max_truths=64)
        assert tl4.consistency().item() == 1.0
        tl4.record(torch.randn(D), degree=0.5)
        assert tl4.consistency().item() == 1.0

        # -- Universality -----------------------------------------
        # PiLayer maps activations [B, N] -> [B, nSym].
        # TruthLayer nDim must match nSym (symbol dimension).
        B, N = 2, 4
        nSym = 6
        tl5 = TruthLayer(nSym, max_truths=64)
        # Store a "positive" moral axiom
        axiom = torch.rand(nSym) * 0.5 + 0.25  # positive vector
        tl5.record(axiom, degree=1.0)

        S = torch.randn(B, N, D)
        V = torch.randn(B, N, D)
        O = torch.randn(B, N, D)

        # Mock symbolic space: expose ``sigma`` attribute (the canonical
        # surface after the C->S swap to SigmaLayer on WholeSpace).
        _sigma = SigmaLayer(N, nSym, monotonic=True, invertible=True,
                            nonlinear=True)
        class _MockSS:
            """Test double for WholeSpace exposing only a ``sigma`` attribute.

            TruthLayer's record / record_svo path reads
            ``symbolic_space.sigma`` to project SVO vectors into the
            symbolic activation space; this mock supplies a real
            ``SigmaLayer`` for those tests.
            """
            sigma = _sigma
        mock_ss = _MockSS()
        lifting = LiftingLayer(nVerbs=8, nDim=D)

        # Universality requires a Mereology-mixed model for the
        # luminosity measure; without one (this is a unit test that
        # builds a bare TruthLayer) the method returns 0.0 cleanly.
        u_score = tl5.universality(S, V, O, lifting, mock_ss)
        assert u_score == 0.0, (
            "universality without `model=` should return 0.0; "
            f"got {u_score}")
        # Truth store should be untouched on the no-model fast path.
        assert len(tl5) == 1, f"truth store not restored: {len(tl5)}"

        print("TruthLayer tests passed.")


class WhatInteractionMemory(LevelledThoughtHistory):
    """One per-row owner of chronological ordinary and legacy thought history.

    Ordinary ``ThoughtRecord`` content and level transitions share this owner's
    existing deque. Suspended contexts are derived by replay, never owned by a
    second stack. Only a closed legacy prefix may precede ordinary history.

    The compatibility API retains the earlier What contract: each ``LTMSlot`` has
    independently optional input / output halves; an input-only slot pushes
    an unanswered question, an output-only slot pops the newest one (LIFO),
    a complete slot has no stack effect.  The stack is the imbalance of the
    chronological sequence -- there is no frame object and opening slots
    are never edited in place. SymbolSpace owns one memory independently
    of whether sentence expectation is enabled.

    Credit boundary (spec 8.2): ``detach_mode == "slot"`` detaches every
    value at append (the established behaviour).  ``detach_mode ==
    "episode"`` keeps values appended after ``begin_thought_episode`` (or the
    ``begin_thought_episode``) LIVE on the autograd graph so the root answer
    loss can reach states created at earlier iterations; ``end`` detaches
    them (call it after the optimizer step).
    """

    DETACH_MODES = ("slot", "episode")

    def __init__(self, batch=1, capacity=1024, detach_mode="slot"):
        self.batch = max(1, int(batch))
        self.capacity = int(capacity)
        self.detach_mode = str(detach_mode)
        self._what_slots = [collections.deque() for _ in range(self.batch)]
        self._what_closure_pressure = [0.0 for _ in range(self.batch)]
        self._episode_live = {}          # row -> live ordinary thought records
        self._thought_namespace = 'name-v1'
        self._thought_next_id = 0
        # Each row's thinking as its records leave it (``Thoughts.advance``).
        self._thought_held = [ThoughtProgress() for _ in range(self.batch)]

    # -- sizing / resets ----------------------------------------------------

    @property
    def ltm_capacity(self):
        return self.capacity

    def ensure_batch(self, batch):
        """Reallocate fresh per-row state when the batch size changes
        (a new microbatch shape does not inherit the old rows' dialogue)."""
        batch = max(1, int(batch))
        if batch == self.batch:
            return
        self.batch = batch
        self._what_slots = [collections.deque() for _ in range(batch)]
        self._what_closure_pressure = [0.0 for _ in range(batch)]
        self._thought_held = [ThoughtProgress() for _ in range(batch)]
        self._episode_live = {}

    def reset(self, batch=None):
        """Clear one row (``batch`` = row index) or every row."""
        if batch is None:
            for dq in self._what_slots:
                dq.clear()
            self._what_closure_pressure = [0.0] * self.batch
            self._thought_held = [ThoughtProgress() for _ in range(self.batch)]
            self._episode_live = {}
            return
        bi = int(batch)
        if 0 <= bi < len(self._what_slots):
            self._what_slots[bi].clear()
            self._what_closure_pressure[bi] = 0.0
            self._thought_held[bi] = ThoughtProgress()
            self._episode_live.pop(bi, None)

    def Reset(self, batch=None, hard=True):
        """Space-style cascade entry: only a HARD (document) reset clears
        the dialogue; a soft sentence reset keeps it."""
        if hard:
            self.reset(batch)

    # -- value snapshots ----------------------------------------------------

    @staticmethod
    def _detach_what_value(value):
        """Detach an interaction snapshot from the live autograd graph."""
        if value is None:
            return None
        if isinstance(value, ConceptualMeaning):
            return value.detached()
        if isinstance(value, WhatQuestion):
            return replace(value, prompt=WhatInteractionMemory._detach_what_value(value.prompt))
        if torch.is_tensor(value):
            if not bool(torch.isfinite(value).all()):
                raise FloatingPointError(
                    "WhatInteractionMemory.append_what_slot: response contains "
                    "NaN/Inf; refusing to store corrupt LTM state")
            return value.detach().clone()
        materialize = getattr(value, "materialize", None)
        if callable(materialize):
            return WhatInteractionMemory._detach_what_value(materialize())
        if isinstance(value, tuple):
            return tuple(WhatInteractionMemory._detach_what_value(v) for v in value)
        if isinstance(value, list):
            return [WhatInteractionMemory._detach_what_value(v) for v in value]
        if isinstance(value, dict):
            return {
                k: WhatInteractionMemory._detach_what_value(v)
                for k, v in value.items()
            }
        return value


    @staticmethod
    def _what_open_indices(slots):
        """Derive the unanswered-input stack from chronological slots."""
        stack = []
        for index, slot in enumerate(slots):
            if slot.operation is WhatSlotOperation.OPEN:
                stack.append(index)
            elif slot.operation is WhatSlotOperation.CLOSE:
                if not stack:
                    raise ValueError(
                        "an output-only LTM slot has no open input to close")
                stack.pop()
        return stack

    @staticmethod
    def _trim_balanced_what_prefix(slots, capacity):
        """Bound memory by evicting only complete chronological prefixes."""
        slots = list(slots)
        while len(slots) > capacity:
            depth = 0
            cut = None
            for index, slot in enumerate(slots):
                if slot.operation is WhatSlotOperation.OPEN:
                    depth += 1
                elif slot.operation is WhatSlotOperation.CLOSE:
                    depth -= 1
                if depth == 0:
                    cut = index + 1
                    break
            if cut is None:
                raise OverflowError(
                    "LTM capacity exhausted by unanswered questions; close "
                    "the newest question before opening another")
            del slots[:cut]
        return slots

    # -- episodes (spec 8.2) -------------------------------------------------


    def in_episode(self, b=0):
        return int(b) in self._episode_live

    def end_what_episode(self, b=0, detach=True):
        """Close row ``b``'s episode; with ``detach`` (the default) every
        slot appended during it is replaced by its detached copy.  Returns
        the number of slots detached."""
        bi = int(b)
        # A legacy credit reservation may end before forward establishes its
        # batch row (for example after an early failure). Ordinary history can
        # exist only in an already-owned row.
        state = self.thought_state(b=bi) if 0 <= bi < self.batch else None
        if state is not None and not state.finished:
            raise RuntimeError("cannot detach an unfinished active thought episode")
        live = self._episode_live.pop(int(b), [])
        if not detach or not live:
            return 0
        ids = {id(s) for s in live}
        pairs = []
        if 0 <= bi < len(self._what_slots):
            out = []
            for slot in self._what_slots[bi]:
                if id(slot) in ids:
                    detached = slot.snapshot(detach=True)
                    pairs.append((slot, detached))
                    slot = detached
                out.append(slot)
            # The held progress reads the detached records' meanings.
            self._thought_held[bi] = self._held_after_detach(bi, pairs)
            self._what_slots[bi] = collections.deque(out)
        return len(pairs)

    # -- the slot API ---------------------------------------------------------

    def append_what_slot(self, slot, b=0):
        """Append one interaction and enforce LIFO/parity invariants.

        A complete slot has no stack effect, an input-only slot pushes, and
        an output-only slot pops the newest unanswered input.  Opening slots
        are immutable; closures are later chronological records.  Values are
        detached at append. Live episode credit belongs to ordinary thought records.
        """
        if not isinstance(slot, LTMSlot):
            raise TypeError("append_what_slot expects an LTMSlot")
        bi = int(b)
        if bi < 0 or bi >= len(self._what_slots):
            raise IndexError(f"LTM row {bi} is outside batch size {self.batch}")
        current = list(self._what_slots[bi])
        if any(isinstance(record, ThoughtRecord) for record in current):
            raise RuntimeError("ordinary thought history requires its explicit transition API")
        open_before = self._what_open_indices(current)
        if slot.operation is WhatSlotOperation.CLOSE and not open_before:
            raise ValueError("an output-only LTM slot requires an open input")
        if open_before and slot.closure_pressure < self._what_closure_pressure[bi]:
            raise ValueError(
                "closure pressure must be monotonic while questions remain open")

        trace = slot.grammar_trace + ({
            "operation": f"what_{slot.operation.value}",
            "iteration": int(slot.iteration),
            "closure_pressure": float(slot.closure_pressure),
            "forced": bool(slot.forced),
            "temporal": (
                slot.question.context_values()
                if slot.question is not None else None),
        },)
        snapshot = self._detach_what_value
        stored = LTMSlot(
            input=snapshot(slot.input),
            output=snapshot(slot.output),
            question=snapshot(slot.question),
            iteration=slot.iteration,
            closure_pressure=slot.closure_pressure,
            forced=slot.forced,
            grammar_trace=snapshot(trace),
        )
        candidate = self._trim_balanced_what_prefix(
            current + [stored], self.capacity)
        open_after = self._what_open_indices(candidate)
        self._what_slots[bi] = collections.deque(candidate)
        self._what_closure_pressure[bi] = (
            float(slot.closure_pressure) if open_after else 0.0)
        return stored

    def get_what_slots(self, n=None, b=0):
        """Return interaction slots, oldest first."""
        bi = int(b)
        if bi < 0 or bi >= len(self._what_slots):
            return []
        slots = [slot for slot in self._what_slots[bi] if isinstance(slot, LTMSlot)]
        if n is None:
            return slots
        n = int(n)
        return [] if n <= 0 else slots[-n:]

    def open_what_slots(self, b=0):
        """Return unanswered input slots in stack order, newest last."""
        slots = self.get_what_slots(b=b)
        return [slots[index] for index in self._what_open_indices(slots)]

    def what_open_depth(self, b=0):
        return len(self.open_what_slots(b=b))

    def what_at_parity(self, b=0):
        return self.what_open_depth(b=b) == 0

    def what_context(self, question=None, b=0):
        """Return the new, target-free portion of grammar chooser context.

        ``open_question`` is the newest unanswered input representation
        and ``latest_output`` the newest output representation (spec 7.3:
        the resolve step consumes them directly); both ``None`` when absent.
        """
        bi = int(b)
        slots = self.get_what_slots(b=bi)
        open_indices = self._what_open_indices(slots)
        open_depth = len(open_indices)
        pressure = (float(self._what_closure_pressure[bi])
                    if 0 <= bi < len(self._what_closure_pressure) else 0.0)
        latest_output = next((slot.output for slot in reversed(slots)
                              if slot.output is not None), None)
        return {
            "temporal": (question.context_values()
                         if question is not None else None),
            "input_mask": tuple(slot.input is not None for slot in slots),
            "output_mask": tuple(slot.output is not None for slot in slots),
            "input_representations": tuple(slot.input for slot in slots),
            "output_representations": tuple(slot.output for slot in slots),
            "open_depth": open_depth,
            "parity": open_depth == 0,
            "closure_pressure": pressure,
            "open_question": (slots[open_indices[-1]].input
                              if open_indices else None),
            "latest_output": latest_output,
        }


@dataclass(frozen=True)
class MeaningExpectation:
    """A symbol-bank prior with a unary memory envelope, never an observation."""

    roles: torch.Tensor
    presence_logits: torch.Tensor
    bindings: object = ()
    scope: object = ()
    symbol_keys: object = None
    symbol_logits: object = None
    symbol_ids: object = None
    symbol_orders: object = None

    def __post_init__(self):
        from Meaning import _freeze_metadata
        if self.roles.ndim != 2 or self.roles.shape[0] != 3 or self.presence_logits.shape != (3,):
            raise ValueError("expectation requires three roles and presence logits")
        object.__setattr__(self, "bindings", _freeze_metadata(self.bindings))
        object.__setattr__(self, "scope", _freeze_metadata(self.scope))
        if any(value is None for value in (self.symbol_keys, self.symbol_logits,
                                            self.symbol_ids, self.symbol_orders)):
            raise ValueError('expectation requires a complete native symbol-bank prior')
        n = len(self.symbol_keys)
        if (not n or self.symbol_keys.shape != (n, self.roles.shape[-1])
                or self.symbol_logits.shape != (n, 2)
                or self.symbol_ids.shape != (n,) or self.symbol_orders.shape != (n,)):
            raise ValueError('expected symbol bank must retain identities, orders and both lanes')

    def detached(self):
        from dataclasses import replace
        return replace(self, **{name: None if getattr(self, name) is None else
            getattr(self, name).detach().clone() for name in ('roles', 'presence_logits',
                'symbol_keys', 'symbol_logits', 'symbol_ids', 'symbol_orders')})

    @property
    def confidence(self):
        """Certainty follows each bank identity, never the envelope's role slot."""
        return self.symbol_logits.detach().sigmoid().amax(-1)

    @property
    def expected_activation(self):
        from Meaning import withheld_symbols
        expected = self.symbol_logits.sigmoid()
        withheld = withheld_symbols(self, self)
        return expected if withheld is None else expected * (1.-withheld[:, None])


class SymbolExpectation(Layer, ExpectationBase):
    """The shared word/field predictor and the bounded recent situation.

    Word and during-read field learning share one activation predictor.
    Recent situations hold addresses of retained rows, with their symbols
    and activations. No sentence is estimated or taken as a target.
    """
    name = 'Discourse'
    _predictor_attr = '_inter_predictor'

    def __init__(self, n_symbols, max_depth, n_dim, *, concept_dim=None, batch=1,
                 ltm_capacity=1024, hidden_dim=None):
        self.concept_dim = int(concept_dim or n_dim)
        super().__init__(self.concept_dim, self.concept_dim)
        self.n_symbols, self.max_depth, self.n_dim = int(n_symbols), int(max_depth), int(n_dim)
        self.sentence_dim = self.word_dim = self.concept_dim
        self._init_expectation_predictor(
            self.concept_dim, 64 if hidden_dim is None else hidden_dim, isolate_rng=False)
        self.layers = []  # nn.Module registration owns the shared predictor.
        self.ltm_capacity = int(ltm_capacity)
        self._inter_chain_window = max(1, min(self.ltm_capacity, 8))
        self.levels = ('word', 'field')
        self.enabled_levels = ('word', 'field')
        self.expectation_enabled = True
        self._external_observations_suspended = False
        self._ltm_store_ref = None
        self._ltm_consolidation = False
        self.register_buffer('_bank_keys', torch.empty(0, self.concept_dim), persistent=False)
        self.register_buffer('_bank_ids', torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer('_bank_addresses', torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer('_bank_orders', torch.empty(0, dtype=torch.long), persistent=False)
        self._bank_order_count = 1
        self._batch = 0
        self.ensure_batch(batch)

    @property
    def _ltm_store(self):
        ref = self.__dict__.get('_ltm_store_ref')
        return None if ref is None else ref()

    @_ltm_store.setter
    def _ltm_store(self, value):
        self.attach_ltm(value)

    def attach_ltm(self, value):
        import weakref
        object.__setattr__(self, '_ltm_store_ref', None if value is None else weakref.ref(value))

    def __setattr__(self, name, value):
        if name == '_ltm_store':
            self.attach_ltm(value)
            return
        super().__setattr__(name, value)

    @property
    def word_predictor(self):
        return self._inter_predictor

    def set_symbol_bank(self, keys, *, identities=None, orders=None, addresses=None):
        if keys.ndim != 2 or keys.shape[-1] != self.concept_dim:
            raise ValueError('symbol bank requires native full-width identity rows')
        self._bank_keys = keys.detach().clone()
        self._bank_ids = (torch.arange(len(keys), device=keys.device) if identities is None else identities.detach().clone())
        self._bank_addresses = self._bank_ids.clone() if addresses is None else addresses.detach().clone()
        self._bank_orders = (torch.zeros(len(keys), device=keys.device, dtype=torch.long) if orders is None else orders.detach().clone())
        if any(value.shape != (len(keys),) for value in (self._bank_ids, self._bank_orders, self._bank_addresses)):
            raise ValueError('symbol identities and orders must align with the bank')
        owner_ref = getattr(self._ltm_store, '_concept_owner', None)
        owner = None if owner_ref is None else owner_ref()
        self._bank_order_count = (len(owner._order_caps()) if owner is not None else
                                 max(1, int(self._bank_orders.max())+1) if len(keys) else 1)

    def predict_sequence(self, source, steps, *, fallback=None, previous=None):
        """Run the shared predictor from a bank of evidence, returning every future field.

        Each order reads its own predicted symbols on the next step. A retained
        idea without a named extension supplies its point at order zero.
        Results have shape [batch, steps, symbols, 2].
        """
        if steps < 0 or source.ndim != 3 or source.shape[1:] != (len(self._bank_keys), 2):
            raise ValueError('sequence prediction requires a nonnegative horizon and two lanes per symbol')
        if not steps or not len(self._bank_keys):
            return source.new_empty(len(source), steps, len(self._bank_keys), 2)
        result = []
        for step in range(steps):
            logits = self.sequence_logits(source, fallback=fallback if step == 0 else None,
                                          previous=previous)
            previous, source = source, logits.sigmoid()
            result.append(source)
        return torch.stack(result, 1)

    def sequence_logits(self, source, *, fallback=None, previous=None):
        """Predict both next-observation lanes from each order's current field."""
        keys = self._bank_keys.to(source).expand(len(source), -1, -1)
        orders = self._bank_orders.to(source.device)
        by_order = torch.arange(self._bank_order_count, device=source.device)[:, None] == orders
        weight = source.amax(-1)[:, None] * by_order[None]
        total = weight.sum(-1, keepdim=True)
        point = (weight @ keys) / total.clamp_min(torch.finfo(source.dtype).eps)
        if fallback is not None:
            zero = torch.where(total[:, 0] > 0, point[:, 0], fallback)
            point = torch.cat((zero[:, None], point[:, 1:]), 1)
        mean = point
        if previous is not None:
            if previous.shape != source.shape:
                raise ValueError('preceding field must match the current symbol bank')
            prior_weight = previous.amax(-1)[:, None] * by_order[None]
            mass = prior_weight.sum(-1, keepdim=True)
            prior = (prior_weight @ keys) / mass.clamp_min(torch.finfo(source.dtype).eps)
            if self._bank_order_count > 1:
                higher_active = (mass[:, 1:] > 0).to(prior)
                higher_count = higher_active.sum(dim=1, keepdim=True)
                higher_prior = (prior[:, 1:] * higher_active).sum(dim=1, keepdim=True) / higher_count.clamp_min(1.0)
                has_higher = higher_count > 0
                lower_prior = torch.where(has_higher, (prior[:, :1] + higher_prior) * 0.5, prior[:, :1])
                prior = torch.cat((lower_prior, prior[:, 1:]), dim=1)
                mass = torch.cat((torch.where(has_higher, mass[:, :1] + higher_count, mass[:, :1]), mass[:, 1:]), dim=1)
            mean = torch.where(mass > 0, (prior + point) * .5, point)
        # Same mean/recent layout as STM, here over two successive openings.
        context = torch.cat((mean, point), -1)
        return self.word_predictor(*self._prediction_inputs((keys, context, source), orders=orders))

    def expect(self, level, *args, **kwargs):
        if level not in self.levels or level not in self.enabled_levels:
            raise ValueError('unknown or disabled expectation level')
        if level == 'word':
            from WordExpectation import word_distribution
            return word_distribution(self, *args, **kwargs)
        raise ValueError('the field read is supplied by SymbolField')

    def ensure_batch(self, batch):
        batch = int(batch)
        if batch == self._batch:
            return
        self._batch = batch
        self._inter_context = [collections.deque(maxlen=self._inter_chain_window) for _ in range(batch)]
        self._inter_context_lanes = [collections.deque(maxlen=self._inter_chain_window) for _ in range(batch)]
        self._inter_context_ids = [collections.deque(maxlen=self._inter_chain_window) for _ in range(batch)]
        self._inter_context_occurrences = [collections.deque(maxlen=self._inter_chain_window) for _ in range(batch)]
        self._expectation_documents = [None] * batch

    @contextmanager
    def suspend_external_observations(self):
        names = ('_batch', '_inter_context', '_inter_context_lanes',
                 '_inter_context_ids', '_inter_context_occurrences',
                 '_expectation_documents', '_external_observations_suspended')
        saved = {name: getattr(self, name) for name in names}
        self._external_observations_suspended = True
        self._batch = 0
        self.ensure_batch(saved['_batch'])
        try:
            yield
        finally:
            for name, value in saved.items():
                setattr(self, name, value)

    def begin_document(self, b, document):
        b = int(b)
        if self._expectation_documents[b] == document:
            return
        self._expectation_documents[b] = document
        self._inter_context[b].clear()
        self._inter_context_lanes[b].clear()
        self._inter_context_ids[b].clear()
        self._inter_context_occurrences[b].clear()

    def _prediction_inputs(self, inputs, *, orders=None):
        """The predictor's inputs: the keys and the context as the whole
        intensions they are. No age is made of them and no present is given
        beside them: the present is on proprioception's record."""
        keys, context, activation = (value.detach() for value in inputs)
        orders = (self._bank_orders if orders is None else orders) if context.ndim == 3 else None
        return (keys, context, activation) if orders is None else (keys, context, activation, orders)


    def migrate_expectation_checkpoint(self, state_dict, prefix=''):
        head = prefix + '_inter_predictor.'
        state_dict.pop(head + 'participant_update', None)
        state_dict.pop(head + 'participant_offset', None)
        old = [key for key in state_dict if key.startswith(prefix + 'predictor.')
               or key.startswith(prefix + 'word_predictor.')
               or key.startswith(prefix + 'cast.')
               or (key.startswith(head) and not key.startswith((head+'context.', head+'local.')))]
        if not old:
            return False
        for key in old:
            del state_dict[key]
        for name, value in self._inter_predictor.state_dict().items():
            state_dict.setdefault(head+name, value.detach().clone())
        warnings.warn('retired sentence/ARMA heads migrated to a fresh shared activation predictor', UserWarning)
        return True

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self.Reset()
        self.migrate_expectation_checkpoint(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)


    def set_expectation_enabled(self, enabled):
        enabled = bool(enabled)
        word_enabled = 'word' in self.enabled_levels
        if enabled != self.expectation_enabled:
            self.Reset()
        self.expectation_enabled = enabled
        self.enabled_levels = tuple(level for level in self.levels
            if (word_enabled if level == 'word' else enabled))


    def Reset(self, batch=None, hard=True):
        if not hard:
            return
        for b in range(self._batch) if batch is None else (int(batch),):
            self._inter_context[b].clear()
            self._inter_context_lanes[b].clear()
            self._inter_context_ids[b].clear()
            self._inter_context_occurrences[b].clear()
            self._expectation_documents[b] = None
    reset = Reset

    def __len__(self):
        return max((len(chain) for chain in self._inter_context), default=0)

    def latest(self, b=0):
        chain, _, _, _ = self._read_context(int(b))
        return None if not chain else tuple(chain[-1])[1]


    def _read_context(self, b):
        from ReferenceContext import SituationAddress
        from Meaning import symbol_identities
        chain, lanes, identities, occurrences = [], [], [], []
        for value, lane, ids, occurrence in zip(self._inter_context[b],
                self._inter_context_lanes[b], self._inter_context_ids[b],
                self._inter_context_occurrences[b], strict=True):
            if isinstance(value, SituationAddress):
                frame = value.read(self._ltm_store)
                if frame is None:
                    continue
                index = self._ltm_store.location(value.occurrence)
                retained = self._ltm_store.row(index)
                meaning, pair = retained['meaning'], retained['evidence']
                value, lane, ids = frame, pair, symbol_identities(meaning)
            chain.append(value)
            lanes.append(lane)
            identities.append(ids)
            occurrences.append(occurrence)
        return chain, lanes, identities, occurrences


    def _prepare_expectation_documents(self, documents, mask, batch):
        self.ensure_batch(batch)
        if documents is None:
            return
        if len(documents) != batch:
            raise ValueError("one document address is required per batch row")
        changed = [(b, document) for b, document in enumerate(documents)
                   if document != self._expectation_documents[b]]
        if mask is None:
            for b, document in changed:
                self.begin_document(b, document)
        elif changed:
            rows = [b for b, _ in changed]
            active = mask[rows].tolist() if torch.is_tensor(mask) else [mask[b] for b in rows]
            for (b, document), live in zip(changed, active, strict=True):
                if live:
                    self.begin_document(b, document)

    def include_occurrence(self, b, occurrence, *, symbols=(), activations=()):
        """Admit a written cover to the ordinary recent situation, without a target."""
        from ReferenceContext import SituationAddress
        b = int(b)
        self.ensure_batch(max(self._batch, b + 1))
        if self._ltm_store is None or self._ltm_store.location(occurrence) is None:
            raise ValueError('a situation occurrence must be retained')
        self._inter_context[b].append(SituationAddress(occurrence, tuple(symbols), tuple(activations)))
        self._inter_context_occurrences[b].append(occurrence)
        self._inter_context_lanes[b].append(None)
        self._inter_context_ids[b].append(None)

    def situation_references(self, b=0):
        """Materialize only the recent addresses admitted by kept closes."""
        from ReferenceContext import SituationAddress
        if int(b) < 0 or int(b) >= self._batch:
            return ()
        frames = [frame for value in self._inter_context[int(b)]
                  if isinstance(value, SituationAddress)
                  and (frame := value.read(self._ltm_store)) is not None]
        return tuple(frames[-self._inter_chain_window:])


    def get_stm_chain(self, n=None, b=0):
        """A stream's durable rows in store order, oldest first.

        The bounded recent situation is a separate per-stream address view.
        Neither view invents an observation from a forecast.
        """
        store = self._ltm_store
        if store is not None:
            if int(b) < 0 or (n is not None and int(n) <= 0):
                return []
            indices = torch.arange(len(store),device=store.slots.device)
            if n is not None:
                indices = indices[-int(n):]
            result = []
            for i in indices.tolist():
                occupied = torch.tensor([0], device=store.slots.device)
                if occupied.numel():
                    depth = int(occupied[-1]) + 1
                    result.append((depth, store.slots[i:i+1].clone(), float(store.trust[i])))
            return result
        return []


    def detach_context(self):
        """End the current encoder graph without erasing observed context.

        Loss tensors already returned/accumulated own their backward graph.
        Future predictions read snapshots after the single optimizer step.
        """
        for b, chain in enumerate(self._inter_context):
            from ReferenceContext import SituationAddress, SituationFrame
            self._inter_context[b] = collections.deque(
                (value.detached() if isinstance(value, (SituationAddress, SituationFrame)) else
                 (value[0], value[1].detach(), value[2]) for value in chain),
                maxlen=self._inter_chain_window)


class ChunkLayer(Layer):
    """Learned BPE-style codebook for perceptual chunking.

    Each entry stores a merge prototype (what the pair looks like) and a
    split prototype (the two constituents).  Forward scores adjacent pairs
    against the codebook; reverse looks up the entry to reconstruct.

    The entropic gate merges a pair only when the codebook match score
    exceeds a learned threshold -- i.e. when encoding the pair as a single
    chunk saves more bits than it costs.

    Merging stops at word boundaries (whitespace characters) so that chunks
    never cross word edges.  In the byte stream the space character (0x20)
    and common whitespace bytes serve as boundary markers.
    """

    def __init__(self, nDim, bpe=False,
                 n_vectors=1024, word_learning=2,
                 cold_start_floor=300):
        """Initialize ChunkLayer; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__(nDim, nDim)
        self.nDim = nDim
        # -- BPE state (active only when ``bpe`` is True) ------------------
        # Cold-start: empty merges table, vocab seeded with 256 single-byte
        # ids so byte_value == chunk_id for the 0..255 range.  This mirrors
        # the Embedding.create() placement of bytes at codebook indices
        # 0..255 (see Spaces.py -- ``byte_value == codebook_index``).
        self.bpe = bool(bpe)
        self.n_vectors = int(n_vectors)
        # ``word_learning`` is now a frozen-vs-active gate:
        #   0 (or negative) -> codebook is held constant for the rest of
        #                       the run (used when loading a pre-trained
        #                       artifact -- avoids Inductor recompile
        #                       churn that vocab growth would trigger).
        #   >= 1            -> active learning mode. The integer value
        #                       no longer matters for the threshold;
        #                       promotion is governed by the two-gate
        #                       criterion below.
        self.word_learning = int(word_learning)
        # ``cold_start_floor`` lets the lift gate be skipped while the
        # vocab is still small (V close to 256). With V=256, V^2=65k,
        # and the gate would demand count > N/65k, which stalls the
        # very first merges. Until len(vocab) reaches this floor, we
        # take argmax unconditionally.
        self.cold_start_floor = int(cold_start_floor)
        self.merges = []            # list[tuple[int, int]] in insertion order
        self.vocab = {}             # dict[tuple[int,...], int]
        self.id_to_bytes = {}       # dict[int, tuple[int,...]]
        for i in range(256):
            key = (i,)
            self.vocab[key] = i
            self.id_to_bytes[i] = key
        self._next_id = 256
        # Task 4 (shared byte codebook): the PerceptStore that owns byte
        # identity across synthesis front ends. Wired by PartSpace
        # (``mirror_to_store``) in bpe/mphf modes; when set, every vocab
        # entry is mirrored into the store (percept_id == chunk_id) and
        # ``bytes_for`` resolves through it -- ``id_to_bytes`` becomes
        # the segmentation-side mirror, not the authority. Stashed
        # without module registration: the store is owned (and
        # registered) by the PartSpace, not this layer.
        object.__setattr__(self, "percept_store", None)
        self._max_merge_len = 1
        # Cumulative pair- and unigram-counts across batches. The two
        # gates of the promotion criterion read these directly:
        #   prior gate:     count(pair) * V^2 > N         (lift > 1)
        #   posterior gate: count(pair) > min unigram_count over vocab
        #                                  (only binds when codebook full)
        # ``_total_pairs`` is the running N (sum of all observed pair
        # counts). ``_pair_counts`` and ``_unigram_counts`` are
        # Python Counters keyed by chunk-id tuple / chunk-id.
        from collections import Counter as _Counter
        self._pair_counts = _Counter()
        self._unigram_counts = _Counter()
        self._total_pairs = 0

    # -- Persistence (unified vocab-artifact schema) -------------------
    #
    # ChunkLayer's BPE merge table is per-corpus state -- discovering it
    # from byte-pair statistics takes many training batches and triggers
    # Inductor recompiles each time the vocab grows. Saving / loading
    # via the vocab-artifact schema in :mod:`embed` lets a trained
    # merge table persist across runs and avoids the cold-start
    # churn. The artifact format is
    # shared with ``WordVectors`` so a single ``.kv`` file can carry
    # both a Lexicon and a BPE codebook side-by-side.

    def save(self, path: str, lexicon_section: dict = None,
             truth_data: dict = None, metadata: dict = None) -> None:
        """Save the BPE merge table to ``path`` via the unified format.

        Args:
            path: destination file path.
            lexicon_section: optional pre-built Lexicon section from
                ``embed.lexicon_section_from_word_vectors``;
                when supplied the artifact carries both the BPE
                codebook and the Lexicon (kind="both").
            truth_data: optional LTM snapshot (legacy passthrough).
            metadata: optional free-form metadata dict.
        """
        from embed import save_artifact, bpe_section_from_chunk_layer
        save_artifact(
            path,
            lexicon=lexicon_section,
            bpe=bpe_section_from_chunk_layer(self),
            truth_data=truth_data,
            metadata=metadata,
        )

    def load(self, path: str) -> "ChunkLayer":
        """Restore the BPE merge table in place from ``path``.

        Accepts unified-schema artifacts with ``kind`` in
        ``{"bpe", "both"}``. Loading a Lexicon-only artifact raises;
        use ``embed.lexicon_to_bpe_seed`` to convert if you
        want to cold-start BPE from a Lexicon's word list.

        Returns ``self`` so calls can chain (``layer.load(...).forward(...)``).
        """
        from embed import load_artifact, KIND_LEXICON
        payload = load_artifact(path)
        if payload.get("kind") == KIND_LEXICON:
            raise ValueError(
                f"ChunkLayer.load: {path!r} is a Lexicon-only artifact "
                f"(kind=lexicon); no BPE section to load. Use "
                f"WordVectors.load instead, or convert via "
                f"embed.lexicon_to_bpe_seed.")
        section = payload.get("bpe")
        if section is None:
            raise ValueError(
                f"ChunkLayer.load: {path!r} has no bpe section "
                f"(kind={payload.get('kind')!r})")
        self.merges = [tuple(p) for p in section.get("merges", [])]
        self.vocab = {tuple(k): int(v) for k, v in section["vocab"].items()}
        self.id_to_bytes = {
            int(k): tuple(v) for k, v in section["id_to_bytes"].items()}
        self._next_id = int(section.get(
            "next_id", max(self.id_to_bytes.keys()) + 1 if self.id_to_bytes else 256))
        self._max_merge_len = int(section.get("max_merge_len", 1))
        # Honor n_vectors / word_learning from the artifact if the
        # caller didn't override at construction.
        self.n_vectors = int(section.get("n_vectors", self.n_vectors))
        self.word_learning = int(section.get(
            "word_learning", self.word_learning))
        # Task 4: an artifact load replaces the vocabulary wholesale --
        # re-mirror it into the shared byte store (no-op when unwired).
        self.mirror_to_store()
        return self

    # -- Shared byte store (Task 4) -------------------------------------

    def mirror_to_store(self, store=None):
        """Mirror the chunk vocabulary into the shared ``PerceptStore``.

        Task 4 (2026-06-09 build-batch plan): byte identity lives in ONE
        store across synthesis front ends -- segmentation (BPE merges /
        MPHF keys) is a strategy OVER the shared byte/percept codebook,
        not a private table. Entries are inserted in chunk-id order and
        ``RadixLayer.insert`` allocates sequential ids, so
        ``percept_id == chunk_id`` for every mirrored entry. That
        alignment is ASSERTED (fail loud): the reverse path
        (``bytes_for`` -> ``store.bytes_for``) relies on it, and a store
        that was grown by another writer cannot host this mirror.
        Idempotent -- re-mirroring an already-mirrored vocabulary is a
        no-op (``insert`` returns the existing id).

        Args:
            store: optional store to adopt as ``self.percept_store``
                before mirroring. ``None`` keeps the current wiring.

        Returns:
            The number of vocabulary entries mirrored (0 when unwired).
        """
        if store is not None:
            object.__setattr__(self, "percept_store", store)
        store = self.percept_store
        if store is None:
            return 0
        mirrored = 0
        for cid in sorted(self.id_to_bytes):
            bt = self.id_to_bytes[cid]
            pid = store.insert(bytes(bt))
            assert int(pid) == int(cid), (
                f"ChunkLayer.mirror_to_store: percept_id {pid} != "
                f"chunk_id {cid} for {bt!r} -- the shared store must be "
                f"dedicated to this vocabulary (insertion in chunk-id "
                f"order keeps the id spaces aligned).")
            mirrored += 1
        return mirrored

    def bytes_for(self, chunk_id):
        """Canonical bytes for ``chunk_id``, via the shared byte store.

        Task 4: when the ``PerceptStore`` is wired, it is the byte-
        identity authority and this resolves through
        ``store.bytes_for`` (the same reverse surface radix uses);
        ``id_to_bytes`` is the segmentation-side mirror and serves only
        as the unwired fallback. Returns ``None`` for unknown ids.
        """
        cid = int(chunk_id)
        store = self.percept_store
        if store is not None and 0 <= cid < len(store):
            return store.bytes_for(cid)
        bt = self.id_to_bytes.get(cid)
        return bytes(bt) if bt is not None else None

    # -- Boundary detection --------------------------------------------

    BOUNDARY_BYTES = frozenset({0x00, 0x09, 0x0A, 0x0D, 0x20})

    # -- BPE forward + training ----------------------------------------

    def forward(self, byte_indices):
        """Greedy longest-match BPE encoding of a batch of byte sequences.

        Active only in BPE mode (``self.bpe == True``); in legacy mode
        this is an identity pass-through so existing downstream callers
        keep their previous semantics.

        Args:
            byte_indices: ``[B, N]`` long tensor of byte values 0..255.
                A zero entry terminates the row (padding sentinel).
        Returns:
            When ``bpe`` is True:
                ``(chunks, spans)`` -- ``chunks`` is ``list[list[int]]`` of
                chunk ids per row; ``spans`` is ``list[list[(start, end,
                key)]]`` where ``key`` is the byte-tuple backing that
                chunk.  ``end`` is inclusive.
            When ``bpe`` is False:
                ``byte_indices`` unchanged.
        """
        if not self.bpe:
            return byte_indices
        if byte_indices.dim() != 2:
            raise ValueError(
                f"ChunkLayer.forward expects [B, N] byte indices, got "
                f"{tuple(byte_indices.shape)}")
        B, N = byte_indices.shape
        rows = byte_indices.tolist()
        # Trie-based longest-match: walks the vocab once per match in
        # O(actual_match_len) instead of the previous nested
        # ``for L in range(upper, 0, -1): tuple(row[i:i+L]) in vocab``
        # which paid O(_max_merge_len) tuple constructions and dict
        # lookups at every position even for short matches. The trie
        # is built lazily and rebuilt only when ``vocab`` grows
        # (frozen vocab = built once, then a no-op).
        self._ensure_trie()
        trie = self._trie
        id_to_bytes = self.id_to_bytes
        vocab = self.vocab
        all_chunks = []
        all_spans = []
        for b in range(B):
            row = rows[b]
            chunks = []
            spans = []
            i = 0
            while i < N:
                bval = row[i]
                if bval == 0:
                    break
                # Descend the trie one byte at a time. Each node is
                # ``[children_dict, terminal_id_or_None]``; track the
                # most recent terminal as the running longest match.
                node = trie
                matched_id = None
                matched_len = 0
                j = i
                while j < N:
                    child = node[0].get(row[j])
                    if child is None:
                        break
                    node = child
                    j += 1
                    if node[1] is not None:
                        matched_id = node[1]
                        matched_len = j - i
                if matched_id is None:
                    # 256 single-byte ids are seeded at __init__ so any
                    # byte 0..255 always has a single-byte match. This
                    # branch is defensive for unexpected vocab gaps.
                    matched_id = vocab.get((bval,), bval)
                    matched_len = 1
                chunks.append(matched_id)
                # ``id_to_bytes[matched_id]`` is the canonical byte tuple
                # for this id (kept in sync with ``vocab`` by
                # ``train_step`` and ``__init__``); the trie walk only
                # accepts paths that exist in the vocab, so the matched
                # row slice equals ``id_to_bytes[matched_id]`` and we
                # avoid re-slicing the row.
                spans.append((i, i + matched_len - 1, id_to_bytes[matched_id]))
                i += matched_len
            all_chunks.append(chunks)
            all_spans.append(spans)
        return all_chunks, all_spans

    def _ensure_trie(self):
        """Build / rebuild the longest-match trie when ``vocab`` changes.

        Each node is ``[children_dict, terminal_id_or_None]``. When
        ``terminal_id`` is not ``None`` the path from root to this node
        spells the byte tuple of vocab entry ``terminal_id``. Rebuild
        triggers off ``len(vocab)`` (vocab only grows under
        ``train_step``); when ``word_learning == 0`` the vocab is
        frozen and this is built once then no-op forever after.
        """
        cur_size = len(self.vocab)
        if getattr(self, '_trie_size', -1) == cur_size:
            return
        root = [{}, None]
        for byte_tuple, chunk_id in self.vocab.items():
            node = root
            for b in byte_tuple:
                children = node[0]
                child = children.get(b)
                if child is None:
                    child = [{}, None]
                    children[b] = child
                node = child
            node[1] = chunk_id
        self._trie = root
        self._trie_size = cur_size

    def train_step(self, byte_indices, k_merges=1):
        """Learn up to ``k_merges`` new BPE merges from pair frequencies.

        Encodes the batch with the current merge table, accumulates
        adjacent-pair and unigram counts into the cumulative tallies
        (``self._pair_counts``, ``self._unigram_counts``,
        ``self._total_pairs``), then promotes top-k pairs that pass
        the two-gate criterion. Returns the number of new merges added
        (0 when none qualify).

        Promotion criterion:
          1. **Prior gate (lift > 1):** ``count(pair) * V^2 > N``,
             where ``V = len(self.vocab)`` and ``N = self._total_pairs``.
             A pair must be more common than uniform-distribution
             chance over the current alphabet. Skipped while
             ``V < cold_start_floor`` (early in the run V^2 is so
             small the gate would stall the first merges).
          2. **Posterior gate (earns its slot):** when the codebook
             is full, ``count(pair)`` must exceed the minimum
             ``self._unigram_counts[c]`` across all current chunk
             ids. While ``len(self.vocab) < n_vectors`` this gate is
             vacuous. The first time it fails after the codebook
             fills, training is converged for the corpus.

        Idempotent w.r.t. vocab size: stops once ``len(vocab)`` reaches
        ``n_vectors`` AND no candidate clears Gate 2. No-op in legacy
        (``bpe=False``) mode.

        ``word_learning <= 0`` is the **frozen** marker -- the
        merge table is held constant for the rest of the run, no new
        entries are added regardless of byte-pair statistics. Use this
        after loading a pre-trained BPE artifact (via ``ChunkLayer.load``)
        so subsequent training runs don't trigger Inductor recompiles
        every time a new pair crosses a threshold.
        """
        if not self.bpe:
            return 0
        if self.word_learning <= 0:
            # Frozen: vocab stays as-is for the rest of the run.
            return 0
        all_chunks, _ = self.forward(byte_indices)
        # Update cumulative tallies from this batch.
        from collections import Counter
        batch_counts = Counter()
        batch_pairs = 0
        for chunks in all_chunks:
            for c in chunks:
                self._unigram_counts[c] += 1
            for a, b in zip(chunks, chunks[1:]):
                batch_counts[(a, b)] += 1
                batch_pairs += 1
        for pair, freq in batch_counts.items():
            self._pair_counts[pair] += freq
        self._total_pairs += batch_pairs
        if not self._pair_counts:
            return 0
        # Compute the two-gate threshold.
        V = len(self.vocab)
        N = self._total_pairs
        prior_threshold = (N // (V * V)) if V >= self.cold_start_floor else 0
        vocab_full = V >= self.n_vectors
        if vocab_full:
            min_unigram = min(self._unigram_counts.values()) \
                if self._unigram_counts else 0
            posterior_threshold = min_unigram
        else:
            posterior_threshold = 0
        threshold = max(prior_threshold, posterior_threshold)
        # Promote top-k pairs from cumulative counts that clear both gates.
        added = 0
        for pair, freq in self._pair_counts.most_common():
            if added >= k_merges:
                break
            if freq <= threshold:
                # Best remaining candidate is below threshold ->
                # nothing else will clear it either; converged.
                break
            if vocab_full:
                # Codebook full and no eviction -- Gate 2 has bound.
                break
            left_bytes = self.id_to_bytes.get(pair[0])
            right_bytes = self.id_to_bytes.get(pair[1])
            if left_bytes is None or right_bytes is None:
                continue
            new_key = left_bytes + right_bytes
            if new_key in self.vocab:
                continue
            new_id = self._next_id
            self._next_id += 1
            self.vocab[new_key] = new_id
            self.id_to_bytes[new_id] = new_key
            # Task 4: promotions mirror into the shared byte store as
            # they happen (id alignment asserted; see mirror_to_store).
            if self.percept_store is not None:
                _pid = self.percept_store.insert(bytes(new_key))
                assert int(_pid) == int(new_id), (
                    f"ChunkLayer.train_step: percept_id {_pid} != "
                    f"chunk_id {new_id} for promoted merge {new_key!r}; "
                    f"the shared store and the vocab id spaces must stay "
                    f"aligned.")
            self.merges.append(pair)
            if len(new_key) > self._max_merge_len:
                self._max_merge_len = len(new_key)
            added += 1
            # Re-evaluate gates after a promotion (V grew by 1; if we
            # just filled the codebook, Gate 2 now binds).
            V = len(self.vocab)
            prior_threshold = (N // (V * V)) if V >= self.cold_start_floor else 0
            vocab_full = V >= self.n_vectors
            if vocab_full:
                min_unigram = min(self._unigram_counts.values()) \
                    if self._unigram_counts else 0
                posterior_threshold = min_unigram
            else:
                posterior_threshold = 0
            threshold = max(prior_threshold, posterior_threshold)
        return added

    # -- Byte-mode hard merge + compaction -----------------------------

    def hard_merge_spans(self, data, byte_indices):
        """Merge contiguous byte slots into spans via mean aggregation.

        Dispatches on ``self.bpe``:
          - ``bpe=False`` (legacy): whitespace-boundary spans via
            ``BOUNDARY_BYTES``.
          - ``bpe=True``: spans come from the learned BPE merge table
            (greedy longest-match via ``self.forward``).  When training,
            runs a single ``train_step`` first so the merge table grows
            from this batch's pair statistics.

        Args:
            data: ``[B, N, D]`` byte-level vectors.
            byte_indices: ``[B, N]`` long -- byte values 0..255.
        Returns:
            ``(data, span_meta)`` where ``data`` has span-start slots
            holding mean vectors (rest zeroed) and ``span_meta`` is
            ``list[list[(start, end, original_vectors)]]`` per batch row.
        """
        if self.bpe:
            if self.training:
                self.train_step(byte_indices)
            return self._hard_merge_spans_bpe(data, byte_indices)

        B, N, D = data.shape
        data = data.clone()
        span_meta = []
        for b in range(B):
            spans = []
            i = 0
            while i < N:
                bval = byte_indices[b, i].item()
                if bval == 0:
                    break
                if bval in self.BOUNDARY_BYTES:
                    data[b, i] = 0.0
                    i += 1
                    continue
                start = i
                while i < N and byte_indices[b, i].item() not in self.BOUNDARY_BYTES:
                    i += 1
                end = i - 1
                original = data[b, start:end + 1].clone()
                data[b, start] = data[b, start:end + 1].mean(dim=0)
                if end > start:
                    data[b, start + 1:end + 1] = 0.0
                spans.append((start, end, original))
            span_meta.append(spans)
        return data, span_meta

    def _hard_merge_spans_bpe(self, data, byte_indices):
        """BPE-mode span construction.

        Each BPE chunk produced by ``self.forward`` becomes one span;
        the span-start slot holds the mean of the span's byte vectors
        and the trailing slots are zeroed, matching the layout that
        ``compact`` / ``uncompact`` expect.  The original pre-merge
        byte vectors are stored in ``span_meta`` so reconstruction via
        ``uncompact`` is exact -- the merge table is used only for
        forward segmentation, never for decoding bytes.
        """
        B, N, D = data.shape
        data = data.clone()
        _, raw_spans = self.forward(byte_indices)
        span_meta = []
        for b in range(B):
            spans = []
            for start, end, _key in raw_spans[b]:
                if end >= N:
                    end = N - 1
                original = data[b, start:end + 1].clone()
                data[b, start] = data[b, start:end + 1].mean(dim=0)
                if end > start:
                    data[b, start + 1:end + 1] = 0.0
                spans.append((start, end, original))
            span_meta.append(spans)
        return data, span_meta

    def compact(self, data, nWordSlots, span_meta, where_encoding=None):
        """Pack active span-start positions into dense [B, nWordSlots, D].

        After packing, overwrites the where-encoding dims ([-4, -3]) with
        sinusoidal encoding of each span's start byte offset, so downstream
        layers see word-level positional encoding instead of byte-level.

        Args:
            data: [B, N, D] sparse byte-level vectors (span starts populated)
            nWordSlots: target dense width
            span_meta: list[list[(start, end)]] or
                list[list[(start, end, original_vectors)]] per batch
            where_encoding: WhereEncoding instance (for sin/cos rewrite)
        Returns:
            dense: [B, nWordSlots, D]
            compact_map: list[list[(dense_idx, start, end, original_vectors)]] -- for reverse
        """
        B, N, D = data.shape
        dense = torch.zeros(B, nWordSlots, D, device=data.device)
        compact_map = []
        for b in range(B):
            mapping = []
            for dense_idx, span in enumerate(span_meta[b]):
                if dense_idx >= nWordSlots:
                    break
                start, end = span[0], span[1]
                original = span[2] if len(span) > 2 else None
                dense[b, dense_idx] = data[b, start]
                mapping.append((dense_idx, start, end, original))
            compact_map.append(mapping)

        # Overwrite where-encoding dims with span start byte offset
        if where_encoding is not None and where_encoding.nDim > 0:
            where_idx = [D + i for i in where_encoding.index]  # e.g. [-4,-3] -> absolute
            for b in range(B):
                for dense_idx, start, _end, _original in compact_map[b]:
                    pos_enc = where_encoding.encode_place(where_encoding.point(torch.tensor(float(start))))
                    dense[b, dense_idx, where_idx] = pos_enc

        return dense, compact_map

    def uncompact(self, dense, compact_map, nByteSlots):
        """Scatter dense word vectors back to byte positions (span copy)."""
        B, _, D = dense.shape
        data = torch.zeros(B, nByteSlots, D, device=dense.device)
        for b in range(B):
            for item in compact_map[b]:
                dense_idx, start, end = item[:3]
                original = item[3] if len(item) > 3 else None
                span_len = end - start + 1
                if original is not None:
                    data[b, start:end + 1] = original.to(device=dense.device, dtype=dense.dtype)
                else:
                    data[b, start:end + 1] = dense[b, dense_idx].unsqueeze(0).expand(span_len, -1)
        return data
#endregion

#region RadixLayer (canonical PerceptStore)


# ---------------------------------------------------------------------------
# RadixTrie
# ---------------------------------------------------------------------------


class _RadixNode:
    """Single node in the :class:`RadixTrie`.

    Each node holds a (possibly empty) ``prefix`` byte-string and a dict
    of ``children`` keyed by the first byte of the child's prefix. A
    non-``None`` ``percept_id`` marks the node as terminal -- the
    walk from the root concatenating prefixes reaches the canonical
    byte sequence assigned that ID.

    Internal nodes (``percept_id is None``) carry shared prefixes; the
    longest-match walk records the deepest terminal it has seen so
    far and returns it when no further child matches.
    """

    __slots__ = ("prefix", "percept_id", "children")

    def __init__(self, prefix: bytes = b"",
                 percept_id: Optional[int] = None) -> None:
        self.prefix: bytes = prefix
        self.percept_id: Optional[int] = percept_id
        self.children: Dict[int, "_RadixNode"] = {}


class RadixTrie:
    """Radix trie over byte-strings with percept-ID payloads.

    Supports:

    * :meth:`insert` -- online insertion of ``(bytes -> percept_id)``;
      forks existing edges as needed.
    * :meth:`longest_match` -- O(L) longest-prefix match; returns the
      ``(percept_id, length)`` of the deepest terminal prefix that
      matches the input.
    * :meth:`get` -- exact lookup for an existing key; ``None`` if
      absent or only a partial match exists.
    * :meth:`serialize` / :meth:`load_state` -- flat ``(prefix,
      percept_id, [child_byte])`` triples for persistence.
    """

    def __init__(self) -> None:
        self.root: _RadixNode = _RadixNode(prefix=b"")
        self._size: int = 0

    # ------------------------------------------------------------------
    # Basic queries
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: bytes) -> bool:
        return self.get(key) is not None

    def get(self, key: bytes) -> Optional[int]:
        """Exact lookup: return the percept ID for ``key`` or ``None``."""
        node = self.root
        remaining = key
        while remaining:
            first = remaining[0]
            child = node.children.get(first)
            if child is None:
                return None
            cp = child.prefix
            if not remaining.startswith(cp):
                return None
            remaining = remaining[len(cp):]
            node = child
        return node.percept_id

    def longest_match(self, key: bytes) -> Tuple[Optional[int], int]:
        """Return ``(percept_id, match_length)`` for the longest known
        prefix of ``key``.

        If no inserted key is a prefix of ``key``, returns
        ``(None, 0)`` so the caller can route the entire input to the
        byte-fallback path.
        """
        node = self.root
        consumed = 0
        best_id: Optional[int] = None
        best_len: int = 0
        if node.percept_id is not None:
            best_id = node.percept_id
            best_len = 0
        remaining = key
        while remaining:
            first = remaining[0]
            child = node.children.get(first)
            if child is None:
                break
            cp = child.prefix
            if not remaining.startswith(cp):
                break
            consumed += len(cp)
            remaining = remaining[len(cp):]
            node = child
            if node.percept_id is not None:
                best_id = node.percept_id
                best_len = consumed
        return best_id, best_len

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def remove(self, key: bytes) -> bool:
        """Retire ``key``'s terminal; ``False`` if it was not terminal.

        The node stays as an inner node, so the walk of every other key
        is unchanged.
        """
        node = self.root
        remaining = bytes(key)
        while remaining:
            child = node.children.get(remaining[0])
            if child is None or not remaining.startswith(child.prefix):
                return False
            remaining = remaining[len(child.prefix):]
            node = child
        if node.percept_id is None:
            return False
        node.percept_id = None
        self._size -= 1
        return True

    def insert(self, key: bytes, percept_id: int) -> bool:
        """Insert ``key`` with the supplied ``percept_id``.

        Returns ``True`` if a new terminal was created and ``False`` if
        the key was already terminal (existing ID is preserved -- this
        method does not overwrite; callers should check :meth:`get`
        first if they want re-key semantics).
        """
        if not isinstance(key, (bytes, bytearray)):
            raise TypeError(
                f"RadixTrie.insert: key must be bytes, got {type(key)!r}")
        key = bytes(key)
        if len(key) == 0:
            if self.root.percept_id is None:
                self.root.percept_id = int(percept_id)
                self._size += 1
                return True
            return False
        node = self.root
        remaining = key
        while True:
            first = remaining[0]
            child = node.children.get(first)
            if child is None:
                # Pure tail-append: new leaf carrying the remainder.
                new_leaf = _RadixNode(prefix=remaining,
                                      percept_id=int(percept_id))
                node.children[first] = new_leaf
                self._size += 1
                return True
            cp = child.prefix
            # Find shared prefix length with the child's edge.
            common = 0
            limit = min(len(cp), len(remaining))
            while common < limit and cp[common] == remaining[common]:
                common += 1
            if common == len(cp):
                # The whole child edge matches; descend.
                remaining = remaining[common:]
                node = child
                if not remaining:
                    if node.percept_id is None:
                        node.percept_id = int(percept_id)
                        self._size += 1
                        return True
                    return False
                continue
            # Partial overlap -> fork the child edge at `common`.
            old_child = child
            split = _RadixNode(prefix=cp[:common])
            # Re-key the old child by its first remaining byte.
            old_child.prefix = cp[common:]
            split.children[old_child.prefix[0]] = old_child
            node.children[first] = split
            if common == len(remaining):
                # New key terminates at the split point.
                split.percept_id = int(percept_id)
                self._size += 1
                return True
            # Branch sibling for the new tail.
            tail = remaining[common:]
            new_leaf = _RadixNode(prefix=tail, percept_id=int(percept_id))
            split.children[tail[0]] = new_leaf
            self._size += 1
            return True

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def serialize(self) -> List[Tuple[bytes, Optional[int], List[int]]]:
        """Pre-order flat dump: ``(prefix, percept_id, child_keys)`` per
        node. ``child_keys`` is the ordered list of first-byte keys for
        the node's children (so :meth:`load_state` can reconstruct the
        edges by re-walking the same list).
        """
        out: List[Tuple[bytes, Optional[int], List[int]]] = []
        stack: List[_RadixNode] = [self.root]
        while stack:
            node = stack.pop()
            keys = sorted(node.children.keys())
            out.append((node.prefix, node.percept_id, list(keys)))
            # Push in reverse so traversal pops in sorted order.
            for k in reversed(keys):
                stack.append(node.children[k])
        return out

    def load_state(
        self, dump: List[Tuple[bytes, Optional[int], List[int]]]
    ) -> None:
        """Rebuild the trie from a :meth:`serialize` dump."""
        if not dump:
            self.root = _RadixNode(prefix=b"")
            self._size = 0
            return
        it = iter(dump)
        prefix, percept_id, keys = next(it)
        root = _RadixNode(prefix=prefix, percept_id=percept_id)
        size = 1 if percept_id is not None else 0
        stack: List[Tuple[_RadixNode, List[int]]] = [(root, list(keys))]
        # Build children depth-first so the iterator matches the
        # pre-order serialisation.
        for node_prefix, node_id, node_keys in it:
            parent, pending = stack[-1]
            while not pending:
                stack.pop()
                if not stack:
                    raise ValueError(
                        "RadixTrie.load_state: dangling node after the "
                        "tree was fully consumed")
                parent, pending = stack[-1]
            first_key = pending.pop(0)
            child = _RadixNode(prefix=node_prefix, percept_id=node_id)
            parent.children[first_key] = child
            if node_id is not None:
                size += 1
            stack.append((child, list(node_keys)))
        self.root = root
        self._size = size


# ---------------------------------------------------------------------------
# BytesFallbackEncoder
# ---------------------------------------------------------------------------


class BytesFallbackEncoder(nn.Module):
    """Per-byte vector codebook + hit-count bookkeeping for unknown chunks.

    The encoder owns a ``[256, D]`` ``nn.Parameter`` and computes the
    fallback vector for an unknown chunk as

        v(chunk) = sum_{b in chunk} byte_codebook[b] / sqrt(len(chunk))

    The division by ``sqrt(L)`` keeps the encoded norm O(1) instead of
    growing linearly with the chunk length, matching the
    expectation of downstream layers operating on unit-scale vectors.

    Hit counts are tracked in a plain Python dict so promotion logic can
    poll them cheaply; they are persisted via the parent
    RadixLayer's ``vocab_extras`` blob.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(
                f"BytesFallbackEncoder: dim must be positive, got {dim}")
        self.dim: int = int(dim)
        # Full-presence percept codes: the what-basis per-row max-abs
        # normalization, followed by the presence-cube clamp.
        init = torch.randn(256, self.dim)
        init = init / init.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        self.byte_codebook = nn.Parameter(init.clamp(0.0, 1.0))
        # Pure-Python hit counters; persisted via vocab_extras.
        self.hit_counts: Dict[bytes, int] = {}

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode(self, chunk: bytes) -> torch.Tensor:
        """Return the fallback vector for ``chunk`` and bump its hit
        counter.

        ``chunk`` must be a non-empty ``bytes`` object.
        """
        if not isinstance(chunk, (bytes, bytearray)):
            raise TypeError(
                f"BytesFallbackEncoder.encode: chunk must be bytes, got "
                f"{type(chunk)!r}")
        if len(chunk) == 0:
            raise ValueError(
                "BytesFallbackEncoder.encode: chunk must be non-empty.")
        chunk_b = bytes(chunk)
        self.hit_counts[chunk_b] = self.hit_counts.get(chunk_b, 0) + 1
        idx = torch.tensor(list(chunk_b),
                           dtype=torch.long,
                           device=self.byte_codebook.device)
        rows = self.byte_codebook.index_select(0, idx)
        return rows.sum(dim=0) / math.sqrt(len(chunk_b))

    def hits(self, chunk: bytes) -> int:
        """Read the hit counter for ``chunk`` (0 if never seen)."""
        return int(self.hit_counts.get(bytes(chunk), 0))

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def extras_dump(self) -> Dict[bytes, int]:
        """Serialise the hit-count dict for storage in ``vocab_extras``."""
        return dict(self.hit_counts)

    def extras_load(self, hit_counts: Dict[bytes, int]) -> None:
        """Restore hit counters from a :meth:`extras_dump` payload."""
        self.hit_counts = {bytes(k): int(v) for k, v in hit_counts.items()}


# ---------------------------------------------------------------------------
# RadixLayer (canonical class; formerly PerceptStore)
# ---------------------------------------------------------------------------


class RadixLayer(Layer):
    """Authoritative store for perceptual identity + invertibility.

    Formerly ``PerceptStore`` in ``bin/PerceptStore.py``; promoted to a
    proper ``Layer`` subclass so the layer-API ``forward()`` /
    ``reverse()`` symmetry holds and the standard Layer cascades
    (Start/End, paramUpdate, sigma) apply uniformly.

    See module docstring for the broader architectural context; see the
    class spec in
    ``doc/plans/2026-05-27-perceptstore-meta-taxonomy-reentrancy.md``
    Sec. Design - PerceptStore for the verbatim contract.

    Components:

    * ``radix_trie`` -- canonical byte sequences with longest-match
      lookup. Authoritative.
    * ``hash_map: dict[bytes -> int]`` -- fast cache mirroring the
      trie's terminal nodes; rebuilt on load.
    * ``inverse_table: list[bytes]`` -- index by percept ID; maps ID
      back to canonical bytes. Structural invertibility.
    * ``codebook`` -- ``nn.Parameter[V, D]`` learned vector payload per
      percept. ``V`` is fixed; insertions activate its unused rows.
    * ``byte_fallback`` -- :class:`BytesFallbackEncoder` for unknown
      chunks; tracks promotion-candidate hit counts.
    * ``promotion_threshold`` / ``promotion_min_length`` -- when a chunk's
      hit count reaches the threshold AND its length is at least the
      minimum, it is promoted into the trie + hash_map + inverse_table
      + codebook.

    Forward path (chunk bytes -> vector):

      1. ``hash_map.get(chunk)`` -> existing percept ID (fast cache hit).
      2. Else ``radix_trie.longest_match(chunk)`` -> permanent percept
         ID + residual bytes. The residual falls through to
         :meth:`byte_fallback.encode`.
      3. ``byte_fallback.encode(residual)`` -> temporary fallback
         vector; increments hit count.
      4. If hit count >= ``promotion_threshold`` AND
         ``len(residual) >= promotion_min_length`` and the residual is
         the whole chunk (so we're learning the full chunk, not just
         the suffix), promote: insert into trie + hash_map +
         inverse_table + codebook (init from the byte-fallback
         encoding).

    Reverse path (percept ID -> canonical bytes):

      1. ``inverse_table[percept_id]`` -> bytes. Exact, no learning.
    """

    # Physical capacity is fixed at construction; admission grows occupancy.
    DEFAULT_INITIAL_CAP: int = 64

    def __init__(
        self,
        dim: int,
        *,
        initial_cap: Optional[int] = None,
        promotion_threshold: int = 4,
        promotion_min_length: int = 2,
        word_bounded: bool = False,
        basis=None,
    ) -> None:
        super().__init__(nInput=int(dim), nOutput=int(dim))
        if dim <= 0:
            raise ValueError(
                f"RadixLayer: dim must be positive, got {dim}")
        self.dim: int = int(dim)
        self.promotion_threshold: int = int(promotion_threshold)
        self.promotion_min_length: int = int(promotion_min_length)
        # 5e word bound: promotion may not cross a word/space/punct boundary.
        self.word_bounded: bool = bool(word_bounded)
        cap = int(initial_cap) if initial_cap is not None \
            else self.DEFAULT_INITIAL_CAP
        if cap <= 0:
            raise ValueError(
                f"RadixLayer: initial_cap must be positive, got {cap}")
        self._capacity: int = cap
        self._size: int = 0
        # 2026-06-04: vector storage is a Codebook *Basis*, not a raw
        # nn.Parameter. When ``basis`` is supplied (PartSpace passes
        # ``subspace.what`` in radix mode) the percept vectors live on that
        # shared Basis -- ONE percept codebook, on ``.what``, so the SubSpace
        # can store ``.active`` selections and materialize lazily (no vector
        # copy). The shared basis is stashed WITHOUT module registration
        # (object.__setattr__) so it is not double-counted in this layer's
        # parameters / state_dict (``.what`` owns it). When ``basis`` is None
        # (standalone / unit tests) we own a private Codebook. The
        # ``codebook`` property exposes the ``[V, D]`` prototype tensor so the
        # existing read / seed call sites are unchanged.
        if basis is not None:
            object.__setattr__(self, "_basis", basis)
            _w = basis.getW()
            if _w is not None:
                self._capacity = int(_w.shape[0])
        else:
            from Spaces import Codebook
            _own = Codebook()
            _own.create(1, self._capacity, self.dim, customVQ=False)
            _own.setW(nn.Parameter(_own.getW().detach().clone()))
            self._basis = _own
        self._basis.freeze_capacity("PartSpace.nVectors")
        # Authoritative trie + cache + inverse table.
        self.radix_trie: RadixTrie = RadixTrie()
        self.hash_map: Dict[bytes, int] = {}
        self.inverse_table: List[bytes] = []
        # Byte-fallback encoder. Owns its own [256, D] Parameter.
        self.byte_fallback: BytesFallbackEncoder = BytesFallbackEncoder(
            self.dim)
        # Frequency-driven concatenation (2026-06-04): per-chunk sighting
        # counts. A spelled-out chunk is promoted to a single percept once
        # it recurs ``promotion_threshold`` times (see ``observe_chunk``).
        self._chunk_hits: Dict[bytes, int] = {}
        # Promotions discovered by the eager lexical stem must not replace a
        # Parameter that the current autograd/compiled graph already owns.
        # Keep their initializers detached on CPU and install them only from
        # ``flush_pending_promotions`` after backward + optimizer.step (or at
        # the corresponding no-grad inference boundary).
        self._pending_promotions: Dict[bytes, torch.Tensor] = {}
        self.part_groups = {}
        self._canonical_group_cache = None
        self._pending_part_groups = {}
        self._formed_this_turn = set()

    def begin_turn(self):
        """A formation may participate in aggregation only on a later turn."""
        self._formed_this_turn.clear()

    def canonical_parts(self, parts):
        """Retile a definition's group using recorded id ancestry, never bytes.

        This migrates the literal when formations overlap or arrive together.
        Observed positions are not expanded: the membership reader still
        compares only the canonical ids retained in the attended field.
        """
        if self._canonical_group_cache is None:
            leaves, prefixes = {}, {}
            # Only recurrent radix formations rewrite membership literals.
            # An identity row's spelling children translate it back to bytes.
            fixed = getattr(getattr(self, 'identity', None), '_fixed_bytes', {})
            for pid, group in sorted(self.part_groups.items()):
                if pid in fixed:
                    continue
                native = tuple(atom for part in group for atom in leaves.get(part, (part,)))
                leaves[pid] = native
                prefixes.setdefault(native[0], []).append((native, pid))
            for choices in prefixes.values():
                choices.sort(key=lambda item: -len(item[0]))
            self._canonical_group_cache = leaves, prefixes
        leaves, prefixes = self._canonical_group_cache
        native = tuple(atom for part in parts for atom in leaves.get(int(part), (int(part),)))
        parts, index = [], 0
        while index < len(native):
            for group, pid in prefixes.get(native[index], ()):
                if native[index:index + len(group)] == group:
                    parts.append(pid)
                    index += len(group)
                    break
            else:
                parts.append(native[index])
                index += 1
        return parts


    @property
    def codebook(self):
        """The ``[V, D]`` percept prototype tensor (an ``nn.Parameter`` when
        owned), backed by the Codebook Basis. Read / seed call sites use
        ``self.codebook`` / ``self.codebook.data`` transparently; logical
        admission leaves this physical tensor unchanged."""
        return self._basis.getW()

    # ------------------------------------------------------------------
    # Basic queries
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def pending_promotions(self) -> int:
        """Number of word/chunk rows waiting for a safe growth boundary."""
        return len(self._pending_promotions)

    def __contains__(self, key: bytes) -> bool:
        return bytes(key) in self.hash_map

    # ------------------------------------------------------------------
    # The WORD view (type="words")
    # ------------------------------------------------------------------
    # The store's promoted collection IS the word store (Alec 2026-07-12:
    # it "already existed but was not labelled as such") — under meronomy
    # synthesis promotion is word_bounded, so promoted multi-byte entries
    # are words by construction, and their vectors are ROWS of the shared
    # PS ``.what`` basis (percept id == codebook row). This view is the
    # LABEL: no new state, nothing new to persist.
    # doc/plans/2026-07-12-word-store-typed-reverse.md.

    WORDS_TYPE = "words"

    def word_ids(self, standalone_bytes=None):
        """LongTensor of percept ids in the type="words" collection.

        Multi-byte entries always qualify (promotion = standalone
        recurrence; seeded byte percepts are single-byte). A SINGLE-byte
        entry qualifies only when its byte is in ``standalone_bytes`` —
        the same "appears standalone" attestation rule the within-whole
        division uses (the stage-0 WS accrues that set from its own
        staged type-runs) — so one-letter words attest without admitting
        every ``spell_out``-seeded byte.
        """
        sb = standalone_bytes or ()
        if hasattr(self, 'identity'):
            return torch.tensor(sorted(self.identity.word_rows.values()), dtype=torch.long)
        ids = [i for i, b in enumerate(self.inverse_table)
               if len(b) >= 2 or (len(b) == 1 and b[0] in sb)]
        return torch.tensor(ids, dtype=torch.long)

    def word_text(self, percept_id: int) -> str:
        """Surface text of one word entry (the realize direction)."""
        return self.bytes_for(int(percept_id)).decode("utf-8", "replace")

    def byte_rows(self):
        """Native addresses of the byte alphabet, valid until admission or restore."""
        device = self._basis.W.device
        cached = self.__dict__.get('_byte_row_table')
        if cached is None or cached.device != device:
            rows = [self.hash_map.get(bytes([value]), -1) for value in range(256)]
            cached = torch.tensor(rows, dtype=torch.long, device=device)
            self.__dict__['_byte_row_table'] = cached
        return cached

    def get_id(self, chunk: bytes) -> Optional[int]:
        """Hash-map lookup. Returns ``None`` if ``chunk`` is unknown."""
        return self.hash_map.get(bytes(chunk))

    def bytes_for(self, percept_id: int) -> bytes:
        """Reverse path: percept ID -> canonical bytes. Raises
        :class:`IndexError` for invalid IDs."""
        pid = int(percept_id)
        if pid < 0 or pid >= self._size:
            raise IndexError(
                f"RadixLayer.bytes_for: percept_id {pid} out of range "
                f"[0, {self._size})")
        return self.inverse_table[pid]

    def vector_for(self, percept_id: int) -> torch.Tensor:
        """Codebook row for ``percept_id`` (size [D])."""
        pid = int(percept_id)
        if pid < 0 or pid >= self._size:
            raise IndexError(
                f"RadixLayer.vector_for: percept_id {pid} out of range "
                f"[0, {self._size})")
        # Gather-then-STE: clamp only this row, not the whole [V,D] store
        # (byte-identical to ``self.codebook[pid]``; see Codebook.lookup_rows).
        return self._basis.lookup_rows(pid)

    def active_prototypes(self) -> torch.Tensor:
        """Return only occupied percept rows, transforming after the slice.

        The backing Codebook's physical capacity may be much larger than the
        radix inventory.  Reading ``self.codebook[:self._size]`` first invokes
        ``Codebook.getW()``, which applies the percept UNORM STE to every
        reserved row before slicing.  Gathering the prefix through
        ``lookup_rows`` is value/gradient-identical and scales with occupancy.
        """
        return self._basis.lookup_rows(slice(0, self._size))

    def associate_span(self, vec, size=None):
        """Nearest ACTIVE percept by cosine (scale-robust to the reverse-path
        norm inflation), optionally RESTRICTED to percepts of byte-length
        ``size`` -- the .where contract's arm (a): a maximal part covering
        exactly the span. Returns a pid, or ``None`` when no candidate exists.
        NaN/Inf fail loud (mirrors :meth:`reverse`)."""
        if not torch.is_tensor(vec) or self._size <= 0:
            return None
        finite = torch.isfinite(vec.detach().cpu())
        if not bool(finite.all()):
            raise RuntimeError(
                "RadixLayer.associate_span: input vector contains NaN/Inf. "
                "Numerical divergence must surface, not be silently masked.")
        W = self.active_prototypes()
        if W is None:
            return None
        W = W.detach()
        target = vec.detach().to(W.device, W.dtype).reshape(-1)
        if target.shape[0] != W.shape[1]:
            return None
        if float(target.norm()) < 1e-12:
            return None                      # zero vector = no symbol here
        if size is not None:
            # Size buckets over active rows; rebuilt when the store grows.
            cache = getattr(self, "_size_buckets", None)
            if cache is None or cache[0] != self._size:
                buckets: dict = {}
                for pid in range(self._size):
                    buckets.setdefault(len(self.inverse_table[pid]), []).append(pid)
                cache = (self._size, buckets)
                object.__setattr__(self, "_size_buckets", cache)
            cand = cache[1].get(int(size))
            if not cand:
                return None
            W = W[cand]
        sims = torch.nn.functional.normalize(W, dim=-1) @ \
            torch.nn.functional.normalize(target, dim=0)
        if size is None:
            # Content-terminated tile (no successor claim): an ACTIVE content
            # slot must never resolve to the 1-byte NUL pad row, which otherwise
            # out-cosines the true word (the "NUL shadow"). Exclude it.
            for pid in range(W.shape[0]):
                if self.inverse_table[pid] == b"\x00":
                    sims[pid] = float("-inf")
        best = int(sims.argmax())
        return int(cand[best]) if size is not None else best

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def _capacity_exhausted(self, required: int) -> RuntimeError:
        return RuntimeError(
            "RadixLayer percept codebook capacity exhausted: "
            f"required {int(required)} rows, PartSpace nVectors={self._capacity}. "
            "No row was allocated. Increase PartSpace <nVectors> before "
            "constructing the model and reload the checkpoint.")

    def _queue_promotion(
        self,
        chunk: bytes,
        init_vector: torch.Tensor,
    ) -> None:
        """Queue one full-chunk promotion without touching live row storage.

        The queue is insertion ordered (ordinary ``dict`` on supported Python)
        so ids are deterministic. Capacity is checked *before* the queue is
        mutated; exhaustion is therefore atomic with respect to the radix
        inventory and its pending state.
        """
        chunk_b = bytes(chunk)
        if chunk_b in self.hash_map or chunk_b in self._pending_promotions:
            return
        required = self._size + len(self._pending_promotions) + 1
        if required > self._capacity:
            raise self._capacity_exhausted(required)
        if (not torch.is_tensor(init_vector)
                or tuple(init_vector.shape) != (self.dim,)):
            raise ValueError(
                "RadixLayer queued promotion initializer must have shape "
                f"({self.dim},), got "
                f"{None if not torch.is_tensor(init_vector) else tuple(init_vector.shape)}")
        self._pending_promotions[chunk_b] = (
            init_vector.detach().to(device="cpu").clone())

    def _promote_or_queue(
        self,
        chunk: bytes,
        init_vector: torch.Tensor,
    ) -> Optional[int]:
        """Form recurrent groups; a fresh part stops aggregation this turn."""
        parts = self.spell_out(chunk)
        if any(p in self._formed_this_turn for p in parts):
            return None
        if self._size >= self._capacity and bytes(chunk) not in self.hash_map:
            raise self._capacity_exhausted(self._size + 1)
        self._pending_part_groups[bytes(chunk)] = tuple(parts)
        return int(self.insert(chunk, init_vector=init_vector))

    def insert(
        self,
        chunk: bytes,
        *,
        init_vector: Optional[torch.Tensor] = None,
    ) -> int:
        """Insert ``chunk`` (canonical bytes) and return its percept ID.

        If ``chunk`` is already known, returns the existing ID without
        modifying state. Otherwise checks the fixed capacity and
        seeds the new row with ``init_vector`` if supplied (else with
        a full-presence random code).
        """
        if not isinstance(chunk, (bytes, bytearray)):
            raise TypeError(
                f"RadixLayer.insert: chunk must be bytes, got "
                f"{type(chunk)!r}")
        if len(chunk) == 0:
            raise ValueError(
                "RadixLayer.insert: chunk must be non-empty.")
        chunk_b = bytes(chunk)
        existing = self.hash_map.get(chunk_b)
        if existing is not None:
            return int(existing)
        # Allocate the next percept ID.
        new_id = self._size
        if new_id >= self._capacity:
            raise self._capacity_exhausted(new_id + 1)
        # Seed the new row. Write the MASTER parameter (self._basis.W), NOT
        # self.codebook: under the [0,1] percept-store STE, ``self.codebook``
        # -> ``_basis.getW()`` returns a non-leaf clamped tensor that does NOT
        # share storage with the master, so a ``.data`` seed there is silently
        # discarded (the row keeps its build-time prefill). Off the percept
        # store getW() == self.W -> same storage, byte-identical.
        master = self._basis.W
        with torch.no_grad():
            if init_vector is None:
                row = master.data[new_id, :].normal_(mean=0.0, std=1.0)
                # §22: normalize before the cube clamp so letter joins do
                # not inherit the max-abs initializer's saturated maxima.
                row.div_(row.norm().clamp(min=1e-8)).clamp_(0.0, 1.0)
            else:
                if not torch.is_tensor(init_vector):
                    raise TypeError(
                        "RadixLayer.insert: init_vector must be a "
                        f"Tensor, got {type(init_vector)!r}")
                if init_vector.shape != (self.dim,):
                    raise ValueError(
                        f"RadixLayer.insert: init_vector shape "
                        f"{tuple(init_vector.shape)} != ({self.dim},)")
                master.data[new_id, :].copy_(
                    init_vector.detach().to(
                        master.device, master.dtype))
        self._register_chunk(chunk_b, new_id)
        # Canonical fold provenance (todo "make abstraction order
        # canonical"): a multi-byte percept row is PRODUCED by the sigma
        # radix synthesis (bytes -> chunk combine) -- stamp FOLD_SIGMA at
        # pass slot 0 on the owning percept codebook. A single-byte atom
        # is an order-0 prototype: no fold, no stamp.
        if len(chunk_b) > 1:
            _rf = getattr(self._basis, "record_fold", None)
            if _rf is not None:
                _rf(new_id, 0, getattr(self._basis, "FOLD_SIGMA", 1))
        return new_id

    def _register_chunk(self, chunk_b, new_id):
        # Update the auxiliary structures.
        self.radix_trie.insert(chunk_b, new_id)
        self.hash_map[chunk_b] = new_id
        if len(chunk_b) == 1:
            self.__dict__.pop('_byte_row_table', None)
        self.inverse_table.append(chunk_b)
        self._size += 1
        group = self._pending_part_groups.pop(chunk_b, None)
        if group:
            self.part_groups[new_id] = group
            self._canonical_group_cache = None
            self._formed_this_turn.add(new_id)

    @torch.no_grad()
    def write_fixed_forms(self, keys, forms, codes):
        """Seat or refresh known chart coordinates in their encounter order.

        An integer is an existing radix seat. A byte key names a row to
        find or allocate. Resolve every address before changing the store.
        """
        basis = self._basis
        if codes.shape != (len(keys), self.dim) or forms.shape != (len(keys),):
            raise ValueError('fixed form rows require aligned addresses and codes')
        new, rows, last = {}, [], {}
        for i, key in enumerate(keys):
            if isinstance(key, int):
                row = key
                if not 0 <= row < self._size:
                    raise IndexError('unavailable fixed radix row')
            else:
                if not isinstance(key, bytes) or not key:
                    raise ValueError('a new fixed radix row requires a nonempty byte key')
                row = self.hash_map.get(key)
                if row is None:
                    row = new.setdefault(key, self._size + len(new))
            rows.append(row)
            last[row] = i
        end = self._size + len(new)
        if end > self._capacity:
            raise self._capacity_exhausted(end)
        addresses = forms.new_tensor(list(last))
        if len(last) < len(rows):
            source = forms.new_tensor(list(last.values()))
            forms, codes = forms[source], codes[source]
        basis.W.index_copy_(0, addresses, codes)
        basis.fixed_row_codes.index_copy_(0, addresses, codes)
        basis.fixed_form_rows.index_copy_(0, addresses, forms)
        basis.fixed_row_mask.index_fill_(0, addresses, True)
        for key, row in new.items():
            self._register_chunk(key, row)
        fold = getattr(basis, 'record_fold', None)
        if fold is not None and new:
            folded = [row for key, row in new.items() if len(key) > 1]
            if folded:
                fold(torch.tensor(folded, dtype=torch.long, device='cpu'), 0, getattr(basis, 'FOLD_SIGMA', 1))
        return rows

    # ------------------------------------------------------------------
    # Lookup path
    # ------------------------------------------------------------------

    def lookup(self, chunk: bytes) -> torch.Tensor:
        """Forward path: canonical bytes -> a vector of size [D].

        Walks the spec'd path:

          1. hash-map hit -> permanent codebook row.
          2. radix longest-match -> known prefix + residual fallback.
          3. byte fallback over residual; bumps hit counter; may promote.

        See :meth:`lookup_with_id` for the same path plus the resolved
        percept ID (``None`` for unpromoted slots).
        """
        vec, _ = self.lookup_with_id(chunk)
        return vec

    def lookup_with_id(
        self, chunk: bytes
    ) -> Tuple[torch.Tensor, Optional[int]]:
        """Forward path with percept-ID resolution.

        Returns ``(vector, percept_id_or_None)``:
          * Hash-map hit -> ``(codebook[pid], pid)``.
          * Whole input matched a known prefix exactly -> ``(vec, pid)``.
          * Promotion fired during the call -> ``(vec, new_pid)``.
          * Unpromoted byte-fallback / partial-match -> ``(vec, None)``.

        Sibling of :meth:`lookup`; both share this single implementation
        so the spec'd Forward path is one routine.
        """
        if not isinstance(chunk, (bytes, bytearray)):
            raise TypeError(
                f"RadixLayer.lookup_with_id: chunk must be bytes, got "
                f"{type(chunk)!r}")
        if len(chunk) == 0:
            raise ValueError(
                "RadixLayer.lookup_with_id: chunk must be non-empty.")
        chunk_b = bytes(chunk)
        # Step 1: hash-map fast path.
        cached = self.hash_map.get(chunk_b)
        if cached is not None:
            # Gather-then-STE (Codebook.lookup_rows): clamp only the gathered
            # row, not the full [V,D] store. Byte-identical to
            # ``self.codebook[cached]`` -- _unorm_ste is elementwise. This is
            # the per-slot radix hot path (was O(V) per lookup).
            return self._basis.lookup_rows(cached), int(cached)
        # Step 2: radix longest-match on the input.
        match_id, match_len = self.radix_trie.longest_match(chunk_b)
        prefix_vec: Optional[torch.Tensor] = None
        if match_id is not None and match_len > 0:
            prefix_vec = self._basis.lookup_rows(match_id)
        residual = chunk_b[match_len:]
        if not residual:
            # Whole chunk matched (rare here since the hash-map miss
            # came first; defensive guard).
            vec = prefix_vec if prefix_vec is not None \
                else self._basis.lookup_rows(match_id)
            return vec, (int(match_id) if match_id is not None else None)
        # Step 3: byte-fallback encode the residual.
        fallback_vec = self.byte_fallback.encode(residual)
        if prefix_vec is None:
            combined = fallback_vec
        else:
            combined = prefix_vec + fallback_vec
        # Step 4: promotion check + hit-counter bookkeeping.
        # Three regimes:
        #   (a) full miss (match_len == 0): encode() already bumped
        #       hit_counts[chunk_b] since residual == chunk_b.
        #   (b) partial miss, first sight: hit_counts[chunk_b] is 0
        #       because encode() bumped only the residual; seed it to 1.
        #   (c) partial miss, repeat sight: hit_counts[chunk_b] was
        #       seeded on a prior call but encode() bumped only the
        #       residual this time, so bump the full-chunk counter too.
        full_hits = self.byte_fallback.hits(chunk_b)
        if (full_hits == 0 and len(residual) < len(chunk_b)):
            self.byte_fallback.hit_counts[chunk_b] = 1
            full_hits = 1
        elif len(residual) < len(chunk_b):
            self.byte_fallback.hit_counts[chunk_b] = full_hits + 1
            full_hits = full_hits + 1
        if (full_hits >= self.promotion_threshold
                and len(chunk_b) >= self.promotion_min_length
                and self._promotable(chunk_b)):
            new_pid = self._promote_or_queue(
                chunk_b, init_vector=combined.detach())
            return combined, (None if new_pid is None else int(new_pid))
        return combined, None

    # ------------------------------------------------------------------
    # Spell-out emission (2026-06-04)
    # ------------------------------------------------------------------

    def spell_out(self, chunk: bytes) -> List[int]:
        """Emit ``chunk`` as a sequence of percept IDs -- the model's
        "send the next-largest percept, up to the size of the word"
        contract.

        At each position take the LONGEST known prefix-percept; when no
        multi-byte prefix is known, fall to a SINGLE-BYTE percept (seeded
        on demand so every byte is always a valid one-row percept). So an
        unfamiliar word is "spelled out" as a run of byte/prefix percepts,
        and a word the trie has already concatenated (via promotion) comes
        back as one percept. EVERY returned id indexes a single
        ``codebook`` (``.what``) row -- which is what lets the SubSpace
        store a ``.active`` selection and materialize without copying.

        Returns the list of percept-store row ids (length >= 1 for a
        non-empty chunk).
        """
        chunk_b = bytes(chunk)
        if len(chunk_b) == 0:
            return []
        pids: List[int] = []
        i = 0
        n = len(chunk_b)
        while i < n:
            remaining = chunk_b[i:]
            match_id, match_len = self.radix_trie.longest_match(remaining)
            if match_id is not None and match_len > 0:
                pids.append(int(match_id))
                i += int(match_len)
                continue
            # No known prefix at this position: emit a single byte-percept,
            # seeding it on first sight so the spell-out always bottoms out.
            one = chunk_b[i:i + 1]
            pid = self.hash_map.get(one)
            if pid is None:
                pid = self.insert(one)
            pids.append(int(pid))
            i += 1
        return pids

    def _promotable(self, chunk_b: bytes) -> bool:
        """Word-bounded gate (5e): a promotable chunk is ONE word-tiling tile."""
        if not self.word_bounded:
            return True
        import Meronomy  # local: Meronomy imports Layers at module load
        return len(Meronomy.word_tiling(chunk_b)) <= 1

    def observe_chunk(self, chunk: bytes) -> Optional[int]:
        """Frequency-driven concatenation: count a full chunk's sightings
        and promote it to a SINGLE percept once it recurs
        ``promotion_threshold`` times (and is at least
        ``promotion_min_length`` bytes). The promoted row is seeded from
        the mean of the chunk's current spell-out percepts so the new
        concatenated percept starts meaningful (a continuation of what was
        being spelled out). Returns the new percept id on promotion, else
        ``None`` (already a percept, too short, boundary-crossing under
        ``word_bounded``, or below threshold).
        """
        chunk_b = bytes(chunk)
        if len(chunk_b) < self.promotion_min_length:
            return None
        if chunk_b in self.hash_map:
            return None
        if not self._promotable(chunk_b):
            return None
        self._chunk_hits[chunk_b] = self._chunk_hits.get(chunk_b, 0) + 1
        if self._chunk_hits[chunk_b] < self.promotion_threshold:
            return None
        pids = self.spell_out(chunk_b)
        with torch.no_grad():
            init = (self._basis.lookup_rows(pids).mean(dim=0).detach()
                    if pids else None)
        new_id = self._promote_or_queue(chunk_b, init_vector=init)
        # Once queued, further sightings must not repeatedly attempt the same
        # promotion.  The byte spell-out returned by this batch remains live;
        # the single promoted row becomes visible after the boundary flush.
        if new_id is not None or chunk_b in self._pending_promotions:
            self._chunk_hits.pop(chunk_b, None)
        return None if new_id is None else int(new_id)

    # ------------------------------------------------------------------
    # Layer-API forward / reverse
    # ------------------------------------------------------------------

    def forward(self, chunks):
        """Layer-API forward: alias of :meth:`lookup_with_id`.

        Accepts a single ``bytes`` / ``bytearray`` chunk and returns
        the ``(vector, percept_id_or_None)`` tuple. Batched / tensor
        inputs are NOT supported here -- the PartSpace's
        ``_embed_radix`` loop calls :meth:`lookup_with_id` per slot for
        clarity; this overload just exposes the same routine under the
        canonical Layer name so the symmetric ``forward()`` /
        ``reverse()`` contract holds.
        """
        return self.lookup_with_id(chunks)

    def decode_activity(self, activity):
        """Vectorized native realization through the fixed decoder storage."""
        from FieldReverse import NativeActivity
        if isinstance(activity, NativeActivity):
            rows, strength = activity.rows, activity.strength.detach()
        else:
            if activity.ndim != 3 or activity.shape[-1] != len(self):
                raise ValueError('radix decode requires [batch, position, active row]')
            strength, rows = activity.detach().max(-1)
        self.activity_decoder.sync(self.inverse_table)
        return self.activity_decoder(rows, strength)

    def reverse(self, vec, *, symbolic_space=None):
        """Decode native concept candidates through their word-owned inverse.

        Without a concept owner this is the standalone percept-table inverse.
        WholeSpace property rows never name words or own a taxonomy.
        """
        if not torch.is_tensor(vec):
            return b''
        if vec.ndim > 1:
            return [self.reverse(row, symbolic_space=symbolic_space) for row in vec]
        if not bool(torch.isfinite(vec).all()):
            raise RuntimeError('RadixLayer.reverse: input vector contains NaN/Inf')
        owner = symbolic_space if callable(getattr(symbolic_space, 'word_surface_for_row', None)) else None
        rows = None
        if owner is not None:
            bank = _active_codebook_prototypes(getattr(owner, 'similarity_codebook', None))
            if bank is None:
                return b''
            rows = [row for row in range(len(bank)) if owner.word_surface_for_row(row) is not None]
            if not rows:
                return b''
            bank = bank[rows]
        else:
            bank = self.active_prototypes()
        if bank is None or not len(bank):
            return b''
        target = vec.detach().to(bank).reshape(-1)
        if target.numel() < bank.shape[1] or float(target.norm()) < 1e-3:
            return b''
        target = target[:bank.shape[1]]
        selected = int((bank - target).square().sum(-1).argmin())
        if owner is not None:
            return owner.word_surface_for_row(rows[selected])
        return self.bytes_for(selected)

    # ------------------------------------------------------------------
    # Growth
    # ------------------------------------------------------------------

    @staticmethod
    def _optimizer_leaves(optimizer):
        """Yield concrete optimizer wrappers from a MultiOptimizer tree."""
        children = getattr(optimizer, "optimizers", None)
        if children is None:
            yield optimizer
            return
        for child in children:
            yield from RadixLayer._optimizer_leaves(child)

    def ensure_atomic_bytes(self, byte_chunks, optimizer=None,
                            owner_space=None):
        """Install required one-byte fallback rows at an eager boundary.

        A multi-byte promotion can wait until the post-step boundary, but an
        unseen byte cannot: :meth:`spell_out` needs its row in the current
        lexical stem.  This routine is therefore the mandatory, pre-gather
        counterpart to :meth:`flush_pending_promotions`.  It validates the
        complete admission transaction before mutating the trie inventory.
        Physical capacity and optimizer ownership stay fixed.

        Callers must invoke it before any read of the current codebook in the
        forward/autograd graph.  ``PartSpace._embed_radix*`` does so once for
        all distinct bytes in the incoming batch.
        """
        requested = []
        seen = set()
        for chunk in byte_chunks:
            if not isinstance(chunk, (bytes, bytearray)):
                raise TypeError(
                    "RadixLayer.ensure_atomic_bytes requires byte chunks; "
                    f"got {type(chunk)!r}")
            chunk_b = bytes(chunk)
            if len(chunk_b) != 1:
                raise ValueError(
                    "RadixLayer.ensure_atomic_bytes requires exactly one "
                    f"byte per chunk; got length {len(chunk_b)}")
            if chunk_b not in seen:
                seen.add(chunk_b)
                requested.append(chunk_b)

        missing = [chunk for chunk in requested
                   if chunk not in self.hash_map]
        if not missing:
            return {
                "inserted": 0,
                "grew": False,
                "old_capacity": self._capacity,
                "new_capacity": self._capacity,
                "optimizer_groups": 0,
            }

        # Pending word rows already reserve logical ids.  Include them in the
        # ceiling check, but do not force them into the live table here: only
        # the byte atoms are required to spell this batch losslessly.
        pending_only = [
            chunk for chunk in self._pending_promotions
            if chunk not in self.hash_map and chunk not in seen
        ]
        required_now = self._size + len(missing)
        required_logical = required_now + len(pending_only)
        if required_logical > self._capacity:
            raise self._capacity_exhausted(required_logical)

        # With enough physical slack installed, insert() cannot resize.  A
        # byte that was somehow also pending is now satisfied immediately;
        # remove that redundant deferred initializer.
        for chunk in missing:
            self.insert(chunk)
            self._pending_promotions.pop(chunk, None)
        return {
            "inserted": len(missing),
            "grew": False,
            "old_capacity": self._capacity,
            "new_capacity": self._capacity,
            "optimizer_groups": 0,
        }

    def flush_pending_promotions(self, optimizer=None, owner_space=None):
        """Commit deferred promotions at an explicit graph-safe boundary.

        Preflight the entire logical admission before writing any row. The
        physical codebook, parameter identity and optimizer moments stay fixed.
        """
        pending = [
            (chunk, init) for chunk, init in self._pending_promotions.items()
            if chunk not in self.hash_map
        ]
        if not pending:
            self._pending_promotions.clear()
            return {"inserted": 0, "grew": False,
                    "old_capacity": self._capacity,
                    "new_capacity": self._capacity,
                    "optimizer_groups": 0}

        required = self._size + len(pending)
        if required > self._capacity:
            raise self._capacity_exhausted(required)
        for chunk, init in pending:
            if not chunk or tuple(init.shape) != (self.dim,):
                raise ValueError(
                    "RadixLayer pending-promotion state is corrupt; "
                    "no queued row was installed.")

        # Capacity and all ownership transitions are now valid.  ``insert``
        # cannot grow in this loop and each queued initializer was prechecked.
        for chunk, init in pending:
            self.insert(chunk, init_vector=init)
        self._pending_promotions.clear()
        return {
            "inserted": len(pending),
            "grew": False,
            "old_capacity": self._capacity,
            "new_capacity": self._capacity,
            "optimizer_groups": 0,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def vocab_extras(self) -> Dict[str, object]:
        """Pure-Python dump of the non-tensor state for ``vocab_extras``.

        The trie, hash map, inverse table, byte-fallback hit counts,
        and the promotion knobs all live in pure-Python structures; the
        codebook + byte-fallback's ``[256, D]`` Parameters travel via
        the standard ``state_dict`` mechanism.
        """
        return {
            "dim": self.dim,
            "capacity": self._capacity,
            "size": self._size,
            "promotion_threshold": self.promotion_threshold,
            "promotion_min_length": self.promotion_min_length,
            "radix_trie": self.radix_trie.serialize(),
            "hash_map": dict(self.hash_map),
            "inverse_table": list(self.inverse_table),
            "byte_fallback_hits": self.byte_fallback.extras_dump(),
            "chunk_hits": dict(self._chunk_hits),
            "part_groups": dict(self.part_groups),
            "pending_part_groups": dict(self._pending_part_groups),
            "identity": self.identity.vocab_extras() if hasattr(self, 'identity') else None,
            "pending_promotions": [
                (chunk, init.detach().to(device="cpu").clone())
                for chunk, init in self._pending_promotions.items()
            ],
        }

    def load_vocab_extras(self, extras: Dict[str, object]) -> None:
        """Restore the pure-Python state from a :meth:`vocab_extras` blob.

        Note: ``codebook`` Parameter shape must already match the
        ``capacity`` recorded in ``extras`` (the caller should have
        loaded the state_dict first, or be calling this on a freshly
        constructed RadixLayer with the matching ``initial_cap``).
        """
        cap = int(extras["capacity"])
        size = int(extras["size"])
        if cap > self._capacity:
            raise ValueError(
                "RadixLayer checkpoint exceeds PartSpace nVectors: "
                f"checkpoint={cap}, nVectors={self._capacity}. "
                "Configure sufficient capacity before model construction.")
        if size > self._capacity:
            raise ValueError(
                f"RadixLayer checkpoint size {size} exceeds live physical "
                f"capacity {self._capacity}")
        self._size = size
        self.promotion_threshold = int(extras["promotion_threshold"])
        self.promotion_min_length = int(extras["promotion_min_length"])
        self.radix_trie = RadixTrie()
        # The serialised entries are lists of ints (JSON-friendly);
        # rebuild them as proper tuples of (bytes, Optional[int], list[int]).
        dump_in = extras["radix_trie"]
        dump_norm: List[Tuple[bytes, Optional[int], List[int]]] = []
        for prefix, percept_id, keys in dump_in:
            dump_norm.append((bytes(prefix),
                              None if percept_id is None
                              else int(percept_id),
                              [int(k) for k in keys]))
        self.radix_trie.load_state(dump_norm)
        self.hash_map = {bytes(k): int(v)
                         for k, v in extras["hash_map"].items()}
        self.inverse_table = [bytes(b) for b in extras["inverse_table"]]
        self.__dict__.pop('_byte_row_table', None)
        self.byte_fallback.extras_load(extras["byte_fallback_hits"])
        self._chunk_hits = {
            bytes(k): int(v)
            for k, v in (extras.get("chunk_hits", {}) or {}).items()
        }
        pending = {}
        for chunk, init in extras.get("pending_promotions", ()) or ():
            chunk_b = bytes(chunk)
            init_t = torch.as_tensor(init).detach().to(device="cpu").clone()
            if tuple(init_t.shape) != (self.dim,):
                raise ValueError(
                    "RadixLayer checkpoint pending initializer has shape "
                    f"{tuple(init_t.shape)}, expected ({self.dim},)")
            pending[chunk_b] = init_t
        if self._size + len(pending) > self._capacity:
            raise ValueError(
                "RadixLayer checkpoint pending promotions exceed configured "
                f"nVectors={self._capacity}")
        self._pending_promotions = pending
        self.part_groups = dict(extras.get("part_groups", {}))
        self._canonical_group_cache = None
        self._pending_part_groups = dict(extras.get("pending_part_groups", {}))
        if extras.get('identity') is not None and hasattr(self, 'identity'):
            self.identity.load_vocab_extras(extras['identity'])
        self._formed_this_turn.clear()


#endregion

#region Tokenizer GPU Layers

class BPEGpuLayer(Layer):
    """GPU BPE tokenizer for the FROZEN-vocab training path.

    The legacy ``ChunkLayer`` greedy longest-match is a Python trie walk
    that needs ``byte_indices.tolist()`` -- a per-step cudaMemcpyDtoH. When
    the BPE vocab is frozen (``word_learning <= 0`` -- the CPU-pretrain ->
    freeze -> GPU-train workflow), the whole tokenizer becomes static
    tensor ops with zero host sync. ``PartSpace`` owns an instance
    of this layer and caches the per-(frozen) vocab static tables on
    itself (``self._bpe_static_tables``); this layer holds the algorithm
    only.

    Bit-identical to the trie walk is asserted by ``test/bpe_gpu_equiv.py``
    before the switch -- a one-token silent divergence corrupts all
    training (fail-loud memory).
    """

    class _BPEGpuUnavailable(Exception):
        """Raised when the static GPU tables cannot be built (e.g. a frozen
        codebook/vocab key mismatch). The caller falls back to the verified
        trie reference -- never a silent wrong result."""

    # Polynomial rolling hash over bytes. 1099511628211 is the FNV-style
    # 64-bit prime; arithmetic wraps mod 2**64 via int64 overflow, which is
    # fine -- the hash only needs to be a consistent bucket; correctness
    # comes from the explicit byte-verify, not from the hash being perfect.
    _HASH_MUL = 1099511628211

    def __init__(self):
        super().__init__(nInput=0, nOutput=0)

    @staticmethod
    def _poly_hash(windows):
        """``windows`` [..., L] int64 byte values -> [...] int64 hash."""
        h = torch.zeros(windows.shape[:-1], dtype=torch.int64,
                        device=windows.device)
        L = windows.shape[-1]
        for k in range(L):
            h = h * BPEGpuLayer._HASH_MUL + (windows[..., k] + 1)
        return h

    @staticmethod
    def build_static_tables(chunk_layer, codebook, device):
        """Frozen vocab -> static device tensors. Call ONCE per (frozen)
        chunk_layer/codebook on the target device; cache the result.

        Returns a dict the GPU tokenizer + the rewired _embed_bpe consume.
        All Python-dict / latin1 work happens HERE (one-time, host), never
        per batch.
        """
        vocab = chunk_layer.vocab               # {byte-tuple: id}
        id_to_bytes = chunk_layer.id_to_bytes   # {id: byte-tuple}
        maxL = int(chunk_layer._max_merge_len)
        V = int(chunk_layer._next_id)           # ids are 0..V-1
        boundary = set(int(b) for b in chunk_layer.BOUNDARY_BYTES)

        tok_bytes = torch.full((V, maxL), -1, dtype=torch.int64)
        tok_len = torch.zeros(V, dtype=torch.int64)
        is_boundary = torch.zeros(V, dtype=torch.bool)
        for i in range(V):
            key = id_to_bytes.get(i)
            if key is None:
                # 0..255 are always seeded; a gap above that would be a
                # vocab bug -- single-byte fallback id == byte value.
                key = (i,) if i < 256 else ()
            kl = len(key)
            tok_len[i] = kl
            if kl:
                tok_bytes[i, :kl] = torch.tensor(
                    [int(b) for b in key], dtype=torch.int64)
                is_boundary[i] = all(int(b) in boundary for b in key)

        # chunk_id -> codebook row (frozen resolve chain). -1 == "skip"
        # (boundary chunk, or byte_mode key not in the codebook -- the
        # original returns None and the sub-token is dropped).
        byte_mode = bool(getattr(codebook, 'byte_mode', False))
        key_to_index = codebook.pretrain.key_to_index
        chunk_to_cb = torch.full((V,), -1, dtype=torch.int64)
        for i in range(V):
            if bool(is_boundary[i]):
                continue
            key = id_to_bytes.get(i, (i,) if i < 256 else ())
            if not key:
                continue
            latin1 = "".join(chr(int(b) & 0xFF) for b in key)
            idx = key_to_index.get(latin1)
            if idx is None:
                if byte_mode:
                    continue          # original: _resolve -> None -> skip
                raise AssertionError(
                    f"build_static_tables: key {latin1!r} missing from "
                    f"frozen codebook.pretrain (word_learning<=0) -- .kv "
                    f"load mismatch.")
            chunk_to_cb[i] = int(idx)

        # Per-length sorted (hash -> id) for longest-match searchsorted.
        by_len = {}
        for L in range(1, maxL + 1):
            ids = [i for i in range(V) if int(tok_len[i]) == L]
            if not ids:
                by_len[L] = None
                continue
            ids_t = torch.tensor(ids, dtype=torch.int64)
            windows = tok_bytes[ids_t, :L]                 # [K, L]
            hashes = BPEGpuLayer._poly_hash(windows)       # [K]
            order = torch.argsort(hashes)
            by_len[L] = (hashes[order].to(device),
                         ids_t[order].to(device))

        return {
            "maxL": maxL, "V": V,
            "tok_bytes": tok_bytes.to(device),
            "tok_len": tok_len.to(device),
            "is_boundary": is_boundary.to(device),
            "chunk_to_cb": chunk_to_cb.to(device),
            "by_len": by_len,
        }

    @staticmethod
    def gpu_longest_match(byte_buf, tables):
        """``byte_buf`` [B, N] long (0..255; 0 terminates a row).

        Returns ``best_id`` [B, N] long and ``best_len`` [B, N] long: the
        id / length of the longest vocab entry starting at each position
        (single-byte fallback guarantees ``best_len >= 1``). Pure tensor
        ops, no host sync.
        """
        B, N = byte_buf.shape
        dev = byte_buf.device
        maxL = tables["maxL"]
        tok_bytes = tables["tok_bytes"]
        # Single-byte baseline: id == byte value (ids 0..255 seeded), len 1.
        best_id = byte_buf.clone()
        best_len = torch.ones(B, N, dtype=torch.int64, device=dev)

        for L in range(2, maxL + 1):
            entry = tables["by_len"].get(L)
            if entry is None or N < L:
                continue
            keys_sorted, ids_sorted = entry
            # [B, N-L+1, L] windows; pad-free positions only.
            win = byte_buf.unfold(1, L, 1).to(torch.int64)     # [B, M, L]
            h = BPEGpuLayer._poly_hash(win)                    # [B, M]
            pos = torch.searchsorted(keys_sorted, h)
            pos = pos.clamp(max=keys_sorted.numel() - 1)
            hit = keys_sorted[pos] == h
            cand_id = ids_sorted[pos]                          # [B, M]
            # Byte-verify (collision-proof): window == tok_bytes[cand_id].
            cb = tok_bytes[cand_id][..., :L]                   # [B, M, L]
            verified = hit & (win == cb).all(dim=-1)           # [B, M]
            # A match of length L at position i beats any shorter one.
            M = win.shape[1]
            sl = slice(0, M)
            take = verified
            best_id[:, sl] = torch.where(take, cand_id, best_id[:, sl])
            best_len[:, sl] = torch.where(
                take, torch.full_like(best_len[:, sl], L),
                best_len[:, sl])
        return best_id, best_len

    @staticmethod
    def segment_words(chunk_ids, tok_count, tables, nIdeas):
        """Tensor word-segmentation, **fully static** (no ``.item()``, no
        boolean-mask compaction -> zero DtoH, fullgraph/CUDA-graph safe).
        Bit-identical semantics to ``_embed_bpe``'s Python sweep:

          * boundary chunk (all bytes in BOUNDARY_BYTES) separates words;
          * non-boundary chunk resolves via ``chunk_to_cb`` (-1 == skip:
            byte_mode key not in codebook);
          * a word = a maximal run of non-boundary chunks, EMITTED only if
            it has >=1 resolved sub-token (empty/all-unresolved runs take
            no slot); per-row emitted words are slotted 0..nIdeas-1 in
            left-to-right order, later words dropped.

        Everything stays ``[B,T]`` (T = chunk buffer width, static). The
        emitter scatters these into static ``[B*nIdeas]`` buffers, so the
        target id ``b*nIdeas+slot`` is the only thing needed -- no dense
        word-id / word-count, hence no host sync.

        Returns (all ``[B,T]``, long/bool): ``sub_cb`` (codebook row, -1
        where not a kept sub-token), ``sub_target`` (``b*nIdeas+slot``, or
        ``B*nIdeas`` trash bucket where not kept), ``sub_pos`` (token index,
        for first-sub-token tiebreak), ``keep`` (bool).
        """
        B, T = chunk_ids.shape
        dev = chunk_ids.device
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
        valid = pos < tok_count.unsqueeze(1)
        ids = chunk_ids.clamp(min=0)
        is_bnd = tables["is_boundary"][ids] | (~valid)          # pad => sep
        cb = tables["chunk_to_cb"][ids]                          # -1 = skip
        resolved = valid & (~is_bnd) & (cb != -1)                # [B,T]

        # run_key = #boundary chunks strictly before this position (a run
        # of non-boundary chunks between two boundaries shares one key).
        bnd_i = is_bnd.to(torch.int64)
        run_key = torch.cumsum(bnd_i, dim=1) - bnd_i             # [B,T]

        # Per (b, run_key): does the run hold >=1 resolved sub-token?
        has_res = torch.zeros(B, T, dtype=torch.int64, device=dev)
        has_res.scatter_reduce_(
            1, run_key, resolved.to(torch.int64),
            reduce="amax", include_self=True)                    # 0/1 grid

        # Slot for an emitted run = #emitted runs with smaller run_key
        # (exclusive cumsum of the has_res grid over the run-key axis).
        emit_excl = torch.cumsum(has_res, dim=1) - has_res       # [B,T]
        slot = emit_excl.gather(1, run_key)                      # [B,T]
        keep = resolved & (slot < nIdeas)                          # [B,T] bool

        b_idx = (torch.arange(B, device=dev)
                 .unsqueeze(1).expand(B, T))                     # [B,T]
        trash = B * nIdeas
        sub_target = torch.where(keep, b_idx * nIdeas + slot,
                                 torch.full_like(slot, trash))
        sub_cb = torch.where(keep, cb, torch.full_like(cb, -1))
        return sub_cb, sub_target, pos, keep

    @staticmethod
    def gpu_chunk_ids(byte_buf, best_id, best_len):
        """Greedy left-to-right consumption -> token-major ``chunk_ids``
        [B, N] long (padded with -1) and ``tok_count`` [B] long.

        Sequential by nature (token k+1 starts at cursor + L[cursor]); a
        bounded on-device scan over a ``[B]`` cursor, fixed N iterations
        with masking -- no ``.any()``/``.item()`` host sync. N is the byte
        buffer width; #tokens per row <= N so N iterations always suffice.
        """
        B, N = byte_buf.shape
        dev = byte_buf.device
        chunk_ids = torch.full((B, N), -1, dtype=torch.int64, device=dev)
        cursor = torch.zeros(B, dtype=torch.int64, device=dev)
        tok_count = torch.zeros(B, dtype=torch.int64, device=dev)
        ar = torch.arange(B, device=dev)
        for t in range(N):
            c = cursor.clamp(max=N - 1)
            cur_byte = byte_buf[ar, c]
            active = (cursor < N) & (cur_byte != 0)
            cur_id = best_id[ar, c]
            cur_len = best_len[ar, c]
            chunk_ids[ar, torch.full_like(cursor, t)] = torch.where(
                active, cur_id, chunk_ids[ar, torch.full_like(cursor, t)])
            tok_count = tok_count + active.to(torch.int64)
            cursor = cursor + torch.where(
                active, cur_len, torch.zeros_like(cur_len))
        return chunk_ids, tok_count


class MPHFGpuLayer(Layer):
    """Static minimal-perfect-hash (MPHF) percept->row index for the
    FROZEN-vocab training path -- the Rework A core mechanism.

    Per the consolidated two-loop spec (§"Percept -> MPHF -> table",
    §IMPLEMENTATION DETAILS D2): each percept's byte slot passes through an
    MPHF producing an ``index in [0, V_percept)``. That index addresses a
    **table** whose every entry holds BOTH (1) the literal surface word
    string and (2) the ConceptualSpace activation vector for that token.
    The table's halves are reused directly from the frozen ``Embedding``
    codebook (``codebook.wv._vectors`` and ``codebook.wv.index_to_key``)
    -- no parallel structures.

    Build/verify pattern mirrors ``BPEGpuLayer``: frozen, built ONCE at
    the CPU->GPU handoff over the frozen lexicon key set, cached on the
    owning ``PartSpace`` as ``self._mphf_static_tables``; runtime is
    pure static tensor ops -- poly-hash + ``searchsorted`` + collision-
    proof byte-verify -- ZERO host sync, O(1) per slot. The MPHF is
    **non-invertible**: the reverse map is the table lookup, never an
    inverse hash. A one-row silent mis-resolution corrupts all training,
    so the byte-verify is exact regardless of hash collisions (fail-loud
    memory).
    """

    class _MPHFUnavailable(Exception):
        """Raised when the static MPHF table cannot be built (e.g. an empty
        or non-Embedding codebook). The caller falls back to the existing
        verified path -- never a silent wrong result."""

    def __init__(self):
        super().__init__(nInput=0, nOutput=0)

    @staticmethod
    def build_mphf_table(codebook, device):
        """Frozen lexicon key set -> static device tensors. Call ONCE per
        (frozen) codebook on the target device; cache the result.

        The frozen key set is ``codebook.wv.index_to_key`` (the ``.kv``
        lexicon + ASCII bootstrap + NULL rows -- frozen at
        ``word_learning<=0``). All Python-dict / utf-8 work happens HERE
        (one-time, host), never per batch.

        Returns a dict the runtime ``mphf_index`` consumes plus the
        ``surface`` list (== ``index_to_key``) for the reverse map.
        """
        wv = getattr(codebook, "wv", None)
        if wv is None or getattr(wv, "index_to_key", None) is None:
            raise MPHFGpuLayer._MPHFUnavailable(
                "build_mphf_table: codebook has no wv.index_to_key "
                "(non-Embedding / numeric codebook).")
        keys = list(wv.index_to_key)
        V = len(keys)
        if V == 0:
            raise MPHFGpuLayer._MPHFUnavailable(
                "build_mphf_table: empty lexicon.")

        # Each key -> its utf-8 byte tuple, EXACTLY as InputSpace lexes a
        # token slot into ``subspace.what.W`` (null-terminated utf-8). The
        # MPHF keys on the same byte representation the percept slot carries
        # so the lookup is byte-for-byte the frozen ``key_to_index`` row.
        key_bytes = []
        maxL = 1
        for k in keys:
            try:
                kb = k.encode("utf-8")
            except Exception:
                # Non-str keys are not lexable percept slots; map to a
                # zero-length entry (never matched -> NULL row fallback).
                kb = b""
            key_bytes.append(kb)
            if len(kb) > maxL:
                maxL = len(kb)

        # Padded row->bytes (-1 pad) + lengths for the collision-proof
        # byte-verify, mirroring ``BPEGpuLayer``'s ``tok_bytes``/``tok_len``.
        tok_bytes = torch.full((V, maxL), -1, dtype=torch.int64)
        tok_len = torch.zeros(V, dtype=torch.int64)
        for i, kb in enumerate(key_bytes):
            kl = len(kb)
            tok_len[i] = kl
            if kl:
                tok_bytes[i, :kl] = torch.tensor(
                    [int(b) for b in kb], dtype=torch.int64)

        # Per-length sorted (poly-hash -> row idx) index for the O(1)
        # exact-key ``searchsorted`` lookup. A length-0 key (empty / NULL
        # sentinel slot) is never matched -- the runtime maps an empty slot
        # to ``null_row`` explicitly, not via the hash.
        by_len = {}
        for L in range(1, maxL + 1):
            ids = [i for i in range(V) if int(tok_len[i]) == L]
            if not ids:
                by_len[L] = None
                continue
            ids_t = torch.tensor(ids, dtype=torch.int64)
            windows = tok_bytes[ids_t, :L]                 # [K, L]
            hashes = BPEGpuLayer._poly_hash(windows)       # [K]
            order = torch.argsort(hashes)
            by_len[L] = (hashes[order].to(device),
                         ids_t[order].to(device))

        # The NULL row: ``\x00`` (byte 0) is the per-row cursor closing / pad
        # sentinel and ``Embedding.create`` seeds it at row 0. An empty /
        # all-zero percept slot resolves here (the NULL char surface), NOT
        # via the hash.
        null_row = int(wv.key_to_index.get("\x00", 0))

        return {
            "maxL": int(maxL),
            "V": int(V),
            "tok_bytes": tok_bytes.to(device),
            "tok_len": tok_len.to(device),
            "by_len": by_len,
            "null_row": null_row,
            # The surface-string half of the D2 table == index_to_key
            # (ASCII-prefilled + NULL; the reverse map's lookup target).
            "surface": keys,
        }

    @staticmethod
    def mphf_index(token_byte_slots, tables, return_verified=False):
        """``token_byte_slots`` [B, K, W] long (0..255; 0 terminates a slot,
        EXACTLY ``InputSpace.subspace.what.W``'s per-token null-terminated
        utf-8 layout).

        Returns ``row`` [B, K] long: the frozen lexicon row index for each
        percept slot. Pure static tensor ops (poly-hash + ``searchsorted``
        + collision-proof byte-verify), ZERO host sync, O(1) per slot.

        Resolution per slot:
          * effective key length L = #leading non-zero bytes (utf-8 token,
            null-terminated -- the byte AFTER the token is the 0 sentinel);
          * L == 0 (empty / pad / NULL-sentinel slot) -> ``null_row``;
          * else poly-hash the L-byte window, ``searchsorted`` the
            length-L sorted hash table, byte-verify against ``tok_bytes``
            (collision-proof: exact regardless of hash); a verified hit ->
            that row, a miss (key not in the frozen lexicon -- OOV) ->
            ``null_row`` (the documented frozen-vocab fallback: the table
            only holds the frozen key set; an OOV percept reconstructs to
            the NULL surface rather than silently aliasing a wrong row).

        When ``return_verified=True``, returns ``(row, verified)`` where
        ``verified`` ``[B, K]`` bool is True only for slots that hit the
        frozen lexicon via the collision-proof byte-verify (False for
        L==0 slots AND OOV slots; the row at those False positions is the
        ``null_row`` fallback). The ``synthesis_mode='mphf'`` selectable
        runtime path uses this signal to gate the OOV->BPE-trie fallback
        per spec.
        """
        if token_byte_slots.dim() == 2:
            token_byte_slots = token_byte_slots.unsqueeze(-1)
        B, K, W = token_byte_slots.shape
        dev = token_byte_slots.device
        bb = token_byte_slots.to(torch.int64).clamp(0, 255)  # [B,K,W]
        null_row = tables["null_row"]
        maxL = tables["maxL"]

        # Effective key length = #leading non-zero bytes (the slot is one
        # token's utf-8 bytes then a 0). ``cumprod`` over (byte != 0) gives
        # 1 for every position up to (not including) the first 0; the sum
        # is the leading-run length -- pure tensor, no host sync.
        nonzero = (bb != 0).to(torch.int64)                  # [B,K,W]
        lead = torch.cumprod(nonzero, dim=-1)                # [B,K,W]
        eff_len = lead.sum(dim=-1)                            # [B,K]

        row = torch.full((B, K), null_row, dtype=torch.int64, device=dev)
        verified_any = torch.zeros((B, K), dtype=torch.bool, device=dev)
        for L in range(1, min(maxL, W) + 1):
            entry = tables["by_len"].get(L)
            if entry is None:
                continue
            keys_sorted, ids_sorted = entry
            win = bb[..., :L]                                 # [B,K,L]
            h = BPEGpuLayer._poly_hash(win)                   # [B,K]
            pos = torch.searchsorted(keys_sorted, h)
            pos = pos.clamp(max=keys_sorted.numel() - 1)
            hit = keys_sorted[pos] == h
            cand = ids_sorted[pos]                            # [B,K]
            cb = tables["tok_bytes"][cand][..., :L]           # [B,K,L]
            verified = hit & (win == cb).all(dim=-1) & (eff_len == L)
            row = torch.where(verified, cand, row)
            verified_any = verified_any | verified
        if return_verified:
            return row, verified_any
        return row

    @staticmethod
    def reverse_map_rows(concept_vectors, codebook):
        """Non-invertible reverse map: a concept-activation vector ->
        nearest ``wv._vectors`` row index.

        The MPHF is NOT inverted; the reverse map is the **table lookup**
        (nearest concept-activation row). ``concept_vectors`` is ``[..., D]``
        (D == ``wv._vectors`` width). Returns the matching ``[...]`` long
        row indices; ``surface[idx]`` (== ``codebook.wv.index_to_key[idx]``)
        is the reconstructed literal surface word. Pure tensor op, no host
        sync (the host ``index_to_key`` indexing is the caller's choice,
        done only off the training-critical path).
        """
        W = codebook.wv._vectors                              # [V, D]
        flat = concept_vectors.reshape(-1, concept_vectors.shape[-1])
        # Cosine-style nearest row (the codebook lives on the periodic unit
        # cell; dot-product nearest is the same neighbour the codebook
        # search uses). Static [N, V] then argmax -- no host sync.
        sims = flat @ W.t()                                   # [N, V]
        idx = sims.argmax(dim=-1)                              # [N]
        return idx.reshape(concept_vectors.shape[:-1])


class SymbolLearningLayer(Layer):
    """Symbol-learning statistics + promotion policy.

    Plan: doc/plans/2026-05-20-knowledge-artifact-order-typed-stm.md
    §Phase 2 / step 6 — scaffold; deferred §Phase 2 → Phase 3 closeout —
    policy + ``extend_artifact`` integration.

    Disabled-by-default and detached from autograd. Inlines the former
    ``SymbolLearningStats`` (accumulator), ``SymbolLearningPolicy``
    (MDL-flavored thresholds), and ``flush_and_promote`` orchestration
    into a single Layer that ``ConceptualSpace`` owns. Promotion still
    happens only at explicit flush boundaries -- never inside autograd
    ``forward``.

    Hook signals:
      * Zero-order / QE via ``observe_qe(activation, snapped)``: squared
        quantization error + online leader-clustering producing per-cluster
        (centroid, qe_ema, stability) summaries.
      * Higher-order / PMI via ``observe_reduce(left_ref, right_ref,
        parent_ref, *, parent_scalar=None, parent_category=None,
        parent_order=None)``: pair counts + the rule's LHS metadata.

    Numerical-divergence policy: NaN / Inf inputs to ``observe_qe`` raise
    ``ValueError`` rather than getting silently ``nan_to_num``-cleaned.
    """

    class _Cluster:
        """One leader-clustering cluster: centroid + EMA of squared QE +
        stability count. Centroid is a detached 1-D tensor."""
        __slots__ = ('centroid', 'qe_ema', 'stability')

        def __init__(self, centroid, qe_ema, stability):
            self.centroid = centroid
            self.qe_ema = float(qe_ema)
            self.stability = int(stability)

    def __init__(self, enabled=False, *,
                 leader_radius=0.5, ema_alpha=0.1,
                 qe_promote_threshold=0.5, stability_n=10,
                 pmi_threshold=1.0, count_threshold=5,
                 default_zero_order_category='NEW',
                 default_zero_order_parent_ref_id=0,
                 default_higher_order_category='NEW',
                 default_higher_order_order=1):
        super().__init__(nInput=0, nOutput=0)
        self.enabled = bool(enabled)
        # Stats hyperparameters.
        self.leader_radius = float(leader_radius)
        self.ema_alpha = float(ema_alpha)
        # Policy thresholds.
        self.qe_promote_threshold = float(qe_promote_threshold)
        self.stability_n = int(stability_n)
        self.pmi_threshold = float(pmi_threshold)
        self.count_threshold = int(count_threshold)
        self.default_zero_order_category = str(default_zero_order_category)
        self.default_zero_order_parent_ref_id = int(
            default_zero_order_parent_ref_id)
        self.default_higher_order_category = str(default_higher_order_category)
        self.default_higher_order_order = int(default_higher_order_order)
        # Accumulator state — plain Python so nothing leaks into autograd.
        self.qe_count = 0
        self.qe_sum_squared = 0.0
        self.pair_counts = {}
        self.pair_info = {}
        self._clusters = []

    @staticmethod
    def enabled_from_config():
        """Read ``<architecture><symbolLearning enabled="..."/>`` from XML.

        Defaults to ``False`` when the key is absent. Accepts ``"true"`` /
        ``"false"`` (case-insensitive) and ``"1"`` / ``"0"``. Any other
        value falls back to ``False``.
        """
        try:
            raw = TheXMLConfig.get("architecture.symbolLearning.enabled",
                                   default=False)
        except (KeyError, TypeError, ValueError, AttributeError):
            return False
        if raw is None:
            return False
        if isinstance(raw, bool):
            return raw
        s = str(raw).strip().lower()
        return s in ("true", "1", "yes", "on")

    def observe_qe(self, activation, snapped):
        """Record one quantization-error measurement.

        Computes squared distance between the pre-snap activation and
        the snapped prototype, updates the aggregate QE counter, and
        runs online leader clustering on the un-snapped activation.

        NaN / Inf inputs raise ``ValueError`` per the project's "fail
        loud on numerical divergence" rule.
        """
        if not self.enabled:
            return
        if torch.isnan(activation).any() or torch.isinf(activation).any():
            raise ValueError(
                "SymbolLearningLayer.observe_qe: NaN/Inf in activation")
        if torch.isnan(snapped).any() or torch.isinf(snapped).any():
            raise ValueError(
                "SymbolLearningLayer.observe_qe: NaN/Inf in snapped")
        with torch.no_grad():
            act = activation.detach()
            snap = snapped.detach()
            diff = act - snap
            sq = float(diff.pow(2).sum().item())
            flat = act.reshape(-1)
        self.qe_count += 1
        self.qe_sum_squared += sq
        self._update_clusters(flat, sq)

    def _update_clusters(self, vec, sq_qe):
        """Online leader clustering."""
        if not self._clusters:
            self._clusters.append(self._Cluster(
                centroid=vec.clone(), qe_ema=sq_qe, stability=1))
            return
        radius_sq = self.leader_radius ** 2
        nearest = None
        nearest_d = math.inf
        for c in self._clusters:
            if c.centroid.shape != vec.shape:
                continue
            d = float((vec - c.centroid).pow(2).sum().item())
            if d < nearest_d:
                nearest_d = d
                nearest = c
        if nearest is None or nearest_d > radius_sq:
            self._clusters.append(self._Cluster(
                centroid=vec.clone(), qe_ema=sq_qe, stability=1))
            return
        a = self.ema_alpha
        nearest.qe_ema = (1.0 - a) * nearest.qe_ema + a * sq_qe
        nearest.centroid = (1.0 - a) * nearest.centroid + a * vec
        nearest.stability += 1

    def observe_reduce(self, left_ref, right_ref, parent_ref, *,
                       parent_scalar=None, parent_category=None,
                       parent_order=None):
        """Record one REDUCE outcome with rule LHS metadata."""
        if not self.enabled:
            return
        key = (int(left_ref), int(right_ref))
        self.pair_counts[key] = self.pair_counts.get(key, 0) + 1
        info = self.pair_info.setdefault(key, {
            'count': 0,
            'parent_scalar_sum': 0.0,
            'parent_ref': int(parent_ref),
            'parent_category': None,
            'parent_order': None,
        })
        info['count'] += 1
        info['parent_ref'] = int(parent_ref)
        if parent_scalar is not None:
            info['parent_scalar_sum'] += float(parent_scalar)
        if parent_category is not None:
            info['parent_category'] = str(parent_category)
        if parent_order is not None:
            info['parent_order'] = int(parent_order)

    def flush(self):
        """Return a snapshot of accumulated stats and reset state."""
        snap = {
            'qe_count': self.qe_count,
            'qe_sum_squared': self.qe_sum_squared,
            'qe_mean': (self.qe_sum_squared / self.qe_count
                        if self.qe_count > 0 else 0.0),
            'pair_counts': dict(self.pair_counts),
            'pair_info': {k: dict(v) for k, v in self.pair_info.items()},
            'clusters': [
                {'centroid': c.centroid.clone(),
                 'qe_ema': c.qe_ema,
                 'stability': c.stability}
                for c in self._clusters
            ],
        }
        self.qe_count = 0
        self.qe_sum_squared = 0.0
        self.pair_counts = {}
        self.pair_info = {}
        self._clusters = []
        return snap

    def propose_candidates(self, snapshot):
        """Apply MDL-flavored thresholds to ``snapshot`` and return a list
        of ``embed.NewRef`` candidates. May be empty.

        Zero-order:
          Promote a cluster with ``stability >= stability_n`` AND
          ``qe_ema >= qe_promote_threshold`` to a new order-0 ref at
          ``default_zero_order_category`` /
          ``default_zero_order_parent_ref_id``. The cluster centroid's
          scalar mean becomes the new ref's learned scalar.

        Higher-order:
          Promote a pair ``(a, b)`` with ``count >= count_threshold`` AND
          ``log(P(a,b) / (P(a) P(b))) >= pmi_threshold`` to a new ref at
          the recorded ``parent_category`` / ``parent_order`` (from the
          rule's LHS metadata). The new ref's scalar is the mean of the
          reduce-time parent activations.
        """
        from embed import NewRef
        candidates = []
        # ---- Zero-order (QE) ----
        for c in snapshot.get('clusters', []):
            if c['stability'] < self.stability_n:
                continue
            if c['qe_ema'] < self.qe_promote_threshold:
                continue
            centroid = c['centroid']
            if isinstance(centroid, torch.Tensor):
                scalar = float(centroid.mean().item())
            else:
                scalar = float(centroid)
            candidates.append(NewRef(
                scalar=scalar,
                order=0,
                parent_ref_id=int(self.default_zero_order_parent_ref_id),
                category=str(self.default_zero_order_category),
            ))
        # ---- Higher-order (PMI × frequency) ----
        pair_counts = snapshot.get('pair_counts', {})
        pair_info = snapshot.get('pair_info', {})
        total = sum(pair_counts.values())
        if total > 0:
            left_marginal = {}
            right_marginal = {}
            for (a, b), n in pair_counts.items():
                left_marginal[a] = left_marginal.get(a, 0) + n
                right_marginal[b] = right_marginal.get(b, 0) + n
            for (a, b), n in pair_counts.items():
                if n < self.count_threshold:
                    continue
                la = left_marginal[a]
                rb = right_marginal[b]
                if la <= 0 or rb <= 0:
                    continue
                # PMI = log[ (n * total) / (la * rb) ]
                pmi = math.log((n * total) / (la * rb))
                if pmi < self.pmi_threshold:
                    continue
                info = pair_info.get((a, b), {})
                count = max(info.get('count', n), 1)
                scalar_sum = info.get('parent_scalar_sum', 0.0)
                scalar = scalar_sum / count if count > 0 else 0.0
                category = info.get('parent_category') \
                    or self.default_higher_order_category
                order = info.get('parent_order')
                if order is None:
                    order = self.default_higher_order_order
                parent_ref = info.get(
                    'parent_ref', self.default_zero_order_parent_ref_id)
                candidates.append(NewRef(
                    scalar=float(scalar),
                    order=int(order),
                    parent_ref_id=int(parent_ref),
                    category=str(category),
                ))
        return candidates

    def flush_and_promote(self, artifact_path):
        """Flush accumulated stats, run the policy, call
        ``embed.extend_artifact`` on any candidates. Returns the
        candidate list (empty when nothing crossed the thresholds).

        Flush boundary is the caller's responsibility (e.g., end of
        training batch). By construction this never mutates the
        artifact inside an autograd forward.
        """
        from embed import extend_artifact
        snap = self.flush()
        candidates = self.propose_candidates(snap)
        if candidates:
            extend_artifact(artifact_path, candidates)
        return candidates


class LeafDecoderHead(nn.Module):
    """Slot-conditioned leaf decoder for the Method-1 -> Method-2
    distillation (doc/plans/2026-07-14-signed-space-snap-design.md, step 3):
    ``leaf_i = W2 · tanh(W1 · S + e_i)`` — a shared trunk plus a per-slot
    embedding (parameter-light; the anchors-over-MLPs house preference).
    Trained to regenerate the EXACT per-word leaves from the collapsed
    root, which the root cannot satisfy while collapsing distinct
    sentences into one attractor (the measured root-separability gap)."""

    def __init__(self, d_in, n_slots, d_out, hidden=256):
        super().__init__()
        self.d_in = int(d_in)
        self.n_slots = int(n_slots)
        self.d_out = int(d_out)
        self.trunk = nn.Linear(self.d_in, hidden)
        self.slot_e = nn.Parameter(torch.randn(self.n_slots, hidden) * 0.02)
        self.out = nn.Linear(hidden, self.d_out)

    def forward(self, S):
        """``S [B, d_in]`` -> predicted leaves ``[B, n_slots, d_out]``."""
        h = self.trunk(S).unsqueeze(1) + self.slot_e.unsqueeze(0)
        return self.out(torch.tanh(h))


    # -- STM shift/reduce driver (formerly stm_driver.STMDriver) -----------

#endregion

#region Operations

# The lift/lower kernels require an explicit mode. Their retired positional
# and smooth analytic paths were removed in the October 1 suite trim.


class Ops:
    """[FROZEN — DEPRECATED FOR GRAMMAR OPS] Pure operations on
    activation vectors in [-1, +1].

    **Status (2026-04-28):** Ops is frozen. No new methods should be
    added here. Grammar-relevant operators (``not``, ``non``, ``lift``,
    ``lower``, ``intersection``, ``union``, ``absorb``, ``swap``,
    ``equals``, ``part``, ``whole``, ``project``, etc.) belong as
    ``GrammarLayer`` subclasses with ``rule_name``, ``arity``,
    ``invertible``, and ``lossy`` fields plus ``forward``/``reverse``
    methods. The Layer-shaped invocation surface lets the bottom-up
    forward path (rule-probability gating) and the SyntacticLayer's
    top-down dispatch use the same Layer instances.

    Existing methods below stay until callers migrate. New operators
    should derive from GrammarLayer instead. ``GrammarLayer``
    subclasses are added one at a time as concrete grammars start
    invoking the corresponding rule — not pre-emptively.

    Tensor utilities (sign, saturate, threshold, distance, what/where/
    when accessors, minMag/maxMag, ...) that are not grammar operators
    can stay on Ops indefinitely as a math-kernel namespace.

    Supersedes the legacy ``Activation`` class. Static namespace; ``Basis``
    (in Spaces.py) delegates its logic, mereology, and metric methods
    here so each formula has a single source of truth.

    Domain/range conventions:
        Values live in [-1, +1].
        monotonic=False (bitonic): sign = direction, magnitude = confidence.
            +1 = true, 0 = unknown, -1 = false.
        monotonic=True (unsigned): [0, 1] scale with a tetralemma pair
            representation for signed ops (negation flips the pair).

    Layout:
        - Tensor ops (conjunction, disjunction, negation, non, pos, norm,
          distance, part, whole, equal, overlap, underlap, boundary,
          copart) expect torch tensors with last-dim semantics.
        - Scalar/elementwise ops (positive, negative, neutral, sign,
          saturate, threshold, complement, convertSensation, minMag,
          maxMag, error, isActive, isEqual, isReducer, true, false,
          unknown) accept torch tensors or python scalars; non-tensor
          inputs are coerced via ``torch.as_tensor``.
    """

    # ---- Tetralemma constants --------------------------------------------

    @staticmethod
    def true():
        """True.

        See class docstring for the operation contract.
        """
        return 1

    @staticmethod
    def false():
        """False.

        See class docstring for the operation contract.
        """
        return -1

    @staticmethod
    def unknown():
        """Unknown.

        See class docstring for the operation contract.
        """
        return 0

    # ---- Evaluation chart (MeronomySpec §3; math kernel, not a grammar
    # op -- permitted on frozen Ops per the class-docstring layout note).

    @staticmethod
    def eval_chart(a):
        """χ(a) = (1 + a) / 2: epistemic scalar → assumed membership.

        The evaluation map of MeronomySpec §3 -- beliefs cash into
        extents when they become membership-fold operands. χ is
        EVALUATION, not injection: no coordinate-wise map from PS
        memberships into a signed cube exists anywhere in the
        architecture. Corners are exact: ``+1 ↦ 1`` (certain-true),
        ``0 ↦ ½`` (Boole's maximal-vagueness point), ``−1 ↦ 0``
        (certain-false).
        """
        t = torch.as_tensor(a)
        return (1 + t) / 2

    @staticmethod
    def eval_chart_inv(m):
        """χ⁻¹(m) = 2m − 1: assumed membership → epistemic scalar.

        Exact inverse of :func:`eval_chart`; affine, total, no
        rectification -- the old ReLU-injection law ``max(0, 2m−1)``
        is retired (the Stage-4 factored interface replaces it; see
        test_meronomy_laws.py's guard).
        """
        t = torch.as_tensor(m)
        return 2 * t - 1

    # ---- Scalar / elementwise primitives ---------------------------------

    @staticmethod
    def positive(x):
        """Positive.

        See class docstring for the operation contract.
        """
        t = torch.as_tensor(x)
        return torch.relu(t)

    @staticmethod
    def negative(x):
        """Negative.

        See class docstring for the operation contract.
        """
        t = torch.as_tensor(x)
        return -torch.relu(-t)

    @staticmethod
    def neutral(x):
        """Neutral.

        See class docstring for the operation contract.
        """
        return 1 - torch.as_tensor(x).abs()

    @staticmethod
    def sign(v):
        """Signum with sgn(0) = 1 (not 0)."""
        t = torch.as_tensor(v).float()
        y = torch.sign(t)
        return torch.where(y == 0, torch.ones_like(y), y)

    @staticmethod
    def saturate(x):
        """Clamp to [-1, +1]. NaN -> 0."""
        t = torch.as_tensor(x)
        return torch.nan_to_num(t.clamp(-1.0, 1.0))

    @staticmethod
    def threshold(x, activationThreshold=0.01):
        """Threshold.

        See class docstring for the operation contract.
        """
        t = torch.as_tensor(x)
        return torch.where(t.abs() < activationThreshold, torch.zeros_like(t), t)

    @staticmethod
    def complement(x):
        """Complement.

        See class docstring for the operation contract.
        """
        t = torch.as_tensor(x)
        return Ops.sign(t) - t

    @staticmethod
    def convertSensation(x):
        """Convert sensation.

        See class docstring for the operation contract.
        """
        return 2 * torch.as_tensor(x) - 1

    @staticmethod
    def minMag(x1, x2):
        """Min mag.

        See class docstring for the operation contract.
        """
        t1, t2 = torch.as_tensor(x1), torch.as_tensor(x2)
        return torch.where(t1.abs() <= t2.abs(), t1, t2)

    @staticmethod
    def maxMag(x1, x2):
        """Max mag.

        See class docstring for the operation contract.
        """
        t1, t2 = torch.as_tensor(x1), torch.as_tensor(x2)
        return torch.where(t1.abs() >= t2.abs(), t1, t2)

    @staticmethod
    def error(x1, x2):
        """Error.

        See class docstring for the operation contract.
        """
        t1, t2 = torch.as_tensor(x1).float(), torch.as_tensor(x2).float()
        return torch.linalg.norm(t1 - t2)

    @staticmethod
    def isActive(x, activationThreshold=0.01):
        """Is active.

        See class docstring for the operation contract.
        """
        return torch.as_tensor(x).abs() >= activationThreshold

    @staticmethod
    def isEqual(x1, x2):
        """Is equal.

        See class docstring for the operation contract.
        """
        return torch.equal(torch.as_tensor(x1), torch.as_tensor(x2))

    @staticmethod
    def isReducer(x1, x2):
        """Is reducer.

        See class docstring for the operation contract.
        """
        t1, t2 = torch.as_tensor(x1), torch.as_tensor(x2)
        return ((t2 - t1).abs().sum() < t2.abs().sum()).item()

    # ---- Tensor primitives -----------------------------------------------

    @staticmethod
    def pos(x):
        """Positive projection (ReLU). Domain [-1, 1], range [0, 1]."""
        return torch.relu(x)

    @staticmethod
    def norm(x):
        """Last-dim L2 norm."""
        return torch.norm(x, dim=-1)

    # ---- Binary fuzzy logic ----------------------------------------------

    # ---- RadMin / RadMax (bitonic same-sign magnitude pooling) -----------
    # Private helpers so kind='radial' on lift / lower can call them
    # directly without round-tripping through Ops.conjunction /
    # Ops.disjunction (which themselves now forward back to lift / lower).

    @staticmethod
    def _radmin(x, y):
        """Same-sign minimum magnitude (zero collapse).
        Pre-Step-2 bitonic conjunction body."""
        same_sign = (x * y > 0).float()
        min_mag = torch.min(torch.abs(x), torch.abs(y))
        return same_sign * torch.sign(x) * min_mag

    @staticmethod
    def _radmax(x, y):
        """Same-sign maximum magnitude with zero passthrough.
        Pre-Step-2 bitonic disjunction body."""
        same_sign = (x * y > 0).float()
        max_mag = torch.max(torch.abs(x), torch.abs(y))
        core = same_sign * torch.sign(x) * max_mag
        x_zero = (x == 0).float()
        y_zero = (y == 0).float()
        return core + x_zero * y + y_zero * x

    # ---- Soft (LogSumExp) RadMin / RadMax -------------------------------
    # 2026-05-29: LSE is the canonical smooth approximation of ``max`` --
    # ``max(x) <= tau * LSE(x/tau) <= max(x) + tau * log(n)``; the
    # gradient is the softmax (every input receives non-zero gradient
    # proportional to its softmax weight). As ``tau -> 0`` the soft
    # form approaches the hard ``_radmax`` / ``_radmin`` exactly; at
    # training-meaningful ``tau`` (default 0.1) both operands receive
    # gradient through the magnitude pool, which the hard form denies
    # to the per-cell loser.

    @staticmethod
    def _soft_radmax(x, y, tau=0.1):
        """LSE smooth same-sign maximum magnitude. See ``_radmax`` for
        the hard form; this is the gradient-friendly drop-in.

        ``soft_max_mag = tau * LSE([|x|/tau, |y|/tau])``. The
        zero-passthrough tail of the hard form is preserved so the
        function still degenerates correctly when one operand is
        exactly zero.
        """
        same_sign = (x * y > 0).float()
        sx, sy = torch.abs(x), torch.abs(y)
        stacked = torch.stack([sx / tau, sy / tau], dim=-1)
        soft_max_mag = tau * torch.logsumexp(stacked, dim=-1)
        core = same_sign * torch.sign(x) * soft_max_mag
        x_zero = (x == 0).float()
        y_zero = (y == 0).float()
        return core + x_zero * y + y_zero * x

    @staticmethod
    def _soft_radmin(x, y, tau=0.1):
        """LSE smooth same-sign minimum magnitude. Mirror of
        ``_soft_radmax`` for the conjunction kernel.

        ``soft_min_mag = -tau * LSE([-|x|/tau, -|y|/tau])`` (the
        canonical soft-min via negation of LSE on negatives).
        """
        same_sign = (x * y > 0).float()
        sx, sy = torch.abs(x), torch.abs(y)
        stacked = torch.stack([-sx / tau, -sy / tau], dim=-1)
        soft_min_mag = -tau * torch.logsumexp(stacked, dim=-1)
        return same_sign * torch.sign(x) * soft_min_mag

    @staticmethod
    def corner_overlap(a, b):
        """Pairwise hyperrectangle-overlap measure on bivector leaves.

        Distinct from ``Ops.overlap`` (mereological parthood-based
        overlap, defined further down). This kernel implements the
        "overlapping corner in any dimension" criterion used by the
        contiguity measure on hoc_shape leaves.

        Args:
            a, b: ``[..., 2]`` tensors -- each is a ``[pos, neg]``
                bivector defining the hyperrectangle interval
                ``[-neg, +pos]`` on its dimension-of-origin.

        Returns:
            tensor of shape ``a.shape[:-1]`` (the leading batch dims
            with the bivector dim collapsed). Each entry in
            ``[-1, +1]``:
              ``+1`` if the intervals overlap (the bivectors share
                    at least one common corner -- equivalent to
                    ``max(-a_neg, -b_neg) <= min(a_pos, b_pos)``).
              ``-1`` if the intervals are disjoint.
              ``0``  if either input is degenerate (no extent --
                    both pos and neg ~ 0), so overlap cannot be
                    decided.

        Vectorized over arbitrary leading dims; no Python iteration.
        Inputs are interpreted as a *single bivector pair* (last
        dim == 2). For higher-D regions the caller stacks bivector
        leaves along an "axis" dim before calling this kernel
        (``a.shape == [..., n_axes, 2]``); in that case the
        any-axis aggregation is the caller's choice (typically
        ``.amax(dim=-1)`` to mark "overlap in any axis = +1").
        """
        if a.shape[-1] != 2 or b.shape[-1] != 2:
            raise ValueError(
                f"Ops.corner_overlap: expected last dim == 2 "
                f"bivector pair, got a={tuple(a.shape)} "
                f"b={tuple(b.shape)}")
        eps = 1e-9
        a_lo = -a[..., 1]
        a_hi =  a[..., 0]
        b_lo = -b[..., 1]
        b_hi =  b[..., 0]
        a_extent = (a[..., 0].abs() + a[..., 1].abs()) > eps
        b_extent = (b[..., 0].abs() + b[..., 1].abs()) > eps
        both_extent = a_extent & b_extent

        lo = torch.maximum(a_lo, b_lo)
        hi = torch.minimum(a_hi, b_hi)
        # Touching corners count as overlap (lo <= hi, inclusive).
        dim_overlap = lo <= hi

        # +1 where both have extent and intervals overlap.
        # -1 where both have extent and intervals are disjoint.
        #  0 where either is degenerate.
        zeros = torch.zeros_like(a_hi)
        ones  = torch.ones_like(a_hi)
        result = torch.where(both_extent & dim_overlap,  ones,  zeros)
        result = torch.where(both_extent & ~dim_overlap, -ones, result)
        return result

    @staticmethod
    def epsilon_delta(in_boxes, out_boxes, norm='inf', eps_floor=1e-6):
        """ε-δ continuity ratios over pairs of bivector hyperrectangles.

        Classical pointwise continuity: ``f`` is continuous at ``x``
        iff ``∀ε > 0, ∃δ > 0`` such that ``‖x' − x‖ < δ ⇒ ‖f(x') −
        f(x)‖ < ε``. Adapted to a finite set of leaf hyperrectangles:
        for each pair ``(R_i, R_j)`` the input-side diameter ``δ_ij``
        and the output-side diameter ``ε_ij`` of the union of the two
        boxes give the empirical ratio ``ε_ij / δ_ij``. The map is
        continuous on the leaf set when this ratio stays bounded.

        Hyperrectangle from a bivector ``[pos, neg]``: per-axis
        interval ``[-|neg|, +pos]``; box diameter on axis ``d`` is
        ``pos_d + |neg_d|``. Union of two boxes has per-axis spread
        ``max(pos_i, pos_j) + max(|neg_i|, |neg_j|)``.

        Args:
            in_boxes:  ``[K, ..., 2]`` -- K leaf input-side bivectors
                (the active higher-order symbol's bivector at each
                leaf's source position).
            out_boxes: ``[K, ..., 2]`` -- matching output-side
                bivectors (the back-projected leaf bivector).
            norm: ``'inf'`` (default; per-axis max -- "did any
                axis blow up") or ``'l2'`` (Euclidean norm of the
                per-axis spread vector).
            eps_floor: clamp on δ to keep the ratio finite when
                input boxes coincide.

        Returns:
            ratios: ``[K, K]`` -- per-pair ε / δ. Symmetric. The
                diagonal carries the per-leaf self-pair ratio
                (``= 1`` when in and out diameters match, e.g. for
                an identity map; consumers typically mask the
                diagonal off when aggregating). Pairs whose δ falls
                below ``eps_floor`` get ``ε / eps_floor``
                (clamped); callers should mask them out with the
                input-extent test instead of trusting the ratio.

        Vectorized over arbitrary leading dims; no Python iteration.
        """
        if in_boxes.shape[-1] != 2 or out_boxes.shape[-1] != 2:
            raise ValueError(
                f"Ops.epsilon_delta: expected last dim == 2 bivector "
                f"pair, got in={tuple(in_boxes.shape)} "
                f"out={tuple(out_boxes.shape)}")
        if in_boxes.shape[0] != out_boxes.shape[0]:
            raise ValueError(
                f"Ops.epsilon_delta: leaf-count mismatch -- "
                f"in_boxes.shape[0]={in_boxes.shape[0]} vs "
                f"out_boxes.shape[0]={out_boxes.shape[0]}")

        def pair_diam(boxes):
            """boxes: [K, ..., 2]. Returns [K, K, ...] pairwise per-
            axis diameters of the union of each box pair."""
            pos = boxes[..., 0]
            neg = boxes[..., 1].abs()
            pos_max = torch.maximum(pos.unsqueeze(0), pos.unsqueeze(1))
            neg_max = torch.maximum(neg.unsqueeze(0), neg.unsqueeze(1))
            return pos_max + neg_max

        in_d  = pair_diam(in_boxes)
        out_d = pair_diam(out_boxes)
        if norm == 'inf':
            delta = in_d.amax(dim=-1)
            eps   = out_d.amax(dim=-1)
        elif norm == 'l2':
            delta = in_d.norm(dim=-1)
            eps   = out_d.norm(dim=-1)
        else:
            raise ValueError(
                f"Ops.epsilon_delta: unknown norm {norm!r}; "
                f"expected 'inf' or 'l2'")

        return eps / delta.clamp_min(eps_floor)

    @staticmethod
    def hyperrectangle_volume(boxes, eps=1e-6):
        """Per-leaf hyperrectangle volume from `[pos, neg]` corner bivectors.

        Companion to :meth:`Ops.corner_overlap` and
        :meth:`Ops.epsilon_delta`; same input contract.

        Args:
            boxes: ``[..., n_axes, 2]`` -- last dim is the bivector
                pair, the preceding dim is the axis count.  Per axis
                ``d`` the side length is ``pos_d + |neg_d|`` (matching
                the box-diameter convention used by
                ``Ops.epsilon_delta.pair_diam``).  Leading dims are
                preserved.
            eps: axes whose side ``< eps`` drop out of the active
                subspace (the rectangle is effectively
                lower-dimensional in that channel).

        Returns:
            ``[...]`` scalar volume per leading-batch element.
            Volume = product of active-axis sides.  An empty active
            subspace returns ``0``.
        """
        if boxes.shape[-1] != 2:
            raise ValueError(
                f"Ops.hyperrectangle_volume: expected last dim == 2 "
                f"bivector pair, got {tuple(boxes.shape)}")
        sides = boxes[..., 0] + boxes[..., 1].abs()           # [..., n_axes]
        active = sides > eps
        # Replace inactive axes' side with 1 so they are neutral in
        # the product; volume returns 0 only when *no* axis is active.
        sides_for_product = torch.where(active, sides,
                                         torch.ones_like(sides))
        any_active = active.any(dim=-1)
        vol = sides_for_product.prod(dim=-1)
        return torch.where(any_active, vol, torch.zeros_like(vol))

    @staticmethod
    def hyperrectangle_overlap_volume(a, b, eps=1e-6):
        """Shared volume of two hyperrectangles in ``[pos, neg]`` form.

        Companion to :meth:`Ops.corner_overlap` (binary corner test) —
        this op returns the actual shared volume, not just an overlap
        indicator.

        Per axis ``d`` the boxes' intervals are ``[-|a_neg|, +a_pos]``
        and ``[-|b_neg|, +b_pos]``.  Shared interval =
        ``max(-|a_neg|, -|b_neg|)`` to ``min(a_pos, b_pos)``;
        width = ``max(0, hi - lo)``.  Axes where either box's side
        ``< eps`` drop out (the rectangle has no extent there).
        Volume = product over the remaining axes' shared widths.

        Args:
            a, b: ``[..., n_axes, 2]`` bivector tensors with matching
                leading dims.
            eps: axis-active threshold.

        Returns:
            ``[...]`` shared-volume scalar per leading element.
        """
        if a.shape[-1] != 2 or b.shape[-1] != 2:
            raise ValueError(
                f"Ops.hyperrectangle_overlap_volume: expected last "
                f"dim == 2 bivector pair, got a={tuple(a.shape)} "
                f"b={tuple(b.shape)}")
        a_lo = -a[..., 1].abs()
        a_hi =  a[..., 0]
        b_lo = -b[..., 1].abs()
        b_hi =  b[..., 0]
        a_side = a[..., 0] + a[..., 1].abs()
        b_side = b[..., 0] + b[..., 1].abs()
        active = (a_side > eps) & (b_side > eps)              # [..., n_axes]

        lo = torch.maximum(a_lo, b_lo)
        hi = torch.minimum(a_hi, b_hi)
        width = (hi - lo).clamp(min=0.0)                      # [..., n_axes]
        # Inactive axes are neutral (side = 1) in the product but
        # only when at least one axis is active overall.
        widths_for_product = torch.where(active, width,
                                          torch.ones_like(width))
        any_active = active.any(dim=-1)
        vol = widths_for_product.prod(dim=-1)
        return torch.where(any_active, vol, torch.zeros_like(vol))

    @staticmethod
    def _code_direction(x):
        """Identity direction, with an exact zero for an absent code."""
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return x / torch.where(norm > 0, norm, torch.ones_like(norm))

    @staticmethod
    def _presence(x, activation):
        """Magnitude belongs to activation; a bare nonzero code is present."""
        present = x.ne(0).any(-1, keepdim=True)
        if activation is None:
            return present.to(x)
        value = torch.as_tensor(activation, device=x.device, dtype=x.dtype)
        if value.ndim == x.ndim - 1:
            value = value.unsqueeze(-1)
        return torch.where(present, value.abs(), 0.)

    @staticmethod
    def _conjunction_kernel(x, y, same_reference=None, *,
                            left_activation=None, right_activation=None):
        """Bind code directions; multiply the separately supplied activations.

        Idempotence is about a shared reference, not equal numerical codes.
        The caller supplies native-reference equality when it has addresses.
        An aliased tensor is the same reference at the direct tensor API.
        """
        left, right = Ops._code_direction(x), Ops._code_direction(y)
        a, b = Ops._presence(x, left_activation), Ops._presence(y, right_activation)
        result = a * b * Ops._code_direction(left * right)
        if same_reference is None:
            return a * left if x is y else result
        return torch.where(same_reference[..., None], a * left, result)

    @staticmethod
    def _disjunction_kernel(x, y, *, left_activation=None, right_activation=None):
        """Probabilistic sum of activations; form length carries no certainty."""
        left, right = Ops._code_direction(x), Ops._code_direction(y)
        a, b = Ops._presence(x, left_activation), Ops._presence(y, right_activation)
        return (a + b - a * b) * Ops._code_direction(left + right - left * right)

    @staticmethod
    def intersection(x, y, monotonic=False):
        """Exact conceptual meet; a silent coordinate adds no restriction.

        Explicit membership fields retain zero as false. Concept codes use
        zero for an unspecified coordinate, so only their nonzero values
        participate in the minimum. The same signed ordering handles evidence
        against, without discarding it when it meets a positive coordinate.
        """
        meet = torch.minimum(x, y)
        if monotonic:
            return meet
        return torch.where(x == 0, y, torch.where(y == 0, x, meet))

    @staticmethod
    def union(x, y, monotonic=False):
        """The independent lattice join."""
        return Ops._lift_kernel(x, y, mode='OR', kind='strict', monotonic=monotonic)

    @staticmethod
    def _negation_kernel(x, monotonic=False):
        """Negation.
        Bitonic: sign flip (-x).
        Monotonic, last-dim == 2: tetralemma swap on a demuxed [aP, aN] bivector.
        Monotonic, last-dim == 2K: paired-index pair flip."""
        if not monotonic:
            return -x
        n = x.shape[-1]
        if n == 2:
            return x.flip(dims=(-1,))
        if n % 2 == 0:
            pair = x.reshape(*x.shape[:-1], n // 2, 2)
            flipped = pair.flip(dims=(-1,))
            return flipped.reshape(*x.shape)
        raise ValueError(
            f"Ops._negation_kernel(monotonic=True) requires even last dim; "
            f"got shape {tuple(x.shape)}"
        )

    @staticmethod
    def _non_kernel(x, monotonic=False, threshold=None):
        """Non-affirming negation -- the 'indeterminate' commitment.

        Bitonic (default): triangular residual 1 - |clamp(x, -1, 1)|.
            Completes the S-space_role trinity partition of unity:
            true(x) + false(x) + non(x) = 1.
        Monotonic: ReLU(x - threshold) if threshold given, else 0."""
        if monotonic:
            if threshold is not None:
                return torch.relu(x - threshold)
            return torch.zeros_like(x)
        return 1.0 - torch.clamp(x, -1.0, 1.0).abs()

    # ---- Inverse logic operations ----------------------------------------
    # ``intersectionReverse`` / ``unionReverse`` need a codebook ``W``
    # to invert the lossy binary op via search. ``Basis`` supplies this via
    # ``self.getW()`` when delegating; standalone callers may pass ``W`` of
    # shape (K, D) directly.

    @staticmethod
    def negationReverse(x, monotonic=False):
        """Inverse of negation. Self-inverse in both modes.
        Bitonic: sign flip. Monotonic: paired-index flip."""
        return Ops._negation_kernel(x, monotonic=monotonic)

    @staticmethod
    def _word_snap(result, W, op_name, left_rows, left_priming):
        """Dispatch the op-respecting word snap (Alec 2026-07-14,
        doc/plans/2026-07-14-signed-space-snap-design.md): the dot-metric
        pair snap over the restricted word rows, replacing the order-filter
        recommender that returned ⊤ sentinels on trained composites.
        ``left_priming`` (``[K]`` over W) is indexed to the restricted rows —
        the present-word bias conjunction's lossy meet leans on."""
        prime = None
        if left_priming is not None and torch.is_tensor(left_priming):
            lr = left_rows.long().to(left_priming.device)
            prime = left_priming.reshape(-1).index_select(0, lr)
        return Ops.word_pair_snap(result, W, left_rows, op_name=op_name,
                                  priming=prime)

    @staticmethod
    def intersectionReverse(result, y, W, monotonic=False, unit_ball=False,
                           left_rows=None, right_rows=None,
                           left_priming=None, right_priming=None,
                           radial=False, snap=False):
        """Inverse-recommend ``(x1, x2)`` for ``conjunction(x1, x2) ≈ result``.

        Replaces the prior brute-force codebook search (which returned
        only the best left operand) with the mereology-guided
        recommender in :func:`Ops._binary_op_recommend`. Returns the
        pair drawn from the augmented codebook (learned ``W`` plus the
        synthetic ⊥ / ⊤ sentinels) — see that function for the
        algorithm. ``y`` is ignored; kept for backward-compatible
        signature. Falls back to ``(result, result)`` if ``W`` is None
        or empty.

        ``left_rows`` / ``right_rows`` (optional ``LongTensor``):
            restricts which learned-codebook rows are eligible for
            ``x1`` / ``x2`` selection. Forwarded to
            ``_binary_op_recommend``. Sentinels remain feasible
            regardless.

        ``left_priming`` / ``right_priming`` (optional ``FloatTensor``):
            soft boost-above-unity weights per W-row, biasing argmin /
            argmax toward primed candidates. Default 1.0 (multiplicative
            identity, no bias). See ``_binary_op_recommend``.

        ``snap`` (Alec 2026-07-14): when True and ``left_rows`` is given,
            use the dot-metric MEET-aware snap (priming-led — the meet is
            lossy) instead of the order-filter recommender. This is the
            selection conjunction owns, distinct from disjunction's.
        """
        if snap and W is not None and left_rows is not None:
            return Ops._word_snap(result, W, 'intersection',
                                  left_rows, left_priming)
        return Ops._binary_op_inverse_impl(
            result, W, 'intersection', monotonic, unit_ball=unit_ball,
            left_rows=left_rows, right_rows=right_rows,
            left_priming=left_priming, right_priming=right_priming,
            radial=radial)

    @staticmethod
    def unionReverse(result, y, W, monotonic=False, unit_ball=False,
                           left_rows=None, right_rows=None,
                           left_priming=None, right_priming=None,
                           radial=False, snap=False):
        """Inverse-recommend ``(x1, x2)`` for ``disjunction(x1, x2) ≈ result``.

        Replaces the prior brute-force codebook search (which returned
        only the best left operand) with the mereology-guided
        recommender in :func:`Ops._binary_op_recommend`. Returns the
        pair drawn from the augmented codebook (learned ``W`` plus the
        synthetic ⊥ / ⊤ sentinels) — see that function for the
        algorithm. ``y`` is ignored; kept for backward-compatible
        signature. Falls back to ``(result, result)`` if ``W`` is None
        or empty.

        ``left_rows`` / ``right_rows`` (optional ``LongTensor``):
            restricts which learned-codebook rows are eligible for
            ``x1`` / ``x2`` selection. Forwarded to
            ``_binary_op_recommend``.

        ``left_priming`` / ``right_priming`` (optional ``FloatTensor``):
            soft boost-above-unity weights per W-row, biasing argmin /
            argmax toward primed candidates. Default 1.0 (multiplicative
            identity, no bias). See ``_binary_op_recommend``.

        ``snap`` (Alec 2026-07-14): when True and ``left_rows`` is given,
            use the dot-metric JOIN snap (fit-determined — the join keeps
            each operand's edge) instead of the order-filter recommender.
        """
        if snap and W is not None and left_rows is not None:
            return Ops._word_snap(result, W, 'union',
                                  left_rows, left_priming)
        return Ops._binary_op_inverse_impl(
            result, W, 'union', monotonic, unit_ball=unit_ball,
            left_rows=left_rows, right_rows=right_rows,
            left_priming=left_priming, right_priming=right_priming,
            radial=radial)

    @staticmethod
    def _binary_op_inverse_impl(result, W, op, monotonic, unit_ball=False,
                                left_rows=None, right_rows=None,
                                left_priming=None, right_priming=None,
                                radial=False):
        """Backward-compatible shim for the union / intersection inverse.

        Delegates to :func:`Ops._binary_op_recommend`. Returns the pair
        ``(x1, x2)`` drawn from the augmented codebook. Falls back to
        ``(result, result)`` when ``W`` is None / empty.

        ``op`` may be the string ``'union'`` / ``'intersection'``, or one
        of the legacy callable handles ``Ops.conjunction`` (→ intersection)
        / ``Ops.disjunction`` (→ union). ``unit_ball`` is accepted for
        signature parity with the prior implementation but the new
        mereology-guided recommender is metric-free; the flag is
        currently ignored.

        ``left_rows`` / ``right_rows`` (optional ``LongTensor``):
            forwarded to ``_binary_op_recommend`` to restrict the W-row
            candidate set for each operand. See that function's
            docstring for the typed restricted-candidate inverse story.
        """
        if W is None or (hasattr(W, 'shape') and W.shape[0] == 0):
            return result, result
        op_name = Ops._normalize_lattice_op(op)
        return Ops._binary_op_recommend(
            result, W, op_name, monotonic=monotonic,
            left_rows=left_rows, right_rows=right_rows,
            left_priming=left_priming, right_priming=right_priming,
            radial=radial)

    @staticmethod
    def _normalize_lattice_op(op):
        """Resolve ``op`` to ``'union'`` or ``'intersection'``.

        Accepts the string names directly, the public callables
        ``Ops.conjunction`` / ``Ops.disjunction`` (or their kernels), and
        the symmetric ``Ops.intersection`` / ``Ops.union`` aliases. Any
        other handle raises ``ValueError`` — the recommender is monotonic
        lattice-only.
        """
        if isinstance(op, str):
            name = op
        else:
            name = getattr(op, 'rule_name', None)
            if name is None:
                name = getattr(op, '__name__', '') or ''
            name = name.replace('_kernel', '').replace('_', '')
        if name in ('conjunction', 'intersection'):
            return 'intersection'
        if name in ('disjunction', 'union'):
            return 'union'
        raise ValueError(
            f"Ops._binary_op_inverse_impl: unsupported op {op!r} "
            "(expected union / intersection / conjunction / disjunction)")

    @staticmethod
    def _lattice_properties(name):
        # Legacy public spellings select a declared algebra once. Consumers
        # inspect its properties; grammar aliases never enter this API.
        return {'union': {'join': True, 'meet': False},
                'intersection': {'join': False, 'meet': True}}[name]

    @staticmethod
    def word_pair_snap(result, W, rows, op_name='union', priming=None):
        """Joint pair snap over word rows (Alec's design call, 2026-07-14;
        doc/plans/2026-07-14-signed-space-snap-design.md).

        ``(x1, x2) = argmax over row pairs of <fold(w_i, w_j), parent>``
        — RAW dot product, NO feasibility filter: the radial order filter
        admitted no real row against trained composite parents, so the
        recommender returned the ⊤ sentinel for EVERY free-derivation
        operand (measured). Dot ignores dims absent from the parent
        (annihilation wildcards contribute nothing) and does not penalize
        a word's support outside the parent — the ADJ(N) rationale.

        ``op_name`` selects the fold AND the selection law (Alec: conjunction
        may want different selection from disjunction). ``'union'`` (radmax /
        join) is well-determined by the fit alone. ``'intersection'`` (radmin
        / meet) is LOSSY — the meet collapses to the dominated operand, so
        the fit is uninformative and the selection leans on ``priming`` (which
        words are present) plus a distinctness tie-break (the meet of a word
        with itself is trivial; two distinct present words is the informative
        recovery).

        ``priming`` (optional ``[K]``, score-space, default 0): additive
        per-row boost — a primed pair's members each add their weight, so
        among fit-tied pairs the most-present pair wins.

        ``x1`` is the higher one-sided-dot member: the symmetric fold cannot
        recover operand ORDER (recorded limitation; the tie-break is
        deterministic, not semantic)."""
        Wr = W.index_select(0, rows.long().to(W.device))       # [K, D]
        flat = result.reshape(-1, W.shape[1])                  # [N, D]
        fold = Ops._radmax if Ops._lattice_properties(op_name)['join'] else Ops._radmin
        pairs = fold(Wr.unsqueeze(1), Wr.unsqueeze(0))         # [K, K, D]
        n, k = flat.shape[0], Wr.shape[0]
        scores = Ops._support_dot(pairs.reshape(-1, W.shape[1]),
                                  flat).reshape(n, k, k)        # [N, K, K]
        if priming is not None:
            p = priming.reshape(-1).to(scores.dtype).to(scores.device)
            scores = scores + (p.unsqueeze(0) + p.unsqueeze(1)).unsqueeze(0)
        if not Ops._lattice_properties(op_name)['join']:
            # Meet-aware distinctness (conjunction only): break fit/priming
            # ties toward two DISTINCT rows — recovering a word ∧ itself
            # carries no information the meet did not already destroy.
            distinct = 1.0 - torch.eye(k, device=scores.device,
                                       dtype=scores.dtype)
            scores = scores + 1e-4 * distinct.unsqueeze(0)
        idx = scores.reshape(n, -1).argmax(dim=-1)
        i, j = idx // k, idx % k
        side = Ops._support_dot(Wr, flat)                      # [N, K]
        ar = torch.arange(n, device=W.device)
        swap = side[ar, j] > side[ar, i]
        ii = torch.where(swap, j, i)
        jj = torch.where(swap, i, j)
        return (Wr[ii].reshape(result.shape),
                Wr[jj].reshape(result.shape))

    @staticmethod
    def _support_dot(cands, flat):
        """Support-restricted normalized dot: ``<p, c> / ||c||_supp(p)``.

        Scores each candidate ONLY over the parent's support — dims the
        parent lacks (a modifier's attenuation, annihilation wildcards)
        cost the candidate nothing (Alec's ADJ(N) rationale), while the
        support-restricted norm kills raw dot's large-row dominance
        (measured: every row of every batch snapped to the same two
        largest-norm words). ``cands [K, D]``, ``flat [N, D]`` →
        ``[N, K]``."""
        supp = (flat != 0).to(flat.dtype)                      # [N, D]
        num = torch.einsum('kd,nd->nk', cands, flat)           # [N, K]
        c2 = torch.einsum('kd,nd->nk', cands * cands, supp)    # [N, K]
        return num / c2.clamp_min(1e-12).sqrt()

    @staticmethod
    def word_side_snap(result, W, rows):
        """One-sided snap + minimal radial residual (word∧other steps;
        Alec's design call, 2026-07-14).

        ``w* = argmax_w <parent, w>`` (raw dot — Decision A: absent dims
        cost nothing, so a modifier-attenuated parent still matches its
        noun where L2 would prefer a low-magnitude decoy). The residual
        carries the parent EXACTLY on the dims ``w*`` does not radially
        dominate and zero elsewhere (MINIMAL residual — the next backward
        step scores against the unexplained content, not the parent's
        echo)."""
        Wr = W.index_select(0, rows.long().to(W.device))       # [K, D]
        flat = result.reshape(-1, W.shape[1])                  # [N, D]
        scores = Ops._support_dot(Wr, flat)                    # [N, K]
        w = Wr[scores.argmax(dim=-1)]                          # [N, D]
        resid = torch.where(flat.abs() > w.abs(), flat,
                            torch.zeros_like(flat))
        return w.reshape(result.shape), resid.reshape(result.shape)

    @staticmethod
    def _binary_op_recommend(result, W, op_name, monotonic=True,
                             left_rows=None, right_rows=None,
                             left_priming=None, right_priming=None,
                             radial=False):
        """Inverse-recommend a pair ``(x1, x2)`` from an augmented codebook.

        ``radial`` (Alec 2026-07-13, "min should be a radial min to deal
        with signed activations"): the elementwise ordering filters and
        the union residual switch to the RADIAL order (per-dim
        MAGNITUDE, matching the ``_radmin`` / ``_radmax`` fold kernels)
        instead of the signed lattice order. Over signed idea vectors
        the lattice comparisons are ill-posed (no real row is elementwise
        comparable to a fold parent), while radially each operand of a
        radmax fold is contained in the parent BY CONSTRUCTION — and the
        ⊥/⊤ sentinel guarantees are restored (|⊥| ≤ |y| always; |⊤| ≥
        |r| for tanh-bounded ideas). Default False = the lattice
        behavior, byte-identical.

        ``op_name``:
          * ``'union'``        — ``y = max(x1, x2)``; pick ``x1`` as the
            largest part ``≤ y`` then ``x2`` as the smallest part
            ``≥ y − x1``.
          * ``'intersection'`` — ``y = min(x1, x2)``; pick ``x1`` as the
            smallest part ``≥ y``, then ``x2`` as the smallest part
            ``≥ y`` distinct from ``x1`` and minimizing
            ``Ops.overlapOf(x2, x1)`` (tie-break: smaller ``norm(x2)``).

        ``W`` is the learned codebook (``[K, D]``); we augment it
        non-mutatingly with sentinels ⊥ = zeros and ⊤ = ones so the
        ordering filters are never empty. Result shape ``(..., D)`` is
        preserved; the two returned tensors are shaped like ``result``.
        Size metric is the canonical last-dim L2 ``Ops.norm``.

        ``monotonic`` is accepted for signature symmetry; the algorithm
        is monotonic-only by construction (the codebase exposes no
        bitonic inverse for these ops).

        ``left_rows`` / ``right_rows`` (optional ``LongTensor``):
            indices into ``W`` (0..K-1) restricting which learned
            codebook rows may be selected for ``x1`` / ``x2``
            respectively. The ⊥ / ⊤ sentinels remain feasible
            regardless of restriction (so the algorithm cannot fail to
            return a pair). When both are ``None`` (default) behavior
            matches the unrestricted algorithm byte-for-byte.

            Used by the typed restricted-candidate inverse for
            lift/lower: the call site computes the intersection
            ``refs_by_category[cat] ∩ refs_by_order[k]`` from the
            attached ``KnowledgeView`` and passes the result, masking
            argmin/argmax to admissible refs only. Plan: §Lift/Lower
            Restricted-Candidate Inverse.

        ``left_priming`` / ``right_priming`` (optional ``FloatTensor``,
        length ``K``):
            soft boost-above-unity weights per W-row (default 1.0 =
            multiplicative identity). For argmax steps, scores are
            multiplied by the weight (primed rows preferred). For
            argmin steps, scores are divided by the weight (primed
            rows look smaller, hence preferred). The ⊥ / ⊤ sentinels
            are pinned to 1.0 regardless of input. When both are
            ``None`` (default), behavior matches the un-primed
            algorithm byte-for-byte.

            Plan: doc/plans/2026-05-20-primed-reverse-generation.md
            §Application: multiplied onto .activation (A. selection).
        """
        if W is None or W.shape[0] == 0:
            return result, result

        K, D = W.shape
        bottom = torch.zeros(1, D, dtype=W.dtype, device=W.device)
        top = torch.ones(1, D, dtype=W.dtype, device=W.device)
        C = torch.cat([bottom, W, top], dim=0)         # [K+2, D]
        K_aug = C.shape[0]

        out_shape = result.shape
        flat = result.reshape(-1, D)                    # [N, D]
        N = flat.shape[0]

        # Broadcast each result position against the augmented codebook.
        y = flat.unsqueeze(1)                           # [N, 1, D]
        S = C.unsqueeze(0).expand(N, K_aug, D)          # [N, K, D]

        sizes = Ops.norm(C)                             # [K]
        NEG_INF = torch.tensor(
            float('-inf'), dtype=W.dtype, device=W.device)
        POS_INF = torch.tensor(
            float('inf'), dtype=W.dtype, device=W.device)

        # Build per-operand candidate masks over the augmented C-rows.
        # ⊥ (index 0) and ⊤ (index K_aug-1) are always feasible. W-row
        # indices from ``left_rows`` / ``right_rows`` shift by +1 to
        # account for the ⊥ prefix.
        def _row_mask(rows):
            if rows is None:
                return torch.ones(K_aug, dtype=torch.bool, device=W.device)
            m = torch.zeros(K_aug, dtype=torch.bool, device=W.device)
            m[0] = True
            m[K_aug - 1] = True
            if rows.numel() > 0:
                c_idx = rows.long().to(W.device) + 1
                c_idx = c_idx[(c_idx >= 1) & (c_idx <= K)]
                if c_idx.numel() > 0:
                    m[c_idx] = True
            return m
        left_mask = _row_mask(left_rows)
        right_mask = _row_mask(right_rows)

        # Build per-operand priming weights over the augmented C-rows.
        # Default = 1.0 everywhere (multiplicative identity, no bias).
        # ⊥ (index 0) and ⊤ (index K_aug-1) are pinned to 1.0 regardless
        # of caller-supplied weights. W-row weights at index i land at
        # C-row index i+1 to account for the ⊥ prefix.
        def _row_weights(priming):
            w = torch.ones(K_aug, dtype=W.dtype, device=W.device)
            if priming is None:
                return w
            p = torch.as_tensor(priming, dtype=W.dtype, device=W.device)
            if p.ndim != 1:
                p = p.reshape(-1)
            # Truncate or pad to K (W's row count); ignore extras.
            k_in = min(int(p.shape[0]), K)
            if k_in > 0:
                w[1:1 + k_in] = p[:k_in]
            return w
        left_w = _row_weights(left_priming)
        right_w = _row_weights(right_priming)

        if Ops._lattice_properties(op_name)['join']:
            # 1) x1 = argmax_{S ≤ y, S in left_rows ∪ sentinels}
            #        norm(S) * priming(S)
            #    (argmax: multiply by priming so primed rows preferred)
            #    Radial: containment is |S| ≤ |y| per dim (the radmax
            #    fold's own order — every operand is radially inside it).
            if radial:
                # A zero parent dim is radmax ANNIHILATION (sign
                # conflict) — a wildcard, not a magnitude bound.
                ya = y.abs()
                le_y = (((S.abs() <= ya) | (ya == 0)).all(dim=-1)
                        & left_mask.unsqueeze(0))       # [N, K]
            else:
                le_y = (S <= y).all(dim=-1) & left_mask.unsqueeze(0)
            primed_sizes = sizes * left_w               # [K_aug]
            scores = torch.where(
                le_y, primed_sizes.unsqueeze(0).expand(N, K_aug), NEG_INF)
            idx1 = scores.argmax(dim=-1)                # [N]
            x1 = C[idx1]                                # [N, D]

            # 2) residual r = y − x1 (lattice) / the dims x1 did not reach
            #    (radial: there the co-operand must supply y exactly).
            if radial:
                r = torch.where(flat.abs() > x1.abs(), flat,
                                torch.zeros_like(flat))  # [N, D]
            else:
                r = flat - x1                           # [N, D]

            # 3) x2 = argmin_{S ≥ r, S in right_rows ∪ sentinels}
            #        norm(S) / priming(S)
            #    (argmin: divide by priming so primed rows look smaller)
            r_b = r.unsqueeze(1)                        # [N, 1, D]
            if radial:
                ge_r = ((S.abs() >= r_b.abs()).all(dim=-1)
                        & right_mask.unsqueeze(0))
            else:
                ge_r = (S >= r_b).all(dim=-1) & right_mask.unsqueeze(0)
            primed_sizes_r = sizes / right_w            # [K_aug]
            scores = torch.where(
                ge_r, primed_sizes_r.unsqueeze(0).expand(N, K_aug), POS_INF)
            idx2 = scores.argmin(dim=-1)                # [N]
            x2 = C[idx2]                                # [N, D]

            return x1.reshape(out_shape), x2.reshape(out_shape)

        if Ops._lattice_properties(op_name)['meet']:
            # 1) x1 = argmin_{S ≥ y, S in left_rows ∪ sentinels}
            #        norm(S) / priming(S)
            #    Radial: the radmin fold's order — operands contain the
            #    parent, |S| ≥ |y| per dim.
            if radial:
                # Zero parent dims are radmin annihilation wildcards.
                ya = y.abs()
                ge_y = ((S.abs() >= ya) | (ya == 0)).all(dim=-1)
            else:
                ge_y = (S >= y).all(dim=-1)             # [N, K]
            ge_y_left = ge_y & left_mask.unsqueeze(0)
            primed_sizes_l = sizes / left_w             # [K_aug]
            scores = torch.where(
                ge_y_left, primed_sizes_l.unsqueeze(0).expand(N, K_aug), POS_INF)
            idx1 = scores.argmin(dim=-1)                # [N]
            x1 = C[idx1]                                # [N, D]

            # 2) x2 = argmin_{S ≥ y, S ≠ x1, S in right_rows ∪ sentinels}
            #    (overlapOf(S, x1).norm + tie) / priming(S)
            same_as_x1 = (
                torch.arange(K_aug, device=W.device).unsqueeze(0)
                == idx1.unsqueeze(1))                   # [N, K]
            feasible = ge_y & ~same_as_x1 & right_mask.unsqueeze(0)
            x1_b = x1.unsqueeze(1).expand(N, K_aug, D)  # [N, K, D]
            overlap = Ops._radmin(S, x1_b)              # [N, K, D]
            overlap_size = Ops.norm(overlap)            # [N, K]
            tie_weight = sizes.unsqueeze(0).expand(N, K_aug)
            primary = overlap_size + 1e-9 * tie_weight
            primary = primary / right_w.unsqueeze(0)    # primed → smaller
            scores = torch.where(feasible, primary, POS_INF)
            # If no S ≠ x1 is feasible (degenerate codebook), fall back
            # to x1 itself for x2 (still satisfies S ≥ y).
            any_feasible = feasible.any(dim=-1)         # [N]
            idx2 = scores.argmin(dim=-1)                # [N]
            idx2 = torch.where(any_feasible, idx2, idx1)
            x2 = C[idx2]                                # [N, D]

            return x1.reshape(out_shape), x2.reshape(out_shape)

        raise ValueError(
            f"Ops._binary_op_recommend: unsupported op_name {op_name!r} "
            "(expected 'union' or 'intersection')")

    # ---- In-space algebra (lift / lower) ---------------------------------
    # Unified synthesis / analysis dispatchers (Logic.md §8).
    #     lift  = synthesis = many → one (∨), default mode='OR'
    #     lower = analysis  = one → many (∧), default mode='AND'
    # Mode dispatch covers AND / OR / NOT; mode='NOT' is self-inverse.
    # Region operands are 2-tuples (lower, upper); points auto-promote to
    # degenerate regions containing the origin when the body is the region
    # form. The codebook-search inverse routes through Basis, which owns
    # the codebook candidates. Standalone Ops inverse helpers recommend
    # candidates that recompose under the requested lattice operation.

    @staticmethod
    def _as_region(x):
        """Promote a point to a degenerate region containing the origin."""
        if isinstance(x, tuple) and len(x) == 2:
            return x
        zero = torch.zeros_like(x)
        return torch.minimum(x, zero), torch.maximum(x, zero)

    @staticmethod
    def top2_select_ste(x, dim=-1):
        """Hard top-2-by-magnitude selection with straight-through gradient.

        Forward: keep only the two largest |x| entries along ``dim``;
        send the rest to 0 (the neutral element for both PiLayer's
        multiplicative AND fold and SigmaLayer's additive OR fold).
        Backward: identity through the mask -- gradient flows to every
        input as if no selection had occurred, so all candidates can
        learn even when they aren't currently in the top-2.

        Used by PiLayer.forward / SigmaLayer.forward when
        ``binary=True`` to realize the 2-operand specialization of the
        N-ary lattice op (binary grammar rules combine exactly two
        constituents; the long tail of latent candidates drops to the
        op's identity element).
        """
        n = x.shape[dim]
        if n <= 2:
            return x
        _, idx = torch.topk(x.abs(), k=2, dim=dim)
        mask = torch.zeros_like(x)
        mask.scatter_(dim, idx, 1.0)
        x_hard = x * mask
        return x + (x_hard - x).detach()

    @staticmethod
    def _lift_kernel(X1, X2=None, mode='OR', kind='strict', inverse=False,
             monotonic=False):
        """Synthesis dispatcher: many → one (∨).  Default mode='OR'.

        Forward bodies (point):
            mode='OR'  kind='strict' (default): torch.max(X1, X2)
                       kind='smooth': (X1 + X2) / 2  (arithmetic mean)
                       kind='radial': RadMax — same-sign max magnitude with
                                      zero passthrough (Ops._radmax body)
                       region: (min ℓ, max u) with point auto-promotion
                               (region body unchanged by kind)
            mode='NOT' Ops._negation_kernel(X1, monotonic=monotonic) (self-inverse)
            mode='AND' routes to Ops._lower_kernel(X1, X2, mode='AND', kind=kind)
                       for symmetry

        Inverse (inverse=True):
            mode='OR'  codebook-search via Basis (raises here without W)
            mode='NOT' self-inverse — same as forward
            mode='AND' routes to Ops._lower_kernel(..., inverse=True)

        """
        if mode == 'NOT':
            return Ops._negation_kernel(X1, monotonic=monotonic)
        if mode == 'AND':
            return Ops._lower_kernel(
                X1, X2, mode='AND', kind=kind, inverse=inverse,
                monotonic=monotonic,
            )
        if mode == 'OR':
            if inverse:
                raise NotImplementedError(
                    "Ops._lift_kernel(..., mode='OR', inverse=True) requires a "
                    "codebook W; use Basis.lift(..., mode='OR', inverse=True) "
                    "or Ops.unionReverse(result, y, W, ...) directly."
                )
            if isinstance(X1, tuple) or isinstance(X2, tuple):
                l1, u1 = Ops._as_region(X1)
                l2, u2 = Ops._as_region(X2)
                return torch.minimum(l1, l2), torch.maximum(u1, u2)
            if kind == 'strict':
                return torch.max(X1, X2)
            if kind == 'smooth':
                return (X1 + X2) / 2
            if kind == 'radial':
                return Ops._radmax(X1, X2)
            if kind == 'soft':
                # LSE smooth same-sign max magnitude. Gradient-friendly
                # drop-in for 'radial'; both operands receive non-zero
                # softmax-weighted gradient per cell.
                return Ops._soft_radmax(X1, X2)
            raise ValueError(f"Ops.lift: unknown kind {kind!r}")
        raise ValueError(f"Ops.lift: unknown mode {mode!r}")


    @staticmethod
    def liftReverseAll(Y, W=None, monotonic=False,
                       left_rows=None, right_rows=None,
                       left_priming=None, right_priming=None):
        """Multi-return reverse for the lift dispatcher (Step 6).

        Pairs with the parent plan's Layer-2.5 grammar convention
        ``X1, X2 = liftReverse(Y)``. For mode='OR' (the analysis-of-
        synthesis direction) the inverse is the mereology-guided
        recommender ``Ops.unionReverse``; with W supplied, returns
        the recommended pair ``(x1, x2)`` such that
        ``disjunction(x1, x2) ≈ Y`` (drawn from the augmented codebook;
        see ``Ops._binary_op_recommend``). Without W, returns ``(Y, Y)``
        so callers get a tuple of the expected shape.

        ``left_rows`` / ``right_rows`` and ``left_priming`` /
        ``right_priming`` are forwarded to ``unionReverse``; see
        ``Ops._binary_op_recommend`` for semantics.
        """
        if W is None or (hasattr(W, 'shape') and W.shape[0] == 0):
            return (Y, Y)
        return Ops.unionReverse(
            Y, Y, W, monotonic=monotonic,
            left_rows=left_rows, right_rows=right_rows,
            left_priming=left_priming, right_priming=right_priming)

    @staticmethod
    def _lower_kernel(X1, X2=None, mode='AND', kind='strict', inverse=False,
              monotonic=False):
        """Analysis dispatcher: one → many (∧).  Default mode='AND'.

        Forward bodies (point):
            mode='AND' kind='strict' (default): torch.min(X1, X2)
                       kind='smooth': X1 * X2  (elementwise product)
                       kind='radial': RadMin — same-sign min magnitude with
                                      zero collapse (Ops._radmin body)
                       region: (max ℓ, min u) with point auto-promotion
                               (region body unchanged by kind)
            mode='NOT' Ops._negation_kernel(X1, monotonic=monotonic) (self-inverse)
            mode='OR'  routes to Ops._lift_kernel(X1, X2, mode='OR', kind=kind) for symmetry

        Inverse (inverse=True):
            mode='AND' codebook-search via Basis (raises here without W)
            mode='NOT' self-inverse — same as forward
            mode='OR'  routes to Ops._lift_kernel(..., inverse=True)

        """
        if mode == 'NOT':
            return Ops._negation_kernel(X1, monotonic=monotonic)
        if mode == 'OR':
            return Ops._lift_kernel(
                X1, X2, mode='OR', kind=kind, inverse=inverse,
                monotonic=monotonic,
            )
        if mode == 'AND':
            if inverse:
                raise NotImplementedError(
                    "Ops._lower_kernel(..., mode='AND', inverse=True) requires a "
                    "codebook W; use Basis.lower(..., mode='AND', inverse=True) "
                    "or Ops.intersectionReverse(result, y, W, ...) directly."
                )
            if isinstance(X1, tuple) or isinstance(X2, tuple):
                l1, u1 = Ops._as_region(X1)
                l2, u2 = Ops._as_region(X2)
                return torch.maximum(l1, l2), torch.minimum(u1, u2)
            if kind == 'strict':
                return torch.min(X1, X2)
            if kind == 'smooth':
                return X1 * X2
            if kind == 'radial':
                return Ops._radmin(X1, X2)
            if kind == 'soft':
                # LSE smooth same-sign min magnitude. Gradient-friendly
                # drop-in for 'radial'; both operands receive non-zero
                # softmax-weighted gradient per cell.
                return Ops._soft_radmin(X1, X2)
            raise ValueError(f"Ops.lower: unknown kind {kind!r}")
        raise ValueError(f"Ops.lower: unknown mode {mode!r}")


    @staticmethod
    def lowerReverseAll(Y, W=None, monotonic=False,
                        left_rows=None, right_rows=None,
                        left_priming=None, right_priming=None):
        """Multi-return reverse for the lower dispatcher (Step 6).

        Pairs with the parent plan's Layer-2.5 grammar convention
        ``X1, X2 = lowerReverse(Y)``. For mode='AND' (the synthesis-of-
        analysis direction) the inverse is the mereology-guided
        recommender ``Ops.intersectionReverse``; with W supplied, returns
        the recommended pair ``(x1, x2)`` such that
        ``conjunction(x1, x2) ≈ Y`` (drawn from the augmented codebook;
        see ``Ops._binary_op_recommend``). Without W, returns ``(Y, Y)``
        so callers get a tuple of the expected shape.

        See ``Ops.liftReverseAll`` for the dual.

        ``left_rows`` / ``right_rows`` and ``left_priming`` /
        ``right_priming`` are forwarded to ``intersectionReverse``; see
        ``Ops._binary_op_recommend`` for semantics.
        """
        if W is None or (hasattr(W, 'shape') and W.shape[0] == 0):
            return (Y, Y)
        return Ops.intersectionReverse(
            Y, Y, W, monotonic=monotonic,
            left_rows=left_rows, right_rows=right_rows,
            left_priming=left_priming, right_priming=right_priming)

    # ---- Axis selectors (what / where / when) ----------------------------
    # The C -> S boundary demux puts content in the canonical
    # [what | where | when] layout; these selectors zero the non-selected
    # blocks. When ``x.ndim < 3`` the block structure isn't accessible
    # (compose() in scalar mode), so selectors degenerate to identity.

    # ---- Metric ----------------------------------------------------------

    @staticmethod
    def distance(x, y, monotonic=False, dim=-1):
        """Distance in [0, 1]. Bitonic: angular. Monotonic: volume-weighted L2.

        Monotonic distance weights each element by max(|x|, |y|) so that
        matching zeros contribute nothing -- zero-volume elements have no
        bearing on parthood."""
        if monotonic:
            w = torch.max(x.abs(), y.abs())
            total_weight = w.sum(dim=dim).clamp(min=epsilon)
            return (w * (x - y) ** 2).sum(dim=dim) / total_weight
        return (1 - F.cosine_similarity(x, y, dim=dim)) / 2

    # ---- Mereology -------------------------------------------------------
    # Parthood is the fundamental mereological operation. Each member of
    # the suite has a vector form (default) and a scalar form (scalar=True).
    #
    # Vector forms (scalar=False):
    #     part(x, y)     = x * (y / ||y||)                     elementwise
    #     whole(x, y)    = (1 - x) * (y / ||y||)               elementwise
    #     equal(x, y)    = part(x, y) * part(y, x)             elementwise
    #     overlap(x, y)  = min(part(x, y), part(y, x))         elementwise
    #     underlap(x, y) = min(whole(x, y), whole(y, x))       elementwise
    #     boundary(x, y) = |part(x, y) - part(y, x)|           elementwise
    #     copart(x, y)   = y - x                               elementwise

    @staticmethod
    def _part_kernel(x, y, monotonic=False, scalar=False):
        """Part of x under y.

        Vector form (default): x * (y / ||y||) -- elementwise projection
        of x into y's unit direction. Returns a tensor shaped like x.

        Scalar form (scalar=True): shared size divided by the size of x.
        Same-sign coordinates share their smaller magnitude; opposite signs
        share nothing. The shared matcher reads the two unsigned lanes.
        Empty-set conventions:
            part(empty, y) = 1, part(x, empty) = 0, part(empty, empty) = 1.
        """
        ny_raw = Ops.norm(y)
        ny = ny_raw.clamp(min=epsilon)
        if not scalar:
            return x * (y / ny.unsqueeze(-1))
        nx = Ops.norm(x)
        from ConceptualMatch import match
        _, score = match(torch.cat((x.clamp_min(0), (-x).clamp_min(0)), -1),
                         torch.cat((y.clamp_min(0), (-y).clamp_min(0)), -1))
        empty_x = nx < epsilon
        empty_y = ny_raw < epsilon
        ones = torch.ones_like(score)
        zeros = torch.zeros_like(score)
        return torch.where(empty_x, ones, torch.where(empty_y, zeros, score))

    @staticmethod
    def whole(x, y, monotonic=False, scalar=False):
        """Whole of x under y: complement of x in y's unit direction.

        Vector form: (1 - x) * (y / ||y||).
        Scalar form: degree to which x contains y, i.e. part(y, x, scalar=True)."""
        if scalar:
            return Ops._part_kernel(y, x, monotonic=monotonic, scalar=True)
        ny = Ops.norm(y).clamp(min=epsilon).unsqueeze(-1)
        return (1.0 - x) * (y / ny)

    @staticmethod
    def _equal_kernel(x, y, monotonic=False, scalar=False):
        """Mutual parthood.

        Vector form: part(x, y) * part(y, x) (elementwise).
        Scalar form partitions [0, 1]:
            equal == 0     -> underlap (disjoint)
            0 < equal < 1  -> overlap  (strictly partial)
            equal == 1     -> identity (perfect mutual parthood)."""
        p_xy = Ops._part_kernel(x, y, monotonic=monotonic, scalar=scalar)
        p_yx = Ops._part_kernel(y, x, monotonic=monotonic, scalar=scalar)
        return p_xy * p_yx

    @staticmethod
    def overlap(x, y, monotonic=False, scalar=False):
        """Overlap.

        Vector form: elementwise min of part(x, y) and part(y, x).
        Scalar form: boolean region indicator 0 < equal(..., scalar=True) < 1."""
        if scalar:
            e = Ops._equal_kernel(x, y, monotonic=monotonic, scalar=True)
            return (e > 0) & (e < 1)
        return torch.minimum(
            Ops._part_kernel(x, y, monotonic=monotonic),
            Ops._part_kernel(y, x, monotonic=monotonic),
        )

    @staticmethod
    def underlap(x, y, monotonic=False, scalar=False):
        """Underlap.

        Vector form: elementwise min of whole(x, y) and whole(y, x).
        Scalar form: boolean region indicator equal(..., scalar=True) == 0."""
        if scalar:
            e = Ops._equal_kernel(x, y, monotonic=monotonic, scalar=True)
            return e == 0
        return torch.minimum(
            Ops.whole(x, y, monotonic=monotonic),
            Ops.whole(y, x, monotonic=monotonic),
        )

    @staticmethod
    def boundary(x, y, monotonic=False, scalar=False):
        """Directional asymmetry of parthood.

        Vector form: |part(x, y) - part(y, x)| (elementwise).
        Scalar form: absolute difference of the two directed parthoods."""
        m = monotonic
        return torch.abs(
            Ops._part_kernel(x, y, monotonic=m, scalar=scalar)
            - Ops._part_kernel(y, x, monotonic=m, scalar=scalar)
        )

    @staticmethod
    def copart(x, y, monotonic=False, scalar=False):
        """Copart of x under y: the part of y not accounted for by x.

        Vector form: y - x.
        Scalar form: 1 - part(y, x, scalar=True), clamped to [0, 1]."""
        if scalar:
            return (1.0 - Ops._part_kernel(y, x, monotonic=monotonic, scalar=True)).clamp(0.0, 1.0)
        return y - x

    @staticmethod
    def _order_align(a, b):
        """Broadcast ``a`` / ``b`` to a common last-dim shape.

        This codebase carries no formal multivector grade ladder; the only
        "orders" present are post-codebook scalar ``[...]`` vs. bivector
        ``[..., 2]``. Align by upcasting a scalar (last dim 1 or missing)
        to a bivector via the ``[x, x]`` lift, else broadcast on the last
        dim. Used by ``partOf`` / ``wholeOf`` / ``overlapOf`` so callers
        don't have to harmonise shapes manually.
        """
        D_a = a.shape[-1]
        D_b = b.shape[-1]
        if D_a == D_b:
            return a, b
        if D_a == 1 and D_b > 1:
            return a.expand(*a.shape[:-1], D_b), b
        if D_b == 1 and D_a > 1:
            return a, b.expand(*b.shape[:-1], D_a)
        raise ValueError(
            f"Ops._order_align: incompatible last dims {D_a} vs {D_b}")

    @staticmethod
    def partOf(S1, S2):
        """Elementwise ``S1 ≤ S2`` reduced over the last dim with ``all``.

        Mereological "is part of": True iff every component of S1 is
        bounded above by the matching component of S2. Order-aligned
        first so scalar and bivector operands compose. Returns a boolean
        tensor shaped like ``S1.shape[:-1]`` (broadcast over S2).
        """
        a, b = Ops._order_align(S1, S2)
        return (a <= b).all(dim=-1)

    @staticmethod
    def wholeOf(S1, S2):
        """Elementwise ``S1 ≥ S2`` reduced over the last dim with ``all``.

        Mereological "contains": True iff every component of S1 is
        bounded below by the matching component of S2. Order-aligned
        first.
        """
        a, b = Ops._order_align(S1, S2)
        return (a >= b).all(dim=-1)

    @staticmethod
    def overlapOf(S1, S2):
        """Elementwise zero-directed min — same semantics as ``Ops._radmin``.

        Returns a tensor shaped like the broadcast of S1 and S2, holding
        the same-sign minimum magnitude (zero collapse on sign
        disagreement). Used by the binary-op inverse recommender to score
        candidate operand pairs by their mutual overlap.
        """
        a, b = Ops._order_align(S1, S2)
        return Ops._radmin(a, b)
#endregion

#region Error Functions
class Loss(nn.Module):
    """Base class for loss computation.

    Subclasses override compute() to define how prediction and target
    tensors are compared. The default compute() is MSE.
    """
    def compute(self, pred, target):
        """Compute loss between pred and target. Override in subclasses."""
        return nn.functional.mse_loss(pred, target)
class ModelLoss(Loss):
    """Weighted reconstruction loss with separate scales for what/where/when.

    Combines a forward task-output loss with a forward reconstruction
    loss; the reconstruction term is decomposed into per-modality
    slices so each (what / where / when) modality carries its own
    weight. Used as the canonical training criterion across the
    model factory.

    The blend between output and reconstruction is set by
    ``reconstruction_scale`` (formerly ``reverse_scale``, retired
    alongside the reverse pipeline 2026-05-14).
    """

    def __init__(self, reconstruction_scale=0.5,
                 what_scale=0.7, where_scale=0.2, when_scale=0.1,
                 embedding_scale=0.1,
                 certainty=False, nOutput=2,
                 bindingDepth=0,
                 nWhere=None, nWhen=None):
        """Initialize ModelLoss; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__()
        # None means unset (config default); an explicit 0.0 is honored (the old `or`-default coerced falsy 0.0 back to the default).
        def _scale(v, default):
            return default if v is None else float(v)
        self.reconstruction_scale = _scale(reconstruction_scale, 0.5)
        self.what_scale = _scale(what_scale, 0.7)
        self.where_scale = _scale(where_scale, 0.2)
        self.when_scale = _scale(when_scale, 0.1)
        self.embedding_scale = _scale(embedding_scale, 0.1)
        # Loss operates on the OUTPUT space_role, which carries no where/when in the
        # converged modality architecture; source the what/where/when split
        # widths from canonical_shape("OutputSpace"). An explicit positive arg
        # still wins (e.g. for unit tests that drive the where/when loss terms).
        from architecture import canonical_shape
        _os_where, _os_when = canonical_shape("OutputSpace")
        self.nWhere = nWhere if (nWhere is not None and nWhere > 0) else _os_where
        self.nWhen = nWhen if (nWhen is not None and nWhen > 0) else _os_when

        if certainty:
            self.output_criterion = CertaintyWeightedCrossEntropy()
        elif nOutput <= 2:
            self.output_criterion = nn.MSELoss()
        elif bindingDepth > 0:
            self.output_criterion = nn.MSELoss()
        else:
            self.output_criterion = nn.CrossEntropyLoss()

    def output(self, pred, target):
        """Output.

        See class docstring for the operation contract.
        """
        return self.output_criterion(pred, target)

    def compute(self, pred, target, nWhere=None, nWhen=None):
        """Per-slot MSE with what/where/when weighting (legacy).

        The constructor band defaults to canonical_shape("OutputSpace")
        == (0, 0) -- right for the lossOut call (output events carry no
        band), wrong for event comparisons: call sites comparing muxed
        ``[what|where|when]`` events pass their own layout's widths
        (the 2026-07-04 nWhere=0 lossRev wiring fix).
        """
        embSize = pred.shape[-1]
        nWhere = self.nWhere if nWhere is None else int(nWhere)
        nWhen = self.nWhen if nWhen is None else int(nWhen)
        nWhat = embSize - nWhere - nWhen

        loss = pred.new_tensor(0.0)
        if nWhat > 0:
            loss = loss + self.what_scale * F.mse_loss(
                pred[..., :nWhat], target[..., :nWhat])
        if nWhere > 0:
            loss = loss + self.where_scale * F.mse_loss(
                pred[..., nWhat:nWhat + nWhere], target[..., nWhat:nWhat + nWhere])
        if nWhen > 0:
            loss = loss + self.when_scale * F.mse_loss(
                pred[..., nWhat + nWhere:], target[..., nWhat + nWhere:])
        return loss

    def compute_masked(self, pred, target, mask, nWhere=None, nWhen=None):
        """Sync-free equivalent of ``compute(pred[mask], target[mask])``.

        ``pred`` / ``target``: ``[B, K, *]``; ``mask``: ``[B, K]`` bool.
        Boolean-mask gather (``pred[mask]``) is data-dependent -- its
        row count must be copied to the host, an implicit
        cudaMemcpyDtoH that breaks CUDA-graph capture. This computes the
        identical per-segment weighted-MSE *mean over masked positions*
        with on-device reductions only (masked-sum / (mask_count *
        seg_width) == the gather-then-``F.mse_loss`` mean). ``mask_count``
        stays a device scalar (never ``.item()``-ed). Empty mask -> 0.0
        with no 0/0 (cleaner than, and replacing, the old
        ``nan_to_num`` gate). Matches ``compute``'s ``embSize =
        pred.shape[-1]`` by first clipping to the shared last dim, as
        the call sites did via ``[:, :D]``. fp reduction order differs
        from the gather form (ULP-level), not the value. Like ``compute``,
        per-call ``nWhere``/``nWhen`` override the constructor band
        (the 2026-07-04 silent-band lossIn wiring fix); ``None`` keeps it.
        """
        D = min(pred.shape[-1], target.shape[-1])
        p = pred[..., :D]
        t = target[..., :D]
        nWhere = self.nWhere if nWhere is None else int(nWhere)
        nWhen = self.nWhen if nWhen is None else int(nWhen)
        nWhat = D - nWhere - nWhen

        se = (p - t) ** 2                          # [B, K, D]
        mf = mask.to(se.dtype).unsqueeze(-1)       # [B, K, 1]
        mcount = mf.sum()                          # device scalar

        def _seg(a, b):
            denom = (mcount * float(b - a)).clamp(min=1.0)
            return (se[..., a:b] * mf).sum() / denom

        loss = p.new_zeros(())
        if nWhat > 0:
            loss = loss + self.what_scale * _seg(0, nWhat)
        if nWhere > 0:
            loss = loss + self.where_scale * _seg(nWhat, nWhat + nWhere)
        if nWhen > 0:
            loss = loss + self.when_scale * _seg(nWhat + nWhere, D)
        return loss

    def register(self, registry, name, pred, target, *, mask=None,
                 nWhere=None, nWhen=None, weight=1., category='reconstruction',
                 objective=None, row=None):
        """Name and normalize each event band; raw metric methods stay raw."""
        n_where = self.nWhere if nWhere is None else int(nWhere)
        n_when = self.nWhen if nWhen is None else int(nWhen)
        width = min(pred.shape[-1], target.shape[-1])
        n_what = width - n_where - n_when
        for band, start, stop, priority in (
                ('what', 0, n_what, self.what_scale),
                ('where', n_what, n_what+n_where, self.where_scale),
                ('when', n_what+n_where, width, self.when_scale)):
            if stop > start:
                registry.squared(name+'.'+band, pred[..., start:stop], target[..., start:stop],
                    mask=mask, weight=weight*priority, category=category,
                    objective=objective, row=row)
        return registry

    def compute_piecewise(self, pred, target):
        """Piecewise reconstruction loss via Chamfer distance.

        Instead of per-slot MSE(pred[v], target[v]), uses bidirectional
        nearest-neighbour matching:

        - **Accuracy**: each predicted token matches its nearest original.
        - **Coverage**: each original token is covered by some prediction.

        This handles token reordering (the grammar pair-merge may swap
        vector positions) and eliminates error shadowing when tokens
        overlap in position space.  The what/where/when component weights
        are applied before computing L2 distances so the matching respects
        the relative importance of content vs position vs time.
        """
        embSize = pred.shape[-1]
        nWhere = self.nWhere
        nWhen = self.nWhen
        nWhat = embSize - nWhere - nWhen

        # Build per-dim weight vector: sqrt so that L2 distance^2 = weighted MSE
        w = pred.new_ones(embSize)
        if nWhat > 0:
            w[:nWhat] = self.what_scale
        if nWhere > 0:
            w[nWhat:nWhat + nWhere] = self.where_scale
        if nWhen > 0:
            w[nWhat + nWhere:] = self.when_scale
        w = w.sqrt()

        p = pred * w
        t = target * w

        # Ensure 3-D [B, N, D]
        if p.dim() == 2:
            p = p.unsqueeze(0)
            t = t.unsqueeze(0)

        # Pairwise squared L2 distances: [B, N_pred, N_target]
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2(a*b)   (MPS-safe, no cdist)
        p_sq = (p * p).sum(dim=-1, keepdim=True)           # [B, N, 1]
        t_sq = (t * t).sum(dim=-1, keepdim=True)           # [B, N, 1]
        dot = torch.bmm(p, t.transpose(1, 2))              # [B, N, N]
        dists_sq = (p_sq - 2 * dot + t_sq.transpose(1, 2)).clamp(min=0)

        # Accuracy: for each predicted token, squared distance to nearest original
        accuracy = dists_sq.min(dim=2).values.mean()
        # Coverage: for each original token, squared distance to nearest prediction
        coverage = dists_sq.min(dim=1).values.mean()

        return accuracy + coverage

    def forward(self, lossOut, lossIn=None, sbow=None):
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        total = lossOut
        if lossIn is not None:
            # A non-finite reconstruction loss (Inf/NaN) is *divergence*,
            # not a recoverable edge case -- it must fail LOUD, never be
            # silently masked (nan_to_num / on-device gate) and left to
            # corrupt the run. (See memory: fail loud on numerical
            # divergence.) The prior ``bool(isfinite.all())`` gate did a
            # per-step cudaMemcpyDtoH. ``torch._assert_async`` keeps the
            # guarantee without that host sync on CUDA: the assertion is
            # enqueued on the stream (no DtoH) and a non-finite loss
            # aborts the process at the next kernel launch -- unmissable,
            # never a silent success; on CPU it asserts immediately
            # (tests still catch divergence).
            #
            # MPS exception: ``torch._assert_async`` is not implemented
            # for the MPS backend as of 2026-05-27 (PyTorch issue #141287).
            # Reduce on CPU, not MPS: radix byte-mode can corrupt MPS
            # scalar reductions, causing finite fp32 losses to report
            # non-finite. This remains syncful on Apple Silicon, but
            # preserves the fail-loud contract without trusting the
            # affected backend reduction. The compiled / CUDA paths remain
            # sync-free.
            if lossIn.device.type == "mps":
                if not bool(torch.isfinite(lossIn.detach().cpu()).all()):
                    raise RuntimeError(
                        "ModelLoss.forward: non-finite reconstruction "
                        "loss (Inf/NaN) -- divergence. Fail-loud per "
                        "project numerical contract; do NOT nan_to_num.")
            else:
                torch._assert_async(torch.isfinite(lossIn).all())
            rr = self.reconstruction_scale
            # Each normalized term has its own priority. Reconstruction no
            # longer takes weight away from the supplied answer.
            total = lossOut + rr * lossIn
        if sbow is not None:
            total = total + self.embedding_scale * sbow
        return total

    def total(self, lossOut, lossIn=None, sbow=None):
        """Total.

        See class docstring for the operation contract.
        """
        return self(lossOut, lossIn, sbow)

class Error:
    """The owner of named trial and batch costs.

    Targeted errors enter through ``error``, ``squared``, ``categorical`` or
    ``binary``. Their detached uninformed baselines are respectively target
    squared norm and log of the outcome count. Contributions combine before
    division: one ratio of means per named term, without a floor or running
    loss scale. Zero-target squared terms and targetless regularizers are
    penalties, with their own strengths. ``add`` registers those penalties
    or reporting-only metrics; it cannot manufacture an error's baseline.

    ``total`` supplies the trained sum and can select an objective or kind.
    ``breakdown`` retains raw error, baseline, priority, contextual weight,
    active count and ownership. Row registries produce selection costs whose
    active-row mean is the same relative objective used for training.
    Summation stays chunked to respect Metal's kernel argument bound.

    Sentence reconstruction books one term, ``reconstruction_order_zero``
    (the one reconstruction: the composition undone, then the perceptual
    inverse), and ``reconstruction.walk_policy`` (the walk's policy charged
    the undone steps), with ``reconstruction.walk_residual``'s three lanes,
    on reconstruction/R; output's walk terms remain output/A. The retired
    compose-forest losses and decomposition are not registered.
    """

    _CATEGORIES = (
        "reconstruction", "output", "prediction", "symbol",
        "truth", "expectation", "embedding", "other", "expectation",
        "grammar", "policy", "reg", "count", "intra", "inter",
    )

    def __init__(self, loss: Loss = None, history_max: int = 1024, *, row_mask=None):
        """Initialize Error; allocate state for the class contract.

        See class docstring for invariants.
        """
        self._loss: Loss = loss
        self._terms: dict = {}   # name -> {weight, value, space, category, count}
        self._history: list = []  # each entry is {name: weighted_scalar}
        self._history_max = int(history_max)
        self._disabled: set = set()
        self.row_mask = None if row_mask is None else torch.as_tensor(row_mask, dtype=torch.bool)

    # ---- setup ---------------------------------------------------------

    def attach(self, loss: Loss):
        """Associate a ``Loss`` instance for ``compute()`` delegation.

        Optional: callers may use ``.add()`` directly and skip ``attach``.
        """
        self._loss = loss

    def reset(self):
        """Clear the per-batch term store.  Preserves history."""
        self._terms.clear()

    def release(self):
        """Each term keeps its contributions' values and drops their graphs.
        Called once the backward that reads them has run, at the end of the
        batch, so that the registry holds no graph into the next one."""
        for rec in self._terms.values():
            for key in ('values', 'numerators', 'baselines', 'entries'):
                if key in rec:
                    rec[key] = [v.detach() if torch.is_tensor(v) else v for v in rec[key]]

    def clear(self):
        """Alias for ``reset``; used by per-subspace transit accumulators.

        When an ``Error`` instance is attached to a ``SubSpace`` as a
        pipeline-carried auxiliary-loss sink, ``runBatch`` calls
        ``clear()`` after harvesting its terms into ``TheError`` so the
        next forward pass starts fresh.
        """
        self._terms.clear()

    def terms(self):
        """Return the current terms as a list of 5-tuples.

        Each tuple is ``(name, tensor, weight, space, category)``.  Same-name
        contributions have been summed at ``add()`` time, so each unique
        name appears once.  Used by ``runBatch`` to fold per-subspace
        accumulators into the module-level ``TheError`` registry while
        preserving tensor references for autograd.
        """
        return [
            (name, self._value(rec), rec["weight"], rec["space"],
             rec["category"])
            for name, rec in self._terms.items()
        ]

    def disable(self, category: str):
        """Exclude all terms of this category from ``.total()``."""
        if category not in self._CATEGORIES:
            warnings.warn(f"Error.disable: unknown category {category!r}; "
                          f"will still work but consider adding it to "
                          f"Error._CATEGORIES for consistency.")
        self._disabled.add(category)

    def enable(self, category: str):
        """Enable.

        See class docstring for the operation contract.
        """
        self._disabled.discard(category)

    # ---- accumulation --------------------------------------------------

    def add(self, name: str, value, *, weight: float = 1.0,
            space: str = None, category: str = "other", kind="penalty",
            objective=None, side=None, trained=True):
        """Register a pre-computed scalar term.

        Repeated ``name`` values are summed (useful when a term is
        contributed from multiple layers).  ``value`` may be ``None``
        (the call becomes a no-op) or a scalar tensor.
        """
        if value is None:
            return
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        from ObjectiveOwnership import default_side, term_owner
        side = default_side(term_owner(name, category, objective or category)) if side is None else side
        if side not in ('R', 'A'):
            raise ValueError('an error side must be R or A')
        rec = self._terms.get(name)
        if rec is None:
            self._terms[name] = {
                "weight": float(weight),
                "values": [value],
                "space": space,
                "category": category,
                "count": 1,
                "kind": kind,
                "objective": objective or category,
                "side": side,
                "trained": trained,
            }
        else:
            # Same-name contributions are kept as a LIST and summed lazily
            # at read time (2026-07-08): the old in-place ``value + value``
            # built a per-contribution add-chain INSIDE the compiled forward
            # (the serial loop adds e.g. ``symbol_l1`` once per word), which
            # inductor inlines transitively into ONE kernel with a buffer
            # argument per contribution -- over Metal's 31-buffer kernel-arg
            # limit on wide configs (N=64: 34-arg kernels; the fullgraph
            # blocker, immune to fusion caps). As a list, each per-pass
            # scalar stays an independent graph output; the sum happens in
            # the eager read (``_value``), chunked.
            rec["values"].append(value)
            # count is telemetry-only; skip the in-trace int bump so dynamo mints no ``count == N`` recompile guard.
            if not torch.compiler.is_compiling():
                rec["count"] += 1

    @staticmethod
    def pyramid_match(put, wanted, axes=(1,)):
        """The spatial pyramid match (Lazebnik, Schmid and Ponce, 2006,
        after Grauman and Darrell) of the content ``put`` and ``wanted``
        ``[B, places..., channels]``, unsigned: each axis of places is padded
        to a power of two; level ``L`` has one place a cell, and each level
        above sums pairs of cells on every axis, up to level 0, one cell.
        At each level the match is the shared size (the least) of the two
        sums in each cell, summed over cells and channels; the levels are
        weighed ``1/2`` at ``L``, halving up to ``1/2^L`` at levels 1 and 0.
        Returns the match ``K`` and the input's total amount, ``[B]``."""
        put, wanted = put.clamp_min(0), wanted.clamp_min(0)
        for axis in axes:
            size = 1 << max(0, (max(put.shape[axis], wanted.shape[axis]) - 1).bit_length())
            pads = lambda t: [0, 0] * (t.ndim - 1 - axis) + [0, size - t.shape[axis]]
            put, wanted = F.pad(put, pads(put)), F.pad(wanted, pads(wanted))
        total = wanted.flatten(1).sum(-1)
        levels = max(put.shape[axis].bit_length() - 1 for axis in axes)
        match = lambda: torch.minimum(put, wanted).flatten(1).sum(-1)
        if levels == 0:
            return match(), total
        K = match() / 2
        for level in range(levels - 1, -1, -1):
            for axis in axes:
                if put.shape[axis] > 1:
                    shape = list(put.shape)
                    shape[axis:axis + 1] = [shape[axis] // 2, 2]
                    put, wanted = put.reshape(shape).sum(axis + 1), wanted.reshape(shape).sum(axis + 1)
            K = K + match() / (1 << (levels - level + 1 if level else levels))
        return K, total

    def pyramid(self, name, put, wanted, *, axes=(1,), **options):
        """Register the error of a content put back against the input's as
        one less their pyramid match over the input's total
        (:meth:`pyramid_match`): nothing when the output is the input, one
        when they share nothing. Returns the term's value."""
        K, total = self.pyramid_match(put, wanted, axes)
        return self.error(name, total - K, total, **options)

    def error(self, name, error, baseline, *, mask=None, weight=1.,
              space=None, category='other', objective=None, trained=True, row=None,
              entry_weight=None, side=None):
        """Register active error and uninformed-baseline sums, never an EMA.

        Repeated contributions are combined before division. The baseline is
        detached. Exactly zero target energy is an ordinary penalty; an empty
        active set contributes zero. No numerical floor changes a baseline.
        With ``row_mask``, row contributions average to the one global ratio,
        so a small-target row cannot acquire its own large normalization.
        """
        from ObjectiveOwnership import default_side, term_owner
        side = default_side(term_owner(name, category, objective or category)) if side is None else side
        if side not in ('R', 'A'):
            raise ValueError('an error side must be R or A')
        error = torch.as_tensor(error)
        baseline = (baseline.to(device=error.device, dtype=error.dtype) if torch.is_tensor(baseline)
                    else torch.full_like(error, baseline)).detach()
        error, baseline = torch.broadcast_tensors(error, baseline)
        valid = torch.ones_like(error, dtype=torch.bool)
        if mask is not None:
            mask = mask.to(device=error.device, dtype=torch.bool)
            while mask.ndim < error.ndim:
                mask = mask.unsqueeze(-1)
            valid = valid & mask
        if self.row_mask is not None and row is None:
            rows = self.row_mask.to(error.device)
            if error.ndim == 0:
                error, baseline, valid = (v.expand(rows.shape[0]) for v in (error, baseline, valid))
            valid = valid & rows.reshape((-1,) + (1,) * (error.ndim - 1))
            dims = tuple(range(1, error.ndim))
            reduce = lambda value: value.sum(dims) if dims else value
        else:
            reduce = lambda value: value.sum()
        weights = valid.to(error.dtype)
        if entry_weight is not None:
            weights = weights * torch.as_tensor(entry_weight, device=error.device, dtype=error.dtype).detach()
        numerator = reduce(torch.where(valid, error, torch.zeros_like(error)) * weights)
        denominator = reduce(torch.where(valid, baseline, torch.zeros_like(baseline)) * weights)
        entries = reduce(weights).detach()
        if row is not None:
            if self.row_mask is None:
                raise ValueError('an indexed contribution requires a row registry')
            selector = (torch.arange(self.row_mask.numel(), device=error.device) == row)
            selector = (selector & self.row_mask.to(error.device)).to(error.dtype)
            numerator, denominator, entries = (v * selector for v in (numerator, denominator, entries))
        rec = self._terms.get(name)
        if rec is None:
            rec = dict(weight=float(weight), space=space, category=category,
                objective=objective or category, side=side, trained=trained, kind='relative', count=0,
                numerators=[], baselines=[], entries=[], row_mask=self.row_mask)
            self._terms[name] = rec
        if 'numerators' not in rec or rec['weight'] != float(weight):
            raise ValueError(f'inconsistent error registration for {name}')
        rec['numerators'].append(numerator)
        rec['baselines'].append(denominator)
        rec['entries'].append(entries)
        if not torch.compiler.is_compiling():
            rec['count'] += 1
        return self._value(rec)

    def squared(self, name, pred, target, **kwargs):
        return self.error(name, (pred-target).square(), target.detach().square(), **kwargs)

    def categorical(self, name, logits, target, **kwargs):
        outcomes = logits.shape[-1]
        error = F.cross_entropy(logits.reshape(-1, outcomes), target.reshape(-1),
                                reduction='none').reshape(target.shape)
        # A one-outcome categorical variable has no choice to learn.
        return self.error(name, error, math.log(outcomes), **kwargs)

    def binary(self, name, logits, target, **kwargs):
        return self.error(name, F.binary_cross_entropy_with_logits(logits, target,
                          reduction='none'), math.log(2), **kwargs)

    @staticmethod
    def squared_value(pred, target, *, mask=None):
        registry = Error()
        registry.squared('squared', pred, target, mask=mask)
        return registry.total()

    def merge(self, other, *, prefix='', weight=1., objective=None, trained=None, detach=False, row=None, exposure=1.):
        """Import constituents, retaining their baselines and ownership.

        Exposure scales each numerator or penalty value, independently of the
        named term's priority. Its baseline and active count remain the same,
        preserving the existing loss when every trial has the same exposure.
        """
        if float(weight) == 0. or float(exposure) == 0.:
            return
        for name, source in other._terms.items():
            if source['category'] in other._disabled:
                continue
            rec = dict(source)
            for key in ('values', 'numerators', 'baselines', 'entries'):
                if key in rec:
                    rec[key] = [v.detach() if detach else v for v in rec[key]]
                    if key in ('values', 'numerators') and float(exposure) != 1.:
                        rec[key] = [v * float(exposure) for v in rec[key]]
                    if row is not None:
                        if self.row_mask is None:
                            raise ValueError('an indexed merge requires a row registry')
                        rec[key] = [v.sum() * ((torch.arange(self.row_mask.numel(), device=v.device) == row)
                                             & self.row_mask.to(v.device)).to(v)
                                    for v in rec[key]]
            if row is not None:
                rec['row_mask'] = self.row_mask
            if 'numerators' in rec and self.row_mask is None and rec.get('row_mask') is not None:
                for key in ('numerators', 'baselines', 'entries'):
                    rec[key] = [v.sum() for v in rec[key]]
                rec['row_mask'] = None
            rec['weight'] *= float(weight)
            if objective is not None:
                rec['objective'] = objective
            if trained is not None:
                rec['trained'] = trained
            key = prefix + name
            previous = self._terms.get(key)
            if previous is None:
                self._terms[key] = rec
            else:
                if (previous['weight'], previous['kind'], previous['trained']) != (
                        rec['weight'], rec['kind'], rec['trained']):
                    raise ValueError(f'inconsistent merged error {key}')
                for field in ('values', 'numerators', 'baselines', 'entries'):
                    if field in rec:
                        previous[field].extend(rec[field])
                previous['count'] += rec['count']

    def scale(self, multiplier):
        """Apply an explicit detached contextual weight to the current terms."""
        for rec in self._terms.values():
            if rec.get('trained', True):
                rec['multiplier'] = rec.get('multiplier', 1.) * multiplier.detach()

    @staticmethod
    def _sum(values):
        total = None
        for start in range(0, len(values), 8):
            group = values[start:start+8]
            part = group[0] if len(group) == 1 else torch.stack(group).sum(0)
            total = part if total is None else total + part
        return total

    @staticmethod
    def _statistics(rec):
        numerator = Error._sum(rec['numerators'])
        baseline = Error._sum(rec['baselines'])
        entries = Error._sum(rec['entries'])
        count = entries.sum()
        mean_count = torch.where(count > 0, count, torch.ones_like(count))
        return numerator, baseline.sum(), count, mean_count

    @staticmethod
    def _value(rec):
        """Materialize a term's value: chunked sum of its contributions.

        Chunks of <=8 go through ``torch.stack(...).sum()`` (pointwise-cat
        realizes as intermediate buffers) so no consumer ever reads every
        leaf -- the Metal 31-buffer discipline, harmless elsewhere. Scalar
        0-dim contributions stack; mixed/multi-element ones fall back to a
        chained add (rare).
        """
        if 'numerators' in rec:
            numerator, baseline, count, mean_count = Error._statistics(rec)
            # An exactly zero origin baseline is a penalty, not a small
            # relative-error denominator. Empty masks remain exact zeros.
            denominator = torch.where(baseline > 0, baseline, mean_count)
            result = numerator / denominator
            if rec.get('row_mask') is not None:
                result = result * rec['row_mask'].sum().to(result)
            return result
        vals = rec["values"]
        if len(vals) == 1:
            return vals[0]
        scalars = [v.reshape(()) for v in vals
                   if isinstance(v, torch.Tensor) and v.numel() == 1]
        others = [v for v in vals
                  if not (isinstance(v, torch.Tensor) and v.numel() == 1)]
        total = None
        for i in range(0, len(scalars), 8):
            chunk = scalars[i:i + 8]
            part = chunk[0] if len(chunk) == 1 else torch.stack(chunk).sum()
            total = part if total is None else total + part
        for v in others:
            total = v if total is None else total + v
        return total

    def compute(self, name: str, pred, target, *,
                weight: float = 1.0, method: str = "compute",
                space: str = None, category: str = "reconstruction"):
        """Compute a term via the attached ``Loss`` instance, then register it.

        ``method`` names a ``Loss`` method (``"compute"``,
        ``"compute_piecewise"``, ``"output"``, or a subclass extension).
        Returns the raw (unweighted) loss tensor for convenience -- the
        registry stores the unweighted value and applies ``weight`` at
        ``.total()`` time.
        """
        if self._loss is None:
            raise RuntimeError(
                "Error.compute() requires an attached Loss instance; "
                "call TheError.attach(model_loss) first."
            )
        fn = getattr(self._loss, method, None)
        if fn is None:
            raise AttributeError(
                f"Error.compute: Loss has no method {method!r}")
        value = fn(pred, target)
        self.add(name, value, weight=weight, space=space, category=category)
        return value

    # ---- aggregation / inspection --------------------------------------

    def total(self, *, kind=None, objective=None):
        """Return the weighted sum of all enabled terms (or ``None``).

        Chunked accumulation (2026-07-08): a plain add-chain over the 30+
        scalar terms inlines TRANSITIVELY under torch.compile into one
        kernel with a buffer argument per leaf -- over Metal's 31-buffer
        kernel-arg limit (the N=64 fullgraph blocker; immune to the fusion
        caps because 0-dim inlining happens at lowering). ``torch.stack``
        chunks of <=8 lower to pointwise-cat (``max_pointwise_cat_inputs``)
        and realize as intermediate buffers, so no kernel reads every leaf.
        Float-add reorder: not byte-identical to the chained sum; term
        order carries no semantics.
        """
        if not self._terms:
            return None
        scalars, others = [], []
        for rec in self._terms.values():
            if (rec["category"] in self._disabled or not rec.get('trained', True)
                    or (objective is not None and rec.get('objective') != objective)):
                continue
            contrib = rec["weight"] * rec.get('multiplier', 1.) * self._value(rec)
            if kind is not None:
                if 'numerators' in rec:
                    _, baseline, _, _ = self._statistics(rec)
                    selected = baseline > 0 if kind == 'relative' else baseline == 0
                    contrib = torch.where(selected, contrib, torch.zeros_like(contrib))
                elif rec.get('kind', 'penalty') != kind:
                    contrib = torch.zeros_like(contrib)
            if isinstance(contrib, torch.Tensor) and contrib.numel() == 1:
                scalars.append(contrib.reshape(()))
            else:
                others.append(contrib)
        total = None
        for i in range(0, len(scalars), 8):
            chunk = scalars[i:i + 8]
            part = chunk[0] if len(chunk) == 1 else torch.stack(chunk).sum()
            total = part if total is None else total + part
        for contrib in others:
            total = contrib if total is None else total + contrib
        if total is not None and self.row_mask is not None and total.ndim == 0:
            # A one-row trial still has a row axis. The scalar summation
            # above must not change its public selection-cost contract.
            total = total.expand(self.row_mask.shape)
        return total

    def breakdown(self):
        """Per-term snapshot keyed by name.

        ``value`` is the trained active-row mean for a row registry, with
        individual selection values retained in ``row_values``. ``weighted``
        includes both the configured priority and detached contextual weight.
        """
        out = {}
        for name, rec in self._terms.items():
            v_tensor = self._value(rec)
            if isinstance(v_tensor, torch.Tensor) and v_tensor.numel() == 1:
                value_f = float(v_tensor.detach().item())
            elif rec.get('row_mask') is not None:
                active = rec['row_mask'].to(v_tensor)
                value_f = float((v_tensor.detach() * active).sum() / active.sum().clamp_min(1))
            else:
                value_f = None
            context_weight = float(torch.as_tensor(rec.get('multiplier', 1.)).detach())
            out[name] = {
                "weight": rec["weight"],
                "value": value_f,
                "weighted": rec["weight"] * context_weight * value_f if value_f is not None else None,
                "space": rec["space"],
                "category": rec["category"],
                "count": rec["count"],
                "kind": rec.get('kind', 'penalty'),
                "objective": rec.get('objective'),
                "trained": rec.get('trained', True),
                "context_weight": context_weight,
            }
            if v_tensor.ndim:
                out[name]['row_values'] = v_tensor.detach().cpu().tolist()
            if 'numerators' in rec:
                numerator, baseline, count, mean_count = self._statistics(rec)
                out[name].update(raw=float((numerator.sum()/mean_count).detach()),
                    baseline=float((baseline/mean_count).detach()),
                    active_entries=float(count.detach()),
                    kind='relative' if float(baseline.detach()) > 0 else 'penalty')
        return out

    def snapshot(self):
        """Record the current weighted breakdown for covariance analysis.

        Only scalar terms are recorded; multi-element tensors are
        skipped (they contribute to ``.total()`` via backprop but not
        to the history).
        """
        snap = {}
        for name, rec in self.breakdown().items():
            if rec['weighted'] is not None:
                snap[name] = rec['weighted']
        if snap:
            self._history.append(snap)
            if len(self._history) > self._history_max:
                self._history.pop(0)

    def covariance(self, n_steps: int = None):
        """Running covariance of weighted term values across recent snapshots.

        Returns ``{"names": [...], "cov": tensor[T,T]}`` where T is the
        number of terms that appeared in the selected window.  Any term
        absent from a given snapshot is treated as zero for that step.
        """
        if not self._history:
            return {"names": [], "cov": torch.zeros(0, 0)}
        hist = self._history if n_steps is None else self._history[-n_steps:]
        names = sorted({k for s in hist for k in s.keys()})
        if not names:
            return {"names": [], "cov": torch.zeros(0, 0)}
        mat = torch.zeros(len(hist), len(names))
        for i, s in enumerate(hist):
            for j, n in enumerate(names):
                mat[i, j] = s.get(n, 0.0)
        centered = mat - mat.mean(dim=0, keepdim=True)
        denom = max(len(hist) - 1, 1)
        cov = (centered.transpose(0, 1) @ centered) / denom
        return {"names": names, "cov": cov}

# Module-level singleton.  Callers do ``from Layers import TheError`` and
# then ``TheError.reset() / .add(...) / .total()``.  A single ``Error``
# instance is kept at module scope so every space and every loss term
# registers into the same bookkeeping store per process.
TheError = Error()

class CertaintyWeightedCrossEntropy(Loss):
    """Cross-entropy weighted by predicted probability of the true class.

    Hybrid of certainty-weighted CE and plain CE, blended by ``alpha``.
    ``alpha=0`` collapses to plain CE; ``alpha=1`` is purely weighted.
    ``epsilon`` floors log inputs to keep gradients finite.
    """
    def __init__(self, alpha=0.5, epsilon=1e-8):
        """Initialize CertaintyWeightedCrossEntropy; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__()
        self.alpha = alpha
        self.epsilon = epsilon

    def forward(self, logits, targets):
        # If targets are one-hot, convert to indices
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        if targets.dim() == 2 and targets.size(1) == logits.size(1):
            targets = targets.argmax(dim=1)
        # Ensure targets are int64 and on the same device as logits
        targets = targets.to(dtype=torch.long, device=logits.device)
        batch_size = logits.size(0)
        batch_indices = torch.arange(batch_size, device=logits.device)

        log_probs = F.log_softmax(logits, dim=1)  # [batch, num_classes]
        ce_loss = -log_probs[batch_indices, targets]
        #norm_logits = torch.norm(logits, dim=1)
        #cwce_loss = -norm_logits * log_probs[batch_indices, targets]
        p_true = torch.exp(log_probs[batch_indices, targets])
        cwce_loss = -p_true * log_probs[batch_indices, targets]  # possibly erroneous
        hybrid_loss = self.alpha * cwce_loss + (1 - self.alpha) * ce_loss
        #norm = torch.norm(hybrid_loss, p=2)
        return hybrid_loss.mean()
#endregion

#region Various kinds of memory
# ZOHMem subclass: Zero-Order Hold memory.
# StateMem subclass: adds a 'state' property.
# RLSMem subclass: Recursive Least Squares memory.
        # Optionally update state (commented out in original code):
        # self.state = self.state + self.momLR * err * in1
        # self.output = self.output + self.state
# ProbMem subclass: probabilistic memory update.
# MeanMem subclass: computes a running mean.
# GammaMem subclass: blends state with output using a second learning rate.
# ExponentialMem subclass: exponential memory update.
# CorrMem subclass: correlational memory update.
#endregion


# Two distance modes:
#   ``use_cosine_sim=False`` (Euclidean, the default):
#     ``argmin_i ||x - c_i||^2 = argmax_i (x . c_i - 0.5 ||c_i||^2)``
#     implemented as one matmul + cached row-norm subtract. ``||c_i||^2``
#     is held in the ``_b_norms_sq`` buffer and refreshed in the
#     codebook setter and at the end of each EMA update. Same FLOPs as
#     ``torch.cdist``'s mm-trick path, but skips the sqrt and the
#     per-row ``||x||^2`` add (both invariant under argmin over codes).
#     The codebook lives in the [-1, +1] hypercube; magnitude carries
#     information (feature intensity) and there is no codebook-level
#     negation operator, so two patterns differ when their coordinates
#     differ. Right metric for PartSpace and WholeSpace.
#
#   ``use_cosine_sim=True`` (dot product, codebook unit-norm):
#     ``indices = (flat @ codebook.T).argmax(dim=-1)``
#     The EMA path renormalizes the codebook to unit L2 each step
#     (see below), so ``a_i`` is unit-norm. For a fixed query ``b``,
#     ``cos(a_i, b) = (a_i . b) / ||b||`` is monotone in ``a_i . b``
#     because ``||b|| >= 0`` is constant across i, so ranking by the
#     raw dot product matches ranking by cosine. The input is NOT
#     normalized -- in ConceptualSpace the input magnitude in
#     [-1, +1] encodes belief certainty (1 = known true, 0 = unknown,
#     -1 = known false) and must be preserved end-to-end.
#
# See doc/Spaces.md "Codebook similarity metric" for the full theory.
class VectorQuantize(nn.Module):
    """Vector-quantization codebook with EMA / cosine / rotation-trick updates.

    Standard VQ-VAE building block: matches each input vector to its
    nearest codebook entry under Euclidean or cosine distance, returns
    a straight-through quantized output, and tracks a commitment loss.
    EMA decay smooths the codebook; dead-code revival rotates unused
    rows toward fresh inputs. See module comment for the two distance
    modes and ``doc/Spaces.md`` "Codebook similarity metric".
    """
    def __init__(
        self,
        dim,
        codebook_size,
        commitment_weight=1.0,
        use_cosine_sim=False,
        decay=0.8,
        threshold_ema_dead_code=0,
        rotation_trick=False,
        eps=1e-5,
        codebook_retire=False,
        learnable_codebook=False,
        ema_update=True,
        allocate_ema_state=True,
        **kwargs,
    ):
        """Initialize VectorQuantize; allocate state for the class contract.

        See class docstring for invariants.
        """
        super().__init__()
        self.dim = dim
        self.codebook_size = codebook_size
        self.commitment_weight = commitment_weight
        self.use_cosine_sim = use_cosine_sim
        self.decay = float(decay)
        self.threshold_ema_dead_code = int(threshold_ema_dead_code)
        self.rotation_trick = bool(rotation_trick)
        self.eps = float(eps)
        # Learnable-codebook mode (Phase 1A.1 -- perceptual codebook).
        # When True the in-call EMA Parameter mutation is suppressed (the
        # codebook is no longer rewritten in ``forward``) and the STE is
        # switched to the codebook-attached form so the codebook
        # ``nn.Parameter`` receives the downstream task-loss gradient and
        # is trained purely by ``optimizer.step`` (eager, OUTSIDE the
        # traced/compiled forward). This makes ``forward`` idempotent:
        # no persistent buffer/Parameter is mutated in-call. Default
        # False preserves the byte-identical EMA path used by the
        # Conceptual/Symbolic codebooks (single-writer invariant).
        self.learnable_codebook = bool(learnable_codebook)
        # Asymmetric VQ (asymmetric-vq plan sec.3, rev. 2026-06-09): master
        # gate for the in-forward EMA codebook update. Constructor parameter,
        # default True (the standard VQ-VAE behavior). The WholeSpace and
        # category VQs pass False -- EMA is a single-objective crutch replaced
        # by the reconstruction gradient on the codebook (the input->codebook
        # leg of the asymmetric routing). Distinct from ``learnable_codebook``
        # (which also flips the in-forward gradient estimator).
        self.ema_update = bool(ema_update)
        # The aligned serial ConceptualSpace dictionary is an indexed-only,
        # optimizer-trained table.  It never enters the VQ EMA writer, so a
        # second full ``[V, D]`` copy in ``embed_avg`` would be pure storage
        # (4.03 GiB at BasicModel's 1M x 1032 shape).  Keep allocation an
        # explicit constructor contract rather than deleting buffers after
        # construction: deletion would leave setter/load/growth paths with an
        # ambiguous half-enabled EMA mode.  The default is deliberately True
        # so every legacy VectorQuantize remains byte-for-byte unchanged.
        self.ema_state_enabled = bool(allocate_ema_state)
        if self.ema_update and not self.ema_state_enabled:
            raise ValueError(
                "VectorQuantize cannot enable ema_update when "
                "allocate_ema_state=False")
        # Gate for the dead-code replacement path. Off by default because
        # reseeding expired rows with fresh samples can blow up the effective
        # number of distinct codes on non-stationary data.
        self.codebook_retire = bool(codebook_retire)
        self.codebook = torch.randn(codebook_size, dim)
        # EMA accumulators used by ``update_ema``. ``cluster_size`` counts
        # how many inputs snap to each code (bootstrapped at 1.0 to match
        # the library default so the first-step smoothed divisor is never
        # zero). ``embed_avg`` is the running sum of the assigned inputs;
        # the codebook is rewritten as ``embed_avg / cluster_size`` (with
        # laplace smoothing) each training step.
        if self.ema_state_enabled:
            self.register_buffer("cluster_size", torch.ones(codebook_size))
            self.register_buffer("embed_avg", self.codebook.data.clone())
        # Cached squared L2 norms of each codebook row, refreshed in the
        # codebook setter and at the end of each EMA update. Used by the
        # Euclidean retrieval path to do
        # ``argmin_i ||x - c_i||^2 = argmax_i (x . c_i - 0.5 ||c_i||^2)``
        # via a single matmul instead of ``torch.cdist``: same FLOPs as
        # cdist's mm-trick, but skips the sqrt and the per-row ||x||^2 add
        # (both invariant under argmin over codes).
        self.register_buffer(
            "_b_norms_sq",
            (self.codebook.data ** 2).sum(dim=-1),
        )
        # Physical capacity and logical occupancy are deliberately separate.
        # ``active_mask`` always has the full, construction-time codebook
        # shape, so changing the active prefix neither replaces Parameters nor
        # invalidates optimizer ownership.  The dense VQ reads only the active
        # prefix for speed, so a new prefix width causes one compiled-graph
        # specialization; power-of-two activation keeps those boundaries few.
        # It is persistent
        # checkpoint state (but never a Parameter).  All rows are active by
        # default for backward compatibility; fixed-capacity users call
        # ``set_active_rows`` before the first forward.
        self.register_buffer(
            "active_mask",
            torch.ones(codebook_size, dtype=torch.bool),
        )
        # Host-side specialization boundary.  Forward reads this Python int;
        # it never reduces/copies ``active_mask`` back to the host.  Only the
        # explicit occupancy API and checkpoint load update it.
        self._active_rows_count = int(codebook_size)
        # Owner-space tag for error messages (set post-construction by the
        # owning Space via ``_tag_vq_name``).
        self.name = ""
        # Per-instance row-chunk override for the matmul/argmax intermediate.
        # ``None`` => derive from ``_VQ_CHUNK_TARGET_BYTES`` at forward time.
        self._vq_chunk_rows = None

    @property
    def codebook(self):
        """Codebook.

        See class docstring for the operation contract.
        """
        external = self.__dict__.get("_external_codebook")
        if external is not None:
            return external
        return self._parameters["_codebook"]

    @codebook.setter
    def codebook(self, value):
        """Codebook.

        See class docstring for the operation contract.
        """
        param = value if isinstance(value, nn.Parameter) else nn.Parameter(value.detach().clone())
        external = self.__dict__.get("_external_codebook")
        if external is not None:
            # Preserve the authoritative owner's Parameter identity for the
            # normal same-shape refresh. A shape change is temporarily held
            # by reference; Codebook's structural mutation seam rebinds the
            # newly registered owner Parameter immediately afterward.
            if tuple(external.shape) == tuple(param.shape):
                with torch.no_grad():
                    external.data.copy_(param.data)
                param = external
            object.__setattr__(self, "_external_codebook", param)
        elif "_codebook" in self._parameters:
            self._parameters["_codebook"] = param
        else:
            self.register_parameter("_codebook", param)
        self.codebook_size = param.shape[0]
        # Keep EMA buffers consistent when the codebook is reassigned
        # externally (e.g. the post-init rescale in Codebook.addVectors).
        # Reset embed_avg to the new values; reshape cluster_size if the
        # codebook size changed.
        if "embed_avg" in self._buffers:
            self._buffers["embed_avg"] = param.data.clone()
        if "cluster_size" in self._buffers:
            cs = self._buffers["cluster_size"]
            if cs.shape[0] != param.shape[0]:
                self._buffers["cluster_size"] = torch.ones(
                    param.shape[0], device=cs.device, dtype=cs.dtype
                )
        # Refresh the cached ||c_i||^2 buffer so the Euclidean retrieval
        # path stays consistent with the codebook. Allocate fresh when
        # the row count changed.
        if "_b_norms_sq" in self._buffers:
            self._buffers["_b_norms_sq"] = (param.data ** 2).sum(dim=-1)
        if "active_mask" in self._buffers:
            old = self._buffers["active_mask"]
            if (old.ndim != 1
                    or int(old.shape[0]) != int(param.shape[0])
                    or old.device != param.device):
                old_n = int(old.numel())
                old_active = int(getattr(
                    self, "_active_rows_count", old_n))
                resized = torch.zeros(
                    int(param.shape[0]), dtype=torch.bool,
                    device=param.device)
                # Preserve legacy physical-growth semantics when no logical
                # active-prefix limit had been installed.  Once a prefix is
                # limited, newly added physical rows remain inactive until an
                # explicit set_active_rows call.
                self._buffers["active_mask"] = resized
                new_active = (
                    int(param.shape[0])
                    if old_active == old_n
                    else min(old_active, int(param.shape[0])))
                self.set_active_rows(new_active)

    def bind_external_codebook(self, storage):
        """Use owner-registered codebook storage without registering it again.

        A standalone VectorQuantize owns ``_codebook``. When embedded in a
        ``Spaces.Codebook``, the parent Basis is the structural owner and VQ
        is only an operational client. Both cases expose the same ``codebook``
        property to the quantization kernels.  Ordinary VQ keeps a Parameter;
        the contextual ConceptualSpace dictionary may bind a persistent buffer
        only when EMA mutation has been disabled.
        """
        if not isinstance(storage, torch.Tensor) or storage.ndim != 2:
            raise TypeError("external codebook must be a 2-D tensor")
        if (not isinstance(storage, nn.Parameter)
                and bool(getattr(self, "ema_state_enabled", True))):
            raise TypeError(
                "external non-Parameter codebook requires EMA updates "
                "to be disabled")
        self._parameters.pop("_codebook", None)
        object.__setattr__(self, "_external_codebook", storage)
        self.codebook_size = int(storage.shape[0])
        self._sync_ema_buffers()

    def _require_ema_state(self, operation):
        """Fail loudly when an EMA-only operation reaches a compact VQ."""
        if not self.ema_state_enabled:
            raise RuntimeError(
                f"VectorQuantize.{operation} requires EMA state, but this "
                "indexed-only codebook was constructed with "
                "allocate_ema_state=False")

    def _sync_ema_buffers(self):
        """Repair EMA buffers when they drift from the live codebook shape.

        Training can reassign the codebook Parameter after construction
        (for example when resizing or reloading weights). The EMA buffers
        must stay row-aligned with that Parameter or the dead-code refresh
        path can end up indexing the wrong rows.
        """
        codebook = self.codebook
        V, D = int(codebook.shape[0]), int(codebook.shape[1])
        if self.ema_state_enabled:
            cluster_size = self.cluster_size
            if (
                cluster_size.ndim != 1
                or int(cluster_size.shape[0]) != V
                or cluster_size.device != codebook.device
            ):
                dtype = (cluster_size.dtype
                         if cluster_size.is_floating_point()
                         else torch.float32)
                self._buffers["cluster_size"] = torch.ones(
                    V, device=codebook.device, dtype=dtype
                )
            embed_avg = self.embed_avg
            if (
                embed_avg.ndim != 2
                or tuple(embed_avg.shape) != (V, D)
                or embed_avg.device != codebook.device
            ):
                dtype = (embed_avg.dtype
                         if embed_avg.is_floating_point()
                         else codebook.dtype)
                self._buffers["embed_avg"] = (
                    codebook.detach().to(dtype=dtype).clone())
        elif "cluster_size" in self._buffers or "embed_avg" in self._buffers:
            raise RuntimeError(
                "VectorQuantize compact EMA contract drifted: an EMA buffer "
                "was installed after allocate_ema_state=False")
        b_norms_sq = self._b_norms_sq
        if (
            b_norms_sq.ndim != 1
            or int(b_norms_sq.shape[0]) != V
            or b_norms_sq.device != codebook.device
        ):
            self._buffers["_b_norms_sq"] = (
                codebook.detach() ** 2
            ).sum(dim=-1)
        active_mask = self.active_mask
        if (
            active_mask.ndim != 1
            or int(active_mask.shape[0]) != V
            or active_mask.device != codebook.device
        ):
            raise RuntimeError(
                "VectorQuantize active mask drifted from its physical "
                "codebook; rebuild/rebind the module before forward: "
                f"mask={tuple(active_mask.shape)} on {active_mask.device}, "
                f"codebook={tuple(codebook.shape)} on {codebook.device}")

    @torch.no_grad()
    def set_active_rows(self, n):
        """Activate exactly the prefix ``[0, n)`` of the physical table.

        This is a value-only mutation of the persistent bool mask.  It never
        resizes or replaces the codebook Parameter, EMA buffers, or the mask
        itself, which keeps optimizer ownership and every physical tensor
        shape stable.  Compiled VQ code specializes once for a newly activated
        prefix width.  At least one row must remain active because nearest-neighbour
        selection has no meaningful result for an empty dictionary.
        """
        n = int(n)
        V = int(self.codebook.shape[0])
        if n < 1 or n > V:
            raise ValueError(
                f"VectorQuantize.set_active_rows requires 1 <= n <= {V}; "
                f"got {n}")
        mask = self.active_mask
        if mask.ndim != 1 or int(mask.shape[0]) != V:
            raise RuntimeError(
                "VectorQuantize active-mask shape drift: "
                f"mask={tuple(mask.shape)}, codebook={tuple(self.codebook.shape)}")
        mask.zero_()
        mask[:n].fill_(True)
        self._active_rows_count = n
        return self

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Load active occupancy while accepting pre-mask checkpoints."""
        if not self.ema_state_enabled:
            # A pre-compact checkpoint may carry these two derived EMA
            # tensors.  They are not authoritative for an indexed-only,
            # optimizer-trained codebook; consume them without allocating a
            # destination so strict checkpoint restore remains possible.
            state_dict.pop(prefix + "cluster_size", None)
            state_dict.pop(prefix + "embed_avg", None)
        mask_key = prefix + "active_mask"
        if mask_key not in state_dict:
            # Preserve the occupancy configured on the newly constructed
            # module.  The default remains all-active for legacy standalone
            # VQs, while a model migrating an old smaller checkpoint into a
            # larger fixed-capacity table can configure the loaded-row prefix
            # before load without exposing the random reserve.  Supplying the
            # value here also lets strict=True loads succeed.
            state_dict[mask_key] = self.active_mask.detach().clone()
        incoming = state_dict[mask_key]
        active_count = None
        if not torch.is_tensor(incoming):
            error_msgs.append(
                f"{mask_key} must be a bool tensor, got "
                f"{type(incoming).__name__}")
        elif incoming.dtype != torch.bool:
            error_msgs.append(
                f"{mask_key} must have dtype bool, got {incoming.dtype}")
        elif tuple(incoming.shape) != tuple(self.active_mask.shape):
            # Let nn.Module's ordinary size-mismatch diagnostic report the
            # exact source/destination shapes too.
            error_msgs.append(
                f"{mask_key} must match physical codebook capacity "
                f"{tuple(self.active_mask.shape)}, got "
                f"{tuple(incoming.shape)}")
        else:
            # This is a checkpoint boundary, not forward: one deliberate host
            # copy validates the canonical contiguous-prefix representation
            # and seeds the cached Python specialization boundary.
            values = incoming.detach().to(device="cpu").tolist()
            seen_inactive = False
            prefix_ok = True
            count = 0
            for value in values:
                if bool(value):
                    if seen_inactive:
                        prefix_ok = False
                        break
                    count += 1
                else:
                    seen_inactive = True
            if count < 1:
                prefix_ok = False
            if not prefix_ok:
                error_msgs.append(
                    f"{mask_key} must contain one non-empty active prefix "
                    "followed only by inactive rows")
            else:
                active_count = int(count)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if active_count is not None:
            self._active_rows_count = active_count

    @staticmethod
    def _rotate_to(src, tgt):
        """Rotation-trick STE from arXiv:2410.06424 -- forwards ``tgt`` but
        rotates the upstream gradient from ``tgt``'s direction back to
        ``src``'s direction and rescales by ``||tgt|| / ||src||`` so
        magnitude is preserved. Mirrors ``vector_quantize_pytorch``'s
        ``rotate_to`` / ``efficient_rotation_trick_transform``.
        """
        eps = 1e-8
        orig_shape = src.shape
        e = src.reshape(-1, src.shape[-1])
        q = tgt.reshape(-1, tgt.shape[-1])
        norm_e = e.norm(dim=-1, keepdim=True).clamp(min=eps)
        norm_q = q.norm(dim=-1, keepdim=True).clamp(min=eps)
        e_hat = e / norm_e
        q_hat = q / norm_q
        w = e_hat + q_hat
        w = w / w.norm(dim=-1, keepdim=True).clamp(min=eps)
        w = w.detach()
        e_dot_w = (e * w).sum(dim=-1, keepdim=True)
        e_dot_u = (e * e_hat.detach()).sum(dim=-1, keepdim=True)
        out = e - 2.0 * e_dot_w * w + 2.0 * e_dot_u * q_hat.detach()
        scale = (norm_q / norm_e).detach()
        return (out * scale).reshape(orig_shape)

    # Default byte budget for one VQ distance/similarity tile.  Keep this
    # substantially below the bounded worker cap: allocator caching can hold
    # the preceding matmul tile while the next one is prepared.  Small VQs
    # (V < 64K) never trigger chunking on first call.  Override per-instance
    # via ``vq._vq_chunk_rows``.
    _VQ_CHUNK_TARGET_BYTES = 512 * (1 << 20)  # 512 MiB

    def forward(self, x, return_all_codes=False, freeze_codebook=False, **kwargs):
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        original_shape = x.shape
        flat = x.reshape(-1, original_shape[-1])
        codebook = self.codebook
        N = flat.shape[0]
        physical_V = int(codebook.shape[0])
        V = int(self._active_rows_count)
        D = codebook.shape[1]
        active_mask = self.active_mask
        if (active_mask.ndim != 1
                or int(active_mask.shape[0]) != physical_V):
            raise RuntimeError(
                "VectorQuantize active-mask shape drift before selection: "
                f"mask={tuple(active_mask.shape)}, "
                f"codebook={tuple(codebook.shape)}")
        if active_mask.device != codebook.device:
            raise RuntimeError(
                "VectorQuantize active mask and codebook are on different "
                f"devices: mask={active_mask.device}, "
                f"codebook={codebook.device}")
        if V < 1 or V > physical_V:
            raise RuntimeError(
                "VectorQuantize cached active-row boundary is invalid: "
                f"active={V}, physical={physical_V}")
        # ``V`` is a Python specialization boundary. This slice is a view of
        # the fixed Parameter, so physical identity/shape stays unchanged
        # while dense retrieval and its temporaries scale with active rows.
        codebook_active = codebook[:V]
        gib = (N * V * 4) / (1024 ** 3)  # float32 bytes -> GiB

        # Chunk over rows of `flat`.  The [chunk, V] intermediate
        # (cdist or matmul) is the dominant allocation; the EMA path
        # below avoids the [N, V] one_hot entirely via bincount +
        # index_add_, so chunk size is bounded only by this matrix.
        chunk = self._vq_chunk_rows
        if chunk is None:
            max_pairs = self._VQ_CHUNK_TARGET_BYTES // 4  # float32 bytes
            chunk = max(1, max_pairs // max(V, 1))
        chunk = min(chunk, N) if N > 0 else 1

        # Intent-priming selection boost (GrammarOpsPass §5; author
        # 2026-06-11). An installed ``selection_boost_fn`` returns
        # boost-above-unity row weights ``[V]`` (or None = identity),
        # produced from the single current intent's graded similarity
        # against this tower's rows. The boost enters the row selection
        # as an additive LOG-boost on the scores — sign-safe in both
        # score modes, monotone in the boost, with 1.0 the exact
        # multiplicative identity. Byte-identical when no producer is
        # installed (or it returns None): primed RECOGNITION is a
        # multiplicative factor on the soft selection, never a guard.
        log_boost = None
        boost_fn = getattr(self, 'selection_boost_fn', None)
        if boost_fn is not None:
            boosts = boost_fn(V, flat.device)
            if boosts is not None:
                if tuple(boosts.shape) != (V,):
                    raise RuntimeError(
                        "VectorQuantize selection boost must be [A]: "
                        f"got {tuple(boosts.shape)} for active rows A={V}")
                log_boost = torch.log(
                    boosts.to(dtype=flat.dtype, device=flat.device)
                    .clamp_min(1e-12))

        # ``indices`` is the argmin/argmax of distances; the gather that
        # follows (codebook[indices]) carries no gradient back through the
        # selection, so the entire indices computation can run under
        # ``no_grad`` to skip saving cdist/matmul intermediates for the
        # backward pass.  EMA update has its own ``no_grad`` block below.
        try:
            with torch.no_grad():
                if self.use_cosine_sim:
                    # Dot-product mode: codebook is unit-norm (maintained by
                    # the EMA path below), so ``argmax_i (flat . codebook_i)``
                    # equals ``argmax_i cos(flat, codebook_i)`` -- the per-row
                    # ``||flat||`` is a positive constant across i and
                    # cancels out of the ranking. Skipping the input
                    # normalization preserves the input magnitude (the
                    # belief-certainty signal in ConceptualSpace) end-to-end
                    # and saves an O(N*D) normalize op per chunk.
                    if N <= chunk:
                        scores = flat @ codebook_active.T
                        if log_boost is not None:
                            scores = scores + log_boost
                        indices = scores.argmax(dim=-1)
                    else:
                        parts = []
                        for s in range(0, N, chunk):
                            scores = flat[s:s+chunk] @ codebook_active.T
                            if log_boost is not None:
                                scores = scores + log_boost
                            parts.append(scores.argmax(dim=-1))
                        indices = torch.cat(parts, dim=0)
                else:
                    # Euclidean mode via the matmul / cached-norm trick:
                    #   ||x - c_i||^2 = ||x||^2 + ||c_i||^2 - 2 (x . c_i)
                    # ||x||^2 is a constant across i, so it drops from
                    # argmin. After negation:
                    #   argmin_i ||x - c_i||^2
                    #     = argmax_i (x . c_i - 0.5 ||c_i||^2)
                    # ``self._b_norms_sq`` (refreshed in the codebook
                    # setter and after every EMA update) is ``[V]``;
                    # ``flat @ codebook.T`` is ``[chunk, V]``. Same
                    # FLOPs as cdist's mm-trick path, skips sqrt and
                    # the per-row ||x||^2 add, and gives Inductor a
                    # cleaner graph (no autograd plumbing for cdist).
                    half_b_norms_sq = (
                        0.5 * self._b_norms_sq[:V]).to(flat.dtype)
                    if N <= chunk:
                        scores = flat @ codebook_active.T
                        scores = scores - half_b_norms_sq
                        if log_boost is not None:
                            scores = scores + log_boost
                        indices = scores.argmax(dim=-1)
                    else:
                        parts = []
                        for s in range(0, N, chunk):
                            scores = flat[s:s+chunk] @ codebook_active.T
                            scores = scores - half_b_norms_sq
                            if log_boost is not None:
                                scores = scores + log_boost
                            parts.append(scores.argmax(dim=-1))
                        indices = torch.cat(parts, dim=0)
        except RuntimeError as e:
            owner = self.name or "<unnamed VQ>"
            raise RuntimeError(
                f"VectorQuantize[{owner}]: distance matrix allocation "
                f"failed even after chunking. flat={tuple(flat.shape)}, "
                f"active_codebook={tuple(codebook_active.shape)} "
                f"(physical rows={physical_V}), chunk={chunk}, "
                f"pairwise matrix = [{N}, {V}] float32 = {gib:.2f} GiB. "
                f"Reduce {owner}.nVectors, reduce batchSize, or set "
                f"vq._vq_chunk_rows to a smaller value. Original error: {e}"
            ) from e
        quantized_raw = codebook_active[indices].reshape(original_shape)
        commit_loss = self.commitment_weight * F.mse_loss(
            x, quantized_raw.detach()
        )

        # EMA codebook update + dead-code replacement. Without these the
        # codebook gets no gradient (commit_loss detaches the quantized
        # side and STE is a no-op for the codes) so codes never track the
        # data distribution. Mirrors ``EuclideanCodebook.update_ema`` and
        # ``expire_codes_`` in vector_quantize_pytorch.
        #
        # ``learnable_codebook`` (Phase 1A.1) suppresses this in-call
        # Parameter mutation entirely -- the exact same gate as
        # ``freeze_codebook`` -- because in that mode the codebook is
        # trained by the downstream task-loss gradient (via the
        # codebook-attached STE below) in the eager ``optimizer.step``,
        # not by an in-forward EMA write. This is what makes ``forward``
        # idempotent for the perceptual codebook.
        if (self.training and not freeze_codebook
                and not self.learnable_codebook and self.ema_update):
            self._require_ema_state("forward EMA update")
            with torch.no_grad():
                self._sync_ema_buffers()
                flat_f = flat.float()
                # Equivalent to ``one_hot(indices, V).t() @ flat_f`` but
                # without ever allocating the [N, V] one-hot tensor: at
                # body-scale microbatch (N in the millions) that matrix
                # alone passes the GPU per-buffer cap.
                #
                # ``torch.bincount`` has a data-dependent output shape
                # (``max(minlength, indices.max()+1)``) so dynamo graph-
                # breaks on it ("Dynamic shape operator aten.bincount.
                # default"). ``indices`` is an argmax/argmin over the V
                # codebook rows, so every value is in ``[0, V)`` and
                # ``bincount(minlength=V)`` would always yield exactly
                # ``[V]``. A fixed ``[V]`` zeros + ``index_add_`` of a
                # ones source is the identical per-entry count with a
                # static output shape -- the same idiom ``embed_sum``
                # uses immediately below.
                embed_sum = torch.zeros(
                    V, D, device=flat_f.device, dtype=flat_f.dtype,
                )
                embed_sum.index_add_(0, indices, flat_f)
                cluster_size_batch = torch.zeros(
                    V, device=flat_f.device, dtype=flat_f.dtype,
                )
                cluster_size_batch.index_add_(
                    0, indices,
                    torch.ones_like(indices, dtype=flat_f.dtype),
                )
                cluster_active = self.cluster_size[:V]
                embed_active = self.embed_avg[:V]
                # Reference-partitioned update law (GrammarOpsPass §6d).
                # ``V`` here is logical A, not physical capacity. A producer
                # that still returns the physical-width legacy mask is
                # accepted and sliced, easing migration of installed laws.
                allowed = None
                mask_fn = getattr(self, 'update_mask_fn', None)
                if mask_fn is not None:
                    partition = mask_fn(V, flat_f.device)
                    if partition is not None:
                        partition = partition.to(
                            device=self.cluster_size.device,
                            dtype=torch.bool)
                        if tuple(partition.shape) == (physical_V,):
                            partition = partition[:V]
                        elif tuple(partition.shape) != (V,):
                            raise RuntimeError(
                                "VectorQuantize update mask must be [A] (or "
                                "legacy [physical_V]): "
                                f"got {tuple(partition.shape)}, A={V}, "
                                f"physical_V={physical_V}")
                        allowed = partition
                if allowed is None:
                    # Preserve the original all-active/no-partition arithmetic
                    # exactly, merely on the active prefix view.
                    cluster_active.mul_(self.decay).add_(
                        cluster_size_batch.to(cluster_active.dtype),
                        alpha=1.0 - self.decay,
                    )
                    embed_active.mul_(self.decay).add_(
                        embed_sum.to(embed_active.dtype),
                        alpha=1.0 - self.decay,
                    )
                else:
                    allow_f = allowed.to(cluster_active.dtype)
                    decay_vec = self.decay * allow_f + (1.0 - allow_f)
                    cluster_active.mul_(decay_vec).add_(
                        cluster_size_batch.to(cluster_active.dtype) * allow_f,
                        alpha=1.0 - self.decay,
                    )
                    embed_active.mul_(decay_vec.unsqueeze(-1)).add_(
                        embed_sum.to(embed_active.dtype)
                        * allow_f.unsqueeze(-1),
                        alpha=1.0 - self.decay,
                    )
                n = cluster_active.sum()
                cs_smooth = (
                    (cluster_active + self.eps)
                    / (n + V * self.eps)
                    * n
                )
                new_embed = embed_active / cs_smooth.unsqueeze(-1)
                if self.use_cosine_sim:
                    new_embed = F.normalize(new_embed, dim=-1)
                if allowed is not None:
                    # §6d: partition-frozen active rows remain bit exact.
                    new_embed = torch.where(
                        allowed.unsqueeze(-1),
                        new_embed.to(codebook_active.dtype),
                        codebook_active,
                    )
                codebook_active.copy_(new_embed.to(codebook_active.dtype))
                # Refresh the cached ||c_i||^2 so the Euclidean retrieval
                # path on the next forward sees the updated codebook. In
                # cosine mode every row is unit-norm by construction, so
                # we still write 1.0 here -- harmless for the dot-product
                # path (which doesn't read this buffer) and keeps the
                # invariant true if useDotProduct is later toggled off.
                self._b_norms_sq[:V].copy_(
                    (codebook_active.detach() ** 2).sum(dim=-1)
                )
                if self.codebook_retire and self.threshold_ema_dead_code > 0:
                    expired = (
                        cluster_active < self.threshold_ema_dead_code
                    ).reshape(-1)
                    if allowed is not None:
                        # Reference-frozen rows never expire or get revived.
                        expired = expired & allowed
                    if int(expired.numel()) != V:
                        raise RuntimeError(
                            "VectorQuantize EMA state corrupt: "
                            f"expired mask has {int(expired.numel())} rows "
                            f"for codebook size {V}"
                        )
                    expired_idx = torch.nonzero(
                        expired, as_tuple=False
                    ).flatten()
                    if int(expired_idx.numel()) > 0:
                        n_expired = int(expired_idx.numel())
                        sample_idx = torch.randint(
                            0, flat.shape[0], (n_expired,), device=flat.device,
                        )
                        sampled = flat[sample_idx].to(codebook_active.dtype)
                        if self.use_cosine_sim:
                            sampled = F.normalize(sampled, dim=-1)
                        codebook_active.index_copy_(0, expired_idx, sampled)
                        thr = float(self.threshold_ema_dead_code)
                        cluster_active.index_fill_(0, expired_idx, thr)
                        embed_active.index_copy_(
                            0,
                            expired_idx,
                            sampled.to(self.embed_avg.dtype) * thr,
                        )

        # Gradient estimator for the quantized output: rotation trick when
        # requested and the input carries gradient, otherwise STE.
        #
        # Two STE forms, identical in FORWARD VALUE (both equal
        # ``quantized_raw``) and identical in the encoder gradient
        # (``d/dx = identity``); they differ only in whether the
        # codebook ``nn.Parameter`` receives gradient:
        #
        #   * vanilla (EMA codebooks): ``x + (quantized_raw - x).detach()``
        #     -- ``quantized_raw`` is detached, so the codebook gets NO
        #     gradient from this output (it is trained by the EMA write
        #     above instead).
        #   * learnable (Phase 1A.1, perceptual codebook):
        #     ``quantized_raw + (x - x.detach())`` -- ``quantized_raw``
        #     stays attached, so the downstream task-loss gradient flows
        #     into the selected codebook rows. With EMA suppressed this
        #     is the ONLY codebook training signal; it lands in the eager
        #     ``optimizer.step`` (outside the traced forward), so the
        #     forward performs no in-call persistent mutation.
        if self.rotation_trick and self.training and x.requires_grad:
            quantized = self._rotate_to(x, quantized_raw)
        elif self.learnable_codebook:
            quantized = quantized_raw + (x - x.detach())
        else:
            quantized = quantized_raw.detach() + (x - x.detach())
        indices = indices.reshape(original_shape[:-1])
        if return_all_codes:
            return quantized, indices, commit_loss, quantized.unsqueeze(0)
        return quantized, indices, commit_loss

    @torch.no_grad()
    def grow_on_novelty(self, x, eps, free_threshold=None):
        """ε-growing codebook: insert novel inputs into dead slots.

        Two-phase logic:

          1. **Dead-slot detection.** A slot is considered "dead"
             (available for re-use) when its EMA ``cluster_size``
             falls below ``free_threshold``.  Default threshold is
             ``self.threshold_ema_dead_code`` if that's > 0, otherwise
             a small fraction of the codebook's initial unit
             ``cluster_size`` (``0.5``) so EMA-decayed never-assigned
             slots count as dead after a few batches.

          2. **Novelty test.** For each row of the flattened encoder
             output ``x``, compute the min-distance to the **live**
             entries (cluster_size > threshold).  Rows whose min-
             distance exceeds ``eps`` are "novel" and get inserted
             into the available dead slots, seeding
             ``cluster_size``/``embed_avg`` so subsequent EMA blends
             pull toward the inserted point.

        Returns the count of inserted slots.  Idempotent when every
        novel row already maps within ``eps`` of a live entry.
        No-op when ``eps <= 0`` or the layer is in eval mode.
        """
        if eps <= 0.0 or not self.training:
            return 0
        self._require_ema_state("grow_on_novelty")
        if free_threshold is None:
            free_threshold = (float(self.threshold_ema_dead_code)
                              if self.threshold_ema_dead_code > 0
                              else 0.5)
        flat = x.reshape(-1, x.shape[-1])
        if self.use_cosine_sim:
            flat = F.normalize(flat, dim=-1)
        A = int(self._active_rows_count)
        physical_V = int(self.cluster_size.shape[0])
        if A < 1 or A > physical_V:
            raise RuntimeError(
                "VectorQuantize.grow_on_novelty cached active-row boundary "
                f"is invalid: active={A}, physical={physical_V}")
        cluster_active = self.cluster_size[:A]
        codebook_active = self.codebook[:A]
        embed_active = self.embed_avg[:A]
        live_mask = (cluster_active > free_threshold).reshape(-1)
        free_idx = torch.nonzero(
            ~live_mask, as_tuple=False).flatten()
        if int(free_idx.numel()) == 0:
            return 0
        live_idx = torch.nonzero(
            live_mask, as_tuple=False).flatten()
        seed_val = max(1.0, float(self.threshold_ema_dead_code))
        if int(live_idx.numel()) == 0:
            # No live entries yet -- seed the first n free slots with
            # the leading rows of x.  Mirrors the dead-code retire's
            # cold-start path.
            n_seed = min(int(free_idx.numel()), int(flat.shape[0]))
            target = free_idx[:n_seed]
            sampled = flat[:n_seed].to(codebook_active.dtype)
            codebook_active.index_copy_(0, target, sampled)
            cluster_active.index_fill_(0, target, seed_val)
            embed_active.index_copy_(
                0, target,
                sampled.to(embed_active.dtype) * seed_val)
            return n_seed
        live_codes = codebook_active.index_select(0, live_idx)
        if self.use_cosine_sim:
            live_codes = F.normalize(live_codes, dim=-1)
        # Pairwise squared L2; min over codes per row.
        x_sq = (flat * flat).sum(dim=-1, keepdim=True)
        c_sq = (live_codes * live_codes).sum(dim=-1, keepdim=True).T
        dots = flat @ live_codes.T
        dists_sq = (x_sq - 2 * dots + c_sq).clamp(min=0.0)
        min_dist = dists_sq.min(dim=-1).values.sqrt()
        novel_mask = min_dist > float(eps)
        novel_rows = torch.nonzero(
            novel_mask, as_tuple=False).flatten()
        if int(novel_rows.numel()) == 0:
            return 0
        n_insert = min(int(novel_rows.numel()),
                       int(free_idx.numel()))
        sampled = flat[novel_rows[:n_insert]].to(
            codebook_active.dtype)
        target = free_idx[:n_insert]
        codebook_active.index_copy_(0, target, sampled)
        cluster_active.index_fill_(0, target, seed_val)
        embed_active.index_copy_(
            0, target, sampled.to(embed_active.dtype) * seed_val)
        return n_insert


def test():
    """Self-test; verifies the round-trip / invariant."""
    torch.autograd.set_detect_anomaly(True)

    TruthLayer.test()
    LinearLayer.test()


    InvertibleLinearLayer.test()

    SigmaLayer.test()
    PiLayer.test()


def main():
    """Main.

    See class docstring for the operation contract.
    """
    try:
        test()
    except ImportError as exc:
        raise SystemExit(str(exc)) from exc


# =====================================================================
# Ops-as-Layer-container (2026-05-02 consolidation pass).
#
# Per the user's design intent: Ops should not own grammar operations
# itself; it should delegate to GrammarLayer instances. Each
# `Ops.<grammar_op>` is now an `_OpHandle` whose:
#   * direct call ``Ops.<op>(args, **kwargs)`` routes to the math
#     kernel (renamed to `Ops._<op>_kernel`) -- preserves backward
#     compat for callers passing `monotonic=` / `mode=` / `kind=`
#     flags.
#   * `.forward(...)` / `.reverse(...)` / `.compose(...)` /
#     `.generate(...)` route through the corresponding GrammarLayer
#     subclass (Language.NotLayer, ConjunctionLayer, etc.). These satisfy the
#     "every Layer has forward and reverse" contract and are the
#     surfaces SyntacticLayer / Chart use.
# =====================================================================
class _OpHandle:
    """Container that exposes both the legacy kernel signature
    (callable; takes flags) AND the GrammarLayer interface
    (forward/reverse/compose/generate)."""

    def __init__(self, kernel, layer):
        """Initialize _OpHandle; allocate state for the class contract.

        See class docstring for invariants.
        """
        self._kernel = kernel
        self._layer = layer

    def __call__(self, *args, **kwargs):
        """Invoke this callable."""
        return self._kernel(*args, **kwargs)

    def forward(self, *args, **kwargs):
        """Forward pass.

        See class docstring for the operation this layer applies.
        """
        return self._layer.forward(*args, **kwargs)

    def reverse(self, *args, **kwargs):
        """Reverse pass; inverse of ``forward``.

        See class docstring for the inversion contract.
        """
        return self._layer.reverse(*args, **kwargs)

    def compose(self, *args, **kwargs):
        """Compose the input via this layer's parse contract."""
        return self._layer.compose(*args, **kwargs)

    def generate(self, *args, **kwargs):
        """Drive the reverse / generation pass."""
        return self._layer.generate(*args, **kwargs)

    @property
    def rule_name(self):
        return self._layer.rule_name

    @property
    def arity(self):
        return self._layer.arity

    @property
    def invertible(self):
        return self._layer.invertible

    @property
    def lossy(self):
        return self._layer.lossy

    @property
    def layer(self):
        """The wrapped GrammarLayer instance (singleton)."""
        return self._layer


def _bind_ops_singletons():
    """Bind `Ops.<grammar_op>` to `_OpHandle` instances so the same
    name resolves either to the legacy kernel (via __call__) or the
    GrammarLayer surface (via .forward / .reverse / .compose /
    .generate).

    Called once at module load. Each `_OpHandle`'s kernel is captured
    BEFORE rebinding, so internal `Ops._<op>_kernel(...)` self-references
    inside Ops static methods continue to route directly to the kernel.
    """
    # Map: legacy op name -> (kernel staticmethod, GrammarLayer subclass).
    # ``absorb`` was retired 2026-05-04 -- the marker lives on
    # ``GrammarLayer.absorb`` (base class) so no kernel/class binding.
    #
    # Post-2026-05-29 grammar-file-refactor (\xa75): the negation / non /
    # conjunction / disjunction / lift / lower / part bindings now live
    # in Language.py because those layer classes moved there. The
    # ``equal`` binding stays here because EqualLayer stays here.
    bindings = (
        ('equal',       Ops._equal_kernel,       EqualLayer),
    )
    for name, kernel, cls in bindings:
        try:
            inst = cls()
        except TypeError:
            continue
        setattr(Ops, name, _OpHandle(kernel, inst))


_bind_ops_singletons()


# Self-test: run the LogicNet smoke test when executed as a script.
if __name__ == "__main__":
    main()


# Backward-compat: grammar rule operator classes have been moved
# to Language.py. Provide module-level lazy attribute lookup so old
# `from Layers import IntersectionLayer` (and similar) continue to
# work. GRAMMAR_LAYER_CLASSES is delegated the same way. See
# doc/plans/2026-05-29-grammar-file-refactor.md §5.
_MOVED_TO_LANGUAGE = frozenset({
    'NonLayer',
    'IntersectionLayer',
    'UnionLayer',
    'ChunkLayer',
    'SumLayer',
    'ProductLayer',
    'ChangeLayer',
    'VerbLayer',
    'ModifierLayer',
    'LowerLayer',
    'ConjunctionLayer',
    'DisjunctionLayer',
    'IsEqualLayer',
    'PartLayer',
    'GRAMMAR_LAYER_CLASSES',
})

_SIGMA_PI4_EXPORTS = frozenset({
    'GivensButterflyOrthogonal',
    'OrthogonalSVDLinear',
    'Pi4',
    'SequentialHouseholder',
    'Sigma4',
    'SigmaPi4Layer',
    'SigmaPi4Stack',
    'SparsePi4',
    'SparseSigma4',
    'cgls_solve_free',
    'householder_masked_pcg',
    'unit_apply_t',
})

@torch.no_grad()
def demote_check(sparse_layers=(), *, min_abs_weight: float = 1e-3):
    """Run dormant sparse-entry demotion across ``sparse_layers`` that support it."""
    removed = {}
    for idx, layer in enumerate(sparse_layers):
        demote = getattr(layer, 'demote_rows', None)
        if callable(demote):
            removed[idx] = int(demote(min_abs_weight=min_abs_weight))
    return removed


def __getattr__(name):
    if name in _MOVED_TO_LANGUAGE:
        import Language
        return getattr(Language, name)
    if name in _SIGMA_PI4_EXPORTS:
        import SigmaPi4
        return getattr(SigmaPi4, name)
    raise AttributeError(
        f"module 'Layers' has no attribute {name!r}")
