"""Visualization-valued operations (part/ask/relations) and direct LTM remember().

Implements Item 1.15 Value Operations and ``remember()``:
- Value operations (``part``, ``ask``, and relational queries) cast their
  logical result into perceptible space so cognition reads them like any other
  percept.
- ``visualize_part(a, b)`` implements ModelLoop Equation 2.1: parts of ``a``
  present in ``b`` take value ``1`` (for-lane ``intersection(a, b)``), parts
  of ``a`` absent from ``b`` take value ``0`` (against-lane ``(a - b)+``), and
  continuous parthood degree ``||V(a ∩ b)|| / ||V(a)||`` lies in ``[0, 1]``.
- ``remember_clause`` joins a remembered clause's decoded field into the row's
  cover of the open-attention field and returns the differentiable loss of
  that cover. The clause trees themselves are written at sentence close by
  ``Memory.Ideas.write_wff``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
from torch.nn import functional as F


def _positive_support(x: torch.Tensor) -> torch.Tensor:
    if x.ndim >= 2 and x.shape[-1] == 2:
        # Two-lane (for, against) evidence -> net non-negative support
        return (x[..., 0] - x[..., 1]).clamp_min(0.0)
    return x.clamp_min(0.0)


def visualize_part(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    visualizer: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """Cast ``part(a, b)`` into perceptible space and return Equation 2.1 proportion.

    Parts of ``a`` present in ``b`` take value ``1`` on the for-lane
    (``intersection(a, b)``); parts of ``a`` absent from ``b`` map to the
    against-lane (``(a - b)+``) and ``0`` in the normalized visualization.
    """
    b_t = b.to(device=a.device, dtype=a.dtype)
    sup_a = _positive_support(a)
    sup_b = _positive_support(b_t)

    present_part = torch.minimum(sup_a, sup_b)
    absent_part = (sup_a - sup_b).clamp_min(0.0)
    # Normalization relative to a's support: 1 where present in b, 0 elsewhere.
    denom_elem = sup_a.clamp_min(1e-6)
    visual_present = torch.where(sup_a > 1e-6, (present_part / denom_elem).clamp(0.0, 1.0), 0.0)
    lanes = torch.stack((present_part, absent_part), dim=-1)

    norm_a = sup_a.sum(dim=-1).clamp_min(1e-6)
    proportion = (present_part.sum(dim=-1) / norm_a).clamp(0.0, 1.0)
    proportion = torch.where(sup_a.sum(dim=-1) > 1e-6, proportion, 0.0)

    rendered = visualizer(visual_present) if visualizer is not None else visual_present
    return {
        "visual": rendered,
        "lanes": lanes,
        "present": present_part,
        "absent": absent_part,
        "proportion": proportion,
    }


def visualize_ask(
    conceptual_field: torch.Tensor,
    query_region: torch.Tensor,
    *,
    visualizer: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """Cast the truth-value readout of ``conceptual_field`` over ``query_region`` to percepts."""
    q = query_region.to(device=conceptual_field.device, dtype=conceptual_field.dtype)
    if conceptual_field.ndim >= 2 and conceptual_field.shape[-1] == 2:
        # [..., V, 2] conceptual evidence weighted by non-negative query region [..., V]
        weights = q.clamp_min(0.0)
        denom = weights.sum(dim=-1).clamp_min(1e-6)
        truth_for = (conceptual_field[..., 0] * weights).sum(dim=-1) / denom
        truth_against = (conceptual_field[..., 1] * weights).sum(dim=-1) / denom
        net = truth_for - truth_against
        visual_raw = conceptual_field * weights.unsqueeze(-1)
    else:
        q_norm = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        c_norm = conceptual_field / conceptual_field.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sim = (c_norm * q_norm).sum(dim=-1)
        truth_for = sim.clamp_min(0.0)
        truth_against = (-sim).clamp_min(0.0)
        net = sim
        visual_raw = net.unsqueeze(-1) * q_norm
    rendered = visualizer(visual_raw) if visualizer is not None else visual_raw
    return {
        "visual": rendered,
        "truth_for": truth_for,
        "truth_against": truth_against,
        "net": net,
    }


def visualize_relation(
    kind: str,
    a: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    *,
    visualizer: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """Cast a relational or existence operation cleanly into a perceptible visualization."""
    op = str(kind).strip().lower()
    if op == "part":
        if b is None:
            raise ValueError("visualize_relation('part') requires two operands")
        return visualize_part(a, b, visualizer=visualizer)
    if op == "whole":
        if b is None:
            raise ValueError("visualize_relation('whole') requires two operands")
        return visualize_part(b, a, visualizer=visualizer)

    b_t = a if b is None else b.to(device=a.device, dtype=a.dtype)
    sa = _positive_support(a)
    sb = _positive_support(b_t)
    if op in ("overlap", "connected", "intersection"):
        raw = torch.minimum(sa, sb)
    elif op in ("underlap", "union"):
        raw = torch.maximum(sa, sb)
    elif op == "equal":
        diff = (sa - sb).abs()
        raw = (torch.maximum(sa, sb) - diff).clamp_min(0.0)
    elif op == "exist":
        raw = sa
    else:
        raise ValueError(f"Unsupported value relation kind: {kind!r}")
    score = raw.sum(dim=-1) / torch.maximum(sa, sb).sum(dim=-1).clamp_min(1e-6)
    rendered = visualizer(raw) if visualizer is not None else raw
    return {"visual": rendered, "score": score.clamp(0.0, 1.0)}


def _decode_idea_field(
    idea: torch.Tensor,
    symbol_decoder: Optional[Callable[[torch.Tensor], torch.Tensor] | torch.Tensor],
) -> torch.Tensor:
    if callable(symbol_decoder):
        return symbol_decoder(idea)
    if torch.is_tensor(symbol_decoder):
        dec = symbol_decoder.to(device=idea.device, dtype=idea.dtype)
        if dec.shape[0] == idea.shape[-1]:
            return idea @ dec
        return idea @ dec.transpose(-1, -2)
    return idea


def _align_width(pred: torch.Tensor, target_w: int) -> torch.Tensor:
    pred_w = int(pred.shape[-1])
    if pred_w < target_w:
        return F.pad(pred, (0, target_w - pred_w))
    if pred_w > target_w:
        return pred[..., :target_w]
    return pred


def clause_field(
    idea: torch.Tensor,
    width: int,
    symbol_decoder: Optional[Callable[[torch.Tensor], torch.Tensor] | torch.Tensor] = None,
) -> torch.Tensor:
    """``D(S)``: the field a clause decodes to, ``[..., width, 2]``. The
    decoded value of each concept is evidence for it where positive and
    against it where negative, so a clause can light either lane."""
    decoded = _align_width(_decode_idea_field(idea, symbol_decoder), int(width))
    return torch.stack((decoded.relu(), (-decoded).relu()), dim=-1)


def cover_loss(cover: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    """``ℓ_k = mean((cover_k − F)²)`` for each row, ``[B]``. With no clause
    the cover is zero and this is ``ℓ_0``."""
    target = field.detach().to(device=cover.device, dtype=cover.dtype)
    return (cover - target).square().flatten(1).mean(dim=-1)


def residual_field(field: torch.Tensor, cover: torch.Tensor) -> torch.Tensor:
    """``max(F − cover_k, 0)``, lane by lane: what the WFF has not yet
    accounted for. It carries no gradient."""
    return (field - cover.to(device=field.device, dtype=field.dtype)).relu().detach()


def remember_clause(
    cover: torch.Tensor,
    root_idea: torch.Tensor,
    field: torch.Tensor,
    *,
    symbol_decoder: Optional[Callable[[torch.Tensor], torch.Tensor] | torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """One ``remember``: join a clause's decoded field into the row's cover.

    ``cover`` ``[B, V, 2]`` is the cover of the clauses already remembered
    (zero before the first), ``root_idea`` ``[B, D]`` the root of the new
    clause and ``field`` ``[B, V, 2]`` the open-attention field. The new cover
    is the greatest of the two, lane by lane, on the rows of ``gate`` and the
    old cover elsewhere. Returns the ``cover``, its ``loss`` ``[B]``
    (:func:`cover_loss`) and the ``residual`` (:func:`residual_field`). The
    cover is for the charge alone: it is never stored and never stands for
    the WFF.
    """
    decoded = clause_field(root_idea, int(cover.shape[-2]), symbol_decoder).to(cover.dtype)
    joined = torch.maximum(cover, decoded)
    if gate is not None:
        joined = torch.where(gate.reshape(-1, 1, 1).bool(), joined, cover)
    return {"cover": joined, "loss": cover_loss(joined, field), "residual": residual_field(field, joined)}
