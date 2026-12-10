"""Visualization-valued operations (part/ask/relations) and direct LTM remember().

Implements Item 1.15 Value Operations and ``remember()``:
- Value operations (``part``, ``ask``, and relational queries) cast their
  logical result into perceptible space so cognition reads them like any other
  percept.
- ``visualize_part(a, b)`` implements ModelLoop Equation 2.1: parts of ``a``
  present in ``b`` take value ``1`` (for-lane ``intersection(a, b)``), parts
  of ``a`` absent from ``b`` take value ``0`` (against-lane ``(a - b)+``), and
  continuous parthood degree ``||V(a ∩ b)|| / ||V(a)||`` lies in ``[0, 1]``.
- ``remember_to_ltm`` writes an intension ``M`` directly to ``LTM0`` tagged with
  the active ``.state`` / ``trust`` and returns a differentiable
  conceptual-field reconstruction loss measuring how faithfully the remembered
  idea recreates the live conceptual field.
"""

from __future__ import annotations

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


def _fit_field_target(target: torch.Tensor, source_dim: int) -> torch.Tensor:
    if target.ndim >= 2 and target.shape[-1] == 2:
        # Collapse [..., V, 2] net lanes into [..., V] before comparing/projecting
        return (target[..., 0] - target[..., 1]).detach()
    return target.detach()


def state_code_table(max_states: int, *, device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return ``[S, 2]`` ``StateEncoding`` quadrature coordinates for ``S`` states."""
    from Spaces import StateEncoding, state_ordinates

    S = max(1, int(max_states))
    coords = state_ordinates(S, device=device, dtype=dtype)
    return StateEncoding().encode(coords).to(device=device, dtype=dtype)


def remember_to_ltm(
    ltm_store: Any,
    idea_intension: torch.Tensor,
    conceptual_field: torch.Tensor,
    *,
    state_code: Optional[torch.Tensor] = None,
    trust: float = 1.0,
    symbol_decoder: Optional[Callable[[torch.Tensor], torch.Tensor] | torch.Tensor] = None,
    referent: Optional[tuple[str, int]] = None,
    order: int = -1,
    source_event_id: Optional[Any] = None,
    evidence: Optional[torch.Tensor] = None,
    dedup_state: bool = True,
    gate: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Write ``idea_intension`` directly to LTM and score conceptual-field reconstruction loss."""
    batched = idea_intension.ndim >= 2
    idea = idea_intension if batched else idea_intension.unsqueeze(0)
    field_target = _fit_field_target(conceptual_field, idea.shape[-1])
    if field_target.ndim == 1:
        field_target = field_target.unsqueeze(0)
    field_target = field_target.to(device=idea.device, dtype=idea.dtype)

    if callable(symbol_decoder):
        reconstructed = symbol_decoder(idea)
    elif torch.is_tensor(symbol_decoder):
        dec = symbol_decoder.to(device=idea.device, dtype=idea.dtype)
        if dec.shape[0] == idea.shape[-1]:
            reconstructed = idea @ dec
        else:
            reconstructed = idea @ dec.transpose(-1, -2)
    else:
        reconstructed = idea

    target_w = int(field_target.shape[-1])
    pred_w = int(reconstructed.shape[-1])
    if pred_w < target_w:
        reconstructed_cmp = F.pad(reconstructed, (0, target_w - pred_w))
    elif pred_w > target_w:
        reconstructed_cmp = reconstructed[..., :target_w]
    else:
        reconstructed_cmp = reconstructed

    per_item_mse = (reconstructed_cmp - field_target).square().mean(dim=-1)
    if gate is not None:
        g = gate.reshape(-1).to(device=idea.device, dtype=idea.dtype)
        reconstruction_loss = (per_item_mse * g).sum() / g.sum().clamp_min(1.0)
    else:
        reconstruction_loss = per_item_mse.mean()

    written_rows: list[int] = []
    if ltm_store is not None:
        B = int(idea.shape[0])
        gate_bool = None if gate is None else gate.reshape(-1).bool()
        ord_tensor = order if torch.is_tensor(order) else None
        for b in range(B):
            if gate_bool is not None and not bool(gate_bool[b]):
                continue
            sc = None
            if state_code is not None:
                sc = state_code[b] if state_code.ndim >= 2 else state_code
            ev_pair = None
            if evidence is not None:
                ev_b = evidence[b] if evidence.ndim >= 2 else evidence
                if float(ev_b.abs().sum()) > 0:
                    ev_pair = (float(ev_b[0].clamp(0.0, 1.0)), float(ev_b[1].clamp(0.0, 1.0)))
            ord_b = int(ord_tensor[b].item()) if ord_tensor is not None else int(order)
            ev_id = (source_event_id, b) if (isinstance(source_event_id, tuple) and B > 1 and not (len(source_event_id) == 2 and isinstance(source_event_id[1], int) and isinstance(source_event_id[0], tuple))) else source_event_id
            if len(ltm_store) + 2 > ltm_store.capacity or len(ltm_store) >= ltm_store.capacity:
                continue
            row = ltm_store.append_idea(
                idea[b].detach(),
                trust=float(trust),
                evidence=ev_pair,
                referent=referent,
                order=ord_b,
                state_code=sc,
                dedup_state=bool(dedup_state),
                source_event_id=ev_id,
            )
            if row is not None:
                written_rows.append(int(row))

    return {
        "rows": tuple(written_rows),
        "per_item_loss": per_item_mse,
        "reconstruction_loss": reconstruction_loss,
        "reconstructed_field": reconstructed_cmp,
    }
