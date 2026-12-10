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


def _fit_field_target(target: torch.Tensor, source_dim: int) -> torch.Tensor:
    if target.ndim >= 2 and target.shape[-1] == 2:
        # Collapse [..., V, 2] net lanes into [..., V] before comparing/projecting
        return (target[..., 0] - target[..., 1]).detach()
    return target.detach()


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


def remember_to_ltm(
    ltm_store: Any,
    idea_intension: torch.Tensor,
    conceptual_field: torch.Tensor,
    *,
    state_code: Optional[torch.Tensor] = None,
    prior_ideas: Optional[torch.Tensor] = None,
    prior_valid: Optional[torch.Tensor] = None,
    trust: float = 1.0,
    symbol_decoder: Optional[Callable[[torch.Tensor], torch.Tensor] | torch.Tensor] = None,
    referent: Optional[tuple[str, int]] = None,
    order: int = -1,
    source_event_id: Optional[Any] = None,
    evidence: Optional[torch.Tensor] = None,
    dedup_state: bool = True,
    gate: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Contribute a derived clause with its ``attend()``-stamped ``.state`` to LTM.

    ``remember_to_ltm`` never invents or overwrites ``.state``: when a derivation's
    ``state_code`` is supplied, LTM stores the clause under that ``.state`` so
    multiple interpretations (e.g. ``S₁`` under α and ``S₂`` under β) form one
    joint-state complex WFF rather than pooling operands across readings. When
    ``prior_ideas`` from earlier ``remember()`` calls in the same sentence are
    supplied, reconstruction loss evaluates the cumulative ``S₁ AND S₂ ...`` WFF
    against ``conceptual_field``.
    """
    batched = idea_intension.ndim >= 2
    idea = idea_intension if batched else idea_intension.unsqueeze(0)
    field_target = _fit_field_target(conceptual_field, idea.shape[-1])
    if field_target.ndim == 1:
        field_target = field_target.unsqueeze(0)
    field_target = field_target.to(device=idea.device, dtype=idea.dtype)

    target_w = int(field_target.shape[-1])
    reconstructed = _decode_idea_field(idea, symbol_decoder)
    reconstructed_cmp = _align_width(reconstructed, target_w)
    if prior_ideas is not None and prior_ideas.ndim >= 3 and int(prior_ideas.shape[1]) > 0:
        B_p, K_p, D_p = prior_ideas.shape
        prior_dec = _align_width(
            _decode_idea_field(prior_ideas.to(device=idea.device, dtype=idea.dtype).reshape(B_p * K_p, D_p), symbol_decoder),
            target_w,
        ).reshape(B_p, K_p, target_w)
        if prior_valid is not None:
            v_mask = prior_valid.to(device=idea.device).bool()[:, :, None]
            prior_dec = torch.where(v_mask, prior_dec, 0.0)
        # Disjunctive / additive cover over positive components, keeping joint identity correlation
        reconstructed_cmp = reconstructed_cmp + prior_dec.sum(dim=1)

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
                sc_b = state_code[b] if state_code.ndim >= 2 else state_code
                sc = sc_b.detach()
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


@dataclass(frozen=True)
class ComplexWFF:
    """State-indexed collection of clause rows in LTM belonging to one sentence WFF."""

    rows: tuple[int, ...]
    states: torch.Tensor
    evidence: torch.Tensor


def _resolve_wff_rows(ltm_store: Any, rows=None, source_event_id=None) -> tuple[int, ...]:
    if rows is not None:
        return tuple(int(r) for r in rows)
    if source_event_id is not None and hasattr(ltm_store, "rows_for_source_event"):
        return tuple(int(r) for r in ltm_store.rows_for_source_event(source_event_id))
    return tuple(range(len(ltm_store)))


def measure_in_state(
    ltm_store: Any,
    query_state: torch.Tensor,
    *,
    rows=None,
    source_event_id=None,
    sharpness: float = 8.0,
) -> dict[str, Any]:
    """Condition on ``query_state`` ``(sought, avoided)`` and apply ``measure()`` within that state."""
    sel = _resolve_wff_rows(ltm_store, rows=rows, source_event_id=source_event_id)
    dev = ltm_store.slots.device
    dt = ltm_store.slots.dtype
    if not sel:
        empty = torch.zeros((0,), device=dev, dtype=dt)
        return {
            "rows": (),
            "weights": empty,
            "measured_evidence": torch.zeros((2,), device=dev, dtype=dt),
            "dominant_row": -1,
            "dominant_idea": torch.zeros((int(ltm_store.nDim),), device=dev, dtype=dt),
        }
    q = torch.as_tensor(query_state, device=dev, dtype=dt).reshape(-1)[:2]
    idx = torch.tensor(sel, device=dev, dtype=torch.long)
    state_bank = getattr(ltm_store, "_state_codes", None)
    if state_bank is not None and len(state_bank) > int(idx.max().item()):
        row_states = state_bank.index_select(0, idx).to(device=dev, dtype=dt)
    else:
        row_states = torch.zeros((len(sel), 2), device=dev, dtype=dt)
    dist2 = (row_states - q[None, :]).square().sum(dim=-1)
    weights = torch.exp(-float(sharpness) * dist2)
    weights = weights / weights.sum().clamp_min(1e-6)

    ev_bank = getattr(ltm_store, "row_evidence", None)
    if ev_bank is not None:
        ev = ev_bank.index_select(0, idx).to(device=dev, dtype=dt)
    else:
        ev = torch.stack(
            (torch.ones((len(sel),), device=dev, dtype=dt), torch.zeros((len(sel),), device=dev, dtype=dt)),
            dim=-1,
        )
    pooled_ev = (weights[:, None] * ev).sum(dim=0)
    # State-internal measure(): cancel shared conflicting evidence, keep stronger lane.
    shared = torch.minimum(pooled_ev[0], pooled_ev[1])
    measured_ev = torch.stack((pooled_ev[0] - shared, pooled_ev[1] - shared))

    weighted_net = weights * (ev[:, 0] - ev[:, 1]).abs().clamp_min(1e-6)
    best_i = int(weighted_net.argmax().item())
    dominant_row = sel[best_i]
    ideas = ltm_store.slots.index_select(0, idx).to(device=dev, dtype=dt)
    dominant_idea = ideas[best_i]
    return {
        "rows": sel,
        "weights": weights,
        "states": row_states,
        "measured_evidence": measured_ev,
        "dominant_row": dominant_row,
        "dominant_idea": dominant_idea,
    }


def query_across_states(
    ltm_store: Any,
    query_idea: torch.Tensor,
    *,
    rows=None,
    source_event_id=None,
    agreement_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a query across all `.state`-indexed clauses in a complex WFF."""
    sel = _resolve_wff_rows(ltm_store, rows=rows, source_event_id=source_event_id)
    dev = ltm_store.slots.device
    dt = ltm_store.slots.dtype
    if not sel:
        empty = torch.zeros((0,), device=dev, dtype=dt)
        return {
            "rows": (),
            "scores": empty,
            "agrees": False,
            "ambiguous": False,
            "max_score": 0.0,
            "min_score": 0.0,
        }
    idx = torch.tensor(sel, device=dev, dtype=torch.long)
    ideas = ltm_store.slots.index_select(0, idx).to(device=dev, dtype=dt)
    q = torch.as_tensor(query_idea, device=dev, dtype=dt).reshape(1, -1)
    q_fit = q[:, :ideas.shape[-1]] if q.shape[-1] >= ideas.shape[-1] else F.pad(q, (0, ideas.shape[-1] - q.shape[-1]))
    scores = F.cosine_similarity(ideas, q_fit.expand_as(ideas), dim=-1)
    max_s = float(scores.max().item())
    min_s = float(scores.min().item())
    agrees = bool((scores >= float(agreement_threshold)).all().item())
    ambiguous = bool((max_s >= float(agreement_threshold)) and (min_s < float(agreement_threshold)))
    state_bank = getattr(ltm_store, "_state_codes", None)
    states = (state_bank.index_select(0, idx).to(device=dev, dtype=dt)
              if state_bank is not None and len(state_bank) > int(idx.max().item())
              else torch.zeros((len(sel), 2), device=dev, dtype=dt))
    return {
        "rows": sel,
        "states": states,
        "scores": scores,
        "agrees": agrees,
        "ambiguous": ambiguous,
        "max_score": max_s,
        "min_score": min_s,
    }
