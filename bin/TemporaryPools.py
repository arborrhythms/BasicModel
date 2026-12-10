"""Preallocated per-stream bind-link and refcount manager for temporary ``Sigma`` concepts.

Implements MTM's narrow binding role:
- ``bind()`` creates a temporary high-order ``Sigma`` concept over the bound
  identities in the tree and surfaces it in the reserved tail seats of
  :class:`CognitiveState`, while preserving immutable source ``.where``,
  ``.when``, ``.tick``, and occurrence references for time-ordered retrieval.
- Reference counting & scheduled deletion: creating or reusing a temporary
  ``Sigma`` bind increments ``sigma_refcount``; ``release_ref`` decrements it and
  marks ``sigma_scheduled_delete = True`` when the count reaches zero;
  ``sweep_deleted`` clears scheduled slots on inter-sentence close or before
  allocating a fresh slot.
- Per-stream isolation: all tensors are non-parameter runtime buffers with
  ``resize_streams()``, ``snapshot()``, ``restore()``, and ``reset()``.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn


def _as_vec(val: Any, length: int, *, device, dtype, fill: float = 0.0) -> torch.Tensor:
    if val is None:
        return torch.full((length,), fill, device=device, dtype=dtype)
    t = torch.as_tensor(val, device=device, dtype=dtype).reshape(-1)
    if t.numel() >= length:
        return t[:length]
    out = torch.full((length,), fill, device=device, dtype=dtype)
    out[:t.numel()] = t
    return out


class BindSymbolLinks(nn.Module):
    """Per-stream bind links, refcounts, and scheduled deletion over temporary ``Sigma`` concepts."""

    def __init__(
        self,
        batch_size: int,
        *,
        bind_slots: int = 8,
        max_members: int = 8,
        width: int = 16,
        where_wires: int = 12,
        when_wires: int = 4,
        device=None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        B = max(1, int(batch_size))
        Kb = max(1, int(bind_slots))
        M = max(2, int(max_members))
        D = max(1, int(width))
        ww = max(1, int(where_wires))
        wn = max(1, int(when_wires))

        self.batch_size = B
        self.bind_slots = Kb
        self.max_members = M
        self.width = D
        self.where_wires = ww
        self.when_wires = wn

        self.register_buffer("sigma_weight", torch.zeros((B, Kb, M), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_occ", torch.full((B, Kb, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_intension", torch.zeros((B, Kb, M, D), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_evidence", torch.zeros((B, Kb, M, 2), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_where", torch.zeros((B, Kb, M, ww), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_when", torch.zeros((B, Kb, M, wn), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_tick", torch.full((B, Kb, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_predicates", torch.zeros((B, Kb, M, D), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_active", torch.zeros((B, Kb), device=device, dtype=torch.bool), persistent=False)
        self.register_buffer("sigma_refcount", torch.zeros((B, Kb), device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_scheduled_delete", torch.zeros((B, Kb), device=device, dtype=torch.bool), persistent=False)

    @torch.no_grad()
    def resize_streams(self, batch: int, device=None) -> None:
        """Resize all per-stream runtime buffers to ``batch`` while preserving leading state."""
        new_b = max(1, int(batch))
        target_dev = self.sigma_intension.device if device is None else torch.device(device)
        if new_b == self.batch_size and target_dev == self.sigma_intension.device:
            return
        keep = min(self.batch_size, new_b)
        for name, buf in list(self.named_buffers()):
            shape = (new_b, *buf.shape[1:])
            if buf.dtype == torch.long:
                fill = -1 if name in ("sigma_occ", "sigma_tick") else 0
                fresh = torch.full(shape, fill, dtype=buf.dtype, device=target_dev)
            else:
                fresh = torch.zeros(shape, dtype=buf.dtype, device=target_dev)
            fresh[:keep].copy_(buf[:keep].to(device=target_dev, dtype=buf.dtype))
            self.register_buffer(name, fresh, persistent=False)
        self.batch_size = new_b

    @torch.no_grad()
    def reset(self, streams: Optional[torch.Tensor | list[int]] = None) -> None:
        """Reset all (or indexed) streams back to zero membership."""
        neg_one_bufs = ("sigma_occ", "sigma_tick")
        if streams is None:
            for name, buf in self.named_buffers():
                buf.fill_(-1 if name in neg_one_bufs else 0)
            return
        idx = (
            streams.nonzero(as_tuple=False).flatten()
            if torch.is_tensor(streams) and streams.dtype == torch.bool
            else streams
        )
        for name, buf in self.named_buffers():
            buf[idx] = -1 if name in neg_one_bufs else 0

    def snapshot(self) -> dict[str, torch.Tensor]:
        """Clone runtime buffers for explore/exploit round branching."""
        return {name: buf.detach().clone() for name, buf in self.named_buffers()}

    @torch.no_grad()
    def restore(self, snap: dict[str, torch.Tensor]) -> None:
        """Restore runtime buffers from a prior ``snapshot()``."""
        for name, buf in self.named_buffers():
            if name in snap:
                buf.copy_(snap[name].to(device=buf.device, dtype=buf.dtype))

    def _clear_slot(self, s: int, slot: int) -> None:
        self.sigma_weight[s, slot].zero_()
        self.sigma_occ[s, slot].fill_(-1)
        self.sigma_intension[s, slot].zero_()
        self.sigma_evidence[s, slot].zero_()
        self.sigma_where[s, slot].zero_()
        self.sigma_when[s, slot].zero_()
        self.sigma_tick[s, slot].fill_(-1)
        self.sigma_predicates[s, slot].zero_()
        self.sigma_active[s, slot] = False
        self.sigma_refcount[s, slot] = 0
        self.sigma_scheduled_delete[s, slot] = False

    def binding_slot_of(self, stream: int, occ_id: int) -> int:
        """Return active temporary ``Sigma`` slot holding ``occ_id`` on ``stream``, or ``-1``."""
        s = int(stream)
        oid = int(occ_id)
        if oid < 0 or not (0 <= s < self.batch_size):
            return -1
        hit = (
            self.sigma_active[s, :, None]
            & (self.sigma_weight[s] > 0)
            & (self.sigma_occ[s] == oid)
        ).any(-1)
        slots = hit.nonzero(as_tuple=False).flatten()
        return int(slots[0]) if slots.numel() else -1

    def _resolve_slot(self, stream: int, slot_or_occ: int, *, by_occ: bool = False) -> int:
        s = int(stream)
        if not (0 <= s < self.batch_size):
            return -1
        slot = self.binding_slot_of(s, slot_or_occ) if by_occ else int(slot_or_occ)
        if slot < 0 or slot >= self.bind_slots or not bool(self.sigma_active[s, slot]):
            return -1
        return slot

    def _append_member(self, stream: int, slot: int, occ: dict[str, Any]) -> int:
        s, k = int(stream), int(slot)
        oid = int(occ.get("occ_id", -1))
        dev = self.sigma_intension.device
        dt = self.sigma_intension.dtype

        existing = (
            ((self.sigma_weight[s, k] > 0) & (self.sigma_occ[s, k] == oid)).nonzero(as_tuple=False).flatten()
            if oid >= 0 else torch.empty(0, dtype=torch.long, device=dev)
        )
        if existing.numel():
            pos = int(existing[0])
            if occ.get("predicate") is not None:
                self.sigma_predicates[s, k, pos].copy_(
                    _as_vec(occ["predicate"], self.width, device=dev, dtype=dt)
                )
            return pos

        free = (self.sigma_weight[s, k] <= 0).nonzero(as_tuple=False).flatten()
        if not free.numel():
            raise OverflowError(f"Temporary Sigma binding slot {k} exceeded max_members={self.max_members}")
        pos = int(free[0])
        self.sigma_weight[s, k, pos] = float(occ.get("weight", 1.0))
        self.sigma_occ[s, k, pos] = oid
        self.sigma_intension[s, k, pos].copy_(
            _as_vec(occ.get("intension"), self.width, device=dev, dtype=dt)
        )
        self.sigma_evidence[s, k, pos].copy_(
            _as_vec(occ.get("evidence", (1.0, 0.0)), 2, device=dev, dtype=dt)
        )
        self.sigma_where[s, k, pos].copy_(
            _as_vec(occ.get("where"), self.where_wires, device=dev, dtype=dt)
        )
        self.sigma_when[s, k, pos].copy_(
            _as_vec(occ.get("when"), self.when_wires, device=dev, dtype=dt)
        )
        self.sigma_tick[s, k, pos] = int(occ.get("tick", -1))
        if occ.get("predicate") is not None:
            self.sigma_predicates[s, k, pos].copy_(
                _as_vec(occ["predicate"], self.width, device=dev, dtype=dt)
            )
        else:
            self.sigma_predicates[s, k, pos].zero_()
        return pos

    @torch.no_grad()
    def bind(
        self,
        stream: int,
        o1: dict[str, Any],
        o2: dict[str, Any],
        *,
        base_symbols: int = 0,
    ) -> tuple[int, int]:
        """Bind ``o1`` and ``o2`` into a temporary high-order ``Sigma`` concept; return ``(seat, slot)``."""
        s = int(stream)
        oid1 = int(o1.get("occ_id", -1))
        oid2 = int(o2.get("occ_id", -1))
        slot = self.binding_slot_of(s, oid1)
        if slot < 0 and oid2 >= 0:
            slot = self.binding_slot_of(s, oid2)
        if slot < 0:
            inactive = (~self.sigma_active[s]).nonzero(as_tuple=False).flatten()
            if not inactive.numel():
                self.sweep_deleted(s)
                inactive = (~self.sigma_active[s]).nonzero(as_tuple=False).flatten()
            if not inactive.numel():
                raise OverflowError(f"Temporary Sigma bind links exhausted on stream {s} (bind_slots={self.bind_slots})")
            slot = int(inactive[0])
            self._clear_slot(s, slot)
            self.sigma_active[s, slot] = True
        self._append_member(s, slot, o1)
        self._append_member(s, slot, o2)
        self.sigma_refcount[s, slot] += 1
        self.sigma_scheduled_delete[s, slot] = False
        return int(base_symbols) + slot, slot

    @torch.no_grad()
    def add_ref(self, stream: int, slot_or_occ: int, *, by_occ: bool = False) -> int:
        """Increment reference count on an active temporary ``Sigma`` bind and clear deletion flag."""
        s = int(stream)
        slot = self._resolve_slot(s, slot_or_occ, by_occ=by_occ)
        if slot < 0:
            return 0
        self.sigma_refcount[s, slot] += 1
        self.sigma_scheduled_delete[s, slot] = False
        return int(self.sigma_refcount[s, slot])

    @torch.no_grad()
    def release_ref(self, stream: int, slot_or_occ: int, *, by_occ: bool = False) -> int:
        """Decrement reference count and return the new count (0 marks slot for deletion)."""
        s = int(stream)
        slot = self._resolve_slot(s, slot_or_occ, by_occ=by_occ)
        if slot < 0:
            return 0
        next_rc = max(0, int(self.sigma_refcount[s, slot]) - 1)
        self.sigma_refcount[s, slot] = next_rc
        if next_rc == 0:
            self.sigma_scheduled_delete[s, slot] = True
        return int(next_rc)

    @torch.no_grad()
    def sweep_deleted(self, stream: Optional[int] = None) -> int:
        """Clear all temporary ``Sigma`` slots scheduled for deletion; return count swept."""
        streams = range(self.batch_size) if stream is None else (int(stream),)
        swept = 0
        for s in streams:
            if not (0 <= s < self.batch_size):
                continue
            dead = (self.sigma_active[s] & self.sigma_scheduled_delete[s]).nonzero(as_tuple=False).flatten().tolist()
            for slot in dead:
                self._clear_slot(s, int(slot))
                swept += 1
        return swept

    @torch.no_grad()
    def record_occurrence_predicate(
        self,
        stream: int,
        occ_id: int,
        predicate: torch.Tensor,
        *,
        tick: Optional[int] = None,
    ) -> bool:
        """Attach or update an observed predicate/condition intension for bound occurrence ``occ_id``."""
        s = int(stream)
        slot = self.binding_slot_of(s, occ_id)
        if slot < 0:
            return False
        hit = (
            (self.sigma_weight[s, slot] > 0)
            & (self.sigma_occ[s, slot] == int(occ_id))
        ).nonzero(as_tuple=False).flatten()
        if not hit.numel():
            return False
        pos = int(hit[0])
        self.sigma_predicates[s, slot, pos].copy_(
            _as_vec(predicate, self.width, device=self.sigma_predicates.device, dtype=self.sigma_predicates.dtype)
        )
        if tick is not None:
            self.sigma_tick[s, slot, pos] = int(tick)
        return True

    def sigma_activations(self) -> torch.Tensor:
        """``[B, bind_slots, 2]`` disjunction over active temporary ``Sigma`` binding concepts."""
        w = self.sigma_weight.clamp_min(0.0)[..., None]
        weighted = self.sigma_evidence * w
        for_act = weighted[..., 0].amax(dim=-1)
        ag_act = weighted[..., 1].amax(dim=-1)
        out = torch.stack((for_act, ag_act), dim=-1)
        return out * self.sigma_active[..., None].to(out.dtype)

    def tail_activations(
        self,
        batch: Optional[int] = None,
        *,
        device=None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """``[B, bind_slots, 2]`` reserved tail activations over temporary ``Sigma`` binds."""
        tail = self.sigma_activations()
        if device is not None or dtype is not None:
            tail = tail.to(device=(tail.device if device is None else device), dtype=(tail.dtype if dtype is None else dtype))
        if batch is not None:
            B = max(1, int(batch))
            if tail.shape[0] < B:
                pad = tail.new_zeros((B - tail.shape[0], tail.shape[1], tail.shape[2]))
                tail = torch.cat((tail, pad), dim=0)
            elif tail.shape[0] > B:
                tail = tail[:B]
        return tail

    def sync_to_cognitive_state(self, cog_state) -> Any:
        """Write current temporary ``Sigma`` activations into ``CognitiveState.bind_slice``."""
        return cog_state.write_bind_seats(self.sigma_activations())

    def query_timeline(
        self,
        stream: int,
        slot_or_occ: int,
        *,
        by_occ: bool = False,
        at_tick: Optional[int] = None,
    ) -> dict[str, Any]:
        """Return time-ordered members (and latest state <= ``at_tick``) of a binding symbol."""
        s = int(stream)
        slot = self.binding_slot_of(s, slot_or_occ) if by_occ else int(slot_or_occ)
        if slot < 0 or slot >= self.bind_slots or not bool(self.sigma_active[s, slot]):
            return {"slot": -1, "occurrences": (), "earliest": None, "latest": None, "latest_predicate": None}

        members = []
        for pos in range(self.max_members):
            if float(self.sigma_weight[s, slot, pos]) <= 0.0:
                continue
            tk = int(self.sigma_tick[s, slot, pos])
            if at_tick is not None and tk > int(at_tick):
                continue
            members.append({
                "member_pos": pos,
                "occ_id": int(self.sigma_occ[s, slot, pos]),
                "tick": tk,
                "weight": float(self.sigma_weight[s, slot, pos]),
                "intension": self.sigma_intension[s, slot, pos].clone(),
                "evidence": self.sigma_evidence[s, slot, pos].clone(),
                "where": self.sigma_where[s, slot, pos].clone(),
                "when": self.sigma_when[s, slot, pos].clone(),
                "predicate": self.sigma_predicates[s, slot, pos].clone(),
            })
        members.sort(key=lambda item: (item["tick"], item["member_pos"]))
        with_pred = [m for m in members if bool(m["predicate"].abs().sum() > 0)]
        return {
            "slot": slot,
            "occurrences": tuple(members),
            "earliest": (members[0] if members else None),
            "latest": (members[-1] if members else None),
            "latest_predicate": (with_pred[-1] if with_pred else (members[-1] if members else None)),
        }
