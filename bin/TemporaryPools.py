"""Preallocated per-stream temporary Sigma and Pi pools and minimal MTM manager.

Implements Item 1.15's temporary binding-symbol and cognition-compilation pools:
- Temporary ``Sigma`` pool (``bind()``): fixed-size per-stream zero-membership
  pool of high-order disjunctions over bound short-term occurrences/identities.
  Active binding symbols are surfaced directly in reserved tail seats of
  :class:`CognitiveState`, while source ``.where``, ``.when``, ``.tick``, and
  occurrence references remain immutable for time-ordered retrieval.
- Temporary ``Pi`` pool (``dequeue()``): fixed-size per-stream zero-membership
  pool of high-order compositions compiled directly in cognition when a head
  treelet is novel or unpromoted. Results are staged on ``dequeue()`` and
  propagated into reserved tail seats of :class:`CognitiveState` on the next
  ``attend()`` / ``cognize()`` tick.
- Per-stream isolation: all membership tensors are non-parameter runtime state
  buffers (no ``nn.Parameter`` mutations) with ``snapshot()`` / ``restore()``
  and ``reset()`` across streams and explore/exploit rounds.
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


class TemporarySymbolPools(nn.Module):
    """Preallocated per-stream temporary ``Sigma`` (bind) and ``Pi`` (compile) pools."""

    def __init__(
        self,
        batch_size: int,
        *,
        bind_slots: int = 8,
        compile_slots: int = 4,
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
        Kc = max(1, int(compile_slots))
        M = max(2, int(max_members))
        D = max(1, int(width))
        ww = max(1, int(where_wires))
        wn = max(1, int(when_wires))

        self.batch_size = B
        self.bind_slots = Kb
        self.compile_slots = Kc
        self.max_members = M
        self.width = D
        self.where_wires = ww
        self.when_wires = wn

        # Temporary Sigma pool (per-stream runtime buffers, zero-initialized)
        self.register_buffer("sigma_weight", torch.zeros((B, Kb, M), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_occ", torch.full((B, Kb, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_intension", torch.zeros((B, Kb, M, D), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_evidence", torch.zeros((B, Kb, M, 2), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_where", torch.zeros((B, Kb, M, ww), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_when", torch.zeros((B, Kb, M, wn), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_tick", torch.full((B, Kb, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_predicates", torch.zeros((B, Kb, M, D), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_active", torch.zeros((B, Kb), device=device, dtype=torch.bool), persistent=False)

        # Temporary Pi pool (per-stream runtime buffers, zero-initialized)
        self.register_buffer("pi_weight", torch.zeros((B, Kc, M), device=device, dtype=dtype), persistent=False)
        self.register_buffer("pi_symbol", torch.full((B, Kc, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("pi_intension", torch.zeros((B, Kc, M, D), device=device, dtype=dtype), persistent=False)
        self.register_buffer("pi_result", torch.zeros((B, Kc, D), device=device, dtype=dtype), persistent=False)
        self.register_buffer("pi_evidence", torch.zeros((B, Kc, 2), device=device, dtype=dtype), persistent=False)
        self.register_buffer("pi_active", torch.zeros((B, Kc), device=device, dtype=torch.bool), persistent=False)

        # Next-tick propagation staging for dequeue()
        self.register_buffer("staged_slot", torch.full((B,), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("staged_evidence", torch.zeros((B, 2), device=device, dtype=dtype), persistent=False)
        self.register_buffer("staged_result", torch.zeros((B, D), device=device, dtype=dtype), persistent=False)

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
                fill = 0
                if name in ("sigma_occ", "sigma_tick", "pi_symbol", "staged_slot"):
                    fill = -1
                fresh = torch.full(shape, fill, dtype=buf.dtype, device=target_dev)
            elif buf.dtype == torch.bool:
                fresh = torch.zeros(shape, dtype=buf.dtype, device=target_dev)
            else:
                fresh = torch.zeros(shape, dtype=buf.dtype, device=target_dev)
            fresh[:keep].copy_(buf[:keep].to(device=target_dev, dtype=buf.dtype))
            self.register_buffer(name, fresh, persistent=False)
        self.batch_size = new_b

    @torch.no_grad()
    def reset(self, streams: Optional[torch.Tensor | list[int]] = None) -> None:
        """Reset all (or indexed) streams back to zero membership."""
        neg_one_bufs = ("sigma_occ", "sigma_tick", "pi_symbol", "staged_slot")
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
        """Bind ``o1`` and ``o2`` into a temporary ``Sigma`` binding symbol; return ``(seat, slot)``."""
        s = int(stream)
        oid1 = int(o1.get("occ_id", -1))
        oid2 = int(o2.get("occ_id", -1))
        slot = self.binding_slot_of(s, oid1)
        if slot < 0 and oid2 >= 0:
            slot = self.binding_slot_of(s, oid2)
        if slot < 0:
            inactive = (~self.sigma_active[s]).nonzero(as_tuple=False).flatten()
            if not inactive.numel():
                raise OverflowError(f"Temporary Sigma pool exhausted on stream {s} (bind_slots={self.bind_slots})")
            slot = int(inactive[0])
            self.sigma_active[s, slot] = True
            self._append_member(s, slot, o1)
            self._append_member(s, slot, o2)
        else:
            self._append_member(s, slot, o1)
            self._append_member(s, slot, o2)
        return int(base_symbols) + slot, slot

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
        """``[B, bind_slots, 2]`` disjunction over active temporary ``Sigma`` binding symbols."""
        w = self.sigma_weight.clamp_min(0.0)[..., None]
        weighted = self.sigma_evidence * w
        for_act = weighted[..., 0].amax(dim=-1)
        ag_act = weighted[..., 1].amax(dim=-1)
        out = torch.stack((for_act, ag_act), dim=-1)
        return out * self.sigma_active[..., None].to(out.dtype)

    def pi_activations(self) -> torch.Tensor:
        """``[B, compile_slots, 2]`` evidence over active temporary ``Pi`` compilation symbols."""
        return self.pi_evidence * self.pi_active[..., None].to(self.pi_evidence.dtype)

    def tail_activations(
        self,
        batch: Optional[int] = None,
        *,
        device=None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Combined ``[B, bind_slots + compile_slots, 2]`` reserved tail activations."""
        tail = torch.cat((self.sigma_activations(), self.pi_activations()), dim=1)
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

    @torch.no_grad()
    def compile_treelet(
        self,
        stream: int,
        *,
        leaves_intension: torch.Tensor,
        leaves_symbol: torch.Tensor,
        result_intension: torch.Tensor,
        result_evidence: Optional[torch.Tensor] = None,
        base_symbols: int = 0,
    ) -> tuple[int, int]:
        """Compile a head treelet into a zero-membership ``Pi`` slot and stage for next ``attend``."""
        s = int(stream)
        inactive = (~self.pi_active[s]).nonzero(as_tuple=False).flatten()
        if not inactive.numel():
            raise OverflowError(f"Temporary Pi pool exhausted on stream {s} (compile_slots={self.compile_slots})")
        slot = int(inactive[0])
        dev = self.pi_intension.device
        dt = self.pi_intension.dtype

        m = min(self.max_members, int(leaves_intension.shape[0]))
        self.pi_active[s, slot] = True
        self.pi_weight[s, slot].zero_()
        self.pi_weight[s, slot, :m] = 1.0
        self.pi_symbol[s, slot].fill_(-1)
        if m > 0:
            self.pi_symbol[s, slot, :m].copy_(leaves_symbol[:m].to(device=dev, dtype=torch.long))
            self.pi_intension[s, slot, :m].copy_(leaves_intension[:m].to(device=dev, dtype=dt))
        res_v = _as_vec(result_intension, self.width, device=dev, dtype=dt)
        ev_v = _as_vec((result_evidence if result_evidence is not None else (1.0, 0.0)), 2, device=dev, dtype=dt)
        self.pi_result[s, slot].copy_(res_v)
        self.pi_evidence[s, slot].copy_(ev_v)
        self.staged_slot[s] = slot
        self.staged_evidence[s].copy_(ev_v)
        self.staged_result[s].copy_(res_v)
        return int(base_symbols) + self.bind_slots + slot, slot

    def propagate_staged(self, cog_state, gate: Optional[torch.Tensor] = None):
        """On the next ``attend`` / ``cognize`` tick, publish staged ``Pi`` results to ``CognitiveState``."""
        B = self.batch_size
        g = (torch.ones((B,), device=self.staged_slot.device, dtype=torch.bool)
             if gate is None else gate.reshape(-1).bool())
        has_staged = g & (self.staged_slot >= 0) & (self.staged_slot < self.compile_slots)
        cur = cog_state.compile_slice
        slots = torch.arange(self.compile_slots, device=cur.device)[None]
        write_mask = ((slots == self.staged_slot[:, None]) & has_staged[:, None]).unsqueeze(-1)
        target = torch.where(
            write_mask,
            self.staged_evidence[:, None, :].to(device=cur.device, dtype=cur.dtype).expand_as(cur),
            cur,
        )
        next_state = cog_state.write_compile_seats(target, gate=has_staged)
        with torch.no_grad():
            self.staged_slot = torch.where(has_staged, -1, self.staged_slot)
        return next_state
