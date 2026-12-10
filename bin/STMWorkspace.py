"""In-place decaying-activation STM workspace over canonical idea and relation tensors.

Implements the physical decaying-activation STM specification:
- Each chunk is a small single-parent tree living in fixed-shape ``[B, C, ...]``
  tensors (no shifting, no copying, no reference counts).
- Each root holds a recency activity starting at ``1.0`` on enqueue or attend,
  decaying by ``1/8`` on each cognition tick (``attend`` / ``cognize``), and
  releasing its subtree when recency reaches zero.
- The head chunk is the live root with highest recency; incoming bottom-up
  attention replaces the lowest-recency chunk when at capacity or no free node
  slot remains.
- Every combination node holds the computed result beside the application
  ``(op_node, operand_node)`` with grounded order-0 occurrence leaves.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch


class DecayingSTMState(NamedTuple):
    """GPU-resident idea and relation (single-parent tree topology) STM tensors."""

    # Ideas: content, order, & immutable source occurrence metadata
    intension: torch.Tensor    # [B, C, D]
    evidence: torch.Tensor     # [B, C, 2]
    symbol: torch.Tensor       # [B, C] long (-1 unset)
    order: torch.Tensor        # [B, C] long (-1 unset)
    where: torch.Tensor        # [B, C, W_where]
    when: torch.Tensor         # [B, C, W_when]
    tick: torch.Tensor         # [B, C] long (-1 unset)
    occurrence: torch.Tensor   # [B, C] long (-1 unset)
    recency: torch.Tensor      # [B, C] float32 (live root recency in [0, 1])
    # Relations: single-parent tree topology
    parent: torch.Tensor       # [B, C] long (-1 root/free)
    children: torch.Tensor     # [B, C, 2] long (-1 leaf/free)
    operator: torch.Tensor     # [B, C] long (-1 leaf/free)
    valid: torch.Tensor        # [B, C] bool


def _slot_mask(capacity: int, idx: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    slots = torch.arange(int(capacity), device=idx.device)[None]
    return (slots == idx[:, None]) & gate[:, None] & (idx[:, None] >= 0)


def _write_at(slab: torch.Tensor, idx: torch.Tensor, value: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    B, C = slab.shape[:2]
    mask = _slot_mask(C, idx, gate)
    while mask.ndim < slab.ndim:
        mask = mask.unsqueeze(-1)
    expanded = value.to(device=slab.device, dtype=slab.dtype)[:, None].expand_as(slab)
    return torch.where(mask, expanded, slab)


def _expand_scalar_or_vec(
    val: Optional[torch.Tensor],
    batch: int,
    extra_shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    fill: float | int = 0,
) -> torch.Tensor:
    if val is None:
        return torch.full((batch, *extra_shape), fill, device=device, dtype=dtype)
    t = torch.as_tensor(val, device=device, dtype=dtype)
    if t.ndim == 0:
        t = t.reshape(1).expand(batch)
    elif t.shape[0] != batch and t.numel() == 1:
        t = t.reshape(1).expand(batch)
    if extra_shape and t.ndim == 1:
        t = t[:, None].expand(batch, *extra_shape)
    return t.reshape(batch, *extra_shape)


class DecayingSTM:
    """Stateless GPU-resident tensor operators over :class:`DecayingSTMState`."""

    DEFAULT_MAX_CHUNKS = 8
    DEFAULT_DECAY_STEP = 0.125

    @staticmethod
    def empty(
        batch: int,
        *,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_nodes: Optional[int] = None,
        width: int = 16,
        where_wires: int = 12,
        when_wires: int = 4,
        device=None,
        dtype: torch.dtype = torch.float32,
    ) -> DecayingSTMState:
        """Allocate a zeroed fixed-shape STM workspace for ``batch`` streams."""
        B = max(1, int(batch))
        chunks = max(1, int(max_chunks))
        C = max(4 * chunks, int(max_nodes or 0))
        D = max(1, int(width))
        ww = max(1, int(where_wires))
        wn = max(1, int(when_wires))
        return DecayingSTMState(
            intension=torch.zeros((B, C, D), device=device, dtype=dtype),
            evidence=torch.zeros((B, C, 2), device=device, dtype=dtype),
            symbol=torch.full((B, C), -1, device=device, dtype=torch.long),
            order=torch.full((B, C), -1, device=device, dtype=torch.long),
            where=torch.zeros((B, C, ww), device=device, dtype=dtype),
            when=torch.zeros((B, C, wn), device=device, dtype=dtype),
            tick=torch.full((B, C), -1, device=device, dtype=torch.long),
            occurrence=torch.full((B, C), -1, device=device, dtype=torch.long),
            recency=torch.zeros((B, C), device=device, dtype=torch.float32),
            parent=torch.full((B, C), -1, device=device, dtype=torch.long),
            children=torch.full((B, C, 2), -1, device=device, dtype=torch.long),
            operator=torch.full((B, C), -1, device=device, dtype=torch.long),
            valid=torch.zeros((B, C), device=device, dtype=torch.bool),
        )

    @staticmethod
    def ideas_relations_dict(state: DecayingSTMState) -> dict[str, dict[str, torch.Tensor]]:
        """Expose canonical ``ideas`` and ``relations`` tensor views for STM."""
        return {
            "ideas": {
                "intension": state.intension,
                "evidence": state.evidence,
                "symbol": state.symbol,
                "order": state.order,
                "where": state.where,
                "when": state.when,
                "tick": state.tick,
                "occurrence": state.occurrence,
                "recency": state.recency,
            },
            "relations": {
                "parent": state.parent,
                "children": state.children,
                "operator": state.operator,
                "valid": state.valid,
            },
        }

    m0_m1_dict = ideas_relations_dict

    @staticmethod
    def roots_mask(state: DecayingSTMState) -> torch.Tensor:
        """``[B, C]`` bool mask of live root chunks."""
        return state.valid & (state.parent < 0) & (state.recency > 0)

    @staticmethod
    def head(state: DecayingSTMState) -> torch.Tensor:
        """``[B]`` long index of the highest-recency live chunk (``-1`` if empty)."""
        roots = DecayingSTM.roots_mask(state)
        rec = torch.where(roots, state.recency, -1.0)
        best = rec.argmax(-1)
        return torch.where(roots.any(-1), best, -1)

    @staticmethod
    def lowest_recency_root(state: DecayingSTMState) -> torch.Tensor:
        """``[B]`` long index of the lowest-recency live chunk (``-1`` if empty)."""
        roots = DecayingSTM.roots_mask(state)
        rec = torch.where(roots, state.recency, 2.0)
        best = rec.argmin(-1)
        return torch.where(roots.any(-1), best, -1)

    @staticmethod
    def _free_slot(state: DecayingSTMState, exclude_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        free = ~state.valid
        if exclude_mask is not None:
            free = free & ~exclude_mask
        slots = torch.arange(state.valid.shape[1], device=free.device)[None]
        idx = torch.where(free, slots, state.valid.shape[1]).argmin(-1)
        return torch.where(free.any(-1), idx, -1)

    @staticmethod
    def subtree_mask(state: DecayingSTMState, roots: torch.Tensor) -> torch.Tensor:
        """``[B, C]`` bool mask covering ``roots`` and every descendant via single-parent links."""
        sub = roots.bool() & state.valid
        parent = state.parent
        has_parent = (parent >= 0) & state.valid
        safe_parent = parent.clamp_min(0)
        steps = min(int(state.valid.shape[1]), 16)
        for _ in range(steps):
            sub = sub | (has_parent & sub.gather(1, safe_parent))
        return sub

    @staticmethod
    def release_subtree(state: DecayingSTMState, roots: torch.Tensor) -> DecayingSTMState:
        """Release ``roots`` and all their single-parent descendants in place."""
        kill = DecayingSTM.subtree_mask(state, roots)
        keep_f = (~kill).unsqueeze(-1)
        return DecayingSTMState(
            intension=state.intension * keep_f.to(state.intension.dtype),
            evidence=state.evidence * keep_f.to(state.evidence.dtype),
            symbol=torch.where(kill, -1, state.symbol),
            order=torch.where(kill, -1, state.order),
            where=state.where * keep_f.to(state.where.dtype),
            when=state.when * keep_f.to(state.when.dtype),
            tick=torch.where(kill, -1, state.tick),
            occurrence=torch.where(kill, -1, state.occurrence),
            recency=torch.where(kill, 0.0, state.recency),
            parent=torch.where(kill, -1, state.parent),
            children=torch.where(kill.unsqueeze(-1), -1, state.children),
            operator=torch.where(kill, -1, state.operator),
            valid=state.valid & ~kill,
        )

    @staticmethod
    def tick_decay(
        state: DecayingSTMState,
        gate: Optional[torch.Tensor] = None,
        *,
        decay_step: float = DEFAULT_DECAY_STEP,
        preserve_mask: Optional[torch.Tensor] = None,
    ) -> DecayingSTMState:
        """Decay live root recencies by ``decay_step`` and release zeroed chunks."""
        B, C = state.valid.shape
        g = (torch.ones((B,), device=state.valid.device, dtype=torch.bool)
             if gate is None else gate.reshape(-1).bool())
        roots = DecayingSTM.roots_mask(state) & g[:, None]
        if preserve_mask is not None:
            roots = roots & ~preserve_mask.bool()
        next_rec = torch.where(roots, (state.recency - float(decay_step)).clamp_min(0.0), state.recency)
        state = state._replace(recency=next_rec)
        expired = roots & (next_rec <= 1e-6)
        return DecayingSTM.release_subtree(state, expired)

    @staticmethod
    def enqueue(
        state: DecayingSTMState,
        gate: Optional[torch.Tensor],
        *,
        intension: torch.Tensor,
        evidence: Optional[torch.Tensor] = None,
        symbol: Optional[torch.Tensor] = None,
        order: Optional[torch.Tensor] = None,
        where: Optional[torch.Tensor] = None,
        when: Optional[torch.Tensor] = None,
        tick: Optional[torch.Tensor] = None,
        occurrence: Optional[torch.Tensor] = None,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
    ) -> tuple[DecayingSTMState, torch.Tensor]:
        """Insert a grounded symbol/occurrence into a free or lowest-recency slot."""
        B, C = state.valid.shape
        dev = state.intension.device
        dt = state.intension.dtype
        D = int(state.intension.shape[-1])
        ww = int(state.where.shape[-1])
        wn = int(state.when.shape[-1])

        g = (torch.ones((B,), device=dev, dtype=torch.bool)
             if gate is None else gate.reshape(-1).bool())
        roots = DecayingSTM.roots_mask(state)
        root_count = roots.long().sum(-1)
        free = DecayingSTM._free_slot(state)
        lowest = DecayingSTM.lowest_recency_root(state)

        need_evict = g & ((root_count >= int(max_chunks)) | (free < 0)) & (lowest >= 0)
        evict_mask = _slot_mask(C, lowest, need_evict)
        state = DecayingSTM.release_subtree(state, evict_mask)

        target = torch.where(need_evict, lowest, free)
        can_write = g & (target >= 0)

        ev_v = _expand_scalar_or_vec(evidence, B, (2,), device=dev, dtype=state.evidence.dtype, fill=0)
        sym_v = _expand_scalar_or_vec(symbol, B, (), device=dev, dtype=torch.long, fill=-1)
        ord_v = _expand_scalar_or_vec(order, B, (), device=dev, dtype=torch.long, fill=0)
        wh_v = _expand_scalar_or_vec(where, B, (ww,), device=dev, dtype=state.where.dtype, fill=0)
        wn_v = _expand_scalar_or_vec(when, B, (wn,), device=dev, dtype=state.when.dtype, fill=0)
        tk_v = _expand_scalar_or_vec(tick, B, (), device=dev, dtype=torch.long, fill=-1)
        occ_v = _expand_scalar_or_vec(occurrence, B, (), device=dev, dtype=torch.long, fill=-1)
        one_rec = torch.ones((B,), device=dev, dtype=torch.float32)
        neg1 = torch.full((B,), -1, device=dev, dtype=torch.long)
        neg2 = torch.full((B, 2), -1, device=dev, dtype=torch.long)
        true_v = torch.ones((B,), device=dev, dtype=torch.bool)

        int_v = intension.to(device=dev, dtype=dt).reshape(B, D)
        next_state = DecayingSTMState(
            intension=_write_at(state.intension, target, int_v, can_write),
            evidence=_write_at(state.evidence, target, ev_v, can_write),
            symbol=_write_at(state.symbol, target, sym_v, can_write),
            order=_write_at(state.order, target, ord_v, can_write),
            where=_write_at(state.where, target, wh_v, can_write),
            when=_write_at(state.when, target, wn_v, can_write),
            tick=_write_at(state.tick, target, tk_v, can_write),
            occurrence=_write_at(state.occurrence, target, occ_v, can_write),
            recency=_write_at(state.recency, target, one_rec, can_write),
            parent=_write_at(state.parent, target, neg1, can_write),
            children=_write_at(state.children, target, neg2, can_write),
            operator=_write_at(state.operator, target, neg1, can_write),
            valid=_write_at(state.valid, target, true_v, can_write),
        )
        return next_state, torch.where(can_write, target, -1)

    @staticmethod
    def attend_chunk(
        state: DecayingSTMState,
        gate: Optional[torch.Tensor],
        chunk_root: torch.Tensor,
        *,
        decay_step: float = DEFAULT_DECAY_STEP,
    ) -> DecayingSTMState:
        """Advance one tick, decay other chunks, and refresh ``chunk_root`` to recency ``1.0``."""
        B, C = state.valid.shape
        g = (torch.ones((B,), device=state.valid.device, dtype=torch.bool)
             if gate is None else gate.reshape(-1).bool())
        cr = chunk_root.reshape(B).to(dtype=torch.long, device=state.valid.device)
        keep_mask = _slot_mask(C, cr, g) & DecayingSTM.roots_mask(state)
        can_refresh = keep_mask.any(-1)
        state = DecayingSTM.tick_decay(state, g, decay_step=decay_step, preserve_mask=keep_mask)
        one = torch.ones((B,), device=state.recency.device, dtype=torch.float32)
        return state._replace(recency=_write_at(state.recency, cr, one, can_refresh))

    @staticmethod
    def apply_operator(
        state: DecayingSTMState,
        gate: Optional[torch.Tensor],
        *,
        op_intension: torch.Tensor,
        op_symbol: Optional[torch.Tensor] = None,
        op_order: Optional[torch.Tensor] = None,
        op_where: Optional[torch.Tensor] = None,
        op_when: Optional[torch.Tensor] = None,
        op_tick: Optional[torch.Tensor] = None,
        op_occurrence: Optional[torch.Tensor] = None,
        result_intension: Optional[torch.Tensor] = None,
        result_evidence: Optional[torch.Tensor] = None,
        result_symbol: Optional[torch.Tensor] = None,
        result_order: Optional[torch.Tensor] = None,
        operand_root: Optional[torch.Tensor] = None,
        second_root: Optional[torch.Tensor] = None,
        decay_step: float = DEFAULT_DECAY_STEP,
    ) -> tuple[DecayingSTMState, torch.Tensor]:
        """Build a single-parent operator application root holding result beside ``(op, arg)``."""
        B, C = state.valid.shape
        dev = state.intension.device
        dt = state.intension.dtype
        D = int(state.intension.shape[-1])
        ww = int(state.where.shape[-1])
        wn = int(state.when.shape[-1])

        g = (torch.ones((B,), device=dev, dtype=torch.bool)
             if gate is None else gate.reshape(-1).bool())
        arg1 = DecayingSTM.head(state) if operand_root is None else operand_root.reshape(B)
        roots = DecayingSTM.roots_mask(state)

        # Without temporal delay (decay_step >= 1), cross-chunk combination is disallowed.
        is_binary = second_root is not None
        if is_binary and float(decay_step) >= 1.0:
            return state, torch.full((B,), -1, device=dev, dtype=torch.long)

        if is_binary:
            arg2 = second_root.reshape(B)
            args_ok = ((arg1 >= 0) & (arg2 >= 0) & (arg1 != arg2)
                       & _slot_mask(C, arg1, g).any(-1) & _slot_mask(C, arg2, g).any(-1))
            left_slot = arg1
            right_slot = arg2
            op_node = torch.full((B,), -1, device=dev, dtype=torch.long)
            new_root = DecayingSTM._free_slot(state)
            can_apply = g & args_ok & (new_root >= 0)
        else:
            args_ok = (arg1 >= 0) & (_slot_mask(C, arg1, g) & roots).any(-1)
            op_node = DecayingSTM._free_slot(state)
            op_excl = _slot_mask(C, op_node, op_node >= 0)
            new_root = DecayingSTM._free_slot(state, exclude_mask=op_excl)
            left_slot = op_node
            right_slot = arg1
            can_apply = g & args_ok & (op_node >= 0) & (new_root >= 0) & (op_node != new_root)

        op_int_v = op_intension.to(device=dev, dtype=dt).reshape(B, D)
        res_int_v = (op_int_v if result_intension is None
                     else result_intension.to(device=dev, dtype=dt).reshape(B, D))
        ev_v = _expand_scalar_or_vec(result_evidence, B, (2,), device=dev, dtype=state.evidence.dtype, fill=0)
        op_sym_v = _expand_scalar_or_vec(op_symbol, B, (), device=dev, dtype=torch.long, fill=-1)
        op_ord_v = _expand_scalar_or_vec(op_order, B, (), device=dev, dtype=torch.long, fill=1)
        op_wh_v = _expand_scalar_or_vec(op_where, B, (ww,), device=dev, dtype=state.where.dtype, fill=0)
        op_wn_v = _expand_scalar_or_vec(op_when, B, (wn,), device=dev, dtype=state.when.dtype, fill=0)
        op_tk_v = _expand_scalar_or_vec(op_tick, B, (), device=dev, dtype=torch.long, fill=-1)
        op_occ_v = _expand_scalar_or_vec(op_occurrence, B, (), device=dev, dtype=torch.long, fill=-1)
        res_sym_v = _expand_scalar_or_vec(result_symbol, B, (), device=dev, dtype=torch.long, fill=-1)
        res_ord_v = _expand_scalar_or_vec(result_order, B, (), device=dev, dtype=torch.long, fill=1)

        int_s, ev_s, sym_s, ord_s = state.intension, state.evidence, state.symbol, state.order
        wh_s, wn_s, tk_s, occ_s = state.where, state.when, state.tick, state.occurrence
        rec_s, par_s, ch_s, opr_s, val_s = (
            state.recency, state.parent, state.children, state.operator, state.valid
        )

        zero_f = torch.zeros((B,), device=dev, dtype=torch.float32)
        one_f = torch.ones((B,), device=dev, dtype=torch.float32)
        neg1 = torch.full((B,), -1, device=dev, dtype=torch.long)
        neg2 = torch.full((B, 2), -1, device=dev, dtype=torch.long)
        true_v = torch.ones((B,), device=dev, dtype=torch.bool)

        if not is_binary:
            int_s = _write_at(int_s, op_node, op_int_v, can_apply)
            sym_s = _write_at(sym_s, op_node, op_sym_v, can_apply)
            ord_s = _write_at(ord_s, op_node, op_ord_v, can_apply)
            wh_s = _write_at(wh_s, op_node, op_wh_v, can_apply)
            wn_s = _write_at(wn_s, op_node, op_wn_v, can_apply)
            tk_s = _write_at(tk_s, op_node, op_tk_v, can_apply)
            occ_s = _write_at(occ_s, op_node, op_occ_v, can_apply)
            rec_s = _write_at(rec_s, op_node, zero_f, can_apply)
            par_s = _write_at(par_s, op_node, new_root, can_apply)
            ch_s = _write_at(ch_s, op_node, neg2, can_apply)
            opr_s = _write_at(opr_s, op_node, neg1, can_apply)
            val_s = _write_at(val_s, op_node, true_v, can_apply)

        # Demote previous root operand(s) under new_root so each node has one parent.
        par_s = _write_at(par_s, right_slot, new_root, can_apply)
        rec_s = _write_at(rec_s, right_slot, zero_f, can_apply)
        if is_binary:
            par_s = _write_at(par_s, left_slot, new_root, can_apply)
            rec_s = _write_at(rec_s, left_slot, zero_f, can_apply)

        # Write application root holding result beside its (left, right) children.
        pair = torch.stack((left_slot, right_slot), -1)
        int_s = _write_at(int_s, new_root, res_int_v, can_apply)
        ev_s = _write_at(ev_s, new_root, ev_v, can_apply)
        sym_s = _write_at(sym_s, new_root, res_sym_v, can_apply)
        ord_s = _write_at(ord_s, new_root, res_ord_v, can_apply)
        wh_s = _write_at(wh_s, new_root, op_wh_v, can_apply)
        wn_s = _write_at(wn_s, new_root, op_wn_v, can_apply)
        tk_s = _write_at(tk_s, new_root, op_tk_v, can_apply)
        occ_s = _write_at(occ_s, new_root, op_occ_v, can_apply)
        rec_s = _write_at(rec_s, new_root, one_f, can_apply)
        par_s = _write_at(par_s, new_root, neg1, can_apply)
        ch_s = _write_at(ch_s, new_root, pair, can_apply)
        opr_s = _write_at(opr_s, new_root, op_sym_v, can_apply)
        val_s = _write_at(val_s, new_root, true_v, can_apply)

        next_state = DecayingSTMState(
            intension=int_s, evidence=ev_s, symbol=sym_s, order=ord_s,
            where=wh_s, when=wn_s, tick=tk_s, occurrence=occ_s, recency=rec_s,
            parent=par_s, children=ch_s, operator=opr_s, valid=val_s,
        )
        return next_state, torch.where(can_apply, new_root, -1)

    @staticmethod
    def dequeue_head(
        state: DecayingSTMState,
        gate: Optional[torch.Tensor] = None,
    ) -> tuple[DecayingSTMState, dict[str, torch.Tensor]]:
        """Pop the head concept from STM so its activation returns to cognition (inverse of enqueue)."""
        B, C = state.valid.shape
        dev = state.intension.device
        g = (torch.ones((B,), device=dev, dtype=torch.bool)
             if gate is None else gate.reshape(-1).bool())
        head_idx = DecayingSTM.head(state)
        has_head = g & (head_idx >= 0)
        safe = head_idx.clamp_min(0)
        head_mask = _slot_mask(C, head_idx, has_head)
        sub_mask = DecayingSTM.subtree_mask(state, head_mask)
        leaves_mask = sub_mask & (state.children[..., 0] < 0) & (state.children[..., 1] < 0)

        def _g1(t):
            return t.gather(1, safe[:, None]).squeeze(1)

        def _g2(t):
            return t.gather(1, safe[:, None, None].expand(-1, -1, t.shape[-1])).squeeze(1)

        info = {
            "root_slot": torch.where(has_head, head_idx, -1),
            "valid": has_head,
            "intension": _g2(state.intension) * has_head[:, None].to(state.intension.dtype),
            "evidence": _g2(state.evidence) * has_head[:, None].to(state.evidence.dtype),
            "symbol": torch.where(has_head, _g1(state.symbol), -1),
            "order": torch.where(has_head, _g1(state.order), -1),
            "where": _g2(state.where) * has_head[:, None].to(state.where.dtype),
            "when": _g2(state.when) * has_head[:, None].to(state.when.dtype),
            "tick": torch.where(has_head, _g1(state.tick), -1),
            "occurrence": torch.where(has_head, _g1(state.occurrence), -1),
            "subtree_mask": sub_mask,
            "leaves_mask": leaves_mask,
        }
        next_state = DecayingSTM.release_subtree(state, head_mask)
        return next_state, info

    @staticmethod
    def dequeue_to_cognitive(
        state: DecayingSTMState,
        cog_state,
        gate: Optional[torch.Tensor] = None,
        *,
        bind_links=None,
    ):
        """Pop the STM head and write its concept/symbol activation back to ``CognitiveState``.

        When ``symbol < 0`` (novel/composed STM idea) and ``bind_links`` is provided, allocates a
        temporary concept at the idea's ``order`` and activates its pass-through symbol in
        ``CognitiveState.bind_slice`` without quantizing onto base concepts.
        """
        next_state, info = DecayingSTM.dequeue_head(state, gate=gate)
        syms = cog_state.symbols
        V = cog_state.effective_base
        ev = info["evidence"].to(device=syms.device, dtype=syms.dtype)
        fallback = ev.new_tensor((1.0, 0.0)).expand_as(ev)
        ev = torch.where(ev.abs().sum(dim=-1, keepdim=True) > 0, ev, fallback)
        sym = info["symbol"].to(device=syms.device, dtype=torch.long)
        valid_base = info["valid"].to(device=syms.device) & (sym >= 0) & (sym < V)
        indices = torch.arange(syms.shape[1], device=syms.device)[None, :, None]
        mask = valid_base[:, None, None] & (indices == sym.clamp(0, max(0, V - 1))[:, None, None])
        updated = torch.where(mask, torch.maximum(syms, ev[:, None, :]), syms)
        if bind_links is not None and int(cog_state.bind_slots) > 0:
            novel = info["valid"].to(device=syms.device) & (sym < 0)
            for b in range(int(syms.shape[0])):
                if not bool(novel[b]):
                    continue
                seat, _slot = bind_links.allocate_concept(
                    b,
                    intension=info["intension"][b],
                    order=max(0, int(info["order"][b].item())),
                    evidence=ev[b],
                    where=info["where"][b],
                    when=info["when"][b],
                    tick=int(info["tick"][b].item()),
                    occ_id=int(info["occurrence"][b].item()),
                    base_symbols=V,
                )
                if 0 <= seat < updated.shape[1]:
                    updated = updated.clone()
                    updated[b, seat] = torch.maximum(updated[b, seat], ev[b])
        return next_state, cog_state.with_symbols(updated), info
