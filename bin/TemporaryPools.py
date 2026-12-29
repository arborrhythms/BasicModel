"""Preallocated per-stream temporary concept and bind-link manager.

Implements MTM's narrow temporary concept & pass-through symbol table:
- Unified temporary concept slots for both ``bind()`` (high-order ``Sigma``
  equivalence classes over bound identities) and ``apply()`` / ``dequeue()``
  (unquantized STM ideas allocated at a given order with a pass-through symbol
  seat in :class:`CognitiveState`, without forcing quantization onto base
  concepts), preserving immutable source ``.where``, ``.when``, ``.tick``, and
  occurrence references for time-ordered retrieval.
- Reference counting & scheduled deletion: creating or reusing a temporary
  concept increments ``sigma_refcount``; ``release_ref`` decrements it and marks
  ``sigma_scheduled_delete = True`` when the count reaches zero; ``sweep_deleted``
  clears scheduled slots on inter-sentence close or before allocating a fresh slot.
- Per-stream isolation: all tensors are non-parameter runtime buffers with
  ``resize_streams()``, ``snapshot()``, ``restore()``, and ``reset()``.
"""

from __future__ import annotations

from typing import Any, Optional, NamedTuple

import torch
from util import witness_dtype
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


class TreeSymbols(NamedTuple):
    """One round's temporary pass-through symbols, following identity slots.

    Children and roots are offsets into this bank. Only the interface to
    CognitiveState translates them to absolute indices. The node values are
    the live differentiable graph storage, never a snapshot of the tree.
    """
    base: int
    graph: tuple
    evidence: torch.Tensor
    held: torch.Tensor

    @property
    def roots(self):
        from Memory import ParseFrontier
        return ParseFrontier.vine(self.graph)

    @property
    def children(self):
        from Memory import ParseFrontier
        return self.graph[ParseFrontier.CHILDREN]

    @property
    def values(self):
        from Memory import ParseFrontier
        return self.graph[ParseFrontier.BUFFER]

    @property
    def nodes(self):
        """Native node coordinates, indexed by the same offsets as roots and children.

        No compaction or copy. The valid mask distinguishes a free seat from a
        held node whose numerical value is zero.
        """
        from Memory import ParseFrontier as C, STMFlatView
        g = self.graph
        return STMFlatView(
            intension=self.values, evidence=self.evidence, order=C.orders(g),
            concept=g[C.ROWS], identity=g[C.IDENTITY], activity=g[C.ACTIVATIONS],
            where=g[C.WHERE], when=g[C.WHEN], valid=self.held,
            children=self.children, refs=g[C.REFS], op=g[C.OPERATOR], vine=self.roots,
            depth=g[C.DEPTH], state=g[C.STATE], negated=g[C.NEGATED], rails=g[C.INTENSION], recency=g[C.RECENCY],
            remembered=g[C.REMEMBERED], region=g[C.REGION])

    def detached(self):
        return TreeSymbols(self.base, tuple(x.detach() for x in self.graph), self.evidence.detach(), self.held)

    def order(self, symbols):
        from Memory import ParseFrontier
        local = symbols - self.base
        seat = local.clamp(0, self.values.shape[1] - 1)
        ranks = ParseFrontier.orders(self.graph).gather(1, seat[:, None])[:, 0]
        return torch.where(local == seat, ranks, -1)

    def symbols(self, offsets):
        return torch.where(offsets >= 0, offsets + self.base, -1)

    def read(self, symbols):
        """Gather a symbol per stream without wrapping an absent seat."""
        local = symbols - self.base
        live = (local >= 0) & (local < self.values.shape[1])
        idx = local.clamp(0, self.values.shape[1] - 1)
        value = self.values.gather(1, idx[:, None, None].expand(-1, 1, self.values.shape[-1]))
        return torch.where(live[:, None], value[:, 0], 0.)

    def resume(self, symbols, gate):
        """Bring an existing fragment to the application end of the root array."""
        from Memory import ParseFrontier
        return ParseFrontier.resume(self.graph, symbols - self.base, gate)


class BindSymbolLinks(nn.Module):
    """Per-stream temporary concepts, pass-through symbol activations, refcounts, and scheduled deletion."""

    KIND_EMPTY = 0
    KIND_BIND = 1
    KIND_IDEA = 2

    @staticmethod
    def tree_symbols(state, base):
        """Functional MTM tree bank beside the longer-lived bind slots.

        A node participates in cognition while referenced by a root or
        parent. A fragment does not add a member to an identity class.
        """
        from Memory import ParseFrontier as C
        held = C.held(state)
        truth = state[C.TRUTH]
        positive = state[C.ACTIVATIONS]
        presence = torch.stack((torch.where(positive > 0, positive, 1.), torch.zeros_like(positive)), -1)
        evidence = torch.where(truth.abs().sum(-1, keepdim=True) > 0, truth, presence)
        return TreeSymbols(base, state, torch.where(held[..., None], evidence, 0.), held)

    @staticmethod
    def tree_references(roots, children):
        """Count every incoming operand and root edge, including (x,x)."""
        B, N = children.shape[:2]
        edges = torch.cat((roots, children.flatten(1)), 1)
        refs = children.new_zeros(B, N + 1)
        return refs.scatter_add(1, torch.where(edges >= 0, edges, N), torch.ones_like(edges))[:, :N]

    @staticmethod
    def reserve_tree(held, reads, gate):
        free = ~held
        oldest = reads.masked_fill(held, torch.iinfo(torch.long).max).argmin(-1)
        return torch.where(gate.reshape(-1).bool() & free.any(-1), oldest, -1)

    @staticmethod
    def closure(children):
        """``[B, N, N]``: the nodes below each node, itself included.

        Squaring doubles the path length, so a fixed number of products
        covers every path (and any cycle) without a predicate per level.
        """
        B, N = children.shape[:2]
        edges = torch.where(children >= 0, children, N)
        reach = torch.zeros((B, N, N + 1), device=children.device).scatter(2, edges, 1.)[..., :N]
        axis = torch.arange(N, device=children.device)
        reach = torch.maximum(reach, (axis[:, None] == axis).to(reach))
        for _ in range(max(0, N - 2).bit_length()):
            reach = (reach @ reach).clamp_max(1.)
        return reach

    @staticmethod
    def below(closure, starts):
        """``[B, N]``: the nodes at or under any of ``starts``."""
        return (starts.to(closure)[:, None] @ closure)[:, 0] > 0

    @staticmethod
    def reachable(children, starts):
        """Follow ordered edges downwards, even when a child has many parents."""
        from HostReads import free
        if free(children):
            # The dense closure is cubic in the seats. Where a predicate costs
            # nothing, walk only the levels that are there.
            B, N = children.shape[:2]
            target = torch.where(children >= 0, children, N).flatten(1)
            seen = frontier = starts.bool()
            while frontier.any():  # free(children)
                take = frontier.repeat_interleave(children.shape[2], 1)
                hits = seen.new_zeros(B, N + 1).scatter_reduce(1, target, take, reduce='amax')[:, :N]
                frontier = hits & ~seen
                seen = seen | frontier
            return seen
        return BindSymbolLinks.below(BindSymbolLinks.closure(children), starts)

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

        self.forest_order = None  # set by the conceptual owner
        self.batch_size = B
        self.bind_slots = Kb
        self.max_members = M
        self.width = D
        self.where_wires = ww
        self.when_wires = wn

        self.register_buffer("sigma_weight", torch.zeros((B, Kb, M), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_occ", torch.full((B, Kb, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_concept_row", torch.full((B, Kb, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_intension", torch.zeros((B, Kb, M, D), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_evidence", torch.zeros((B, Kb, M, 2), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_where", torch.zeros((B, Kb, M, ww), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_when", torch.zeros((B, Kb, M, wn), device=device, dtype=dtype), persistent=False)
        self.register_buffer("sigma_tick", torch.full((B, Kb, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_predicates", torch.zeros((B, Kb, M, D), device=device, dtype=dtype), persistent=False)
        dims = (B, Kb, M)
        for name in ('link_valid', 'link_is_fresh', 'link_settled', 'link_pending'):
            self.register_buffer(name, torch.zeros(dims, device=device, dtype=torch.bool), persistent=False)
        self.register_buffer('link_episode', torch.zeros(dims, device=device, dtype=torch.long), persistent=False)
        self.register_buffer('link_dispute', torch.zeros(dims, device=device), persistent=False)
        self.register_buffer('link_mass_accum', torch.zeros(dims, device=device), persistent=False)
        self.register_buffer('link_target_features', torch.zeros((*dims, 14), device=device,
                                                                 dtype=witness_dtype()), persistent=False)
        self.register_buffer("sigma_active", torch.zeros((B, Kb), device=device, dtype=torch.bool), persistent=False)
        self.register_buffer("sigma_order", torch.full((B, Kb), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_kind", torch.zeros((B, Kb), device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_ledger", torch.zeros((B, Kb), device=device, dtype=torch.bool), persistent=False)
        self.register_buffer("sigma_presented", torch.zeros((B, Kb), device=device, dtype=torch.bool), persistent=False)
        self.register_buffer("sigma_refcount", torch.zeros((B, Kb), device=device, dtype=torch.long), persistent=False)
        self.register_buffer("sigma_scheduled_delete", torch.zeros((B, Kb), device=device, dtype=torch.bool), persistent=False)

    @staticmethod
    def _empty(name):
        return -1 if name in ('sigma_occ', 'sigma_tick', 'sigma_order', 'sigma_concept_row', 'chain_last_tick',
                              'chain_bind_seat', 'part_concept_row', 'part_tick') else 0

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
                fill = self._empty(name)
                fresh = torch.full(shape, fill, dtype=buf.dtype, device=target_dev)
            else:
                fresh = torch.zeros(shape, dtype=buf.dtype, device=target_dev)
            fresh[:keep].copy_(buf[:keep].to(device=target_dev, dtype=buf.dtype))
            self.register_buffer(name, fresh, persistent=False)
        self.batch_size = new_b

    @torch.no_grad()
    def reset(self, streams: Optional[torch.Tensor | list[int]] = None) -> None:
        """Reset all (or indexed) streams back to zero membership."""
        if streams is None:
            self._expire_links(self.sigma_active)
            for name, buf in self.named_buffers():
                buf.fill_(self._empty(name))
            return
        if torch.is_tensor(streams) and streams.dtype == torch.bool:
            self._clear_mask(streams.to(self.sigma_active).reshape(-1, 1).expand(-1, self.bind_slots))
            return
        idx = streams
        selected = torch.zeros_like(self.sigma_active)
        selected[idx] = True
        self._expire_links(selected)
        for name, buf in self.named_buffers():
            buf[idx] = self._empty(name)

    def snapshot(self) -> dict[str, torch.Tensor]:
        """Clone the runtime buffers, to put one understanding's bindings back with ``restore()``."""
        return {name: buf.detach().clone() for name, buf in self.named_buffers()}

    @torch.no_grad()
    def restore(self, snap: dict[str, torch.Tensor]) -> None:
        """Restore runtime buffers from a prior ``snapshot()``."""
        for name, buf in self.named_buffers():
            if name in snap:
                buf.copy_(snap[name].to(device=buf.device, dtype=buf.dtype))

    def _clear_slot(self, s: int, slot: int) -> None:
        selected = torch.zeros_like(self.sigma_active)
        selected[s, slot] = True
        self._expire_links(selected)
        for name, buf in self.named_buffers():
            if name.startswith('link_'):
                buf[s, slot].zero_()
        self.sigma_weight[s, slot].zero_()
        self.sigma_occ[s, slot].fill_(-1)
        self.sigma_concept_row[s, slot].fill_(-1)
        self.sigma_intension[s, slot].zero_()
        self.sigma_evidence[s, slot].zero_()
        self.sigma_where[s, slot].zero_()
        self.sigma_when[s, slot].zero_()
        self.sigma_tick[s, slot].fill_(-1)
        self.sigma_predicates[s, slot].zero_()
        self.sigma_active[s, slot] = False
        self.sigma_ledger[s, slot] = False
        self.sigma_presented[s, slot] = False
        self.sigma_order[s, slot] = -1
        self.sigma_kind[s, slot] = self.KIND_EMPTY
        self.sigma_refcount[s, slot] = 0
        self.sigma_scheduled_delete[s, slot] = False

    @staticmethod
    def first_slot(mask):
        """First eligible address per stream, or -1, without compacting."""
        slots = torch.arange(mask.shape[-1], device=mask.device)
        first = torch.where(mask, slots, len(slots)).amin(-1)
        return torch.where(first == len(slots), -1, first)

    def reservation_plan(self):
        """Prefer free seats. Reclaim scheduled seats only on full streams."""
        free = ~self.sigma_active
        reclaim = (~free.any(-1, keepdim=True) & self.sigma_scheduled_delete
                   & (self.sigma_refcount == 0))
        return self.first_slot(free | reclaim), reclaim

    @torch.no_grad()
    def bind_batch(self, gate, identities, occurrences, vectors, locations, ticks):
        """One ledger edge per stream. Reject a full row atomically.

        Member zero owns the identity. Other members are its occurrences.
        One reference belongs to the ledger, independent of mention count.
        """
        ids = self.sigma_occ
        active = self.sigma_active
        known = active & self.sigma_ledger & (ids[..., 0] == identities[:, None])
        free, _ = self.reservation_plan()
        existing = self.first_slot(known)
        slot = torch.where(existing >= 0, existing, free)
        select = gate[:, None] & (torch.arange(self.bind_slots, device=ids.device) == slot[:, None])
        fresh = select & ~known
        self._clear_mask(fresh)
        cols = torch.arange(self.max_members, device=ids.device)
        held = self.sigma_weight > 0
        same = held & (ids == occurrences[:, None, None]) & (cols > 0)
        pos = self.first_slot(~held & (cols > 0))
        add = select & ~same.any(-1) & (pos >= 0)
        head = fresh[..., None] & (cols == 0)
        tail = add[..., None] & (cols == pos[..., None])
        write = head | tail
        ids.copy_(torch.where(head, identities[:, None, None],
                              torch.where(tail, occurrences[:, None, None], ids)))
        self.sigma_weight.masked_fill_(write, 1)
        self.sigma_evidence[..., 0].masked_fill_(write, 1)
        self.sigma_tick.copy_(torch.where(write, ticks[:, None, None], self.sigma_tick))
        self.sigma_intension.copy_(torch.where(write[..., None], vectors[:, None, None], self.sigma_intension))
        self.sigma_where.copy_(torch.where(write[..., None], locations[:, None, None], self.sigma_where))
        self.sigma_ledger.logical_or_(fresh)
        active.logical_or_(fresh)
        self.sigma_kind.masked_fill_(fresh, self.KIND_BIND)
        self.sigma_order.masked_fill_(fresh, max(0, (self.forest_order or 1) - 1))
        self.sigma_refcount.masked_fill_(fresh, 1)
        self.sigma_scheduled_delete.masked_fill_(fresh, False)
        return torch.where((add | (select & same.any(-1))).any(-1), slot, -1)

    @torch.no_grad()
    def bind_everywhere(self, critic, gate, identities, occurrences, vectors, locations,
                        ticks, features, eligible, *, evidence=None, step=None):
        """Reserve the new identity before allocating any competing edge.

        A hub is a ledger identity. Member zero names it, subsequent seats
        carry the same occurrence across all of its candidate hubs.
        """
        from IdentityCredit import stage
        def attach():
            object.__setattr__(self, '_scorer', critic)
            object.__setattr__(self, '_credit_step', step)
            slot = self.bind_batch(gate, identities, occurrences, vectors, locations, ticks)
            cols = torch.arange(self.max_members, device=gate.device)
            fresh = torch.arange(self.bind_slots, device=gate.device) == slot[:, None]
            ids = self.sigma_occ
            same = (ids == occurrences[:, None, None]) & (cols > 0)
            free = (ids == -1) & (cols > 0)
            pos = self.first_slot(torch.where(fresh[..., None], same, free))
            candidates = eligible & ~fresh & self.sigma_ledger & ~self.sigma_scheduled_delete
            candidates &= ~same.any(-1) & (pos >= 0) & (slot >= 0)[:, None]
            write = (candidates | fresh)[..., None] & (cols == pos[..., None])
            mass = critic.prior(features, candidates, fresh)
            poles = self.sigma_evidence
            earlier = (poles * (~write & ~fresh[..., None])[..., None]).amax(2)
            data = vectors.new_zeros(len(gate), 2)
            data[:, 0] = 1
            if evidence is not None:
                data = evidence.to(data)
            for buf, value in ((self.sigma_weight, mass[..., None]), (ids, occurrences[:, None, None]),
                               (self.sigma_tick, ticks[:, None, None])):
                buf.copy_(torch.where(write, value, buf))
            for buf, value in ((self.sigma_intension, vectors), (self.sigma_where, locations), (poles, data)):
                buf.copy_(torch.where(write[..., None], value[:, None, None], buf))
            poles[:, :, 0].copy_(torch.where(fresh[..., None], data[:, None], poles[:, :, 0]))
            best = mass.masked_fill(~candidates, -1).argmax(1)
            rejected = features[torch.arange(len(gate), device=gate.device), best]
            targets = torch.where(fresh[..., None], rejected[:, None], features)
            self.link_target_features.copy_(torch.where(write[..., None], targets[:, :, None].to(self.link_target_features),
                                                       self.link_target_features))
            self.link_is_fresh.logical_or_(write & fresh[..., None])
            self.link_valid.logical_or_(write)
            spike = (torch.maximum(earlier, data[:, None]).amin(-1) - earlier.amin(-1)).clamp(0., 1.)
            self.settle_links(write * spike[..., None], write * self.sigma_weight, step=step)
        stage(self, step, attach)

    @torch.no_grad()
    def route(self, mass, error, *, cost, rebate, step=None, pending=False, settled=False):
        """Distribute actual query mass over the hub, including its original member."""
        from IdentityCredit import outcome, stage
        def apply():
            w = self.sigma_weight.float()
            if pending:
                w = w * self.link_pending
            n = len(mass)
            mu = torch.zeros_like(w)
            mu[:n] = mass[..., None] * w[:n] / w[:n].sum(-1, keepdim=True).clamp_min(1.e-12)
            signal = torch.zeros_like(w)
            prices = error if settled else outcome(error, cost, rebate)
            signal[:n] = prices if pending else prices[..., None]
            self.settle_links(signal, mu, step=step)
            if pending:
                self.link_pending[:n].zero_()
        stage(self, step, apply)

    @torch.no_grad()
    def settle_links(self, outcome, mass, *, step=None, rate=.5):
        valid = self.link_valid
        routed = valid & (mass > 0) & (outcome != 0)
        self.link_mass_accum.add_(torch.where(routed, mass, 0.))
        self.link_settled.logical_or_(routed)
        w = self.sigma_weight.float()
        # The same occurrence can have one edge in each hub. Normalize
        # within that mention only, never across its earlier siblings.
        ids = self.sigma_occ.flatten(1)
        same = (ids[:, :, None] == ids[:, None, :]) & valid.flatten(1)[:, None]
        changed = valid & (same & routed.flatten(1)[:, None]).any(-1).view_as(valid)
        next_w = (w - rate * torch.where(routed, mass * outcome, 0.)).clamp_min(0.)
        total = (same * next_w.flatten(1)[:, None]).sum(-1).view_as(w)
        normalized = torch.where(total > 0, next_w / total.clamp_min(1.e-12), w)
        self.sigma_weight.copy_(torch.where(changed, normalized, w))
        if step is not None and step.active:
            self._scorer.distill(step, self.link_target_features, normalized, changed & ~self.link_is_fresh)

    def _expire_links(self, slots):
        step = getattr(self, '_credit_step', None)
        if step is None or not self._scorer.training:
            return
        from BreakPacket import current
        from LocalLearning import LocalTrainingStep
        offline = not step.active
        if offline:
            if current() is not None:
                return
            step = LocalTrainingStep(step.lr)
        from Language import round_cost
        dead = torch.zeros_like(self.sigma_active)
        dead[:len(slots)] = slots
        unused = self.link_valid & ~self.link_settled & dead[..., None]
        self.settle_links(self.sigma_weight.new_tensor(round_cost()), unused.float(), step=step)
        if offline:
            step.publish_offline()

    @torch.no_grad()
    def release_identity(self, identity):
        """Drop the ledger pin before a transient number may be reused."""
        release = self.sigma_ledger & (self.sigma_occ[..., 0] == identity)
        self.update_refs(-release.long())
        self.sigma_ledger.logical_and_(~release)

    def _reserve_slot(self, stream):
        slots, reclaim = self.reservation_plan()
        streams = torch.arange(self.batch_size, device=slots.device)
        self._clear_mask(reclaim & (streams == stream)[:, None])
        return int(slots[stream])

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
        return int(self.first_slot(hit))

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

        occupied = self.sigma_weight[s, k] > 0
        existing = occupied & (self.sigma_occ[s, k] == oid) & (oid >= 0)
        # One host address at the dictionary API boundary. Existing
        # members precede all free positions in the combined search.
        pos = int(self.first_slot(torch.cat((existing, ~occupied))))
        if pos < 0:
            raise OverflowError(f"Temporary Sigma binding slot {k} exceeded max_members={self.max_members}")
        if pos < self.max_members:
            if occ.get("predicate") is not None:
                self.sigma_predicates[s, k, pos].copy_(
                    _as_vec(occ["predicate"], self.width, device=dev, dtype=dt)
                )
            return pos

        pos -= self.max_members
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
        order: Optional[int] = None,
    ) -> tuple[int, int]:
        """Bind ``o1`` and ``o2`` into a temporary high-order ``Sigma`` concept; return ``(seat, slot)``."""
        s = int(stream)
        oid1 = int(o1.get("occ_id", -1))
        oid2 = int(o2.get("occ_id", -1))
        slot = self.binding_slot_of(s, oid1)
        if slot < 0 and oid2 >= 0:
            slot = self.binding_slot_of(s, oid2)
        if slot < 0:
            slot = self._reserve_slot(s)
            if slot < 0:
                raise OverflowError(f"Temporary Sigma bind links exhausted on stream {s} (bind_slots={self.bind_slots})")
            self._clear_slot(s, slot)
            self.sigma_active[s, slot] = True
        self.sigma_kind[s, slot] = self.KIND_BIND
        if order is not None:
            self.sigma_order[s, slot] = max(0, int(order))
        elif self.forest_order is not None:
            self.sigma_order[s, slot] = max(0, self.forest_order - 1)
        else:
            o_in = max(int(o1.get("order", -1)), int(o2.get("order", -1)))
            if o_in >= 0:
                self.sigma_order[s, slot] = o_in + 1
        self._append_member(s, slot, o1)
        self._append_member(s, slot, o2)
        self.sigma_refcount[s, slot] += 1
        self.sigma_scheduled_delete[s, slot] = False
        return int(base_symbols) + slot, slot

    @torch.no_grad()
    def allocate_concept(
        self,
        stream: int,
        *,
        intension: Any,
        order: Optional[int] = None,
        evidence: Any = (1.0, 0.0),
        where: Any = None,
        when: Any = None,
        tick: int = -1,
        occ_id: int = -1,
        base_symbols: int = 0,
    ) -> tuple[int, int]:
        """Allocate a temporary concept + pass-through symbol seat for ``apply()`` / ``dequeue()``."""
        s = int(stream)
        if not (0 <= s < self.batch_size):
            raise IndexError(f"stream index {s} out of range for batch_size={self.batch_size}")
        slot = self._reserve_slot(s)
        if slot < 0:
            raise OverflowError(f"Temporary concept slots exhausted on stream {s} (bind_slots={self.bind_slots})")
        self._clear_slot(s, slot)
        self.sigma_active[s, slot] = True
        self.sigma_kind[s, slot] = self.KIND_IDEA
        resolved_order = (0 if self.forest_order is None else self.forest_order) if order is None else int(order)
        self.sigma_order[s, slot] = max(0, resolved_order)
        self.sigma_refcount[s, slot] = 1
        self.sigma_scheduled_delete[s, slot] = False
        self._append_member(
            s,
            slot,
            {
                "occ_id": int(occ_id),
                "intension": intension,
                "evidence": evidence,
                "where": where,
                "when": when,
                "tick": int(tick),
                "weight": 1.0,
            },
        )
        return int(base_symbols) + slot, slot

    def concept_at(self, stream: int, slot: int) -> Optional[dict[str, Any]]:
        """Return metadata and unquantized intension for temporary concept ``slot``, if active."""
        s = int(stream)
        k = int(slot)
        if not (0 <= s < self.batch_size) or not (0 <= k < self.bind_slots) or not bool(self.sigma_active[s, k]):
            return None
        acts = self.sigma_activations()
        return {
            "slot": k,
            "kind": int(self.sigma_kind[s, k]),
            "order": int(self.sigma_order[s, k]),
            "intension": self.sigma_intension[s, k, 0].detach().clone(),
            "evidence": acts[s, k].detach().clone(),
            "where": self.sigma_where[s, k, 0].detach().clone(),
            "when": self.sigma_when[s, k, 0].detach().clone(),
            "tick": int(self.sigma_tick[s, k, 0]),
            "occ_id": int(self.sigma_occ[s, k, 0]),
            "refcount": int(self.sigma_refcount[s, k]),
            "scheduled_delete": bool(self.sigma_scheduled_delete[s, k]),
        }

    def initial_loop_carry(
        self,
        batch: int,
        *,
        width: int,
        device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fixed-shape 5-tensor carry for temporary concepts inside ``torch.while_loop``."""
        B = max(1, int(batch))
        Kb = self.bind_slots
        D = max(1, int(width))
        pool_tail = self.tail_activations(B, device=device, dtype=dtype)
        pool_intension = torch.zeros((B, Kb, D), device=device, dtype=dtype)
        pool_order = torch.full((B, Kb), -1, device=device, dtype=torch.long)
        pool_written = torch.zeros((B, Kb), device=device, dtype=torch.bool)
        reserved = torch.zeros((B, Kb), device=device, dtype=torch.bool)
        keep = min(B, self.batch_size)
        if keep > 0:
            w_copy = min(D, self.width)
            pool_intension[:keep, :, :w_copy].copy_(
                self.sigma_intension[:keep, :, 0, :w_copy].to(device=device, dtype=dtype)
            )
            pool_order[:keep].copy_(self.sigma_order[:keep].to(device=device))
            # A previous sentence's presentation may be replaced unless
            # another owner retained it. Explicit bindings and manually
            # allocated temporary concepts keep their own lifetimes.
            reusable = (self.sigma_presented[:keep] & (self.sigma_refcount[:keep] == 1)
                        & (self.sigma_kind[:keep] == self.KIND_IDEA))
            reserved[:keep].copy_((self.sigma_active[:keep] & ~reusable).to(device=device))
        return (pool_tail, pool_intension, pool_order, pool_written, reserved)

    @staticmethod
    def allocate_in_carry(
        pool_carry: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        gate: torch.Tensor,
        *,
        intension: torch.Tensor,
        order: torch.Tensor,
        evidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Branchless fullgraph-safe allocation of a temporary concept + pass-through symbol inside ``while_loop``."""
        pool_tail, pool_intension, pool_order, pool_written, reserved = pool_carry
        B, Kb, D = pool_intension.shape
        dev = pool_tail.device
        fire = gate.reshape(B).to(device=dev, dtype=torch.bool)
        # A sequential cursor can walk into an identity, or wrap onto
        # a live node. Reserve only a genuinely unused slot per stream.
        slot = BindSymbolLinks.reserve_tree(reserved, torch.zeros_like(pool_order), fire)
        slot_mask = fire[:, None] & (torch.arange(Kb, device=dev)[None, :] == slot[:, None])
        ev = evidence.to(device=dev, dtype=pool_tail.dtype)
        fallback = ev.new_tensor((1.0, 0.0)).expand_as(ev)
        ev = torch.where(ev.abs().sum(dim=-1, keepdim=True) > 0, ev, fallback)
        vec = intension.to(device=dev, dtype=pool_intension.dtype)
        if vec.shape[-1] > D:
            vec = vec[..., :D]
        elif vec.shape[-1] < D:
            vec = torch.cat((vec, vec.new_zeros((B, D - vec.shape[-1]))), dim=-1)
        ord_v = order.to(device=dev, dtype=pool_order.dtype).clamp_min(0)
        next_tail = torch.where(slot_mask[..., None], ev[:, None, :], pool_tail)
        next_int = torch.where(slot_mask[..., None], vec[:, None, :], pool_intension)
        next_ord = torch.where(slot_mask, ord_v[:, None], pool_order)
        next_written = pool_written | slot_mask
        return (next_tail, next_int, next_ord, next_written, reserved | slot_mask)

    @torch.no_grad()
    def _clear_mask(self, mask):
        """Clear selected slots, including every member and its provenance."""
        self._expire_links(mask)
        for name, buf in self.named_buffers():
            if not name.startswith(("sigma_", "link_")):
                continue
            fill = self._empty(name)
            buf[:len(mask)].masked_fill_(mask.view(*mask.shape, *([1] * (buf.ndim - 2))), fill)

    @torch.no_grad()
    def sync_from_carry(self, pool_carry) -> torch.Tensor:
        """Publish one fixed-size batch. Keep the count on the device."""
        tail, vectors, orders, written, _ = pool_carry
        batch = len(written)
        if batch > self.batch_size:
            self.resize_streams(batch)
        mask = written.to(self.sigma_active)
        expired = self.sigma_presented[:batch] & (self.sigma_refcount[:batch] == 1)
        self._clear_mask(mask | expired)
        self.sigma_active[:batch].logical_or_(mask)
        self.sigma_presented[:batch].logical_or_(mask)
        self.sigma_kind[:batch].masked_fill_(mask, self.KIND_IDEA)
        self.sigma_refcount[:batch].masked_fill_(mask, 1)
        self.sigma_weight[:batch, :, 0].masked_fill_(mask, 1.)

        def publish(dest, src, select):
            dest.copy_(torch.where(select, src.to(dest), dest))

        width = min(self.width, vectors.shape[-1])
        if self.forest_order is not None:
            orders = torch.full_like(orders, self.forest_order)
        publish(self.sigma_order[:batch], orders, mask)
        publish(self.sigma_intension[:batch, :, 0, :width], vectors[..., :width], mask[..., None])
        publish(self.sigma_evidence[:batch, :, 0], tail, mask[..., None])
        return mask.sum()

    @torch.no_grad()
    def update_refs(self, delta):
        """Apply net ownership changes per stream and slot before reclamation."""
        refs = self.sigma_refcount
        change = delta.to(refs)
        live = self.sigma_active & (change != 0)
        refs.copy_(torch.where(live, (refs + change).clamp_min(0), refs))
        pending = self.sigma_scheduled_delete
        pending.copy_(torch.where(live, refs == 0, pending))
        return refs

    def _change_reference(self, stream, identity, by_occ, amount):
        """Scalar compatibility boundary. Only the returned count is read back."""
        stream, identity = int(stream), int(identity)
        if not 0 <= stream < self.batch_size or identity < 0:
            return 0
        device = self.sigma_active.device
        slots = torch.arange(self.bind_slots, device=device)
        if by_occ:
            hits = ((self.sigma_occ[stream] == identity)
                    & (self.sigma_weight[stream] > 0)).any(-1) & self.sigma_active[stream]
            selected = hits & (hits.long().cumsum(0) == 1)
        else:
            selected = (slots == identity) & self.sigma_active[stream]
        mask = (torch.arange(self.batch_size, device=device) == stream)[:, None] & selected
        counts = self.update_refs(mask.long() * amount)
        return int(torch.where(mask, counts, 0).sum())

    def add_ref(self, stream: int, slot_or_occ: int, *, by_occ: bool = False) -> int:
        """Retain a live temporary symbol, cancelling any scheduled deletion."""
        return self._change_reference(stream, slot_or_occ, by_occ, 1)

    def release_ref(self, stream: int, slot_or_occ: int, *, by_occ: bool = False) -> int:
        """Schedule deletion when the last reference is released."""
        return self._change_reference(stream, slot_or_occ, by_occ, -1)

    @torch.no_grad()
    def sweep_deleted(self, stream: Optional[int] = None) -> torch.Tensor:
        """Reclaim unreferenced scheduled slots without compacting the bank."""
        dead = self.sigma_active & self.sigma_scheduled_delete & (self.sigma_refcount == 0)
        if stream is not None:
            dead &= torch.arange(self.batch_size, device=dead.device)[:, None] == stream
        self._clear_mask(dead)
        return dead.sum()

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
        )
        pos = int(self.first_slot(hit))
        if pos < 0:
            return False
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

    def spread(self, cog_state, *, gain: float = 1.0):
        """Spread activation across reserved temporary MTM neurons and their bound concept rows."""
        symbols = cog_state.symbols
        base = int(cog_state.effective_base)
        batch = min(len(symbols), self.batch_size)
        if not batch or not base or not cog_state.bind_slots:
            return cog_state
        rows = self.sigma_concept_row[:batch]
        valid = (self.sigma_active[:batch, :, None]
                 & self.link_valid[:batch] & (rows >= 0) & (rows < base))
        mass = self.sigma_weight[:batch][..., None].to(symbols)
        index = rows.clamp(0, base - 1).flatten(1)[..., None].expand(-1, -1, 2)
        member_act = symbols[:batch].gather(1, index).reshape(*rows.shape, 2)
        drive = (member_act * mass).masked_fill(~valid[..., None], -torch.inf).amax(2)
        seats = min(self.bind_slots, cog_state.bind_slots)
        tail = cog_state.bind_slice[:batch, :seats]
        drive = torch.maximum(drive[:, :seats], tail)
        live = valid[:, :seats].any(-1) & (drive.abs().sum(-1) > 0)
        drive = torch.where(live[..., None], drive, 0.)
        new_tail = torch.maximum(tail, torch.where(live[..., None], drive, 0.))
        updated = cog_state.write_bind_seats(
            torch.cat((new_tail, cog_state.bind_slice[:batch, seats:]), 1)
            if seats < cog_state.bind_slots else new_tail)
        source = (float(gain) * drive[:, :, None] * mass[:, :seats]).clamp(0., 1.)
        source = source.masked_fill(~(valid[:, :seats] & live[..., None])[..., None], -torch.inf).flatten(1, 2)
        idx_s = rows[:, :seats].clamp(0, base - 1).flatten(1)[..., None].expand(-1, -1, 2)
        out_base = updated.symbols[:batch].scatter_reduce(1, idx_s, source, 'amax')
        if batch < len(updated.symbols):
            out_base = torch.cat((out_base, updated.symbols[batch:]), 0)
        return updated.with_symbols(out_base)

    @torch.no_grad()
    def forget_temporary(self, stream: Optional[int] = None, *, min_weight: float = 2.0 ** -10) -> int:
        """Unified forgetting for temporary graph nodes and candidate slots.

        Reclaims scheduled deletions, zero-refcount seats, and expired low-weight
        members in one pass across ``BindSymbolLinks``.
        """
        reclaimed = self.sweep_deleted(stream)
        streams = range(self.batch_size) if stream is None else (int(stream),)
        for s in streams:
            if not (0 <= s < self.batch_size):
                continue
            for slot in range(self.bind_slots):
                if not bool(self.sigma_active[s, slot]):
                    continue
                if int(self.sigma_refcount[s, slot]) <= 0 and not bool(self.sigma_presented[s, slot]):
                    self._clear_slot(s, slot)
                    reclaimed += 1
                    continue
                live_members = self.link_valid[s, slot] & (self.sigma_weight[s, slot].abs() >= float(min_weight))
                if bool(self.link_valid[s, slot].any()) and not bool(live_members.any()):
                    self._clear_slot(s, slot)
                    reclaimed += 1
        return reclaimed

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


TemporaryConceptLinks = BindSymbolLinks
