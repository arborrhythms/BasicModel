"""STM, MTM and LTM share one commit boundary: the kept close.

Trial-local STM updates are functional; a discarded trial changes no retained
store. The kept close retains STM's working set, commits MTM's identities and
writes LTM's durable ideas and relations. State keys and layouts do not depend
on this module path. STMChunks shares canonical OCCURRENCE, SYMBOL, and RELATION
tags with Memory/LTM1. ShortTermMemory still owns its unchanged shift/reduce
scorer; that coupling is carried for a later round.
"""
from __future__ import annotations

import collections.abc
import copy
import hashlib
import json
import math
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from Attention import LookHistory

import torch
from architecture import STATE_WIRES, WHERE_WIRES
from torch import nn

OCCURRENCE, SYMBOL, RELATION, IDENTITY = 1, 2, 3, 4
REL_UNKNOWN, REL_ISA, REL_HASA, REL_PART, REL_IMPLIES, REL_TYPE = 0, 1, 2, 3, 4, 5
VERSION = 6
# Reserved outside both address inventories. It never consumes a learnable seat.
NULL_CONCEPT = torch.iinfo(torch.int64).max


from Layers import Layer, MeaningExpectation
from util import TheXMLConfig
from Meaning import ConceptualMeaning
from ClauseRow import ClauseRows
from EntryRead import EntryRead


@dataclass(frozen=True)
class LTMWriteRecord:
    """Deferred LTM modification recorded while LTM is read-only during a sentence."""
    target: str
    op: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


def _detach_ltm_arg(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_detach_ltm_arg(v) for v in value)
    if isinstance(value, list):
        return [_detach_ltm_arg(v) for v in value]
    if isinstance(value, dict):
        return {k: _detach_ltm_arg(v) for k, v in value.items()}
    return value


class STMFlatView(NamedTuple):
    """Flat, compacted per-stream M0/M1 view of the held STM tree nodes."""
    intension: torch.Tensor
    evidence: torch.Tensor
    order: torch.Tensor
    concept: torch.Tensor
    identity: torch.Tensor
    activity: torch.Tensor
    where: torch.Tensor
    when: torch.Tensor
    valid: torch.Tensor
    children: torch.Tensor
    refs: torch.Tensor
    op: torch.Tensor
    vine: torch.Tensor
    depth: torch.Tensor
    state: torch.Tensor = None


class MTMRememberedBuffer(NamedTuple):
    """Fixed-shape multi-``.state`` buffer of STM trees remembered into MTM.

    Each stream ``b`` holds up to ``S = max_states`` snapshots indexed by
    ``.state`` ordinates ``i / (S - 1)``. Calling :meth:`remember` snapshots
    the current held STM tree into slot ``state_index[b]``, stamps its
    ``.state`` coordinate, clears STM, and advances ``state_index[b]``.
    """

    intension: torch.Tensor
    evidence: torch.Tensor
    order: torch.Tensor
    concept: torch.Tensor
    identity: torch.Tensor
    activity: torch.Tensor
    where: torch.Tensor
    when: torch.Tensor
    valid: torch.Tensor
    children: torch.Tensor
    op: torch.Tensor
    vine: torch.Tensor
    depth: torch.Tensor
    state_code: torch.Tensor
    slot_valid: torch.Tensor
    state_index: torch.Tensor

    @staticmethod
    def empty(batch, max_states, stm_state):
        """Allocate an empty ``MTMRememberedBuffer`` matching ``stm_state`` layout."""
        B = int(batch)
        S = max(1, int(max_states))
        buf_t = stm_state[STMChunks.BUFFER]
        C = int(buf_t.shape[1])
        E = int(STMChunks.entries(stm_state))
        K = min(C, STMChunks.nodes(E))
        D = int(buf_t.shape[-1])
        dev = buf_t.device
        dt = buf_t.dtype
        ww = int(stm_state[STMChunks.WHERE].shape[-1])
        wn = int(stm_state[STMChunks.WHEN].shape[-1])
        return MTMRememberedBuffer(
            intension=buf_t.new_zeros((B, S, K, D)),
            evidence=stm_state[STMChunks.TRUTH].new_zeros((B, S, K, 2)),
            order=torch.full((B, S, K), -1, dtype=torch.long, device=dev),
            concept=torch.full((B, S, K), -1, dtype=torch.long, device=dev),
            identity=torch.full((B, S, K), -1, dtype=torch.long, device=dev),
            activity=buf_t.new_zeros((B, S, K)),
            where=stm_state[STMChunks.WHERE].new_zeros((B, S, K, ww)),
            when=stm_state[STMChunks.WHEN].new_zeros((B, S, K, wn)),
            valid=torch.zeros((B, S, K), dtype=torch.bool, device=dev),
            children=torch.full((B, S, K, 2), -1, dtype=torch.long, device=dev),
            op=torch.full((B, S, K), -1, dtype=torch.long, device=dev),
            vine=torch.full((B, S, E), -1, dtype=torch.long, device=dev),
            depth=torch.zeros((B, S), dtype=torch.long, device=dev),
            state_code=torch.zeros((B, S, 2), dtype=dt, device=dev),
            slot_valid=torch.zeros((B, S), dtype=torch.bool, device=dev),
            state_index=torch.zeros((B,), dtype=torch.long, device=dev),
        )

    @staticmethod
    def state_table(max_states, *, device=None, dtype=torch.float32):
        """Return ``[S, 2]`` ``StateEncoding`` quadrature coordinates for ``S`` slots."""
        from Spaces import StateEncoding, state_ordinates
        S = max(1, int(max_states))
        coords = state_ordinates(S, device=device, dtype=dtype)
        return StateEncoding().encode(coords).to(device=device, dtype=dtype)

    @staticmethod
    def current_state_code(buf, state_table=None):
        """Return ``[B, 2]`` ``.state`` quadrature coordinate for ``buf.state_index``."""
        S = int(buf.slot_valid.shape[1])
        if state_table is None:
            table = MTMRememberedBuffer.state_table(
                S, device=buf.intension.device, dtype=buf.intension.dtype
            )
        else:
            table = state_table.to(device=buf.intension.device, dtype=buf.intension.dtype)
        return table.index_select(0, buf.state_index.clamp(0, max(0, S - 1)))

    @staticmethod
    def remember(buf, stm_state, gate, *, state_table=None):
        """Snapshot ``stm_state`` to MTM at current ``.state``, clear STM, advance ``state_index``."""
        B, S = buf.slot_valid.shape
        active = gate.reshape(-1).bool() & (STMChunks.root(stm_state) >= 0) & (buf.state_index < S)
        cur_code = MTMRememberedBuffer.current_state_code(buf, state_table)
        stamped = STMChunks.set_state(stm_state, cur_code)
        flat = STMChunks.flat_view(stamped)
        slot_mask = active[:, None] & (
            torch.arange(S, device=active.device)[None] == buf.state_index[:, None]
        )

        def _write(old, new):
            m = slot_mask.reshape(B, S, *([1] * (old.ndim - 2)))
            return torch.where(m, new[:, None, ...].expand_as(old), old)

        new_buf = MTMRememberedBuffer(
            intension=_write(buf.intension, flat.intension.to(buf.intension)),
            evidence=_write(buf.evidence, flat.evidence.to(buf.evidence)),
            order=_write(buf.order, flat.order),
            concept=_write(buf.concept, flat.concept),
            identity=_write(buf.identity, flat.identity),
            activity=_write(buf.activity, flat.activity.to(buf.activity)),
            where=_write(buf.where, flat.where.to(buf.where)),
            when=_write(buf.when, flat.when.to(buf.when)),
            valid=_write(buf.valid, flat.valid),
            children=_write(buf.children, flat.children),
            op=_write(buf.op, flat.op),
            vine=_write(buf.vine, flat.vine),
            depth=torch.where(slot_mask, flat.depth[:, None].expand_as(buf.depth), buf.depth),
            state_code=_write(buf.state_code, cur_code.to(buf.state_code)),
            slot_valid=buf.slot_valid | slot_mask,
            state_index=torch.where(active, (buf.state_index + 1).clamp_max(S), buf.state_index),
        )
        cleared_stm = STMChunks.clear(stm_state, STMChunks.held(stm_state) & active[:, None])
        return new_buf, cleared_stm

    @staticmethod
    def attention_features(buf):
        """Compact per-slot features ``([B, S, D + 5], [B, S] valid, [B, 1] state_frac)``."""
        B, S, K, D = buf.intension.shape
        root_idx = buf.vine[..., 0] if buf.vine.shape[-1] > 0 else buf.slot_valid.new_full((B, S), -1, dtype=torch.long)
        has_root = buf.slot_valid & (root_idx >= 0)
        safe_root = root_idx.clamp(0, max(0, K - 1))
        root_gather = buf.intension.gather(2, safe_root[:, :, None, None].expand(B, S, 1, D)).squeeze(2)
        node_valid_f = buf.valid.to(buf.intension)
        node_denom = node_valid_f.sum(dim=2, keepdim=True).clamp_min(1.0)
        mean_node = (buf.intension * node_valid_f[..., None]).sum(dim=2) / node_denom
        root_intension = torch.where(has_root[..., None], root_gather, mean_node)
        valid_f = buf.slot_valid.to(buf.intension)[..., None]
        depth_f = (buf.depth.to(buf.intension) / float(max(1, buf.vine.shape[-1])))[..., None]
        ev_strength = (
            (buf.evidence.detach().amax(-1) * node_valid_f).sum(dim=2) / node_denom.squeeze(-1)
        )[..., None]
        slot_feats = torch.cat((
            root_intension.detach(),
            valid_f,
            buf.state_code.detach().to(buf.intension),
            depth_f,
            ev_strength,
        ), dim=-1) * valid_f
        state_frac = (buf.state_index.to(buf.intension) / float(max(1, S)))[:, None]
        return slot_feats, buf.slot_valid, state_frac

    @staticmethod
    def materialize_slot(buf, slot_idx, template_stm):
        """Reconstruct a full ``STMChunks`` tuple from MTM slot ``slot_idx``.

        Streams where ``~buf.slot_valid[:, slot_idx]`` keep ``template_stm``.
        """
        B, S, K, D = buf.intension.shape
        E = int(buf.vine.shape[-1])
        s = max(0, min(S - 1, int(slot_idx)))
        t_buf = template_stm[STMChunks.BUFFER]
        C = int(t_buf.shape[1])
        A = int(template_stm[STMChunks.PERCEPTS].shape[-1])
        dev = t_buf.device
        dt = t_buf.dtype
        out = list(STMChunks.empty(B, E, D, percepts=A, device=dev, dtype=dt, nodes=C))
        k_lim = min(C, K)
        n_valid = buf.valid[:, s, :k_lim]

        def _copy_node(field_idx, tensor):
            t = out[field_idx].clone()
            t[:, :k_lim] = tensor[:, s, :k_lim].to(device=t.device, dtype=t.dtype)
            out[field_idx] = t

        _copy_node(STMChunks.BUFFER, buf.intension)
        _copy_node(STMChunks.TRUTH, buf.evidence)
        _copy_node(STMChunks.ORDERS, buf.order)
        _copy_node(STMChunks.ROWS, buf.concept)
        _copy_node(STMChunks.IDENTITY, buf.identity)
        _copy_node(STMChunks.ACTIVATIONS, buf.activity)
        _copy_node(STMChunks.WHERE, buf.where)
        _copy_node(STMChunks.WHEN, buf.when)
        _copy_node(STMChunks.CHILDREN, buf.children)
        _copy_node(STMChunks.OPERATOR, buf.op)

        st_t = out[STMChunks.STATE].clone()
        st_code = buf.state_code[:, s].to(device=st_t.device, dtype=st_t.dtype)
        st_t[:, :k_lim] = torch.where(
            n_valid[..., None],
            st_code[:, None, :].expand(B, k_lim, st_t.shape[-1]),
            st_t[:, :k_lim],
        )
        out[STMChunks.STATE] = st_t

        named_t = out[STMChunks.NAMED].clone()
        named_t[:, :k_lim] = ((buf.identity[:, s, :k_lim] >= 0) & n_valid).long()
        out[STMChunks.NAMED] = named_t

        read_t = out[STMChunks.READ].clone()
        read_t[:, :k_lim] = n_valid.long()
        out[STMChunks.READ] = read_t

        slot_ok = buf.slot_valid[:, s].to(device=dev)
        if E > 0 and k_lim > 0:
            vine_s = buf.vine[:, s].to(device=dev)
            v_ok = (vine_s >= 0) & (vine_s < k_lim) & slot_ok[:, None]
            pos_vals = torch.arange(E, device=dev, dtype=torch.long)[None, :].expand(B, E)
            safe_nodes = torch.where(v_ok, vine_s.clamp(0, k_lim - 1), k_lim)
            stack_pad = torch.full((B, k_lim + 1), -1, dtype=torch.long, device=dev)
            stack_pad.scatter_(1, safe_nodes, torch.where(v_ok, pos_vals, -1))
            stack_t = out[STMChunks.STACK].clone()
            stack_t[:, :k_lim] = stack_pad[:, :k_lim]
            out[STMChunks.STACK] = stack_t

        out[STMChunks.DEPTH] = buf.depth[:, s].to(device=dev)
        return tuple(
            torch.where(slot_ok.reshape(B, *([1] * (nt.ndim - 1))), nt, ot.to(nt))
            for nt, ot in zip(out, template_stm)
        )


class STMChunks:
    """Functional operations over each row's STM tree.

    STM is one rooted tree for each row. Its right side is the vine, of at
    most ``stmCapacity`` entries (:meth:`entries`): ``STACK`` is a node's place
    on the vine counted from the head (0, the root, the first entry) to the
    end (``DEPTH - 1``, the newest), ``-1`` for a node off the vine. A rule's
    node takes the place of what it read, which hangs under it; the nodes are
    stored in a pool of places (``stmNodes`` in ``data/model.xml``, 512; a
    tree built by hand has ``2 * stmCapacity``, :meth:`nodes`), and a node
    with no place free is dropped. The pool is large because the tree is
    not reduced: every word and every operator applied keeps its node until
    the tree is computed (Alec, 2026-12-04). ``VINE`` carries the vine's
    bound as its width. ``CHILDREN`` names a rule
    node's left and right (``-1`` none; a unary node has a left alone). A
    node is held when it is on the vine or a child of a held node
    (:meth:`held`); nothing is held off the tree. The root is the head of
    the vine (:meth:`root`): ``act``, ``think`` and ``dequeue`` remove it
    (:meth:`dequeue`) and ``next`` puts it at the end (:meth:`next`). ``NAMED``
    marks a node that holds its identity's value: the mention a publication
    named (``ChunkJournal.publish``) or an identity given to the tree with
    its value; such nodes are what a refresh and the bind menu read.

    Readers address the vine newest first (:meth:`at`, :meth:`stack_indices`):
    position 0 is the end.
    """
    BUFFER, DEPTH, ORDERS, GRAMMAR, ROWS, ACTIVATIONS = range(6)
    REFS, IDENTITY, TIMELINE, STACK, READ, WHERE, WHEN = range(6, 13)
    TRUTH = 13
    HEADS = 14
    # The percepts a look returned (plan §9.17.5.10, 3): each chunk's rows
    # of the first Pi (``-1`` none) and their activity, ``attendedPercepts``
    # wide.
    PERCEPTS, PERCEPT_ACTIVITY = 15, 16
    # The tree: each node's left and right child; whether a node holds its
    # identity's value.
    CHILDREN, NAMED = 17, 18
    # The vine's bound is this field's width, ``[B, stmCapacity]``; its
    # values are not read (the vine's places are in ``STACK``).
    VINE = 19
    # The operator that made a rule's node: its concept (``-1`` for a leaf).
    # The operator is a node of the tree; no trace beside the tree names it.
    OPERATOR = 20
    # Wordline state quadrature coordinate (``[B, C, 2]``).
    STATE = 21
    OCCURRENCE, SYMBOL, RELATION = OCCURRENCE, SYMBOL, RELATION
    IDENTITY_REF, ACTION = 4, 5
    FIELDS =('buffer', 'depth', 'orders', 'grammar_orders', 'concept_rows',
              'concept_activations', 'chunk_refs', 'chunk_identity', 'chunk_timeline',
              'chunk_stack', 'chunk_read', 'chunk_where', 'chunk_when', 'chunk_truth',
              'chunk_heads', 'chunk_percepts', 'chunk_percept_activity',
              'chunk_children', 'chunk_named', 'chunk_vine',
              'chunk_operator', 'chunk_state')
    # Partition of batched STM fields into M0 (idea content/metadata) and
    # M1 (tree topology, vine stack, and relational structure).
    M0_FIELDS = ('buffer', 'orders', 'grammar_orders', 'concept_rows',
                 'concept_activations', 'chunk_identity', 'chunk_timeline',
                 'chunk_where', 'chunk_when', 'chunk_truth', 'chunk_percepts',
                 'chunk_percept_activity', 'chunk_named', 'chunk_operator',
                 'chunk_state')
    M1_FIELDS = ('chunk_refs', 'chunk_heads', 'chunk_children', 'chunk_stack',
                 'chunk_read', 'chunk_vine', 'depth')
    # Fields whose empty value is -1; the rest are zero.
    _MINUS = (ORDERS, GRAMMAR, ROWS, IDENTITY, STACK, PERCEPTS, CHILDREN, OPERATOR)
    # Fields that are not one value for each node of the tree.
    _ROW_FIELDS = (DEPTH, VINE)


    @staticmethod
    def empty(batch, capacity, width, *, percepts=None, device=None, dtype=torch.float32, nodes=None):
        """Construction only: B streams × stmCapacity chunks × conceptual width.

        Each chunk has two tagged references, two four-coordinate percept
        bands, the ``percepts`` occurrences a look returned
        (``attendedPercepts`` where not given) and its two children; each row
        has its place. Neither a word count nor a journal length can enlarge
        this set. ``nodes``: the places of the pool (``2 * capacity`` where
        not given, and never fewer).
        """
        shape = (int(batch), max(STMChunks.nodes(capacity), int(nodes or 0)))
        if min(shape) < 1 or int(width) < 0:
            raise ValueError('STM construction requires positive streams and capacity')
        if percepts is None:
            from BasicPercepts import attended_capacity
            percepts = attended_capacity()
        def longs(extra=(), fill=0):
            return torch.full((*shape, *extra), fill, dtype=torch.long, device=device)
        def floats(extra=()):
            return torch.zeros((*shape, *extra), dtype=dtype, device=device)
        return (floats((int(width),)), torch.zeros(shape[0], dtype=torch.long, device=device),
                longs(fill=-1), longs(fill=-1), longs(fill=-1), floats(),
                longs((2, 2)), longs(fill=-1), longs(), longs(fill=-1), longs(),
                floats((WHERE_WIRES,)), floats((4,)), floats((2,)), longs((2,)),
                torch.full((*shape, int(percepts)), -1, dtype=torch.int32, device=device), floats((int(percepts),)),
                longs((2,), fill=-1), longs(),
                torch.full((shape[0], int(capacity)), -1, dtype=torch.long, device=device),
                longs(fill=-1),
                floats((STATE_WIRES,)))

    @staticmethod
    def nodes(capacity):
        """The fewest places a row's tree is stored in for a vine of
        ``capacity`` entries: a binary tree over them has ``2 * capacity - 1``
        nodes. A model's pool is ``stmNodes`` (:attr:`ShortTermMemory.nodes`)."""
        return 2 * int(capacity)

    @staticmethod
    def entries(state):
        """The vine's bound, ``stmCapacity``: the width of ``VINE``."""
        return state[STMChunks.VINE].shape[1]

    @staticmethod
    def room(state):
        """``[B]`` bool: a push can be placed, the vine short of its bound and
        a place free in the tree."""
        return (state[STMChunks.DEPTH] < STMChunks.entries(state)) & ~STMChunks.held(state).all(-1)

    @staticmethod
    def held(state):
        """``[B, C]`` bool: the nodes of each row's tree, those on the vine and
        every child of a held node."""
        return (state[STMChunks.STACK] >= 0) | (STMChunks.parents(state) >= 0)

    @staticmethod
    def parents(state):
        """``[B, C]``: the node each node hangs under (``-1`` none), read from
        ``CHILDREN`` by one scatter; a write that lands nowhere goes to a
        spare column."""
        children = state[STMChunks.CHILDREN]
        B, C = children.shape[:2]
        slots = torch.arange(C, device=children.device)[None, :, None].expand(B, C, 2)
        out = torch.full((B, C + 1), -1, dtype=torch.long, device=children.device)
        target = torch.where(children >= 0, children, C)
        return out.scatter(1, target.flatten(1), slots.flatten(1))[:, :C]

    @staticmethod
    def vine(state):
        """``[B, stmCapacity]``: the node at each place of the vine counted
        from the head (``-1`` past the end)."""
        stack = state[STMChunks.STACK]
        places = torch.arange(STMChunks.entries(state), device=stack.device)[None, :, None]
        match = stack[:, None, :] == places
        found, index = match.max(-1)
        return torch.where(found, index, -1)

    @staticmethod
    def flat_view(state):
        """Compact all held tree nodes ``[B, C]`` into fixed width ``K = 2 * stmCapacity``."""
        held = STMChunks.held(state)
        B, C = held.shape
        K = min(C, STMChunks.nodes(STMChunks.entries(state)))
        slots = torch.arange(C, device=held.device)[None].expand_as(held)
        nodes = torch.where(held, slots, C).sort(-1).values[:, :K]
        valid = nodes < C
        safe = nodes.clamp_max(C - 1)
        idx_k = torch.arange(K, device=held.device)[None].expand(B, K)
        inv = torch.full((B, C + 1), -1, dtype=torch.long, device=held.device).scatter(
            1, torch.where(valid, safe, C), idx_k)
        gather = STMChunks.gather
        intension = gather(state[STMChunks.BUFFER], safe) * valid[..., None]
        evidence = gather(state[STMChunks.TRUTH], safe) * valid[..., None]
        order = torch.where(valid, gather(state[STMChunks.ORDERS], safe), -1)
        concept = torch.where(valid, gather(state[STMChunks.ROWS], safe), -1)
        identity = torch.where(valid, gather(state[STMChunks.IDENTITY], safe), -1)
        activity = gather(state[STMChunks.ACTIVATIONS], safe) * valid
        where = gather(state[STMChunks.WHERE], safe) * valid[..., None]
        when = gather(state[STMChunks.WHEN], safe) * valid[..., None]
        raw_children = gather(state[STMChunks.CHILDREN], safe)
        children = torch.where(
            valid[..., None] & (raw_children >= 0),
            inv.gather(1, raw_children.clamp(0, C - 1).flatten(1)).reshape(B, K, 2),
            -1,
        )
        refs = torch.where(valid[..., None, None], gather(state[STMChunks.REFS], safe), 0)
        op = torch.where(valid, gather(state[STMChunks.OPERATOR], safe), -1)
        chunk_state = gather(state[STMChunks.STATE], safe) * valid[..., None]
        raw_vine = STMChunks.vine(state)
        vine = torch.where(raw_vine >= 0, inv.gather(1, raw_vine.clamp(0, C - 1)), -1)
        return STMFlatView(
            intension=intension,
            evidence=evidence,
            order=order,
            concept=concept,
            identity=identity,
            activity=activity,
            where=where,
            when=when,
            valid=valid,
            children=children,
            refs=refs,
            op=op,
            vine=vine,
            depth=state[STMChunks.DEPTH],
            state=chunk_state,
        )

    @staticmethod
    def set_state(state, code):
        """Stamp ``.state`` quadrature coordinates ``[B, 2]`` or ``[2]`` onto held nodes."""
        if len(state) <= STMChunks.STATE:
            return state
        cur = state[STMChunks.STATE]
        if not torch.is_tensor(code):
            code = torch.as_tensor(code, device=cur.device, dtype=cur.dtype)
        else:
            code = code.to(device=cur.device, dtype=cur.dtype)
        if code.ndim == 1:
            code = code[None, :].expand(cur.shape[0], -1)
        held = STMChunks.held(state)[..., None]
        updated = torch.where(held, code[:, None, :].expand_as(cur), cur)
        result = list(state)
        result[STMChunks.STATE] = updated
        return tuple(result)

    @staticmethod
    def named(state):
        """``[B, C]`` bool: the held nodes that hold their identity's value."""
        return STMChunks.held(state) & (state[STMChunks.NAMED] > 0)

    @staticmethod
    def leaf_order(state, value=None):
        """Each row's leaves in the order a preorder walk meets them (root,
        then left, then right), ``[B, C]`` slots (``-1`` after them): every
        vine entry's subtree in the vine's order, each rule node's left
        before its right. A leaf is a held node with no child.
        Each node's count of leaves, then the place of its first leaf, by
        rounds of relaxation over the children and the vine; a write that
        lands nowhere goes to a spare column."""
        children, stack = state[STMChunks.CHILDREN], state[STMChunks.STACK]
        B, C = stack.shape
        held = STMChunks.held(state)
        left, right = children[..., 0], children[..., 1]
        leaf = held & (left < 0)
        def of(t, index):
            return torch.where(index >= 0, t.gather(1, index.clamp_min(0)), 0)
        size = leaf.long()
        for _ in range(C):
            size = torch.where(held & (left >= 0), of(size, left) + of(size, right), leaf.long())
        # A vine entry starts after the leaves of the entries before it.
        before = (stack[:, None, :] >= 0) & (stack[:, None, :] < stack[:, :, None])
        start = torch.where(stack >= 0, (before * size[:, None, :]).sum(-1), -1)
        spare = torch.full((B, 1), -1, dtype=torch.long, device=stack.device)
        for _ in range(C):
            known = start >= 0
            for child, first in ((left, start), (right, start + of(size, left))):
                hit = known & (child >= 0)
                widened = torch.cat((start, spare), 1)
                widened = widened.scatter(1, torch.where(hit, child, C), torch.where(hit, first, -1))
                start = torch.where(widened[:, :C] >= 0, widened[:, :C], start)
        slots = torch.arange(C, device=stack.device)[None].expand(B, C)
        out = torch.full((B, C + 1), -1, dtype=torch.long, device=stack.device)
        placed = leaf & (start >= 0)
        out = out.scatter(1, torch.where(placed, start, C), torch.where(placed, slots, -1))
        return out[:, :C]

    @staticmethod
    def name_operator(state, choice):
        """Write the operator a choice names on the node its rule made: the
        node that stands, after the rule, where the rule read (the end of the
        vine for a binary rule, its entry for a unary). For a writer that
        applies the rule with a choice of its own (the journal). Nothing is
        written where the choice names none or the rule left no node."""
        operator = getattr(choice, 'operator', None)
        if operator is None:
            return state
        kind = choice.kind
        active = choice.applied.bool() & ((kind == 1) | (kind == 2))
        target = STMChunks.at(state, torch.where(kind == 2, choice.position, 0))
        made = STMChunks.gather(state[STMChunks.CHILDREN][..., 0], target.clamp_min(0)[:, None])[:, 0] >= 0
        result = list(state)
        result[STMChunks.OPERATOR] = STMChunks.write(
            state[STMChunks.OPERATOR], target, operator.to(target.device), active & (target >= 0) & made)
        return tuple(result)

    @staticmethod
    def prefix(state, *, right_first=None, parent=None):
        """Each row's nodes read in prefix order, ``[B, C]`` (``-1`` after
        them): every vine entry's subtree from the head to the end, each
        operator's node before its left and its right. An optional per-node
        right_first mask changes visit order only. Each node's
        successor is its left child, else what follows its subtree (its
        right sibling, else what follows its parent's, else the next vine
        entry); the successors and then each node's distance to the end are
        resolved by reading twice as far each round, so the rounds grow
        with the logarithm of the pool and not with the tree's depth."""
        children, stack, depth = state[STMChunks.CHILDREN], state[STMChunks.STACK], state[STMChunks.DEPTH]
        B, C = stack.shape
        rounds = max(1, C.bit_length())
        if parent is None:
            parent = STMChunks.parents(state)
        held = (stack >= 0) | (parent >= 0)
        left, right = children[..., 0], children[..., 1]
        if right_first is not None:
            # A pending operator may have only one child. Visit whichever
            # child is present without changing the stored grammatical roles.
            reverse = (right_first | (left < 0)) & (right >= 0)
            left, right = torch.where(reverse, right, left), torch.where(reverse, left, right)
        slots = torch.arange(C, device=stack.device)[None].expand(B, C)
        above = parent.clamp_min(0)
        sibling = right.gather(1, above)
        direct = (parent >= 0) & (left.gather(1, above) == slots) & (sibling >= 0)
        vine = STMChunks.vine(state)
        entries = vine.shape[1]
        following = torch.where((stack >= 0) & (stack + 1 < depth[:, None]),
                                vine.gather(1, (stack + 1).clamp(0, max(entries - 1, 0))), C)
        # What follows a node's subtree; C is the end.
        leaves = torch.where(direct, sibling, torch.where(stack >= 0, following, C))
        resolved = direct | (stack >= 0) | (parent < 0)
        defer = torch.where(resolved, slots, above)
        for _ in range(rounds):
            ready = resolved.gather(1, defer)
            leaves = torch.where(~resolved & ready, leaves.gather(1, defer), leaves)
            defer = torch.where(resolved | ready, defer, defer.gather(1, defer))
            resolved = resolved | ready
        successor = torch.where(held, torch.where(left >= 0, left, leaves), C)
        end = torch.full((B, 1), C, dtype=torch.long, device=stack.device)
        jump = torch.cat((successor, end), 1)
        distance = torch.cat((held.long(), torch.zeros_like(end)), 1)
        for _ in range(rounds):
            distance = distance + distance.gather(1, jump)
            jump = jump.gather(1, jump)
        start = torch.where(depth > 0, vine[:, 0].clamp_min(0), C)
        total = distance.gather(1, start[:, None])
        rank = total - distance[:, :C]
        out = torch.full((B, C + 1), -1, dtype=torch.long, device=stack.device)
        placed = held & (rank >= 0) & (rank < C)
        return out.scatter(1, torch.where(placed, rank, C), torch.where(placed, slots, -1))[:, :C]

    @staticmethod
    def root(state):
        """``[B]``: each row's root, the head of its vine (``-1`` with no
        node): what ``act``, ``think`` and ``dequeue`` remove."""
        return torch.where(state[STMChunks.DEPTH] > 0, STMChunks.vine(state)[:, 0], -1)

    @staticmethod
    def next(state, gate):
        """``next``: each gated row's root, with what is under
        it, leaves the head of the vine and stands at its end; the entry
        after it is the root. A reader of the root so meets each entry in
        turn and comes round. A row with one entry or none is unchanged."""
        stack, depth = state[STMChunks.STACK], state[STMChunks.DEPTH]
        turn = (gate.reshape(-1).bool() & (depth > 1))[:, None]
        result = list(state)
        result[STMChunks.STACK] = torch.where(
            turn & (stack >= 0), torch.where(stack == 0, depth[:, None] - 1, stack - 1), stack)
        return tuple(result)

    @staticmethod
    def spoken(state, gate):
        """The nodes ``act`` speaks under each gated row's root, in the order
        a preorder walk meets them (:meth:`prefix`), so the surface order is
        the tree's: each node that holds percepts, and each leaf that holds a
        value alone (a part a reverse rule left, :meth:`split`). Returns the
        nodes ``[B, K]`` and which are present ``[B, K]``, ``K`` at most two
        for each entry of the vine. A node with children and no percepts is
        never one: it is spoken by its leaves."""
        root = STMChunks.root(state)
        C = state[STMChunks.STACK].shape[1]
        slots = torch.arange(C, device=root.device)[None]
        at = (gate.reshape(-1).bool() & (root >= 0))[:, None] & (slots == root[:, None])
        speaks = STMChunks.under(state, at) & ((state[STMChunks.PERCEPTS] >= 0).any(-1)
                                               | (state[STMChunks.CHILDREN][..., 0] < 0))
        order = STMChunks.prefix(state)
        chosen = (order >= 0) & speaks.gather(1, order.clamp_min(0))
        K = min(C, STMChunks.nodes(STMChunks.entries(state)))
        places = torch.where(chosen, slots, C).sort(-1).values[:, :K]
        present = places < C
        return order.gather(1, places.clamp_max(C - 1)).clamp_min(0), present

    @staticmethod
    def act(state, gate):
        """What each gated row's root holds, with what is under it, as
        readings (:meth:`held_percepts`), a column for each node
        :meth:`spoken` gives, in its order: what ``act`` takes down the way
        back and paints, and ``imagine`` lights. A leaf that holds a value
        alone has its column and no percepts in it (:meth:`unspoken` gives
        its value). The root is read and stays."""
        nodes, present = STMChunks.spoken(state, gate)
        percepts = STMChunks.gather(state[STMChunks.PERCEPTS], nodes)
        held = present[..., None] & (percepts >= 0)
        holds = held.any(-1, keepdim=True)
        return (torch.where(held, percepts, -1),
                STMChunks.gather(state[STMChunks.PERCEPT_ACTIVITY], nodes) * held,
                STMChunks.gather(state[STMChunks.WHERE], nodes) * holds)

    @staticmethod
    def unspoken(state, gate):
        """The leaves under each gated row's root that hold a value and no
        percepts, in the columns of :meth:`act`: their values ``[B, K, D]``,
        their ``.where`` bands ``[B, K, wires]`` and which columns they are
        ``[B, K]``."""
        nodes, present = STMChunks.spoken(state, gate)
        alone = present & ~(STMChunks.gather(state[STMChunks.PERCEPTS], nodes) >= 0).any(-1)
        return (STMChunks.gather(state[STMChunks.BUFFER], nodes) * alone[..., None],
                STMChunks.gather(state[STMChunks.WHERE], nodes) * alone[..., None], alone)

    @staticmethod
    def paint(painted, readings):
        """The readings ``readings`` (:meth:`act`) put beside those already
        painted: ``painted`` is ``(percepts, activity, where, count)``, the
        first three as :meth:`held_percepts` gives them and ``count``
        ``[B]`` the columns filled. A reading with no column left is not
        painted."""
        percepts, activity, where, count = painted
        new = (readings[0] >= 0).any(-1)                                   # [B, columns]
        columns = percepts.shape[1]
        # Each new reading's column, after those filled; the column past the
        # last takes what does not fit and is cut off.
        target = torch.where(new, count[:, None] + new.long().cumsum(1) - 1, columns).clamp_max(columns)

        def put(old, value):
            wide = torch.cat((old, old[:, :1]), 1)
            index = target.reshape(*target.shape, *([1] * (old.ndim - 2))).expand_as(value)
            return wide.scatter(1, index, value.to(old))[:, :columns]
        return (put(percepts, readings[0]), put(activity, readings[1]), put(where, readings[2]),
                (count + new.sum(-1)).clamp_max(columns))

    @staticmethod
    def dequeue(state, gate):
        """Each gated row's root, the oldest entry, is removed with what is
        under it: ``dequeue`` drops it, ``act`` and ``think`` remove it after
        using it (the caller reads it first, :meth:`act`). The entry after
        it is the root."""
        root = STMChunks.root(state)
        slots = torch.arange(state[STMChunks.STACK].shape[1], device=root.device)[None]
        return STMChunks.clear(state, (gate.reshape(-1).bool() & (root >= 0))[:, None] & (slots == root[:, None]))

    @staticmethod
    def split(state, gate, left, right, binary):
        """A reverse rule's place in the tree: each gated row's root, the
        oldest entry, is removed with what is under it, and its parts stand
        in its place, ``left`` ``[B, D]`` the root and, where ``binary``
        ``[B]``, ``right`` after it; every later entry keeps its order after
        them. The parts are leaves that hold a value alone: no percepts, no
        operator, no children (Alec, 2026-12-08: a reverse rule on an entry
        the tree composed gives "The learned inverse", not the children it
        kept). A row with no root, or with no room for the parts (a binary
        split on a full vine, or too few places free once the root is gone),
        is unchanged. The values keep their gradient."""
        root = STMChunks.root(state)
        binary = binary.reshape(-1).bool()
        slots = torch.arange(state[STMChunks.STACK].shape[1], device=root.device)[None]
        at = (root >= 0)[:, None] & (slots == root[:, None])
        parts = 1 + binary.long()
        free = (~STMChunks.held(state) | STMChunks.under(state, at)).sum(-1)
        live = (gate.reshape(-1).bool() & (root >= 0) & (free >= parts)
                & (~binary | (state[STMChunks.DEPTH] < STMChunks.entries(state))))
        state = STMChunks.clear(state, at & live[:, None])
        made = []
        # Each part is allocated at the end of the vine, so that the second
        # allocation cannot take the first's place; then the parts move to
        # the head.
        for take, value in ((live, left), (live & binary, right)):
            depth = state[STMChunks.DEPTH]
            state, node = STMChunks.allocate_chunk(state, take)
            result = list(state)
            result[STMChunks.STACK] = STMChunks.write(state[STMChunks.STACK], node, depth, take)
            result[STMChunks.BUFFER] = STMChunks.write(state[STMChunks.BUFFER], node,
                                                       value.to(state[STMChunks.BUFFER]), take)
            result[STMChunks.DEPTH] = depth + take.long()
            state = tuple(result)
            made.append(node)
        first, second = made
        stack = state[STMChunks.STACK]
        is_first, is_second = slots == first[:, None], slots == second[:, None]
        moved = torch.where(live[:, None] & (stack >= 0) & ~is_first & ~is_second, stack + parts[:, None], stack)
        moved = torch.where(is_first, 0, torch.where(is_second, 1, moved))
        result = list(state)
        result[STMChunks.STACK] = moved
        state = tuple(result)
        return STMChunks.read(state, torch.stack((first, second), -1), torch.stack((live, live & binary), -1))

    @staticmethod
    def swap_node(state, query):
        """The node a swap acts on, ``[B]`` (``-1`` none): of the held nodes a
        binary rule made, the one whose value best matches ``query`` ``[B, D]``,
        a score for each node as the bind menu scores chunks."""
        value = state[STMChunks.BUFFER]
        width = min(value.shape[-1], query.shape[-1])
        score = (value[..., :width] * query[:, None, :width].to(value)).sum(-1)
        binary = STMChunks.held(state) & (state[STMChunks.CHILDREN][..., 1] >= 0)
        score = score.detach().masked_fill(~binary, -torch.inf)
        return torch.where(binary.any(-1), score.argmax(-1), -1)


    @staticmethod
    def locate(state, where, *, band=WHERE):
        """Resolve an occupied chunk by an exact where or when band."""
        if band not in (STMChunks.WHERE, STMChunks.WHEN):
            raise ValueError('chunk lookup requires the WHERE or WHEN band')
        where = torch.as_tensor(where, device=state[band].device, dtype=state[band].dtype)
        where = where.expand(state[band].shape[0], state[band].shape[-1])
        match = (state[band] == where[:, None]).all(-1) & (state[STMChunks.READ] > 0)
        return torch.where(match.any(-1), match.long().argmax(-1), -1)


    @staticmethod
    def gather(value, indices):
        if not value.requires_grad:
            B, C = indices.shape[0], value.shape[1]
            idx = indices.reshape(B, -1)
            idx = torch.where(idx < 0, idx + C, idx)
            flat = value.expand(B, *value.shape[1:]).reshape(B, C, -1)
            out = flat.gather(1, idx.unsqueeze(-1).expand(B, idx.shape[1], flat.shape[2]))
            return out.reshape(B, *indices.shape[1:], *value.shape[2:])
        # By index, not gather: the backward keeps the indices and not a
        # copy of ``value``.
        streams = torch.arange(value.shape[0], device=indices.device)
        return value[streams.reshape(-1, *([1] * (indices.ndim - 1))), indices]


    @staticmethod
    def at(state, position=0):
        """The node at a newest-first vine position (0 the end); -1 when absent."""
        depth = state[STMChunks.DEPTH]
        if isinstance(position, int):
            place = depth - (1 + position)
        elif torch.is_tensor(position) and position.device == depth.device:
            place = depth - 1 - position
        else:
            place = depth - 1 - torch.as_tensor(position, device=depth.device)
        match = (state[STMChunks.STACK] == place[:, None]) & (place[:, None] >= 0)
        found, idx = match.max(-1)
        return torch.where(found, idx, -1)


    @staticmethod
    def stack_indices(state):
        """``[B, stmCapacity]``: the node at each newest-first vine position,
        -1 past the head."""
        stack, depth = state[STMChunks.STACK], state[STMChunks.DEPTH]
        place = depth[:, None] - 1 - torch.arange(STMChunks.entries(state), device=stack.device)[None]
        match = (stack[:, None, :] == place[:, :, None]) & (place[:, :, None] >= 0)
        found, idx = match.max(-1)
        return torch.where(found, idx, -1)


    @staticmethod
    def by_node(state, positional):
        """A newest-first vine view ``[B, stmCapacity, ...]`` laid on the
        tree's places ``[B, C, ...]``: each position's value at its node,
        zero at every node off the vine."""
        indices = STMChunks.stack_indices(state)
        B, C = state[STMChunks.STACK].shape
        out = positional.new_zeros(B, C + 1, *positional.shape[2:])
        target = torch.where(indices >= 0, indices, C)
        target = target.reshape(*target.shape, *([1] * (positional.ndim - 2))).expand_as(positional)
        return out.scatter(1, target, positional)[:, :C]

    @staticmethod
    def stack_view_with_indices(state):
        """Return ``(stack_view, stack_indices)`` while computing stack indices once."""
        indices = STMChunks.stack_indices(state)
        result = []
        for field, value in enumerate(state[:6]):
            if field == STMChunks.DEPTH:
                result.append(value)
                continue
            member = STMChunks.gather(value, indices.clamp_min(0))
            mask = (indices >= 0).reshape(*indices.shape, *([1]*(value.ndim-2)))
            result.append(torch.where(mask, member, -1 if field in (STMChunks.ORDERS, STMChunks.GRAMMAR, STMChunks.ROWS) else 0))
        return tuple(result), indices

    @staticmethod
    def buffer_stack_view(state):
        """A read-only positional view of only ``STMChunks.BUFFER``."""
        indices = STMChunks.stack_indices(state)
        value = state[STMChunks.BUFFER]
        member = STMChunks.gather(value, indices.clamp_min(0))
        mask = (indices >= 0).reshape(*indices.shape, *([1] * (value.ndim - 2)))
        return torch.where(mask, member, 0)

    @staticmethod
    def stack_view(state):
        """A read-only positional view for grammar and legacy stack consumers."""
        return STMChunks.stack_view_with_indices(state)[0]

    @staticmethod
    def parse_table_empty(state, width: int, *, dtype=torch.float32, fill=0):
        """``[B, stmNodes, width]`` parse table indexed by STM tree node slot."""
        B, C = state[STMChunks.STACK].shape
        return state[STMChunks.BUFFER].new_full((B, C, int(width)), fill, dtype=dtype)

    @staticmethod
    def parse_write(table, physical, values, gate):
        """Write ``values`` ``[B, width]`` at node ``physical`` ``[B]`` where ``gate`` ``[B]``."""
        return STMChunks.write(table, physical, values.to(table), gate)

    @staticmethod
    def parse_read(table, physical):
        """Gather ``[B, width]`` from node ``physical`` ``[B]`` (zeros where ``physical < 0``)."""
        valid = physical >= 0
        gathered = STMChunks.gather(table, physical.clamp_min(0)[:, None])[:, 0]
        return torch.where(valid.reshape(-1, *([1] * (gathered.ndim - 1))), gathered, 0)


    @staticmethod
    def request_width(capacity, width):
        """The width of :meth:`request_view` for a stack of ``capacity``
        entries of ``width`` values: each entry's value and six scalars, and
        the depth."""
        return int(capacity) * (int(width) + 6) + 1 if int(capacity) else 0

    @staticmethod
    def request_view(state):
        """The whole stack as ``attend`` reads it, ``[B, capacity * (width +
        6) + 1]``, detached. Entries are taken newest first by stack
        position; for each, its value (BUFFER), its occupancy (one where an
        entry is at that position), its order and grammar order (each plus
        one, so that none is zero), its activation and the kinds of its two
        references (REFS); a position with no entry is all zeros. The
        depth closes it."""
        state = tuple(value.detach() for value in state)
        view, indices = STMChunks.stack_view_with_indices(state)
        present = indices >= 0
        kinds = STMChunks.gather(state[STMChunks.REFS][..., 0], indices.clamp_min(0))      # [B, C, 2]
        kinds = torch.where(present[..., None], kinds, 0)
        buffer = view[STMChunks.BUFFER]
        scalars = torch.stack((present.to(buffer), (view[STMChunks.ORDERS] + 1).to(buffer),
                               (view[STMChunks.GRAMMAR] + 1).to(buffer), view[STMChunks.ACTIVATIONS].to(buffer),
                               *kinds.to(buffer).unbind(-1)), -1)
        entries = torch.cat((buffer, scalars), -1).flatten(1)
        return torch.cat((entries, view[STMChunks.DEPTH].to(buffer)[:, None]), -1)


    @staticmethod
    def write(value, indices, member, gate):
        positions = torch.arange(value.shape[1], device=value.device)[None]
        mask = gate.reshape(-1, 1) & (indices[:, None] >= 0) & (positions == indices[:, None])
        return torch.where(mask.reshape(*mask.shape, *([1]*(value.ndim-2))), member[:, None], value)


    @staticmethod
    def under(state, mask):
        """``[B, C]`` bool: the nodes ``mask`` and every node under them.
        Each round reads the mask twice as far up the tree (the parent, then
        its parent's parent, ...)."""
        up = STMChunks.parents(state)
        for _ in range(max(1, (mask.shape[1] - 1).bit_length())):
            mask = mask | (mask.gather(1, up.clamp_min(0)) & (up >= 0))
            up = torch.where(up >= 0, up.gather(1, up.clamp_min(0)), -1)
        return mask

    @staticmethod
    def clear(state, mask):
        """Clear the nodes ``mask`` ``[B, C]`` and every node under them. A
        cleared node leaves its parent's children and the vine; the vine
        closes up behind it, so its places stay counted from the head."""
        C = mask.shape[1]
        mask = STMChunks.under(state, mask)
        result = list(state)
        masks = {}
        for field, value in enumerate(state):
            if field in STMChunks._ROW_FIELDS:
                continue
            ndim = value.ndim
            selected = masks.get(ndim)
            if selected is None:
                selected = masks[ndim] = mask.reshape(*mask.shape, *([1] * (ndim - 2)))
            result[field] = torch.where(selected, -1 if field in STMChunks._MINUS else 0, value)
        kept = result[STMChunks.CHILDREN]
        gone = (kept >= 0) & mask.gather(1, kept.clamp_min(0).flatten(1)).reshape(kept.shape)
        result[STMChunks.CHILDREN] = torch.where(gone, -1, kept)
        stack = result[STMChunks.STACK]
        on = stack >= 0
        # The vine closes up: each entry's place is the count of entries
        # that stand before it.
        taken = torch.zeros(stack.shape[0], C + 1, dtype=torch.long, device=stack.device)
        taken = taken.scatter(1, torch.where(on, stack.clamp(0, C - 1), C), 1)[:, :C]
        rank = (taken.cumsum(1) - taken).gather(1, stack.clamp(0, C - 1))
        result[STMChunks.STACK] = torch.where(on, rank, -1)
        result[STMChunks.DEPTH] = on.sum(-1)
        return tuple(result)


    @staticmethod
    def allocate_chunk(state, gate):
        """Return (cleared state, index): a node no tree holds, the first
        never read, else the oldest read; a row whose tree holds every node
        refuses with -1 (the new node is dropped)."""
        off = ~STMChunks.held(state)
        free = off & (state[STMChunks.READ] == 0)
        oldest = state[STMChunks.READ].masked_fill(~off, torch.iinfo(torch.long).max).argmin(-1)
        has_free, free_idx = free.max(-1)
        index = torch.where(has_free, free_idx, oldest)
        valid = gate.reshape(-1).bool() & off.any(-1)
        index = torch.where(valid, index, -1)
        mask = torch.arange(off.shape[1], device=off.device)[None] == index[:, None]
        return STMChunks.clear(state, mask), index


    @staticmethod
    def read(state, indices, gate=None, *, count=None):
        """Refresh only actual reads; enumerating an offered bind calls no read.
        A read is marked by the count of reads so far, not by a time."""
        if indices.ndim == 1:
            indices = indices[:, None]
        if gate is None:
            gate = torch.ones_like(indices, dtype=torch.bool)
        elif gate.ndim == 1:
            gate = gate[:, None]
        count = state[STMChunks.READ].amax(-1)+1 if count is None else torch.as_tensor(count, device=indices.device).expand(indices.shape[0])
        positions = torch.arange(state[STMChunks.STACK].shape[1], device=indices.device)[None, :, None]
        touched = ((positions == indices[:, None]) & gate[:, None] & (indices[:, None] >= 0)).any(-1)
        result = list(state)
        result[STMChunks.READ] = torch.where(touched, count[:, None], state[STMChunks.READ])
        return tuple(result)


    @staticmethod
    def deposit(state, value, gate, *, order=None, grammar_order=None, row=None,
                activation=None, refs=None, identity=None, timeline=None,
                where=None, when=None, truth=None, count=None, named=False,
                chunk_state=None):
        """Push one arrival at the end of the vine; with the vine at its bound
        or every place held it is dropped (index -1)."""
        before = state
        state, index = STMChunks.allocate_chunk(state, gate.reshape(-1).bool() & STMChunks.room(state))
        active = index >= 0
        result = list(state)
        b = value.shape[0]
        defaults = {STMChunks.BUFFER:value, STMChunks.ORDERS:order, STMChunks.GRAMMAR:grammar_order, STMChunks.ROWS:row,
                    STMChunks.ACTIVATIONS:activation, STMChunks.REFS:refs, STMChunks.IDENTITY:identity,
                    STMChunks.TIMELINE:timeline, STMChunks.WHERE:where, STMChunks.WHEN:when, STMChunks.TRUTH:truth,
                    STMChunks.STATE:chunk_state}
        for field, member in defaults.items():
            if member is None:
                continue
            member = torch.as_tensor(member, device=state[field].device, dtype=state[field].dtype)
            member = member.expand(b, *state[field].shape[2:])
            result[field] = STMChunks.write(state[field], index, member, active)
        result[STMChunks.STACK] = STMChunks.write(state[STMChunks.STACK], index, before[STMChunks.DEPTH], active)
        result[STMChunks.NAMED] = STMChunks.write(state[STMChunks.NAMED], index, torch.full_like(index, int(named)), active)
        result[STMChunks.DEPTH] = before[STMChunks.DEPTH] + active.long()
        reads = before[STMChunks.READ].amax(-1)+1 if count is None else count
        out = STMChunks.read(tuple(result), index, active, count=reads)
        out = tuple(t.clone() if t is prev else t for t, prev in zip(out, before))
        return out, index


    @staticmethod
    def hold(state, percepts, activity, gate, slot):
        """Keep what a look returned, its rows of the first Pi ``percepts``
        ``[B, A]`` (``-1`` none) and their activity ``[B, A]``, in the chunk
        ``slot`` ``[B]`` of the unit ``enqueue`` placed, in the rows ``gate``
        where ``slot`` is above ``-1``. A look alone keeps nothing in STM:
        what it returned stands in the loop's own buffer until a ``enqueue``
        (Alec, 2026-12-05). Returns the state and the chunk ``[B]`` (``-1``
        none)."""
        live = gate.reshape(-1).bool() & (slot >= 0)
        state = list(state)
        state[STMChunks.PERCEPTS] = STMChunks.write(state[STMChunks.PERCEPTS], slot,
            percepts.to(state[STMChunks.PERCEPTS]), live)
        state[STMChunks.PERCEPT_ACTIVITY] = STMChunks.write(state[STMChunks.PERCEPT_ACTIVITY], slot,
            activity.to(state[STMChunks.PERCEPT_ACTIVITY]), live)
        return tuple(state), torch.where(live, slot, -1)

    @staticmethod
    def forget_percepts(state, gate):
        """At a sentence's opening, in the rows ``gate``: the percepts the
        last sentence's pushes kept go; they are of another bank."""
        gate = gate.reshape(-1).bool()
        state = list(state)
        state[STMChunks.PERCEPTS] = torch.where(gate[:, None, None], -1, state[STMChunks.PERCEPTS])
        state[STMChunks.PERCEPT_ACTIVITY] = torch.where(
            gate[:, None, None], 0., state[STMChunks.PERCEPT_ACTIVITY])
        return tuple(state)

    @staticmethod
    def held_percepts(state, only=None):
        """Each chunk's rows of the first Pi, their activity and its ``.where``
        band, ``[B, chunks, A]``, ``[B, chunks, A]`` and ``[B, chunks,
        wires]`` (``-1``, nothing, where none): a chunk that leaves STM, or
        that an arrival takes, is cleared, and its percepts with it.
        ``only`` ``[B, C]`` bool: the nodes read (every node where not
        given)."""
        percepts = state[STMChunks.PERCEPTS]
        held = (percepts >= 0).any(-1)
        if only is not None:
            held = held & only
        activity = state[STMChunks.PERCEPT_ACTIVITY] * (percepts >= 0)
        where = state[STMChunks.WHERE] * held[..., None]
        # The chunks that hold percepts, side by side: the readings do not
        # grow with the pool. At most two for each entry of the vine, the
        # first by place.
        C = held.shape[1]
        columns = min(C, STMChunks.nodes(STMChunks.entries(state)))
        slots = torch.arange(C, device=held.device)[None].expand_as(held)
        nodes = torch.where(held, slots, C).sort(-1).values[:, :columns]
        present = nodes < C
        nodes = nodes.clamp_max(C - 1)
        return (torch.where(present[..., None], STMChunks.gather(percepts, nodes), -1),
                STMChunks.gather(activity, nodes) * present[..., None],
                STMChunks.gather(where, nodes) * present[..., None])

    @staticmethod
    def resolve_top_reference(state, value, row, order, activation, gate):
        index = STMChunks.at(state)
        gate = gate.reshape(-1).bool() & (index >= 0) & (row.reshape(-1) >= 0)
        result = list(state)
        for field, member in ((STMChunks.BUFFER,value), (STMChunks.ROWS,row), (STMChunks.ORDERS,order), (STMChunks.ACTIVATIONS,activation)):
            result[field] = STMChunks.write(state[field], index, member.reshape(value.shape[0], *state[field].shape[2:]), gate)
        return tuple(result)


    @staticmethod
    def soft_reset_rows(state, gate):
        """A sentence's end: each gated row's tree cleared."""
        return STMChunks.clear(state, gate.reshape(-1, 1).bool() & STMChunks.held(state))


    @staticmethod
    def keep_close(state, gate, *, refs, value=None, when=None):
        """The kept close: the end of the vine becomes the tree's one node, its
        idea, and every other node is cleared."""
        top = STMChunks.at(state)
        active = gate.reshape(-1).bool() & (top >= 0)
        positions = torch.arange(state[STMChunks.STACK].shape[1], device=top.device)[None]
        result = list(STMChunks.clear(state, active[:, None] & STMChunks.held(state) & (positions != top[:, None])))
        for field, member in ((STMChunks.REFS,refs), (STMChunks.BUFFER,value), (STMChunks.WHEN,when)):
            if member is not None:
                result[field] = STMChunks.write(result[field], top, member, active)
        return STMChunks.read(tuple(result), top, active)


    @staticmethod
    def identity_sources(state, identities, timelines, *, exclude=None):
        """Locate the named node of the tree that holds an identity and
        timeline (:attr:`NAMED`), one that names the identity first; never
        the node ``exclude`` (the reader itself) where it is given."""
        match = ((identities[..., None] == state[STMChunks.IDENTITY][:, None])
                 & (timelines[..., None] == state[STMChunks.TIMELINE][:, None])
                 & STMChunks.named(state)[:, None] & (identities[..., None] >= 0))
        if exclude is not None:
            slots = torch.arange(match.shape[-1], device=match.device)
            match = match & (slots != exclude[..., None])
        field = match & ((state[STMChunks.REFS][:,None,:,0,0] == STMChunks.SYMBOL)
                         | (state[STMChunks.REFS][:,None,:,0,0] == STMChunks.IDENTITY_REF))
        match = torch.where(field.any(-1)[...,None],field,match)
        return match.long().argmax(-1), match.any(-1)


    @staticmethod
    def refresh(state, indices, gate=None, *, witness=False):
        """Read the current value of a bound identity/timeline from the tree."""
        identities = STMChunks.gather(state[STMChunks.IDENTITY], indices.clamp_min(0))
        timelines = STMChunks.gather(state[STMChunks.TIMELINE], indices.clamp_min(0))
        sources, available = STMChunks.identity_sources(state, identities, timelines, exclude=indices)
        available = available & (indices >= 0)
        if gate is not None:
            available &= gate
        values = torch.where(available[..., None], STMChunks.gather(state[STMChunks.BUFFER], sources),
                             STMChunks.gather(state[STMChunks.BUFFER], indices.clamp_min(0)))
        state = STMChunks.read(state, torch.where(available, sources, -1), available)
        result = STMChunks.read(state, indices, gate), values
        if witness:
            record = torch.stack((sources, identities, timelines), -1)
            return (*result, torch.where(available[..., None], record, -1))
        return result


    @staticmethod
    def bind_menu(state, mention, *, discourse=None, orders=None, exclusions=None, codebook=None):
        """Fixed variants: dummy first, then each identity the discourse holds
        (``discourse``: the identities MTM holds at the front of the symbol
        array, :func:`PrependedSymbols.discourse`), then each named node of
        this sentence's tree (:attr:`NAMED`, an identity it published). A
        referent of an earlier sentence is read from the discourse alone.
        Returns the points, the identities, each column's place (the
        discourse's ``P`` places, then the tree's nodes; ``-1`` the dummy),
        whether it is offered, and each column's order."""
        batch, positions, width = mention.shape
        if discourse is None:
            none = torch.full((batch, 0), -1, dtype=torch.long, device=mention.device)
            discourse = (mention.new_zeros(batch, 0, width), none, none, none)
        values, ids, ranks, _ = discourse
        values = values[..., :width].to(mention)
        if values.shape[-1] < width:
            values = torch.nn.functional.pad(values, (0, width - values.shape[-1]))
        # The named nodes of the tree, at most two for each entry of the vine
        # (the first by place): the menu does not grow with the pool.
        discourse_places = ids.shape[1]
        named = STMChunks.named(state) & (state[STMChunks.IDENTITY] >= 0)
        C = named.shape[1]
        columns = min(C, STMChunks.nodes(STMChunks.entries(state)))
        slots = torch.arange(C, device=named.device)[None].expand_as(named)
        nodes = torch.where(named, slots, C).sort(-1).values[:, :columns]
        present = nodes < C
        nodes = nodes.clamp_max(C - 1)
        values = torch.cat((values, STMChunks.gather(state[STMChunks.BUFFER], nodes).to(mention)), 1)
        offered = torch.cat((ids >= 0, present), 1)
        ids = torch.cat((ids, torch.where(present, state[STMChunks.IDENTITY].gather(1, nodes), -1)), 1)
        ranks = torch.cat((ranks, torch.where(present, state[STMChunks.ORDERS].gather(1, nodes), -1)), 1)
        own = mention[:, :, None]
        candidates = values[:, None].expand(batch, positions, -1, width)
        available = offered[:, None].expand(batch, positions, -1)
        from ConceptualMatch import match
        covered, covers = match(own, candidates, codebook=codebook)
        available = available & ((covered == 1) | (covers == 1))
        if orders is not None:
            # With an open order each candidate supplies its own typed read.
            # A dummy still has no order; ReferenceContext rejects that close.
            available = available & ((orders[..., None] < 0) | (orders[..., None] == ranks[:, None]))
        if exclusions is not None:
            x, y = exclusions[:, 1], exclusions[:, 2]
            ax, ay = own.index_select(-1, x) >= .3, own.index_select(-1, y) >= .3
            bx, by = candidates.index_select(-1, x) >= .3, candidates.index_select(-1, y) >= .3
            same = ranks[:,None,:,None] == exclusions[:,0]
            available = available & ~(((ax & ~bx & by & ~ay) | (ay & ~by & bx & ~ax)) & same).any(-1)
        dummy = torch.zeros(batch, positions, 1, dtype=torch.long, device=mention.device)
        # Each column's place: the discourse's places, then each named node's
        # own place in the tree after them.
        places = torch.cat((torch.arange(discourse_places, device=mention.device)[None].expand(batch, -1),
                            discourse_places + nodes), 1)[:, None].expand(batch, positions, -1)
        return (torch.cat((torch.zeros_like(own), candidates), 2),
                torch.cat((dummy, ids[:, None].expand_as(places)), 2),
                torch.cat((dummy-1, places), 2),
                torch.cat((torch.ones_like(dummy,dtype=torch.bool), available), 2))


    @staticmethod
    def apply_choice(state, choice, *, operand_actions=None):
        """A rule's node in the tree. A binary rule reads the last two entries
        of the vine and leaves one new node in their place whose left and
        right are the two it read: they leave the vine and hang under it. A
        unary rule (bind among them) leaves one new node in the place of the
        entry it read, which hangs under it as its left alone: the tree is
        not reduced, and what a rule read keeps its node and its value
        (Alec, 2026-12-04). The new node starts as a copy of the grammatical
        head (a unary rule's, the entry it read) and takes the rule's value.
        With no place free it is dropped: nothing changes. Swap (kind 3)
        exchanges the left and right of the binary node whose value best
        matches the choice's candidate (:meth:`swap_node`)."""
        active = choice.applied.bool()
        bind = (torch.zeros_like(active) if choice.stack_arity is None else
                (choice.kind == 1) & (choice.stack_arity == 1))
        binary = active & (choice.kind == 1) & ~bind
        unary = active & ((choice.kind == 2) | bind)
        newest, older = STMChunks.at(state), STMChunks.at(state, 1)
        chosen = torch.where(bind, newest, STMChunks.at(state, choice.position))
        head = torch.ones_like(newest) if choice.head_role is None else choice.head_role
        source = torch.where(binary, torch.where(head == 2, newest, older), chosen)
        first = torch.where(binary, older, chosen)
        state, fresh = STMChunks.allocate_chunk(state, (binary & (older >= 0)) | (unary & (chosen >= 0)))
        node = fresh
        binary = binary & (older >= 0) & (fresh >= 0)
        unary = unary & (chosen >= 0) & (fresh >= 0)
        valid = binary | unary
        state = STMChunks.read(state, torch.stack((newest, first), -1),
                     torch.stack((valid, valid), -1))
        result = list(state)
        for field, value in enumerate(state):
            if field in STMChunks._ROW_FIELDS or field in (STMChunks.STACK, STMChunks.CHILDREN, STMChunks.READ,
                                           STMChunks.PERCEPTS, STMChunks.PERCEPT_ACTIVITY):
                continue
            member = STMChunks.gather(value, source.clamp_min(0)[:, None])[:, 0]
            result[field] = STMChunks.write(value, node, member, valid)
        truth_action = getattr(choice, 'truth_action', None)
        if truth_action is not None:
            from FieldLogic import scoped_truth
            poles = STMChunks.gather(state[STMChunks.TRUTH], source.clamp_min(0)[:, None])[:, 0]
            result[STMChunks.TRUTH] = STMChunks.write(result[STMChunks.TRUTH], node,
                scoped_truth(poles, truth_action), unary)
        # The node reads its identity's value from a named node; what a
        # binary rule read keeps its own (a named operand stays the identity's),
        # and the entry a unary rule read gives its name up to the rule's node.
        named = STMChunks.write(result[STMChunks.NAMED], node, torch.zeros_like(node), valid)
        result[STMChunks.NAMED] = STMChunks.write(named, chosen, torch.zeros_like(node), unary)
        place = STMChunks.gather(state[STMChunks.STACK], first.clamp_min(0)[:, None])[:, 0]
        slots = torch.arange(state[STMChunks.STACK].shape[1], device=newest.device)[None]
        read = (slots == first[:, None]) | (binary[:, None] & (slots == newest[:, None]))
        stack = torch.where(valid[:, None] & read, -1, state[STMChunks.STACK])
        result[STMChunks.STACK] = STMChunks.write(stack, node, place, valid)
        result[STMChunks.DEPTH] = state[STMChunks.DEPTH] - binary.long()
        children = torch.stack((first, torch.where(binary, newest, -1)), -1)
        result[STMChunks.CHILDREN] = STMChunks.write(state[STMChunks.CHILDREN], node, children, valid)
        target = node
        result[STMChunks.BUFFER] = STMChunks.write(result[STMChunks.BUFFER], target, choice.candidate, valid)
        # The node is its operator: the operator's concept where the choice
        # names it, and never its head's.
        operator = getattr(choice, 'operator', None)
        result[STMChunks.OPERATOR] = STMChunks.write(
            result[STMChunks.OPERATOR], target, torch.full_like(node, -1) if operator is None else operator, valid)
        previous = STMChunks.gather(state[STMChunks.GRAMMAR], source.clamp_min(0)[:, None])[:, 0]
        pair = torch.stack((STMChunks.gather(state[STMChunks.GRAMMAR], newest.clamp_min(0)[:, None])[:, 0],
                            STMChunks.gather(state[STMChunks.GRAMMAR], older.clamp_min(0)[:, None])[:, 0]), -1)
        grammar = torch.where(binary, torch.where((pair >= 0).all(-1), pair.amax(-1)+1, -1),
                              torch.where(previous >= 0, previous+1, -1))
        for field, member in ((STMChunks.GRAMMAR,grammar), (STMChunks.ORDERS,choice.order),
                               (STMChunks.ROWS,torch.full_like(newest,-1)), (STMChunks.ACTIVATIONS,choice.candidate.new_zeros(len(newest)))):
            if member is not None:
                result[field] = STMChunks.write(result[field], target, member, valid)
        # SYMBOL/IDENTITY and reference-free compressed values are resolved.
        # ACTION records remain only until both operands can be compressed.
        unresolved = (state[STMChunks.REFS][..., 0] == STMChunks.ACTION).any(-1)
        unresolved = STMChunks.gather(unresolved, torch.stack((older, newest), -1).clamp_min(0)).any(-1)
        references = state[STMChunks.REFS].new_zeros(len(newest), 2, 2)
        if operand_actions is not None:
            references = torch.stack((torch.full_like(operand_actions,STMChunks.ACTION), operand_actions), -1)
            references = torch.where(unresolved[:, None, None], references, 0)
        result[STMChunks.REFS] = STMChunks.write(result[STMChunks.REFS], target, references, binary)
        if choice.identity is not None:
            result[STMChunks.IDENTITY] = STMChunks.write(result[STMChunks.IDENTITY], target, choice.identity, bind & valid)
        if choice.chunk is not None:
            selected = choice.chunk.clamp_min(0)
            timeline = STMChunks.gather(state[STMChunks.TIMELINE], selected[:, None])[:, 0]
            result[STMChunks.TIMELINE] = STMChunks.write(result[STMChunks.TIMELINE], target, timeline, bind & valid & (choice.chunk >= 0))
            result = list(STMChunks.read(tuple(result), choice.chunk, bind & valid & (choice.chunk >= 0)))
        held_bind = getattr(choice, 'held_bind', None)
        if held_bind is not None:
            # A referent of the discourse gives its timeline (identity, timeline).
            result[STMChunks.TIMELINE] = STMChunks.write(result[STMChunks.TIMELINE], target, held_bind[:, 2],
                                                         bind & valid & (held_bind[:, 1] >= 0))
        result = list(STMChunks.read(tuple(result), node, valid))
        # Swap exchanges the two sides of one binary node, never a value or an age.
        swapped = STMChunks.swap_node(state, choice.candidate)
        transpose = active & (choice.kind == 3) & (swapped >= 0)
        sides = STMChunks.gather(state[STMChunks.CHILDREN], swapped.clamp_min(0)[:, None])[:, 0]
        result[STMChunks.CHILDREN] = STMChunks.write(result[STMChunks.CHILDREN], swapped, sides.flip(-1), transpose)
        return tuple(result)


class MemoryStore:
    """Shared tensor ownership, without adding state or a storage layout.

    A snapshot owns its storage. Committed snapshots detach the graph; STM's
    trial snapshots may retain it. CPU checkpoint copies use the same rule.
    """

    def __deepcopy__(self, memo):
        import weakref
        result = object.__new__(type(self))
        memo[id(self)] = result
        result.__dict__.update({name: copy.deepcopy(value, memo)
                               for name, value in self.__dict__.items()
                               if name not in ('_owner', '_time_owner')})
        for name in ('_owner', '_time_owner'):
            reference = self.__dict__.get(name)
            owner = None if reference is None else reference()
            if owner is not None:
                # A cloned history and its thought clock belong to the
                # cloned model, even though the live links are weak.
                setattr(result, name, weakref.ref(copy.deepcopy(owner, memo)))
        return result

    @staticmethod
    def _snapshot_tensor(value, *, detach=True, cpu=False):
        value = value.detach() if detach else value
        if cpu:
            value = value.cpu()
        return value.clone()

    @torch.no_grad()
    def restore_runtime_state(self, state):
        """Roll back admitted tensors without importing a durable checkpoint.

        A trial snapshot belongs to this construction. Migration, source
        validation and checkpoint warnings belong only to checkpoint loads.
        Validate the complete shape before changing any live buffer.
        """
        current = self.state_dict()
        if current.keys() != state.keys() or any(
                not torch.is_tensor(state[name]) or value.shape != state[name].shape
                or value.dtype != state[name].dtype for name, value in current.items()):
            raise ValueError('runtime memory snapshot differs from its construction')
        for name, value in current.items():
            value.copy_(state[name].to(value.device))
        self.clear_caches()


_BOOL_SCALAR_CACHE = {}


def _cached_bool_scalar(device, flag):
    if torch.compiler.is_compiling():
        return torch.full((), bool(flag), dtype=torch.bool, device=device)
    key = (device, bool(flag))
    t = _BOOL_SCALAR_CACHE.get(key)
    if t is None:
        t = torch.full((), bool(flag), dtype=torch.bool, device=device)
        _BOOL_SCALAR_CACHE[key] = t
    return t


class STMAttendHistory(NamedTuple):
    """One sentence path's narrowed looks. A column has one tensor row per turn."""
    occurrences: LookHistory | None
    observations: dict[str, torch.Tensor]
    decisions: dict[str, torch.Tensor]
    errors: torch.Tensor
    active: torch.Tensor

    @classmethod
    def empty(cls, like, present, occurrences=None):
        return cls(occurrences, {}, {}, like.new_zeros(2, len(present), device=present.device), torch.zeros_like(present))

    @staticmethod
    def _write(columns, values, turn, budget, *, in_place=False):
        slot = turn.reshape(1)
        written = {}
        compiling = torch.compiler.is_compiling()
        for name, value in values.items():
            before = columns.get(name)
            if before is None:
                before = value.new_zeros(budget, *value.shape)
            elif name in ('ids', 'evidence'):
                # Eager field binding packs just the reached concept seats.
                # Compiled binding gives every turn the same physical width.
                width = max(before.shape[1], value.shape[0])
                if before.shape[1] < width:
                    padding = before.new_full((budget, width - before.shape[1], *before.shape[2:]),
                                              -1 if name == 'ids' else 0)
                    before = torch.cat((before, padding), dim=1)
                if value.shape[0] < width:
                    padding = value.new_full((width - value.shape[0], *value.shape[1:]),
                                             -1 if name == 'ids' else 0)
                    value = torch.cat((value, padding))
            if (in_place and not compiling and not before.requires_grad and not value.requires_grad
                    and before.dtype == value.dtype):
                written[name] = before.index_copy_(0, slot, value.unsqueeze(0))
            else:
                written[name] = before.index_copy(0, slot, value.unsqueeze(0).to(before.dtype))
        return written

    def record(self, turn, budget, field, extent, active, surprise, choice, costs, *, measurements=None, in_place=False):
        ids = field.concept_ids
        shared = ids.ndim == 1
        if shared:
            ids = ids[:, None].expand(-1, len(active))
        values = dict(ids=ids, evidence=field.evidence, extent=extent, active=active,
                      seats=torch.full((), ids.shape[0], dtype=ids.dtype, device=ids.device),
                      shared=_cached_bool_scalar(ids.device, shared))
        if surprise is not None:
            values['surprise'] = surprise
        if measurements:
            values.update(measurements)
        observations = self._write(self.observations, values, turn, budget, in_place=in_place)
        decisions = self.decisions
        if choice is not None:
            decisions = self._write(decisions, choice, turn, budget, in_place=in_place)
        if costs is None:
            return STMAttendHistory(self.occurrences, observations, decisions,
                                  self.errors if in_place else self.errors.clone(),
                                  self.active if in_place else self.active.clone())
        errors = torch.stack(costs)
        return STMAttendHistory(self.occurrences, observations, decisions, self.errors.to(errors) + errors, self.active | active)

    def decision(self, turn, index, where, code):
        # The occurrence history gives the word. Its place and code are
        # those of the same word in the sentence bank at every turn.
        stream = torch.arange(len(index), device=index.device)
        slot = index.clamp_min(0)
        found = index[:, None] >= 0
        return dict({k: column[turn] for k, column in self.decisions.items()},
                    index=index, slot=slot, round=turn,
                    where=torch.where(found, where[stream, slot].detach(), 0.),
                    code=torch.where(found, code[stream, slot].detach(), 0.))


class ModelState(torch.nn.Module):
    """STM's clock, the last attended extent, and the active sentence's look history."""
    def __init__(self):
        super().__init__()
        from RowTime import encoder
        tick = torch.zeros((), dtype=torch.long)
        # BasicModel serializes the tick under the existing checkpoint key.
        self.register_buffer('when_time', tick, persistent=False)
        self.register_buffer('when_code', encoder().encode(tick).float(), persistent=False)
        self.last_where = None
        self.look_history = None
        self.look_costs = None
        self.opening_concept_cost = None
        # The field's activation over symbols as the last sentence's looks
        # left it, ``[B, V, 2]`` detached (``Attends.end``), plus the unified
        # symbolic ``CognitiveState`` mirror.
        self.field_activation = None
        self.cognitive_state = None
        # A tick names one durable head per stream. Signed names use the
        # same occurrence/relation convention as the sentence-close result.
        self.register_buffer('_heads', tick.new_empty(0, 1), persistent=False)

    def set_cognitive_state(self, state):
        """Record the symbolic ``CognitiveState`` and mirror ``field_activation``."""
        if state is None:
            self.cognitive_state = None
            self.field_activation = None
            return
        detached = state.detached()
        self.cognitive_state = detached
        self.field_activation = detached.symbols

    @property
    def _used_ticks(self):
        # Host reservation/checkpoint metadata; tensor publication and lookup
        # read the whole fixed-capacity index without asking for its count.
        return int((self._heads[:, 0] >= 0).sum())

    def reserve_heads(self, streams, additional):
        """Reserve room before a captured publication, without assigning a tick."""
        used = self._used_ticks
        width = max(self._heads.shape[1], int(streams) + 1)
        needed = used + int(additional)
        if needed > len(self._heads) or width != self._heads.shape[1]:
            capacity = max(16, 2 * used, needed) if needed > len(self._heads) else len(self._heads)
            grown = self._heads.new_full((capacity, width), -1)
            grown[:used, :self._heads.shape[1]].copy_(self._heads[:used])
            self._heads = grown

    def publish_heads(self, tick, heads):
        """Record each retained native address at its stream's tick in one merge.

        The host close may pass its list of heads and reserve here. A captured
        caller passes tensors into storage reserved at its opening boundary.
        """
        if not torch.is_tensor(heads):
            if not heads or all(head in (0, -1) for head in heads):
                return
            additional = len(heads) if torch.is_tensor(tick) and tick.ndim else 1
            self.reserve_heads(len(heads), additional)
            heads = self._heads.new_tensor(heads)
        if heads.ndim != 1:
            raise ValueError('sentence heads require one name per stream')
        from TemporalHeads import publish
        tick = torch.as_tensor(tick, dtype=self._heads.dtype, device=self._heads.device)
        self._heads.copy_(publish(self._heads, tick, heads.to(self._heads)))

    def root_at(self, stream, tick):
        """Look up stream/tick coordinates; a missing root has address -1."""
        streams, ticks = torch.broadcast_tensors(torch.as_tensor(stream, device=self._heads.device),
                                                 torch.as_tensor(tick, device=self._heads.device))
        rows = self._heads
        if not len(rows) or rows.shape[1] == 1:
            return torch.full_like(ticks, -1, dtype=torch.long)
        keys = torch.where(rows[:, 0] >= 0, rows[:, 0], torch.iinfo(rows.dtype).max)
        at = torch.searchsorted(keys, ticks.contiguous()).clamp_max(len(rows) - 1)
        valid = (rows[at, 0] == ticks) & (ticks >= 0) & (streams >= 0) & (streams < rows.shape[1] - 1)
        value = rows[at, (streams + 1).clamp(1, rows.shape[1] - 1)]
        return torch.where(valid, value, -1)

    def forget_heads(self, kept, *, relations):
        """Release temporal references before a forgotten seat can be reused."""
        if not self._used_ticks:
            return
        rows = self._heads[:self._used_ticks]
        heads = rows[:, 1:]
        relevant = heads > 0 if relations else heads < -1
        addresses = heads if relations else -heads - 2
        heads.masked_fill_(relevant & ~torch.isin(addresses, kept.to(heads)), -1)
        remaining = rows[(heads != -1).any(1)]
        self._heads.fill_(-1)
        self._heads[:len(remaining)].copy_(remaining)

    def get_extra_state(self):
        return self._heads[:self._used_ticks].detach().clone()

    def set_extra_state(self, rows):
        if (not torch.is_tensor(rows) or rows.dtype != torch.long or rows.ndim != 2 or not rows.shape[1]
                or (len(rows) and (rows.shape[1] < 2 or bool((rows[:, 0] < 0).any())
                    or bool((rows[1:, 0] <= rows[:-1, 0]).any()) or bool((rows[:, 1:] == 0).any())))):
            raise ValueError('invalid per-stream sentence root index')
        self._heads = rows.detach().to(self.when_time.device, copy=True)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        state.setdefault(prefix + '_extra_state', self._heads.new_empty(0, 1))
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def begin_looks(self, spans, present, occurrences=None):
        self.look_history = STMAttendHistory.empty(self.when_code, present, occurrences)
        self.look_costs = None
        empty = spans.new_full((len(spans), 2), -1)
        if self.last_where is None or self.last_where.shape != empty.shape:
            self.last_where = empty
        else:
            self.last_where = torch.where(present[:, None], empty, self.last_where.to(empty))

    @staticmethod
    def where_after(spans, index, previous):
        stream = torch.arange(len(index), device=index.device)
        selected = spans[stream, index.clamp_min(0)]
        return torch.where(index[:, None] >= 0, selected, previous)

    def observe(self, spans, index):
        self.last_where = self.where_after(spans, index, self.last_where)

    def observe_look(self, spans, index, previous):
        """Advance the look's location, carried explicitly in a tensor loop."""
        if torch.compiler.is_compiling():
            return self.where_after(spans, index, previous)
        self.last_where = previous
        self.observe(spans, index)
        return self.last_where

    def request_state(self, registry, where=None):
        # The two occupied endpoints locate even a multi-byte percept.
        start, end = (self.last_where if where is None else where).unbind(-1)
        endpoints = torch.stack((start, end - 1), -1)
        location = registry.band(endpoints).detach().flatten(1)
        return torch.cat((location, self.when_code.expand(len(start), -1).to(location)), -1)


class _CountedRows:
    """Host topology writers already know the occupied extent they publish."""

    def _init_count(self):
        self.register_buffer('count', torch.tensor(0, dtype=torch.long))
        self._remember_count(0)

    def _remember_count(self, value):
        count = self.count
        if not torch.compiler.is_compiling() and not count.is_inference():
            self._count_cache = (count, count._version, value)

    def _write_count(self, value):
        self.count.fill_(value)
        self._remember_count(value)

    def _known_count(self):
        """The published extent, if the tensor has not changed since publication."""
        if torch.compiler.is_compiling():
            return None
        count = self.count
        cached = self.__dict__.get('_count_cache')
        if not count.is_inference() and cached is not None and cached[0] is count and cached[1] == count._version:
            return cached[2]
        return None

    def __len__(self):
        value = self._known_count()
        if value is not None:
            return value
        value = int(self.count)
        self._remember_count(value)
        return value


class Memory(MemoryStore, nn.Module):
    """Common base class for all model memories (STM, MTM, LTM).

    Canonical reference tags and the shared ``Ideas`` (M0) and
    ``Relations`` (M1) data structures are defined within this scope.
    """
    OCCURRENCE, SYMBOL, RELATION = OCCURRENCE, SYMBOL, RELATION
    VERSION = VERSION
    NULL_CONCEPT = NULL_CONCEPT
    memory_tier = 'memory'

    def __init__(self, *args, **kwargs):
        if args or kwargs:
            super().__init__(*args, **kwargs)
        else:
            nn.Module.__init__(self)

    @property
    def m0(self):
        return None

    @property
    def m1(self):
        return None

    class Ideas(ClauseRows, EntryRead, _CountedRows, MemoryStore, Layer):
        """The common idea read; durability and working syntax have separate owners."""
        columns = ('slots', 'episodic_concepts', 'episodic_values', 'trust', 'referent', 'activity', 'row_names', 'order')
        caches = ('_observation_revision', '_coordinate_counts', '_coordinate_joint')
        auxiliary = {'count': 'occupied seats', 'names_issued': 'row names issued',
            'percept_layout': 'construction geometry', 'truth_schema': 'checkpoint layout',
            'forget_passes': 'pass count', 'forget_sentences': 'kept sentence count',
            'forget_last_sentence': 'last scheduled pass', 'forget_pending': 'scheduled pass'}

        def __init__(self, width, capacity, *, percept_width, episodic_concepts=0,
                     relation_capacity=8192, read_capacity=None, content_width=None,
                     relation_type=None):
            super().__init__(width, width)
            self.nDim, self.capacity = int(width), int(capacity)
            self.percept_width, self.episodic_capacity = int(percept_width), int(episodic_concepts)
            if self.capacity <= 0 or not 0 <= self.percept_width <= self.nDim or self.episodic_capacity < 0:
                raise ValueError('invalid idea construction')
            self.content_width = self.nDim if content_width is None else int(content_width)
            self.when_start = self.percept_width-4 if self.percept_width >= WHERE_WIRES+4 else None
            self.ltm_window = int(TheXMLConfig.get('architecture.ltmWindow', default=1024) if read_capacity is None else read_capacity)
            if self.ltm_window <= 0:
                raise ValueError('ltmWindow must be positive')
            self.register_buffer('slots', torch.zeros(self.capacity,self.nDim))
            self.register_buffer('episodic_concepts', torch.full((self.capacity,self.episodic_capacity),-1,dtype=torch.long))
            self._mark_empty_episodes()
            self.register_buffer('episodic_values', torch.zeros(self.capacity,self.episodic_capacity))
            self.register_buffer('trust', torch.zeros(self.capacity))
            self.register_buffer('referent', torch.stack((torch.zeros(self.capacity,dtype=torch.long),
                torch.full((self.capacity,),-1,dtype=torch.long)), -1))
            self.register_buffer('activity', torch.zeros(self.capacity))
            self._init_count()
            # A row is named by a count of the names issued; its time is the
            # model's present, stamped in its when band.
            self.register_buffer('row_names',torch.full((self.capacity,),-1,dtype=torch.long))
            self.register_buffer('order', torch.full((self.capacity,), -1, dtype=torch.int8))
            self.register_buffer('names_issued', torch.tensor(0,dtype=torch.long))
            self.register_buffer('percept_layout', torch.tensor(self.percept_width,dtype=torch.long))
            self.register_buffer('truth_schema', torch.tensor(19,dtype=torch.long))
            for name in ('forget_passes','forget_sentences','forget_last_sentence'):
                self.register_buffer(name,torch.tensor(0,dtype=torch.long))
            self.register_buffer('forget_pending',torch.tensor(False))
            from MemoryActivity import Activity
            self.activity_config = Activity.from_xml()
            import weakref
            object.__setattr__(self,'parts',(Memory.Relations if relation_type is None else relation_type)(relation_capacity))
            self.parts._occurrence_store = weakref.ref(self)
            self.clear_caches()

        def _apply(self, fn, recurse=True):
            res = super()._apply(fn, recurse=recurse)
            parts = self.__dict__.get('parts')
            if recurse and parts is not None:
                parts._apply(fn, recurse=True)
            return res

        def _mark_empty_episodes(self):
            column = self.episodic_concepts
            self._empty_episode_version = None if torch.compiler.is_compiling() or column.is_inference() else (weakref.ref(column), column._version)

        def _episode_reserves(self, symbol):
            """A freshly cleared episode bank cannot reserve a relation name."""
            if not self.episodic_capacity or not len(self):
                return False
            column = self.episodic_concepts
            n = len(self)
            if not torch.compiler.is_compiling() and not column.is_inference():
                empty = self._empty_episode_version
                if empty is not None and empty[0]() is column and empty[1] == column._version:
                    return False
                present_cache = self.__dict__.get('_episode_present_cache')
                if (present_cache is not None and present_cache[0] is column
                        and present_cache[1] == column._version and present_cache[2] == n):
                    return symbol in present_cache[3]
                present = frozenset(v for v in column[:n].reshape(-1).tolist() if v >= 0)
                self._episode_present_cache = (column, column._version, n, present)
                return symbol in present
            return bool(column[:n].eq(symbol).any())

        def _names_issued_value(self) -> int:
            cached = self.__dict__.get('_names_issued_cache')
            if (not torch.compiler.is_compiling() and not self.names_issued.is_inference()
                    and cached is not None and cached[0] is self.names_issued
                    and cached[1] == self.names_issued._version):
                return cached[2]
            val = int(self.names_issued)
            if not torch.compiler.is_compiling() and not self.names_issued.is_inference():
                self.__dict__['_names_issued_cache'] = (self.names_issued, self.names_issued._version, val)
            return val

        def _record_names_issued(self, value: int):
            if not torch.compiler.is_compiling() and not self.names_issued.is_inference():
                self.__dict__['_names_issued_cache'] = (self.names_issued, self.names_issued._version, int(value))

        def _occupied_names(self):
            """Rebuild after checkpoint restore, compaction, or external writes."""
            column = self.row_names
            cached = self.__dict__.get('_name_cache')
            if torch.compiler.is_compiling() and cached is not None:
                return cached
            n = len(self)
            if (not torch.compiler.is_compiling() and not column.is_inference() and cached is not None
                    and cached[0] is column and cached[1] == column._version and len(cached[2]) >= n):
                if len(cached[2]) > n:
                    del cached[2][n:]
                return cached
            names = column[:n].tolist() if n else []
            index = {}
            for seat, name in enumerate(names):
                index.setdefault(name, seat)
            cached = (column, None if torch.compiler.is_compiling() or column.is_inference() else column._version, names, index)
            self._name_cache = cached
            return cached

        def _write_name(self, row, name):
            column, _, names, index = self._occupied_names()
            column[row] = name
            if row == len(names) and not torch.compiler.is_compiling() and not column.is_inference():
                names.append(name)
                index.setdefault(name, row)
                self._name_cache = (column, column._version, names, index)

        def row_name(self, row):
            row = int(row)
            if 0 <= row < len(self):
                return self._occupied_names()[2][row]
            return int(self.row_names[row])

        def index_of_row(self, reference):
            seat = self._occupied_names()[3].get(int(reference))
            if torch.compiler.is_compiling():
                return seat
            return seat if seat is not None and seat < len(self) else None

        def clear_caches(self):
            for name in self.caches:
                setattr(self, name, None)
            self.__dict__.pop('_referent_cache', None)
            self.__dict__.pop('_next_row_name', None)
            self.__dict__.pop('_names_issued_cache', None)
            self.__dict__.pop('_name_cache', None)
            self.__dict__.pop('_trust_host_cache', None)
            self.__dict__.pop('_activity_host_cache', None)
            self.__dict__.pop('_slot_band_flags', None)

        def _occupied_referents(self):
            column = self.referent
            cached = self.__dict__.get('_referent_cache')
            if torch.compiler.is_compiling() and cached is not None:
                return cached
            n = len(self)
            if (not torch.compiler.is_compiling() and not column.is_inference() and cached is not None
                    and cached[0] is column and cached[1] == column._version and len(cached[2]) >= n):
                if len(cached[2]) > n:
                    del cached[2][n:]
                return cached
            refs = column[:n].tolist() if n else []
            cached = (column, None if torch.compiler.is_compiling() or column.is_inference() else column._version, refs)
            self._referent_cache = cached
            return cached

        def _write_referent(self, row, reference):
            column, _, refs = self._occupied_referents()
            column[row] = column.new_tensor(reference)
            if row == len(refs) and not torch.compiler.is_compiling() and not column.is_inference():
                refs.append(list(reference))
                self._referent_cache = (column, column._version, refs)

        def rebuild_caches(self):
            self._ensure_observations()

        @property
        def _idea_revision(self):
            return id(self.slots), self.slots._version, id(self.referent), self.referent._version, len(self)

        def _observation_order(self, owner, pair):
            reference = self._decode_referent(*pair)
            return 0 if reference is None or owner is None else max(0,owner._concept_source_order(reference))

        def _ensure_observations(self):
            if self._observation_revision == self._idea_revision:
                return
            support = (self.slots[:len(self)].detach() >= .3).float()
            owner = self.owner()
            count = 1 if owner is None else len(owner._order_caps())
            if owner is None:
                orders = self.referent.new_zeros(len(self))
            else:
                orders = self.referent.new_tensor([self._observation_order(owner, pair)
                    for pair in self.referent[:len(self)].tolist()])
            separate = support[None] * (torch.arange(count,device=support.device)[:,None] == orders)[...,None]
            self._coordinate_counts = separate.sum(1)
            self._coordinate_joint = separate.transpose(1,2) @ separate
            self._observation_revision = self._idea_revision

        def coordinate_exclusion_mask(self, start=0, *, order=None):
            """Pairs with eight disjoint observations on each side, in the owner's coordinates."""
            self._ensure_observations()
            if len(self) < 16 or (order is not None and not 0 <= order < len(self._coordinate_counts)):
                return None
            eligible = self._coordinate_counts >= 8
            joint = self._coordinate_joint
            if order is not None:
                eligible, joint = eligible[order], joint[order]
            eligible[..., :int(start)] = False
            return eligible[..., :, None] & eligible[..., None, :] & (joint == 0)

        def coordinate_exclusions(self, start=0, *, order=None):
            """Enumerate the observed pairs once for callers that need named coordinates."""
            mask = self.coordinate_exclusion_mask(start, order=order)
            return () if mask is None else tuple(map(tuple, mask.triu(1).nonzero().tolist()))

        def _append_cache_state(self):
            return self._observation_revision == self._idea_revision

        def _append_cached(self, row, valid, reference):
            if valid:
                support = (self.slots[row].detach() >= .3).float()
                order = self._observation_order(self.owner(), reference)
                self._coordinate_counts[order].add_(support)
                self._coordinate_joint[order].add_(support[:, None] * support[None, :])
                self._observation_revision = self._idea_revision

        def validate_referents(self, state, prefix, names):
            count = int(state[prefix+'count'])
            refs = state[prefix+'referent']
            if not 0 <= count <= self.capacity or refs.shape != self.referent.shape:
                raise ValueError('invalid idea referent checkpoint column')
            kinds, values = refs[:count].unbind(-1)
            valid = ((values == -1) & (kinds == 0)) | ((kinds == SYMBOL) & (values > 0))
            valid |= (kinds == IDENTITY) & (values >= 0)
            valid |= (kinds == OCCURRENCE) & torch.isin(values, names[:count].to(values))
            if not bool(valid.all()):
                raise ValueError('idea referent names an unavailable occurrence or concept')

        @property
        def time(self):
            return self.slots[:,:0] if self.when_start is None else self.slots[:,self.when_start:self.when_start+4]

        def owner(self):
            ref = self.__dict__.get('_concept_owner')
            return None if ref is None else ref()

        def referent_of(self, index):
            idx = int(index)
            if 0 <= idx < len(self):
                return self._decode_referent(*self._occupied_referents()[2][idx])
            return self._decode_referent(*self.referent[idx].tolist())

        def _decode_referent(self, tag, value):
            return ('sym',value) if tag == SYMBOL else ('id',value) if tag == IDENTITY else ('ltm',self.address_domain,value) if tag == OCCURRENCE else None

        def order_of_row(self, row, seen=None, *, reference=Ellipsis):
            if reference is Ellipsis:
                reference = self.referent_of(row)
            owner = self.owner()
            if reference is None and owner is not None:
                pending = owner.mtm.pending.get(self.occurrence_of(row))
                if pending is not None:
                    meaning = pending[1]
                    marks = dict(meaning.bindings)
                    reference = marks.get('_identity') or meaning.role_refs[0]
                    forward = marks.get('_forward_references', ())
                    if reference is None and len(forward) == 1 and forward[0][0] == 0:
                        reference = ('sym', forward[0][1])
            if reference is None:
                return 0
            seen = set() if seen is None else set(seen)
            name = ('occurrence', self.address_domain, self.row_name(row))
            if name in seen:
                return -1
            seen.add(name)
            if reference[0] == 'ltm':
                target = self.location(reference)
                return -1 if target is None else self.order_of_row(target,seen)
            return 0 if owner is None else owner._concept_allocator.order_of(reference[1], seen)

        def occurrence_of(self, index):
            if isinstance(index,tuple) and index[:1] == ('sym',):
                return index
            if not 0 <= int(index) < len(self):
                raise IndexError('unavailable idea')
            return ('ltm',self.address_domain,self.row_name(index))

        def raw_meaning_of(self, index):
            if isinstance(index,tuple):
                return self.part_row(index[1])['meaning']
            if not 0 <= int(index) < len(self):
                raise IndexError('unavailable idea')
            return self._idea_description(index, self.referent_of(index))

        def _idea_description(self, index, reference):
            return ConceptualMeaning.from_description(self.slots[int(index)].detach(),
                role_refs=(reference, None, None), sentence_kind='idea')

        def meaning_of(self, index):
            value = self.raw_meaning_of(index)
            return self.read_reference_bindings(index,value)

        @staticmethod
        def _idea_evidence(value):
            return max(value, 0.), max(-value, 0.)

        def _host_scalar_at(self, col_name, cache_name, row):
            col = getattr(self, col_name)
            row = int(row)
            can_cache = not torch.compiler.is_compiling() and not col.is_inference()
            if can_cache:
                cached = self.__dict__.get(cache_name)
                if cached is not None and cached[0] is col and cached[1] == col._version and row in cached[2]:
                    return cached[2][row]
                n = max(len(self), row + 1)
                vals = col[:n].tolist()
                table = {i: v for i, v in enumerate(vals)}
                self.__dict__[cache_name] = (col, col._version, table)
                return table[row]
            return float(col[row])

        def _record_host_scalar(self, col_name, cache_name, row, value):
            col = getattr(self, col_name)
            if torch.compiler.is_compiling() or col.is_inference():
                return
            cached = self.__dict__.get(cache_name)
            val = float(value)
            if cached is not None and cached[0] is col and cached[1] == col._version:
                cached[2][int(row)] = val
            else:
                self.__dict__[cache_name] = (col, col._version, {int(row): val})

        def evidence_of(self, index):
            return self._idea_evidence(self._host_scalar_at('trust', '_trust_host_cache', index))

        def sentence_row(self, index):
            """The retained meaning, order and evidence consumed at sentence close."""
            if isinstance(index, tuple):
                return self.part_row(index[1])
            trust = self._host_scalar_at('trust', '_trust_host_cache', index)
            return dict(trust=trust, evidence=self._idea_evidence(trust),
                        order=self.order_of_row(index), meaning=self.meaning_of(index))

        def row(self, index):
            if isinstance(index, tuple):
                return self.part_row(index[1])
            return dict(self.sentence_row(index), point=self.slots[int(index)],
                        referent=self.referent_of(index),
                        activity=self._host_scalar_at('activity', '_activity_host_cache', index),
                        row_id=self.row_name(index), time=self.entry_time(index).clone(),
                        occurrence=self.occurrence_of(index))

        def ideas(self):
            return torch.arange(len(self),device=self.slots.device)

        def _fit(self, value):
            if value is None:
                return self.slots.new_zeros(self.nDim)
            value=value.reshape(-1).to(self.slots)
            if len(value) == self.nDim:
                return value
            out=self.slots.new_zeros(self.nDim)
            out[:min(len(value),self.nDim)]=value[:self.nDim]
            return out

        def _validate_local_references(self, meaning):
            """Check retained operands before a write; no metadata is stored here."""
            pending = [meaning.role_refs, meaning.bindings, meaning.scope]
            while pending:
                value = pending.pop()
                if isinstance(value, dict):
                    pending.extend(value.values())
                elif isinstance(value, (tuple, list)):
                    if value and isinstance(value[0], str) and value[0] in ('ltm', 'thought'):
                        if (len(value) != 3 or not isinstance(value[1], str)
                                or type(value[2]) is not int or value[2] < 0):
                            raise ValueError('invalid semantic occurrence reference')
                        if value[:2] == ('ltm', self.address_domain) and self.location(tuple(value)) is None:
                            reader = self.__dict__.get('_external_memory')
                            external = None if reader is None else reader()
                            if external is None or external is self or external.location(tuple(value)) is None:
                                raise ValueError('semantic constituent occurrence is unavailable')
                    else:
                        pending.extend(value)

        def _reference_value(self,reference):
            if reference is None:
                return 0,-1
            if reference[0] == 'sym' and len(reference) == 2 and int(reference[1]) > 0:
                return SYMBOL,int(reference[1])
            if reference[0] == 'id' and len(reference) == 2 and int(reference[1]) >= 0:
                return IDENTITY,int(reference[1])
            if reference[:2] == ('ltm',self.address_domain) and len(reference) == 3 and int(reference[2]) >= 0:
                if self.location(reference) is None:
                    raise ValueError('referent names an unavailable idea')
                return OCCURRENCE,int(reference[2])
            raise ValueError('a referent must name a concept or a retained idea')

        def _defer_ltm0_op(self, op, *args, **kwargs):
            return False

        @property
        def intension(self):
            return self.slots

        @property
        def evidence(self):
            return torch.stack((self.trust.relu(), (-self.trust).relu()), -1)

        @property
        def concept_ids(self):
            return torch.where(self.referent[:, 0] == SYMBOL, self.referent[:, 1], -1)

        @property
        def identity_ids(self):
            return torch.where(self.referent[:, 0] == IDENTITY, self.referent[:, 1], -1)

        @torch.no_grad()
        def recall_intension(self, query, *, top_k=None, min_score=0.0, normalize=True,
                             where=None, when=None, active_only=True):
            """Content-addressable inner-product recall over M0 intensions (slots)."""
            if not torch.is_tensor(query):
                query = torch.as_tensor(query, device=self.slots.device, dtype=self.slots.dtype)
            squeezed = query.ndim == 1
            q = query[None] if squeezed else query
            if q.ndim != 2 or q.shape[-1] != self.nDim:
                raise ValueError(f'M0 intension recall requires [D] or [B, D] query of width {self.nDim}')
            n = len(self)
            k = n if top_k is None else max(0, min(int(top_k), n))
            if k == 0:
                empty_s = self.slots.new_empty(0 if squeezed else (q.shape[0], 0))
                empty_i = self.row_names.new_empty(0 if squeezed else (q.shape[0], 0))
                return empty_s, empty_i
            q = q.to(device=self.slots.device, dtype=self.slots.dtype)
            bank = self.slots[:n]
            if normalize:
                q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                bank = bank / bank.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            scores = torch.matmul(q, bank.T)
            if self.when_start is not None:
                for wanted, start, width in ((where, self.when_start - WHERE_WIRES, WHERE_WIRES),
                                             (when, self.when_start, 4)):
                    if wanted is None:
                        continue
                    w = torch.as_tensor(wanted, device=scores.device, dtype=scores.dtype)
                    if w.ndim == 1:
                        w = w[None]
                    if w.shape[-1] != width or w.shape[0] not in (1, q.shape[0]):
                        raise ValueError(f'query address band requires {width} native coordinates')
                    band = self.slots[:n, start:start + width]
                    active_w = w.ne(0).any(-1, keepdim=True)
                    dist = (w[:, None, :] - band[None, :, :]).square().sum(-1)
                    weight = torch.where(active_w, torch.exp(-dist) * band.ne(0).any(-1)[None], 1.)
                    scores = scores * weight
            live = self.row_names[:n] >= 0
            if active_only:
                live = live & (self.activity[:n] > 0)
            scores = torch.where(live[None], scores, -torch.inf)
            scores = torch.where(scores >= float(min_score), scores, -torch.inf)
            top_scores, top_idx = torch.topk(scores, k, dim=-1)
            valid = torch.isfinite(top_scores)
            top_scores = torch.where(valid, top_scores, 0.)
            top_idx = torch.where(valid, top_idx, -1)
            return (top_scores[0], top_idx[0]) if squeezed else (top_scores, top_idx)

        def _dedup_state_row(self, point, state_code=None, tol=1e-4):
            """Find an existing live row at matching (what/where/when, state) address."""
            n = len(self)
            if n == 0:
                return None
            point_f = self._fit(point)
            slots = self.slots[:n]
            delta = (slots - point_f[None]).abs()
            ws = getattr(self, 'when_start', None)
            if ws is not None and 0 <= int(ws) and int(ws) + 4 <= delta.shape[-1]:
                if not bool(point_f[int(ws):int(ws) + 4].any()):
                    delta = torch.cat((delta[:, :int(ws)], delta[:, int(ws) + 4:]), dim=-1)
            diffs = delta.amax(-1)
            mask = (self.row_names[:n] >= 0) & (diffs <= tol)
            if state_code is not None:
                states = getattr(self, '_state_codes', None)
                if states is None or len(states) < n:
                    return None
                sc = torch.as_tensor(state_code, device=states.device, dtype=states.dtype).reshape(-1)
                if sc.numel() >= 2:
                    mask = mask & ((states[:n] - sc[:2][None]).abs().amax(-1) <= tol)
            hits = mask.nonzero(as_tuple=False).flatten()
            return int(hits[0].item()) if hits.numel() else None

        def append_meaning(self,meaning,*,trust=0.,evidence=None,surprise=-1.,referent=None,entry=None,order=-1,
                           state_code=None,dedup_state=False,source_event_id=None):
            if self._defer_ltm0_op(
                'append_meaning', meaning, trust=trust, evidence=evidence,
                surprise=surprise, referent=referent, entry=entry, order=order,
                state_code=state_code, dedup_state=dedup_state, source_event_id=source_event_id,
            ):
                return None
            if not isinstance(meaning,ConceptualMeaning) or meaning.roles.shape[-1] != self.nDim:
                raise ValueError('idea width differs from its store')
            occupied=[i for i, v in enumerate(meaning.role_mask_flags()) if v]
            if len(occupied) != 1:
                raise ValueError('LTM0 stores one idea; write semantic pairs through write_clause')
            self._validate_local_references(meaning)
            if evidence is None:
                if not math.isfinite(float(trust)):
                    raise ValueError('idea trust must be finite')
                trust = max(-1., min(1., float(trust)))
            pair=(max(float(trust),0.),max(-float(trust),0.)) if evidence is None else tuple(map(float,evidence))
            slot_idx = occupied[0]
            if dedup_state:
                existing = self._dedup_state_row(meaning.roles[slot_idx], state_code=state_code)
                if existing is not None:
                    if source_event_id is not None:
                        smap = getattr(self, '_source_event_map', None)
                        if smap is None:
                            smap = {}
                            object.__setattr__(self, '_source_event_map', smap)
                        rows_list = smap.setdefault(source_event_id, [])
                        if existing not in rows_list:
                            rows_list.append(existing)
                    return existing
            if referent is None:
                referent=meaning.role_refs[slot_idx] or dict(meaning.bindings).get('_identity')
            reference=self._reference_value(referent)
            if entry is None and isinstance(self,LTM0) and meaning.extension:
                from EpisodicMemory import for_meaning
                entry=for_meaning(self,meaning)
            row = self._append_point(meaning.roles[slot_idx], pair, reference, entry,
                                     surprise, meaning, order=order)
            if state_code is not None and row is not None:
                states = getattr(self, '_state_codes', None)
                if states is None or len(states) < self.capacity:
                    states = torch.zeros((self.capacity, 2), device=self.slots.device, dtype=self.slots.dtype)
                    object.__setattr__(self, '_state_codes', states)
                sc = torch.as_tensor(state_code, device=states.device, dtype=states.dtype).reshape(-1)[:2]
                for r in range(row, len(self)):
                    states[r].copy_(sc)
            if source_event_id is not None and row is not None:
                smap = getattr(self, '_source_event_map', None)
                if smap is None:
                    smap = {}
                    object.__setattr__(self, '_source_event_map', smap)
                srev = getattr(self, '_source_event_of_row', None)
                if srev is None:
                    srev = {}
                    object.__setattr__(self, '_source_event_of_row', srev)
                sev = getattr(self, '_source_event_evidence', None)
                if sev is None:
                    sev = {}
                    object.__setattr__(self, '_source_event_evidence', sev)
                rows_list = smap.setdefault(source_event_id, [])
                if row not in rows_list:
                    rows_list.append(row)
                srev[row] = source_event_id
                if source_event_id not in sev:
                    # Record the common source event's evidence once so compatible
                    # wordlines describing the same observation do not double-count it.
                    sev[source_event_id] = (float(pair[0]), float(pair[1]))
            return row

        def rows_for_source_event(self, source_event_id):
            """Return LTM0 row indices that describe ``source_event_id``."""
            smap = getattr(self, '_source_event_map', None) or {}
            return tuple(smap.get(source_event_id, ()))

        def source_event_of(self, row):
            """Return the common ``source_event_id`` recorded for ``row``, if any."""
            srev = getattr(self, '_source_event_of_row', None) or {}
            return srev.get(int(row))

        def source_event_evidence(self, source_event_id):
            """Return deduplicated ``(for, against)`` evidence for ``source_event_id`` (counted once)."""
            sev = getattr(self, '_source_event_evidence', None) or {}
            return sev.get(source_event_id, (0.0, 0.0))

        def _append_point(self, point, pair, reference, entry, surprise, meaning, *, order=-1):
            if len(pair) != 2 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in pair):
                raise ValueError('idea trust must be finite and in [-1, 1]')
            values=([pair[0]] if pair[0] else [])+([-pair[1]] if pair[1] else []) or [0.]
            if len(self)+len(values)>self.capacity:
                raise OverflowError('LTM0 construction capacity exhausted; forgetting is required')
            first=len(self)
            clamped_order = max(-1, min(127, int(order)))
            for value in values:
                row=len(self)
                cache = self._append_cache_state()
                self._write_point(row,point)
                self.trust[row]=value
                self._record_host_scalar('trust', '_trust_host_cache', row, value)
                self._write_referent(row, reference)
                self.order[row] = clamped_order
                self._write_count(row + 1)
                self._append_cached(row, cache, reference)
                if entry is not None:
                    for name,data in zip(('episodic_concepts','episodic_values'),entry):
                        getattr(self,name)[row].copy_(data.detach())
                from MemoryActivity import written
                written(self,row,surprise)
                if meaning is not None:
                    self._keep_working(row,meaning,reference)
            from MemoryActivity import written_complete
            written_complete(self, range(first,len(self)))
            return first

        def append_idea(self,point,**kwargs):
            return self.append_meaning(ConceptualMeaning.from_description(self._fit(point)),**kwargs)

        def _keep_working(self,row,meaning,reference):
            owner=self.owner()
            if owner is not None:
                owner.mtm.hold_pending(self.occurrence_of(row),meaning)

        def append_relation(self,part,whole,*,truth_plus=0.,truth_minus=0.,surprise=-1.):
            return ('sym',self.parts.add(part,whole,truth_plus=truth_plus,truth_minus=truth_minus,surprise=surprise))

        @torch.no_grad()
        def compact_rows(self,keep):
            if self._defer_ltm0_op('compact_rows', keep):
                return
            keep_list = (None if torch.is_tensor(keep) else [int(r) for r in keep])
            keep=torch.as_tensor(keep,device=self.slots.device,dtype=torch.long)
            n_before = len(self)
            issued_before = (None if not torch.compiler.is_compiling() and not self.names_issued.is_inference()
                             and self.__dict__.get('_names_issued_cache') is None
                             else self._names_issued_value()) if not torch.compiler.is_compiling() else None
            if keep_list is not None:
                if keep_list and (len(set(keep_list)) != len(keep_list) or any(r < 0 or r >= n_before for r in keep_list)):
                    raise ValueError('invalid retained idea seats')
                keep_sorted = sorted(keep_list)
                keep = self.slots.new_tensor(keep_sorted, dtype=torch.long)
                kept_set = set(keep_sorted)
            else:
                if keep.numel():
                    if len(keep.unique()) != len(keep) or bool(((keep<0)|(keep>=n_before)).any()):
                        raise ValueError('invalid retained idea seats')
                    keep = keep.sort().values
                keep_sorted = keep.tolist() if keep.numel() else []
                kept_set = set(keep_sorted)
            owner = self.owner()
            if owner is not None:
                removed = [self.occurrence_of(row) for row in range(n_before) if row not in kept_set]
            if len(keep_sorted) < n_before:
                self._forget_transitions(keep)
            temporal = self.__dict__.get('_temporal_owner')
            if temporal is not None and temporal() is not None and len(keep_sorted) < n_before:
                temporal().forget_heads(self.row_names[keep], relations=False)
            prev_names_cache = self.__dict__.get('_name_cache') if not torch.compiler.is_compiling() else None
            prev_ref_cache = self.__dict__.get('_referent_cache') if not torch.compiler.is_compiling() else None
            for name in self.columns:
                value = getattr(self, name)
                retained = value.index_select(0, keep) if keep.numel() else None
                value.fill_(-1 if name in ('episodic_concepts', 'order') else 0)
                if name == 'referent':
                    value[:, 1] = -1
                if retained is not None:
                    value[:len(keep_sorted)].copy_(retained)
            self._write_count(len(keep_sorted))
            states = getattr(self, '_state_codes', None)
            if states is not None and len(states) >= n_before:
                if keep_sorted:
                    retained_states = states.index_select(0, keep.to(states.device))
                    states.zero_()
                    states[:len(keep_sorted)].copy_(retained_states)
                else:
                    states.zero_()
            srev = getattr(self, '_source_event_of_row', None)
            smap = getattr(self, '_source_event_map', None)
            sev = getattr(self, '_source_event_evidence', None)
            if srev is not None or smap is not None:
                row_remap = {old: new for new, old in enumerate(keep_sorted)}
                if srev is not None:
                    new_srev = {row_remap[r]: ev for r, ev in srev.items() if r in row_remap}
                    srev.clear()
                    srev.update(new_srev)
                if smap is not None:
                    live_events = set()
                    for ev_id in list(smap.keys()):
                        mapped = [row_remap[r] for r in smap[ev_id] if r in row_remap]
                        if mapped:
                            smap[ev_id] = mapped
                            live_events.add(ev_id)
                        else:
                            del smap[ev_id]
                    if sev is not None:
                        for ev_id in [k for k in sev if k not in live_events]:
                            del sev[ev_id]
            if not keep_sorted:
                self._mark_empty_episodes()
            self.clear_caches()
            if issued_before is not None:
                self._record_names_issued(issued_before)
            if prev_names_cache is not None and prev_names_cache[0] is self.row_names and len(prev_names_cache[2]) >= n_before:
                old_names = prev_names_cache[2]
                new_names = [old_names[r] for r in keep_sorted]
                new_index = {n: seat for seat, n in enumerate(new_names)}
                self._name_cache = (self.row_names, self.row_names._version, new_names, new_index)
            elif not keep_sorted and not self.row_names.is_inference():
                self._name_cache = (self.row_names, self.row_names._version, [], {})
            if prev_ref_cache is not None and prev_ref_cache[0] is self.referent and len(prev_ref_cache[2]) >= n_before:
                old_refs = prev_ref_cache[2]
                new_refs = [old_refs[r] for r in keep_sorted]
                self._referent_cache = (self.referent, self.referent._version, new_refs)
            elif not keep_sorted and not self.referent.is_inference():
                self._referent_cache = (self.referent, self.referent._version, [])
            if owner is not None:
                for reference in removed:
                    owner.mtm.pending.pop(reference,None)
                    owner.mtm.forget(reference)

        @torch.no_grad()
        def _forget_transitions(self, keep):
            """Drop the transitions that name a row not in ``keep``, and the last
            idea of a stream when it is such a row: a forgotten idea leaves no
            link behind."""
            transitions = self.parts.__dict__.get('_transition_rows')
            last = self.__dict__.get('_transitions_last')
            openings = self.__dict__.get('_percept_openings')
            if not transitions and not last and not openings:
                return
            names = self.row_names[:len(self)]
            gone = set(names.tolist()) - set(names.index_select(0, keep).tolist())
            if transitions:
                drop = {row for row, pair in self.parts.reference_pairs(sorted(transitions)).items()
                        if any(kind == OCCURRENCE and value in gone for kind, value in pair)}
                if drop:
                    self.parts._index()
                    self.parts.retain([row for row in sorted(self.parts._endpoints) if row not in drop])
            if openings:
                for stream in [i for i, opening in openings.items() if opening[-1] in gone]:
                    del openings[stream]
            if last:
                for stream in [stream for stream, name in last.items() if name in gone]:
                    del last[stream]

        @torch.no_grad()
        def reset(self):
            self.compact_rows(())
            states = getattr(self, '_state_codes', None)
            if states is not None:
                states.zero_()
            for attr in ('_source_event_map', '_source_event_of_row', '_source_event_evidence'):
                d = getattr(self, attr, None)
                if isinstance(d, dict):
                    d.clear()
            for name in ('forget_passes','forget_sentences','forget_last_sentence','forget_pending'):
                getattr(self,name).zero_()



        def read_structure(self, reference, *, max_nodes=128, max_depth=16,
                           max_records=1024):
            """Read actual chain references; an idea has no stored derivation."""
            for name, value in (("max_nodes", max_nodes), ("max_depth", max_depth),
                                ("max_records", max_records)):
                if type(value) is not int or value < 0:
                    raise ValueError(f"{name} must be a non-negative integer")
            if not isinstance(reference, tuple) or reference[:1] not in (('ltm',), ('sym',)):
                raise ValueError('structure requires an idea or chain reference')
            from ChainRead import envelope
            incomplete, occurrences, rows, edges, visited = [], [], [], [], set()
            pending, scanned = [(reference, 0)], 0
            while pending:
                current, depth = pending.pop()
                if current in visited:
                    continue
                if depth > max_depth:
                    incomplete.append('depth_limit'); continue
                if len(visited) >= max_nodes:
                    incomplete.append('node_limit'); break
                if scanned >= max_records:
                    incomplete.append('record_limit'); break
                index = self.location(current)
                if index is None:
                    incomplete.append('unavailable_reference'); continue
                scanned += 1
                visited.add(current)
                value = {key: self._snapshot_tensor(item) if torch.is_tensor(item) else item
                         for key, item in self.row(index).items()}
                if value['meaning'] is None:
                    incomplete.append('unavailable_metadata'); continue
                occurrences.append(current); rows.append(value)
                if isinstance(index, tuple):
                    children = [(role, envelope(self, ref)) for role, ref in
                        enumerate(self.parts.references(index[1])) if ref[0] != SYMBOL]
                    edges.extend((current, role, child) for role, child in children)
                    pending.extend((child, depth + 1) for _, child in reversed(children))
            return dict(occurrences=tuple(occurrences), rows=tuple(rows), edges=tuple(edges),
                        records_scanned=scanned, incomplete=tuple(dict.fromkeys(incomplete)))


        def relations(self, reading=None):
            """Native Part symbols, optionally selected by their arguments' types."""
            rows = self.parts.indices()
            if reading is None or reading == 'part':
                return rows
            required = {'implies': 'conditional', 'equal': 'equality',
                        'definition': 'definition', 'attribution': 'attribution',
                        'subsumption': 'subsumption'}[reading]
            return rows.new_tensor([row for row in rows.tolist()
                                    if required in self.part_row(row)['readings']])

    class Relations(_CountedRows, MemoryStore, nn.Module):
        """A tagged ordered pair, its two trust lanes, and its activity."""
        OCCURRENCE, SYMBOL, RELATION, IDENTITY = OCCURRENCE, SYMBOL, RELATION, IDENTITY
        columns = ('refs', 'ref_kinds', 'truth_plus', 'truth_minus', 'activity')
        caches = ('_pairs', '_parts', '_wholes', '_references', '_endpoints', '_index_version',
                  'relation_order', '_order_revision', 'effective_plus',
                  'effective_minus', '_effective_source', '_effective_addresses', '_effective_levels')
        auxiliary = {'count': 'occupied relation rows', 'layout_version': 'checkpoint schema'}

        def __init__(self, capacity=8192):
            super().__init__()
            self.capacity = int(capacity)
            if self.capacity < 2:
                raise ValueError('LTM1 needs a reserved zero and a relation seat')
            self.allocate = self.handle_reserved = None
            self.register_buffer('refs', torch.full((self.capacity, 2), -1, dtype=torch.long))
            self.register_buffer('ref_kinds', torch.zeros(self.capacity, 2, dtype=torch.int8))
            for name in ('truth_plus', 'truth_minus', 'activity'):
                self.register_buffer(name, torch.zeros(self.capacity))
            self._init_count()
            self.register_buffer('layout_version', torch.tensor(VERSION, dtype=torch.long))
            self.register_buffer('relation_order', torch.full((self.capacity,), -1, dtype=torch.long), persistent=False)
            # These are physical relation and concept seats. Logical names in refs
            # retain their full width. Every candidate STM1 reserves this workspace.
            address_dtype = torch.int32 if self.capacity <= 2**31 else torch.int64
            self.register_buffer('_effective_addresses', self.refs.new_zeros(
                self.capacity, 3, dtype=address_dtype), persistent=False)
            for name in ('effective_plus', 'effective_minus'):
                self.register_buffer(name, torch.zeros(self.capacity), persistent=False)
            from MemoryActivity import Activity
            self.activity_config = Activity.from_xml()
            self._concept_owner = None
            self._symbol_epoch = 0
            self._writes_deferred = False
            self._pending_writes = None
            self._ltm_write_owner = None
            self.clear_caches()

        def _defer_ltm_op(self, op, *args, **kwargs):
            if not self.__dict__.get('_writes_deferred', False):
                return False
            record = LTMWriteRecord('ltm1', op, _detach_ltm_arg(args), _detach_ltm_arg(kwargs))
            owner_ref = self.__dict__.get('_ltm_write_owner')
            owner = None if owner_ref is None else owner_ref()
            if owner is not None:
                pending = owner.__dict__.get('_pending_writes')
                if pending is None:
                    pending = owner._pending_writes = []
                pending.append(record)
            else:
                pending = self.__dict__.get('_pending_writes')
                if pending is None:
                    pending = self._pending_writes = []
                pending.append(record)
            return True

        def _unindex_row(self, row):
            pair = self._endpoints.pop(row, None)
            if pair is None:
                return
            left, right = pair
            if self._pairs.get((left, right)) == row:
                del self._pairs[(left, right)]
            transitions = self.__dict__.get('_transition_rows')
            is_transition = False
            if transitions and row in transitions:
                transitions.discard(row)
                is_transition = True
            # The presentation's handles keep the row: retention can leave an
            # extra candidate (:meth:`sentence_handles`), as it does where
            # the index is rebuilt.
            if not is_transition:
                held = self._parts.get(right)
                if held is not None and left in held:
                    held.remove(left)
                    if not held:
                        del self._parts[right]
                held = self._wholes.get(left)
                if held is not None and right in held:
                    held.remove(right)
                    if not held:
                        del self._wholes[left]
                for reference in {left, right}:
                    rows_ref = self._references.get(reference)
                    if rows_ref is not None and row in rows_ref:
                        rows_ref.remove(row)
                        if not rows_ref:
                            del self._references[reference]

        def _clear_index(self):
            self._pairs, self._parts, self._wholes, self._references, self._endpoints = {}, {}, {}, {}, {}

        def clear_caches(self):
            self._clear_index()
            self._index_version = self._order_revision = None
            self.relation_order.fill_(-1)
            self._effective_source = None
            self._effective_levels = None
            self.effective_plus.zero_()
            self.effective_minus.zero_()

        def rebuild_caches(self):
            self._index()
            self._sort()
            self.refresh_effective()

        def _reserved_handle(self, row):
            if self.handle_reserved is not None and self.handle_reserved(row):
                return True
            if self.rows_referencing(SYMBOL, row):
                return True
            ref = getattr(self, '_occurrence_store', None)
            store = None if ref is None else ref()
            return store is not None and store._episode_reserves(row)

        @property
        def revision(self):
            return (id(self.refs), self.refs._version, self.ref_kinds._version,
                    self.truth_plus._version, self.truth_minus._version, self.count._version)

        @property
        def _topology_revision(self):
            return (id(self.refs), self.refs._version, id(self.ref_kinds), self.ref_kinds._version, id(self.count), self.count._version)

        @property
        def symbol_revision(self):
            return (id(self), self._symbol_epoch)

        @torch.no_grad()
        def refresh_effective(self):
            """Read endpoint confidence in dependency order, without evidential access.

            The source pair is unchanged. An allocated concept contributes its
            for-lane radius, and a relation endpoint its stronger effective lane.
            Operators contribute no factor.
            """
            owner = None if self._concept_owner is None else self._concept_owner()
            trust = None if owner is None else owner.similarity_codebook.trust
            revision = (self.revision, None if trust is None else trust.revision)
            if revision == self._effective_source:
                return
            levels = self._effective_read_levels(owner)
            for packed in levels:
                rows, concepts = packed[:, 0], packed[:, 1:]
                kinds, refs = self.ref_kinds[rows], self.refs[rows]
                # Symbols and occurrences can address spaces larger than LTM1.
                children = torch.where(kinds == RELATION, refs, 0)
                weights = torch.maximum(self.effective_plus[children], self.effective_minus[children])
                weights = torch.where(kinds == RELATION, weights, 1.)
                if trust is not None and len(trust.lengths):
                    tdev = trust.allocated.device
                    address = concepts.clamp_min(0).to(tdev)
                    allocated = trust.allocated[address].to(weights.device)
                    weights = torch.where((concepts >= 0) & allocated,
                                          trust.lengths[address, 0].to(weights), weights)
                scale = weights.amin(-1)
                self.effective_plus[rows] = self.truth_plus[rows] * scale
                self.effective_minus[rows] = self.truth_minus[rows] * scale
            self._effective_source = revision

        def _effective_read_levels(self, owner):
            """Stage direct operand addresses in dependency order when topology or seating changes."""
            self._sort()
            self._index()
            seats = {}
            if owner is not None:
                for kind, value in self._references:
                    if kind == SYMBOL and value in owner._concept_allocator.concepts:
                        row = owner._concept_row_of(value)
                        if row is not None:
                            seats[value] = row
            revision = self._topology_revision
            saved = self._effective_levels
            if saved is None or saved[:2] != (revision, seats):
                from graphlib import TopologicalSorter
                graph = TopologicalSorter({row: [value for kind, value in pair if kind == RELATION]
                                           for row, pair in self._endpoints.items()})
                graph.prepare()
                records, sizes = [], []
                while graph.is_active():
                    level = graph.get_ready()
                    sizes.append(len(level))
                    records.extend((row, *(seats.get(value, -1) if kind == SYMBOL else -1
                                           for kind, value in self._endpoints[row])) for row in level)
                    graph.done(*level)
                if records:
                    addresses = self._effective_addresses
                    if addresses.dtype == torch.int32 and max(seats.values(), default=-1) >= 2**31:
                        self._effective_addresses = addresses = addresses.long()
                    addresses[:len(records)].copy_(addresses.new_tensor(records))
                self._effective_levels = (revision, seats, sizes)
            sizes = self._effective_levels[2]
            return self._effective_addresses[:sum(sizes)].split(sizes) if sizes else ()

        @property
        def effective_revision(self):
            self.refresh_effective()
            # Removing the last relation performs no effective-pair writes. A
            # derived reader must still observe that the underlying table changed.
            return (self.revision, self.effective_plus._version, self.effective_minus._version)

        def evidence(self, row):
            if not self.contains(row):
                raise IndexError('unavailable relation')
            self.refresh_effective()
            from MemoryActivity import accessed
            accessed(self, row)
            return self.effective_plus[row], self.effective_minus[row]

        @staticmethod
        def reference(value, kind=SYMBOL):
            if isinstance(value, (tuple, list)):
                if len(value) != 2:
                    raise ValueError('a relation reference requires its tag and value')
                kind, value = value
            kind, value = int(kind), int(value)
            if kind not in (OCCURRENCE, SYMBOL, RELATION, IDENTITY) or value == -1 or (kind not in (OCCURRENCE, IDENTITY) and value <= 0):
                raise ValueError('invalid tagged relation reference')
            return kind, value

        @contextmanager
        def sentence_handles(self):
            """Track which names can denote a relation during this presentation.

            The opening index includes mutations since the last presentation.
            A newly published handle joins it immediately. Retention can leave
            an extra candidate, whose actual denotation the reader still checks.
            """
            if self.__dict__.get('_sentence_handles') is not None:
                yield
                return
            self._index()
            self._sentence_handles = set(self._endpoints)
            try:
                yield
            finally:
                self._sentence_handles = None

        def _index(self):
            if self._index_version == self._topology_revision:
                return
            self._clear_index()
            for row, (left, right) in self.reference_pairs(self.indices()).items():
                if (left, right) in self._pairs:
                    raise ValueError('duplicate tagged relation')
                self._index_pair(row, left, right)
            self._index_version = self._topology_revision

        def _index_pair(self, row, left, right):
            import bisect
            self._pairs[left, right] = row
            self._endpoints[row] = left, right
            handles = self.__dict__.get('_sentence_handles')
            if handles is not None:
                handles.add(row)
            if row in self.__dict__.get('_transition_rows', ()):
                # A transition is neither a part nor a kind (:meth:`add_transition`).
                return
            bisect.insort(self._parts.setdefault(right, []), left, key=lambda ref: self._pairs[ref, right])
            bisect.insort(self._wholes.setdefault(left, []), right, key=lambda ref: self._pairs[left, ref])
            for reference in {left, right}:
                bisect.insort(self._references.setdefault(reference, []), row)

        def protected_references(self, rows=None):
            """The references the relations hold. A transition is not one: it is
            dropped with the idea it names, which it does not keep."""
            pending = self.indices().tolist() if rows is None else list(rows)
            transitions = self.__dict__.get('_transition_rows')
            if rows is None and transitions:
                pending = [row for row in pending if row not in transitions]
            seen, references = set(), set()
            while pending:
                pairs = self.reference_pairs(pending)
                seen.update(pairs)
                for pair in pairs.values():
                    references.update(pair)
                children = {value for pair in pairs.values() for kind, value in pair if kind == RELATION}
                pending = sorted(children - seen)
                if pending and not all(self.contains_rows(pending)):
                    raise ValueError('dangling relation reference')
            return references

        @torch.no_grad()
        def sequence(self, references):
            """Join ordered operands. A single occurrence or subexpression is already a head."""
            operands = iter(reversed(references))
            head = next(operands, None)
            for left in operands:
                head = RELATION, self.add(left, head, truth_plus=1.)
            return head

        @torch.no_grad()
        def add_transition(self, before, after):
            """Record that the idea named ``after`` followed the idea named
            ``before`` (``architecture.ideaTransitions``): a pair of occurrence
            references, held as an observation and neither counted nor read. A
            pair already held is that link, and is not marked again.

            The link is a relation of this LTM1, the one store of relations,
            told apart from the others by its mark (:meth:`transition_rows`).
            It is read as neither a part nor a kind: :meth:`parts` and
            :meth:`wholes` do not give it, so it gives no concept or idea an
            order or a member."""
            if self._defer_ltm_op('add_transition', before, after):
                return None
            pair = (OCCURRENCE, int(before)), (OCCURRENCE, int(after))
            row = self.find(*pair)
            if row is not None:
                return row
            row = self.add(*pair, truth_plus=1.)
            self.__dict__.setdefault('_transition_rows', set()).add(row)
            left, right = pair
            for table, key, value in ((self._parts, right, left), (self._wholes, left, right)):
                held = table.get(key)
                if held is not None and value in held:
                    held.remove(value)
                    if not held:
                        del table[key]
            return row

        def transition_rows(self):
            """The handles of the transitions recorded by ``add_transition``."""
            return frozenset(self.__dict__.get('_transition_rows', ()))

        def infer_relation_kind(self, rows, m0=None):
            """Infer binary relation kind (is-a, has-a, part, implies, type) from operands."""
            scalar = not torch.is_tensor(rows) and not isinstance(rows, (tuple, list))
            idx = (self.refs.new_tensor([int(rows)] if scalar else rows, dtype=torch.long)
                   if not torch.is_tensor(rows)
                   else rows.to(device=self.refs.device, dtype=torch.long))
            if idx.numel() == 0:
                return self.ref_kinds.new_empty(0)
            kinds = self.ref_kinds.index_select(0, idx)
            refs = self.refs.index_select(0, idx)
            k0, k1 = kinds[:, 0], kinds[:, 1]
            out = torch.full((len(idx),), REL_UNKNOWN, dtype=torch.int8, device=kinds.device)
            ord_mat = torch.full((len(idx), 2), -1, dtype=torch.long, device=kinds.device)
            distinct_when = torch.zeros(len(idx), dtype=torch.bool, device=kinds.device)
            if m0 is not None and len(m0) > 0:
                n = len(m0)
                names = m0.row_names[:n].to(device=kinds.device)
                sorted_names, perm = names.sort()
                pos = torch.searchsorted(sorted_names, refs.clamp_min(0)).clamp_max(n - 1)
                matched = (kinds == OCCURRENCE) & (refs >= 0) & (sorted_names[pos] == refs)
                m0_idx = perm[pos]
                ord_mat = torch.where(matched, m0.order[:n].to(device=kinds.device)[m0_idx].to(torch.long), -1)
                if getattr(m0, 'when_start', None) is not None:
                    when_mat = m0.slots[:n, m0.when_start:m0.when_start + 4].to(device=kinds.device)[m0_idx]
                    has_when = matched & when_mat.ne(0).any(-1)
                    distinct_when = has_when[:, 0] & has_when[:, 1] & (when_mat[:, 0] != when_mat[:, 1]).any(-1)
            sym_ord = torch.full((len(idx), 2), -1, dtype=torch.long, device=kinds.device)
            owner_ref = self.__dict__.get('_concept_owner')
            owner = None if not callable(owner_ref) else owner_ref()
            if owner is not None and hasattr(owner, 'symbol_order'):
                for side in (0, 1):
                    sym_mask = (kinds[:, side] == SYMBOL) & (refs[:, side] >= 0)
                    for pos_i in sym_mask.nonzero(as_tuple=False).flatten().tolist():
                        ord_val = owner.symbol_order(int(refs[pos_i, side]))
                        if ord_val is not None:
                            sym_ord[pos_i, side] = ord_val
            both_sym = (k0 == SYMBOL) & (k1 == SYMBOL)
            sym_kind = torch.where((sym_ord[:, 0] >= 0) & (sym_ord[:, 1] >= 0) & (sym_ord[:, 0] < sym_ord[:, 1]),
                                   out.new_tensor(REL_TYPE), out.new_tensor(REL_PART))
            out = torch.where(both_sym, sym_kind, out)
            out = torch.where((k0 == SYMBOL) & ((k1 == OCCURRENCE) | (k1 == IDENTITY)),
                              out.new_tensor(REL_HASA), out)
            occ_sym = ((k0 == OCCURRENCE) | (k0 == IDENTITY)) & (k1 == SYMBOL)
            occ_sym_kind = torch.where((k0 == OCCURRENCE) & (ord_mat[:, 0] > 0),
                                       out.new_tensor(REL_HASA), out.new_tensor(REL_ISA))
            out = torch.where(occ_sym, occ_sym_kind, out)
            both_occ = (k0 == OCCURRENCE) & (k1 == OCCURRENCE)
            occ_kind = torch.where(
                distinct_when,
                out.new_tensor(REL_IMPLIES),
                torch.where((ord_mat[:, 0] >= 0) & (ord_mat[:, 1] >= 0) & (ord_mat[:, 0] < ord_mat[:, 1]),
                            out.new_tensor(REL_ISA), out.new_tensor(REL_PART)),
            )
            out = torch.where(both_occ, occ_kind, out)
            has_rel = (k0 == RELATION) | (k1 == RELATION)
            out = torch.where(has_rel & (k0 > 0) & (k1 > 0), out.new_tensor(REL_IMPLIES), out)
            return out[0] if scalar else out

        def leaves(self, head):
            """Follow a typed head left to right, preserving repeated occurrences."""
            pending = [] if head is None else [head]
            while pending:
                kind, name = pending.pop()
                if kind == RELATION:
                    left, right = self.references(name)
                    pending.extend((right, left))
                else:
                    yield kind, name

        def add(self, part, whole, *, ref_kinds=(SYMBOL, SYMBOL), truth_plus=0., truth_minus=0.,
                surprise=-1., symbol=None):
            if self._defer_ltm_op(
                'add', part, whole, ref_kinds=ref_kinds,
                truth_plus=truth_plus, truth_minus=truth_minus, surprise=surprise, symbol=symbol,
            ):
                return None
            left, right = self.reference(part, ref_kinds[0]), self.reference(whole, ref_kinds[1])
            if (SYMBOL, NULL_CONCEPT) in (left, right):
                raise ValueError('a null-concept cannot be a relation endpoint')
            truth_plus, truth_minus = float(truth_plus), float(truth_minus)
            if any(not math.isfinite(x) or not 0 <= x <= 1 for x in (truth_plus, truth_minus)):
                raise ValueError('relation trust has two independent lanes in [0, 1]')
            if not math.isfinite(float(surprise)) or not (surprise == -1. or 0 <= surprise <= 1.):
                raise ValueError('relation surprise must be unknown or in [0, 1]')
            for kind, value in (left, right):
                if kind == RELATION and not self.contains(value):
                    raise ValueError('relation child must exist before its parent')
            row = self.find(left, right)
            self._sort()
            new = row is None
            if new:
                if symbol is not None:
                    row = int(symbol)
                elif self.allocate is None:
                    # find() synchronized the live endpoint index above. Preserve
                    # first-free order, including holes left by retention.
                    row = next((cid for cid in range(1, self.capacity)
                                if cid not in self._endpoints and not self._reserved_handle(cid)), None)
                    if row is None:
                        raise OverflowError('LTM1 capacity exhausted; forgetting is required')
                else:
                    row = int(self.allocate())
                if not 0 < row < self.capacity:
                    raise OverflowError('LTM1 handle exceeds its constructed capacity')
                if self.contains(row):
                    raise RuntimeError('a live relation cannot be reassigned')
                self.refs[row] = self.refs.new_tensor((left[1], right[1]))
                self.ref_kinds[row] = self.ref_kinds.new_tensor((left[0], right[0]))
                self.relation_order[len(self)] = row
                self._write_count(len(self) + 1)
                self._order_revision = self._topology_revision
            elif symbol is not None and int(symbol) != row:
                raise ValueError('a tagged pair already has a different handle')
            if right[0] == SYMBOL and (left[0] == SYMBOL or right[1] in getattr(self, '_class_rows', ())):
                # The topology cache compares the original scalar observation
                # before rounding it into the trust columns.
                if new or truth_plus > float(self.truth_plus[row]) or truth_minus > float(self.truth_minus[row]):
                    self._symbol_epoch += 1
            self.truth_plus[row].clamp_min_(truth_plus)
            self.truth_minus[row].clamp_min_(truth_minus)
            from MemoryActivity import written, accessed
            if new:
                written(self, row, surprise)
                self._index_pair(row, left, right)
                self._index_version = self._topology_revision
            else:
                accessed(self, row)
            return row

        @torch.no_grad()
        def retain(self, indices):
            if self._defer_ltm_op('retain', indices):
                return
            kept_list = indices.tolist() if torch.is_tensor(indices) else [int(i) for i in indices]
            source = getattr(self, '_occurrence_store', None)
            source = None if source is None else source()
            temporal = getattr(source, '_temporal_owner', None)
            if not kept_list:
                if temporal is not None and temporal() is not None:
                    empty = indices if torch.is_tensor(indices) else self.refs.new_empty(0, dtype=torch.long)
                    temporal().forget_heads(empty, relations=True)
                # An expiring trial has no retained dependencies. Reset the
                # physical rows and publish the known empty order directly.
                if not len(self):
                    removed_symbol = False
                elif self._index_version == self._topology_revision:
                    removed_symbol = any(right[0] == SYMBOL for _, right in self._endpoints.values())
                else:
                    removed_symbol = bool((self.ref_kinds[:, 1] == SYMBOL).any())
                self._symbol_epoch += int(removed_symbol)
                for name in self.columns:
                    getattr(self, name).fill_(-1 if name == 'refs' else 0)
                self._write_count(0)
                self.relation_order.fill_(-1)
                self._clear_index()
                self._order_revision = self._index_version = self._topology_revision
                self.__dict__.pop('_transition_rows', None)
                return
            selected = set(kept_list)
            if self.__dict__.get('_transition_rows'):
                self._transition_rows &= selected
            if self._index_version == self._topology_revision:
                if len(selected) != len(kept_list) or not all(i in self._endpoints for i in kept_list):
                    raise ValueError('invalid LTM1 retention selection')
                if any(kind == RELATION and child not in selected
                       for i in kept_list for kind, child in self._endpoints[i]):
                    raise ValueError('cannot discard a retained relation dependency')
                removed_rows = [r for r in self._endpoints if r not in selected]
                if temporal is not None and temporal() is not None and removed_rows:
                    kept_t = (indices.to(device=self.refs.device, dtype=torch.long)
                              if torch.is_tensor(indices)
                              else self.refs.new_tensor(kept_list, dtype=torch.long))
                    temporal().forget_heads(kept_t, relations=True)
                if removed_rows:
                    if any(self._endpoints[r][1][0] == SYMBOL for r in removed_rows):
                        self._symbol_epoch += 1
                    drop_t = self.refs.new_tensor(removed_rows, dtype=torch.long)
                    for name in self.columns:
                        getattr(self, name)[drop_t] = -1 if name == 'refs' else 0
                    for r in removed_rows:
                        self._unindex_row(r)
                self._write_count(len(kept_list))
                ordered = self._ordered_from_endpoints(self._endpoints)
                self.relation_order.fill_(-1)
                if ordered:
                    self.relation_order[:len(ordered)] = self.relation_order.new_tensor(ordered)
                self._order_revision = self._index_version = self._topology_revision
                return
            indices = (indices.to(device=self.refs.device, dtype=torch.long)
                       if torch.is_tensor(indices)
                       else self.refs.new_tensor(kept_list, dtype=torch.long))
            if len(selected) != len(kept_list) or not all(self.contains_rows(indices)):
                raise ValueError('invalid LTM1 retention selection')
            if any(kind == RELATION and child not in selected for pair in self.reference_pairs(indices).values() for kind, child in pair):
                raise ValueError('cannot discard a retained relation dependency')
            if temporal is not None and temporal() is not None and len(kept_list) < len(self):
                temporal().forget_heads(indices, relations=True)
            erase = torch.ones(self.capacity, dtype=torch.bool, device=self.refs.device)
            erase[indices] = False
            if bool((erase & self.ref_kinds[:, 1].eq(SYMBOL)).any()):
                self._symbol_epoch += 1
            for name in self.columns:
                getattr(self, name)[erase] = -1 if name == 'refs' else 0
            self._write_count(len(kept_list))
            self._index()
            self._sort()

        def _save_to_state_dict(self, destination, prefix, keep_vars):
            """The relations' state, and the marks of the transitions
            (:meth:`add_transition`), ``transitions`` ``[capacity]``: true at
            each relation row that is a transition."""
            super()._save_to_state_dict(destination, prefix, keep_vars)
            marks = torch.zeros(self.capacity, dtype=torch.bool)
            rows = sorted(self.__dict__.get('_transition_rows', ()))
            if rows:
                marks[torch.tensor(rows, dtype=torch.long)] = True
            destination[prefix + 'transitions'] = marks

        def _load_from_state_dict(self, state, prefix, *args, **kwargs):
            import warnings
            version = state.get(prefix+'layout_version')
            if version is None or int(version) not in (5, VERSION):
                raise ValueError('unsupported LTM1 checkpoint layout')
            # The marks of transitions are restored with the relations they
            # mark; a checkpoint saved without them marks none.
            marks = state.pop(prefix+'transitions', None)
            if marks is not None and tuple(marks.shape) != (self.capacity,):
                raise ValueError('transition marks differ from construction')
            self.__dict__.pop('_transition_rows', None)
            allowed = {*self.columns, 'count', 'layout_version'}
            for key in tuple(state):
                if key.startswith(prefix) and key[len(prefix):] not in allowed:
                    state.pop(key)
                    warnings.warn('LTM1 checkpoint: dropped retired field or cache '+key[len(prefix):])
            state[prefix+'layout_version'] = self.layout_version.clone()
            if prefix+'activity' not in state:
                state[prefix+'activity'] = torch.where(state[prefix+'ref_kinds'][:,0] != 0,
                    torch.full_like(self.activity,self.activity_config.default), 0.)
            for name in self.columns:
                value = state.get(prefix+name)
                target = getattr(self, name)
                if value is None or value.shape != target.shape or value.dtype != target.dtype:
                    raise ValueError('relation checkpoint column differs from construction')
            refs, kinds = state[prefix+'refs'], state[prefix+'ref_kinds']
            occupied = kinds.ne(0).any(-1)
            valid = ((kinds >= OCCURRENCE) & (kinds <= RELATION)).all(-1)
            if bool((occupied & ~valid).any()) or bool((~occupied & refs.ne(-1).any(-1)).any()):
                raise ValueError('invalid restored reference tags')
            seen = set()
            for row in occupied.nonzero().flatten().tolist():
                if row == 0:
                    raise ValueError('zero is not a relation handle')
                pair = tuple(self.reference((int(k), int(v))) for k, v in zip(kinds[row], refs[row]))
                if pair in seen:
                    raise ValueError('duplicate restored tagged relation')
                seen.add(pair)
                if any(k == RELATION and (v >= self.capacity or not bool(occupied[v])) for k, v in pair):
                    raise ValueError('dangling restored relation reference')
            if int(occupied.sum()) != int(state.get(prefix+'count', -1)):
                raise ValueError('relation count disagrees with occupied rows')
            self.ordered_rows(refs,kinds)
            for name in ('truth_plus','truth_minus','activity'):
                values = state[prefix+name]
                if not bool(torch.isfinite(values).all() & (values >= 0).all() & (values <= 1).all()):
                    raise ValueError('invalid restored relation '+name)
            if marks is not None:
                # A transition is indexed as neither a part nor a kind.
                marked = (marks.to(device=occupied.device, dtype=torch.bool) & occupied).nonzero().flatten().tolist()
                if marked:
                    self.__dict__['_transition_rows'] = set(marked)
            super()._load_from_state_dict(state, prefix, *args, **kwargs)
            self.clear_caches()
            self._symbol_epoch += 1
            self.rebuild_caches()

        @staticmethod
        def _ordered_from_endpoints(endpoints):
            """Pure-host topological order from cached endpoints (zero GPU reads)."""
            children = {row: [v for k, v in endpoints[row] if k == RELATION]
                        for row in sorted(endpoints)}
            visiting, visited, ordered = set(), set(), []
            for root in children:
                pending = [(root, False)]
                while pending:
                    row, finished = pending.pop()
                    if finished:
                        visiting.remove(row)
                        visited.add(row)
                        ordered.append(row)
                    elif row in visiting:
                        raise ValueError('cyclic relation reference')
                    elif row not in visited:
                        if row not in children:
                            raise ValueError('dangling relation reference')
                        visiting.add(row)
                        pending.append((row, True))
                        pending.extend((value, False) for value in children[row])
            return ordered

        @staticmethod
        def ordered_rows(refs, kinds):
            """Topological order for a live slab or an epoch snapshot."""
            rows = kinds[:, 0].ne(0).nonzero().flatten()
            children = {row: [v for k, v in pair if k == RELATION]
                        for row, pair in LTM1._read_pairs(refs, kinds, rows).items()}
            visiting, visited, ordered = set(), set(), []
            for root in children:
                pending = [(root, False)]
                while pending:
                    row, finished = pending.pop()
                    if finished:
                        visiting.remove(row)
                        visited.add(row)
                        ordered.append(row)
                    elif row in visiting:
                        raise ValueError('cyclic relation reference')
                    elif row not in visited:
                        if row not in children:
                            raise ValueError('dangling relation reference')
                        visiting.add(row)
                        pending.append((row, True))
                        pending.extend((value, False) for value in children[row])
            return ordered


        @torch.no_grad()
        def _sort(self):
            """Keep the constructed order slab in dependency order; handles stay stable."""
            if self._order_revision == self._topology_revision:
                return
            if self._index_version == self._topology_revision:
                ordered = self._ordered_from_endpoints(self._endpoints)
            else:
                ordered = self.ordered_rows(self.refs, self.ref_kinds)
            self.relation_order.fill_(-1)
            if ordered:
                self.relation_order[:len(ordered)] = self.relation_order.new_tensor(ordered)
            self._order_revision = self._topology_revision


        @staticmethod
        def _read_pairs(refs, kinds, rows):
            # One transfer for both tagged endpoints and the row they belong to.
            packed = torch.cat((rows[:, None], kinds[rows], refs[rows]), dim=1)
            return {row: ((ka, a), (kb, b)) for row, ka, kb, a, b in packed.tolist()}

        def reference_pairs(self, rows):
            """Read the requested handles, preserving their order, including after reuse."""
            if torch.is_tensor(rows):
                rows = rows.tolist()
            if self._index_version == self._topology_revision:
                try:
                    return {i: self._endpoints[i] for i in rows}
                except KeyError:
                    raise IndexError('unavailable relation') from None
            handles = torch.as_tensor(rows, dtype=torch.long, device=self.refs.device)
            if not all(self.contains_rows(rows)):
                raise IndexError('unavailable relation')
            return self._read_pairs(self.refs, self.ref_kinds, handles)

        def reference_if_present(self, row):
            """A bounded traversal may reach a symbol that is not a relation."""
            row = int(row)
            if self._index_version == self._topology_revision:
                return self._endpoints.get(row)
            if not self.contains(row):
                return None
            return tuple(zip(self.ref_kinds[row].tolist(), self.refs[row].tolist()))

        def references(self, row):
            pair = self.reference_if_present(row)
            if pair is None:
                raise IndexError('unavailable relation')
            return pair

        def indices(self):
            return self.ref_kinds[:, 0].ne(0).nonzero().flatten()

        def contains_rows(self, rows):
            if self._index_version == self._topology_revision:
                rows = rows.tolist() if torch.is_tensor(rows) else rows
                return [i in self._endpoints for i in rows]
            handles = torch.as_tensor(rows, dtype=torch.long, device=self.refs.device)
            admitted = (handles > 0) & (handles < self.capacity)
            return (admitted & self.ref_kinds[handles.clamp(0, self.capacity-1)].ne(0).all(-1)).tolist()

        def contains(self, row):
            row = int(row)
            if self._index_version == self._topology_revision:
                return row in self._endpoints
            return 0 < row < self.capacity and bool(self.ref_kinds[row].ne(0).all())

        def find(self, part, whole, *, ref_kinds=(SYMBOL, SYMBOL)):
            self._index()
            return self._pairs.get((self.reference(part, ref_kinds[0]), self.reference(whole, ref_kinds[1])))


        def parts(self, whole):
            self._index()
            values = tuple(self._parts.get(self.reference(whole), ()))
            return values if isinstance(whole, tuple) else tuple(v for k, v in values if k == SYMBOL)


        def wholes(self, part):
            self._index()
            values = tuple(self._wholes.get(self.reference(part), ()))
            return values if isinstance(part, tuple) else tuple(v for k, v in values if k == SYMBOL)


        def rows_referencing(self, kind, value):
            self._index()
            return tuple(self._references.get(self.reference(value, kind), ()))


        def stratum(self, row):
            return 2 if any(kind == RELATION for kind, _ in self.references(row)) else 1


        @torch.no_grad()
        def remove(self, part, whole):
            if self._defer_ltm_op('remove', part, whole):
                return
            row = self.find(part, whole)
            if row is None:
                return
            if self._references.get((RELATION, row)):
                raise ValueError('cannot discard a retained relation dependency')
            source = getattr(self, '_occurrence_store', None)
            source = None if source is None else source()
            temporal = getattr(source, '_temporal_owner', None)
            if temporal is not None and temporal() is not None:
                self.retain([i for i in sorted(self._endpoints) if i != row])
                return
            _, right = self._endpoints[row]
            if right[0] == SYMBOL:
                self._symbol_epoch += 1
            for name in self.columns:
                getattr(self, name)[row] = -1 if name == 'refs' else 0
            self._unindex_row(row)
            self._write_count(len(self._endpoints))
            ordered = self._ordered_from_endpoints(self._endpoints)
            self.relation_order.fill_(-1)
            if ordered:
                self.relation_order[:len(ordered)] = self.relation_order.new_tensor(ordered)
            self._order_revision = self._index_version = self._topology_revision


        def remove_symbol(self, symbol):
            if self._defer_ltm_op('remove_symbol', symbol):
                return
            removed = set(self.rows_referencing(SYMBOL, symbol))
            if self.contains(symbol):
                removed.add(int(symbol))
            pending = list(removed)
            while pending:
                for parent in self.rows_referencing(RELATION, pending.pop()):
                    if parent not in removed:
                        removed.add(parent); pending.append(parent)
            self.retain([i for i in sorted(self._endpoints) if i not in removed])


        def row(self, index):
            if not self.contains(index):
                raise IndexError('unavailable relation')
            return {name: getattr(self, name)[int(index)] for name in self.columns}


        def readings(self, index, types):
            left_ref, right_ref = self.references(index)
            left, right = set(types(left_ref)), set(types(right_ref))
            readings = []
            if 'situation' in left and 'situation' in right:
                readings.append('conditional')
            if 'situation' in left and 'speech_individual' in right:
                readings.append('attribution')
            if left_ref != right_ref and 'object' in left and 'word' in right:
                readings.append('definition')
            if 'kind' in left and 'kind' in right:
                readings.append('subsumption')
            if 'singleton' in right and 'definition' not in readings:
                readings.append('equality')
            if 'spatial' in left and 'spatial' in right:
                readings.append('part')
            return tuple(readings)

IdeaRows = Memory.Ideas
LTM1 = Memory.Relations


class ShortTermMemory(Memory, Layer):
    memory_tier = 'stm'
    """Runtime idea stack plus shift/reduce scorer for ConceptualSpace.

    Newest ideas live at slot 0; capacity defaults to 8 and is configurable
    via ``<ConceptualSpace><stmCapacity>``. See ``doc/STM.md``.
    """

    DEFAULT_CAPACITY = 8

    @property
    def m0(self):
        return self._thought_stores

    @property
    def m1(self):
        return tuple(store.parts for row in self._thought_stores for store in row)

    @torch.no_grad()
    def reserve_pending_ids(self, pool_capacity, device=None):
        cap = int(pool_capacity)
        dev = self._live_buffer.device if device is None else torch.device(device)
        if self.pending_ids.shape != (cap,) or self.pending_ids.device != dev:
            self.register_buffer('pending_ids', torch.full((cap,), -1, dtype=torch.long, device=dev), persistent=False)
        return self.pending_ids

    @torch.no_grad()
    def reserve_sentence_seen_rows(self, seen_cap, batch=None, device=None):
        cap = int(seen_cap)
        b = int(self._active_batch if batch is None else batch)
        dev = self._live_buffer.device if device is None else torch.device(device)
        cur = self.__dict__.get('_buffers', {}).get('_sentence_seen_rows')
        if cur is None or cur.shape != (b, cap) or cur.device != dev:
            self.register_buffer('_sentence_seen_rows', torch.full((b, cap), -1, dtype=torch.long, device=dev), persistent=False)
        return self._sentence_seen_rows

    def reserve_look_history(self, like, streams, budget):
        """Reserve the initial STM columns from which each candidate takes its own copy."""
        history = getattr(self, '_empty_look_history', None)
        if (history is None or history[2].device != like.device or history[2].dtype != like.dtype
                or history[0].shape[0] < streams or history[0].shape[1] < budget):
            capacity = max(streams, getattr(self, '_init_batch', streams))
            shape = (capacity, budget)
            history = (torch.full(shape, -1, device=like.device, dtype=torch.long),
                       torch.zeros(shape, device=like.device, dtype=torch.bool), like.new_zeros(shape))
            self._empty_look_history = history
        return tuple(column[:streams, :budget] for column in history)

    @staticmethod
    def reserve_word_sources(width, parts, wholes):
        """Reserve the two live physical folds for this sentence's candidate walks.

        Each source is [batch, 1, locations, channels] in the word carry.
        The sentence driver owns the lifetime through its common backward.
        Untouched columns are never read.
        """
        return tuple(source.new_empty(width, source.shape[0], *source.shape[2:])
                     for source in (parts, wholes))

    def __init__(self, batch=1, capacity=None, concept_dim=0, nodes=None):
        super().__init__(nInput=0, nOutput=0)
        # Construction bound: nStreams × stmCapacity (default eight) × D.
        # The same fixed tensors serve parsing, recent entries and recall.
        self._init_capacity = int(capacity or self.DEFAULT_CAPACITY)
        self._init_concept_dim = int(concept_dim)
        self._init_batch = self._active_batch = int(batch)
        self._word_subspace = None
        # The pool of places for each row's tree: ``stmNodes`` of the
        # configuration where not given, and never fewer than a binary tree
        # over the vine's entries needs.
        if nodes is None:
            nodes = TheXMLConfig.space('ConceptualSpace', 'stmNodes', default=0) or 0
        self._init_nodes = max(STMChunks.nodes(self._init_capacity), int(nodes))
        for name, value in zip(STMChunks.FIELDS, STMChunks.empty(
                batch, self._init_capacity, concept_dim, nodes=self._init_nodes)):
            self.register_buffer('_live_'+name, value, persistent=False)
        self._live_capacity = self._init_capacity
        self._live_max_depth_host = 0
        # Scope reserves 2 clause flags/references + 12 journal head fields;
        # whole provenance reserves 3 indices + 2 span endpoints. Prefix
        # views may expose the legacy widths, never shrink these owners.
        from ChunkJournal import empty_scope
        self._scope_columns, self._whole_columns = 2, 3
        self.register_buffer('_live_clause_state', empty_scope(self._live_buffer), persistent=False)
        nodes = self._init_nodes
        self.register_buffer('_live_wholes', torch.full((batch, nodes, 5), -1, dtype=torch.long), persistent=False)
        # One unary-history entry per node of the tree and depth per stream.
        self.register_buffer('_live_last_unary', torch.full((batch, nodes), -1, dtype=torch.long), persistent=False)
        self.register_buffer('_live_unary_history_depth', torch.zeros(batch,dtype=torch.long), persistent=False)
        self.register_buffer('_chunk_prop_slab', None, persistent=False)
        self.register_buffer('_chunk_prop_count', None, persistent=False)
        self._thought_contents = tuple((None,) * nodes for _ in range(batch))
        _mtm_cap = int(TheXMLConfig.space('ConceptualSpace', 'mtmCapacity', default=64) or 64)
        self.register_buffer('pending_ids', torch.full((_mtm_cap,), -1, dtype=torch.long), persistent=False)
        self.register_buffer('_sentence_seen_rows', torch.empty((batch, 0), dtype=torch.long), persistent=False)
        object.__setattr__(self, '_thought_slot_live', torch.zeros((batch, nodes), dtype=torch.bool, device='cpu'))
        from ThoughtStrata import construct
        object.__setattr__(self, '_thought_stores', construct(batch, nodes, concept_dim,
            episodic_concepts=int(TheXMLConfig.space('SymbolSpace', 'episodicConcepts', 4)),
            entries=self._init_capacity))

    @torch.no_grad()
    def resize_streams(self, batch, device=None):
        """Reallocate fixed-shape stream buffers for a newly resolved ``batch`` size."""
        batch = int(batch)
        if batch < 1:
            raise ValueError(f'STM batch must be positive (got {batch})')
        if batch == self._init_batch:
            self._active_batch = batch
            return
        dev = self._live_buffer.device if device is None else torch.device(device)
        for name, value in zip(STMChunks.FIELDS, STMChunks.empty(
                batch, self._init_capacity, self._init_concept_dim, nodes=self._init_nodes)):
            self.register_buffer('_live_' + name, value.to(dev), persistent=False)
        self._init_batch = self._active_batch = batch
        self._live_max_depth_host = 0
        from ChunkJournal import empty_scope
        self.register_buffer('_live_clause_state', empty_scope(self._live_buffer), persistent=False)
        # The tree's places, as at construction.
        nodes = self._init_nodes
        self.register_buffer('_live_wholes', torch.full(
            (batch, nodes, 5), -1, dtype=torch.long, device=dev), persistent=False)
        self.register_buffer('_live_last_unary', torch.full(
            (batch, nodes), -1, dtype=torch.long, device=dev), persistent=False)
        self.register_buffer('_live_unary_history_depth', torch.zeros(
            batch, dtype=torch.long, device=dev), persistent=False)
        self.register_buffer('_chunk_prop_slab', None, persistent=False)
        self.register_buffer('_chunk_prop_count', None, persistent=False)
        self._thought_contents = tuple((None,) * nodes for _ in range(batch))
        self._empty_look_history = None
        if hasattr(self, '_sentence_seen_rows') and self._sentence_seen_rows is not None:
            cap = int(self._sentence_seen_rows.shape[1])
            self.register_buffer('_sentence_seen_rows', torch.full(
                (batch, cap), -1, dtype=torch.long, device=dev), persistent=False)
        object.__setattr__(self, '_thought_slot_live', torch.zeros((batch, nodes), dtype=torch.bool, device='cpu'))
        from ThoughtStrata import construct
        stores = construct(
            batch, nodes, self._init_concept_dim,
            episodic_concepts=int(TheXMLConfig.space('SymbolSpace', 'episodicConcepts', 4)),
            entries=self._init_capacity,
        )
        for row in stores:
            row.to(dev)
        object.__setattr__(self, '_thought_stores', stores)

    @property
    def state(self):
        return tuple(getattr(self, '_live_'+name)[:self._active_batch] for name in STMChunks.FIELDS)

    def set_state(self, state):
        if len(state) != len(STMChunks.FIELDS):
            raise ValueError('STM requires the complete shared chunk state')
        batch = state[0].shape[0]
        self.ensure_batch(batch)
        compiling = torch.compiler.is_compiling()
        for name, value in zip(STMChunks.FIELDS, state):
            previous = getattr(self, '_live_'+name)
            if value.shape[1:] != previous.shape[1:]:
                raise ValueError('STM chunk shape exceeds its construction')
            if (name == 'chunk_truth' and not compiling
                    and value.device == previous.device and value.dtype == previous.dtype):
                with torch.no_grad():
                    previous[:batch].copy_(value)
                continue
            if (not compiling and value.device == previous.device and value.dtype == previous.dtype
                    and value.storage_offset() == 0
                    and value.stride() == previous.stride()
                    and value.grad_fn is previous.grad_fn
                    and value.untyped_storage()._cdata == previous.untyped_storage()._cdata):
                continue
            full = value if batch == self._init_batch else torch.cat((value, previous[batch:].to(value)), 0)
            if name == 'chunk_truth' and full.device == previous.device and full.dtype == previous.dtype:
                with torch.no_grad():
                    previous.copy_(full)
            else:
                self._assign_live(self, '_live_'+name, full)
        if not compiling:
            self._live_max_depth_host = state[1].detach().amax()

    def attach_word_subspace(self, word_subspace):
        if int(word_subspace._idea_capacity) != self._init_capacity or int(word_subspace._stm_payload_dim) != self._init_concept_dim:
            raise ValueError('attached STM owner disagrees with the constructed chunk shape')
        object.__setattr__(self, '_word_subspace', word_subspace)

    # -- per-forward live working buffer ---------------------------------
    # Fresh, plain-attribute tensors avoid torch.compile input mutation.

    @staticmethod
    def _assign_live(owner, name, value):
        """Install a live STM tensor.

        Under the compiler this is an in-place copy whenever the existing
        tensor has the same shape/dtype/device: with a ``torch.while_loop``
        in the graph, dynamo (torch 2.14 nightly) drops a later attribute
        *assignment* of an attribute assigned earlier in the same graph
        (the per-forward seed), so the reads after the word loop -- the
        sentence reduce and the reconstruction loss -- saw the empty seed.
        An in-place copy is tracked correctly and keeps the gradient.
        Eager execution keeps the plain assignment (the buffer may change
        shape, and a persisted buffer must not be mutated in place).
        """
        current = (owner._buffers[name] if hasattr(owner, '_buffers') and name in owner._buffers
                   else owner.__dict__.get(name))
        if (torch.compiler.is_compiling() and torch.is_tensor(value)
                and torch.is_tensor(current)
                and tuple(current.shape) == tuple(value.shape)
                and current.dtype == value.dtype
                and current.device == value.device
                and current is not value):
            current.copy_(value)
            return
        if hasattr(owner, '_buffers') and name in owner._buffers:
            owner._buffers[name] = value
        else:
            object.__setattr__(owner, name, value)

    def detach_live(self):
        """Cut the autograd history of the live STM state at a brick
        boundary.  The state carries values across bricks; under the
        compiler it is updated by in-place copies (``_assign_live``), and
        an in-place copy on a tensor with a graph chains every brick's
        graph to the previous one (the loop checkpoints of all earlier
        bricks stayed alive: 1-1.5 GiB per brick at B = 8, W = 256)."""
        for name, value in list(self._buffers.items()):
            if name.startswith("_live_") and torch.is_tensor(value) \
                    and value.grad_fn is not None:
                self._buffers[name] = value.detach()
        for name, value in list(self.__dict__.items()):
            if name.startswith("_live_") and torch.is_tensor(value) \
                    and value.grad_fn is not None:
                object.__setattr__(self, name, value.detach())

    @property
    def _buffer(self):
        return self._live_buffer[:self._active_batch]

    @_buffer.setter
    def _buffer(self, value):
        if value.shape != self._buffer.shape:
            raise ValueError('STM buffer cannot resize after construction')
        full = value if self._active_batch == self._init_batch else torch.cat((value, self._live_buffer[self._active_batch:].to(value)), 0)
        self._assign_live(self, '_live_buffer', full)

    @property
    def _depth(self):
        return self._live_depth[:self._active_batch]

    @_depth.setter
    def _depth(self, value):
        self._set_member('depth', value)

    @property
    def _orders(self):
        return self._live_orders[:self._active_batch]

    @_orders.setter
    def _orders(self, value):
        self._set_member('orders', value)

    @property
    def _grammar_orders(self):
        return self._live_grammar_orders[:self._active_batch]

    @_grammar_orders.setter
    def _grammar_orders(self, value):
        self._set_member('grammar_orders', value)

    @property
    def _concept_rows(self):
        return self._live_concept_rows[:self._active_batch]

    @_concept_rows.setter
    def _concept_rows(self, value):
        self._set_member('concept_rows', value)

    @property
    def _concept_activations(self):
        return self._live_concept_activations[:self._active_batch]

    @_concept_activations.setter
    def _concept_activations(self, value):
        self._set_member('concept_activations', value)

    def _set_member(self, name, value):
        previous = getattr(self, '_live_'+name)
        if value.shape != previous[:self._active_batch].shape:
            raise ValueError('STM metadata cannot resize after construction')
        full = value if self._active_batch == self._init_batch else torch.cat(
            (value, previous[self._active_batch:].to(value)), 0)
        self._assign_live(self, '_live_'+name, full)

    @property
    def _clause_state(self):
        return self._live_clause_state[:self._active_batch,:,:self._scope_columns]

    @_clause_state.setter
    def _clause_state(self, value):
        if value.ndim != 3 or value.shape[-1] not in (2,14):
            raise ValueError('STM clause scope exceeds its constructed provenance width')
        columns = value.shape[-1]
        padded = torch.nn.functional.pad(value,(0,14-columns))
        self._set_member('clause_state',padded)
        self._scope_columns = columns

    @property
    def _last_unary(self):
        return self._live_last_unary[:self._active_batch]

    @_last_unary.setter
    def _last_unary(self, value):
        self._set_member('last_unary',value)

    @property
    def _unary_history_depth(self):
        return self._live_unary_history_depth[:self._active_batch]

    @_unary_history_depth.setter
    def _unary_history_depth(self, value):
        self._set_member('unary_history_depth',value)

    @property
    def _max_depth_host(self):
        # The tensor captures the installed state, including a trial whose
        # depth is subsequently overwritten. Only an eager width consumer
        # needs a Python integer. Checkpoints use the same integer format.
        depth = self._live_max_depth_host
        if torch.is_tensor(depth):
            self._live_max_depth_host = depth = int(depth)
        return depth

    @_max_depth_host.setter
    def _max_depth_host(self, value):
        self._live_max_depth_host = int(value)

    @property
    def nodes(self):
        """The places of each row's tree: the pool (``stmNodes``)."""
        return max(self._init_nodes, STMChunks.nodes(self.capacity))

    @property
    def capacity(self):
        ss = self._word_subspace
        if ss is None:
            return self._live_capacity
        return ss._idea_capacity

    @property
    def concept_dim(self):
        ss = self._word_subspace
        if ss is None:
            return self._init_concept_dim
        return ss._stm_payload_dim

    def begin_forward(self, batch, device=None, dtype=None):
        """Start another forward in the same constructed shared working set."""
        self.ensure_batch(batch)
        for name in STMChunks.FIELDS:
            value = getattr(self, '_live_'+name)
            target = dtype if value.is_floating_point() and dtype is not None else value.dtype
            self._assign_live(self, '_live_'+name, value.detach().to(device=device, dtype=target))
        gate = torch.ones(batch, dtype=torch.bool, device=self._buffer.device)
        self.set_state(STMChunks.soft_reset_rows(self.state, gate))
        if not torch.compiler.is_compiling():
            from ThoughtChunks import _init_meta_cache
            _init_meta_cache(self, self.state, batch)
        from ClauseScope import ClauseScope
        self._clause_state = ClauseScope.reset(self._clause_state[:batch].to(self._buffer.device), gate)

    def ensure_clause_state(self):
        from ClauseScope import ClauseScope
        value = getattr(self, '_clause_state', None)
        if not torch.is_tensor(value) or value.shape[:2] != self._buffer.shape[:2]:
            raise ValueError('STM clause scope disagrees with its construction')
        if value.device != self._buffer.device:
            value = value.to(self._buffer.device)
            self._clause_state = value
        return value

    def ensure_order_state(self):
        for slab in (self._orders, self._grammar_orders):
            if slab.shape != self._buffer.shape[:2] or slab.device != self._buffer.device:
                raise ValueError('STM order state disagrees with its construction')
        return self._orders, self._grammar_orders

    def ensure_reference_state(self):
        for slab in (self._concept_rows, self._concept_activations):
            if slab.shape != self._buffer.shape[:2] or slab.device != self._buffer.device:
                raise ValueError('STM reference state disagrees with its construction')
        return self._concept_rows, self._concept_activations

    @staticmethod
    def _coerce_order_rows(value, batch, device, *, default=-1):
        if value is None:
            return torch.full(
                (int(batch),), int(default), dtype=torch.long, device=device)
        if torch.is_tensor(value):
            return value.to(device=device, dtype=torch.long).reshape(int(batch))
        return torch.full(
            (int(batch),), int(value), dtype=torch.long, device=device)

    @staticmethod
    def _coerce_concept_rows(value, batch, device):
        if value is None:
            return torch.full(
                (int(batch),), -1, dtype=torch.long, device=device)
        if torch.is_tensor(value):
            return value.to(
                device=device, dtype=torch.long).reshape(int(batch))
        return torch.full(
            (int(batch),), int(value), dtype=torch.long, device=device)

    @staticmethod
    def _coerce_concept_activations(value, batch, device, dtype,
                                    concept_rows=None):
        if value is None:
            activations = torch.zeros(
                (int(batch),), dtype=dtype, device=device)
        elif torch.is_tensor(value):
            activations = value.to(
                device=device, dtype=dtype).reshape(int(batch))
        else:
            activations = torch.full(
                (int(batch),), float(value), dtype=dtype, device=device)
        if concept_rows is not None:
            activations = torch.where(
                concept_rows >= 0, activations,
                torch.zeros_like(activations))
        return activations

    # -- idea-stack API (chart compose consumer surface) ------------------
    #
    # A5: all operations act on the single live store (the ``_buffer`` /
    # ``_depth`` / ``_max_depth_host`` properties -> the ``_live_*`` plain
    # attributes). The former ``ss is None`` branch (SymbolSubSpace-attached
    # vs standalone ``_fallback_*``) is gone -- the live data is no longer a
    # registered buffer on either, so the compiled forward never sees it as a
    # graph input. ``capacity`` still proxies to ``ss._idea_capacity`` when
    # attached so an externally-grown idea-stack capacity sizes the next
    # ``begin_forward`` correctly.

    def ensure_batch(self, batch):
        if not 0 < int(batch) <= self._init_batch:
            raise ValueError('STM batch exceeds its constructed nStreams')
        self._active_batch = int(batch)

    # -- slot-whole provenance (meronomy fold-ladder plan, Phase 2b) --------
    # One fixed-shape slab ``_wholes`` ``[B, capacity, 3]`` of longs mirrors
    # the buffer discipline (newest at slot 0): per slot the index of the
    # coarser analysis whole (the word) the unit belongs to, the unit's loop
    # position and the clause whole's index; ``-1`` = none / a fold across
    # wholes.  It is carried through the compiled word loop like the
    # reference slabs, so the pure ``functional_wholes_*`` primitives below
    # are the only mutation paths (eager methods wrap them).

    @property
    def _wholes(self):
        return self._live_wholes[:self._active_batch,:,:self._whole_columns]

    @_wholes.setter
    def _wholes(self, value):
        if value.ndim != 3 or value.shape[-1] not in (3,5):
            raise ValueError('STM whole provenance exceeds its constructed width')
        columns = value.shape[-1]
        self._set_member('wholes',torch.nn.functional.pad(value,(0,5-columns),value=-1))
        self._whole_columns = columns

    def ensure_whole_state(self):
        """Return the active view of the constructed whole/span provenance."""
        buf = self._buffer
        wholes = getattr(self, "_wholes", None)
        if (not torch.is_tensor(wholes) or wholes.shape[:2] != buf.shape[:2]
                or wholes.dtype != torch.long):
            raise ValueError('STM whole provenance disagrees with its construction')
        if wholes.device != buf.device:
            wholes = wholes.to(buf.device)
            self._wholes = wholes
        return wholes

    @staticmethod
    def functional_wholes_push(wholes, gate_b, whole_b, unit_b, clause_b):
        """Masked newest-first push of ``(whole, unit, clause)`` at slot 0."""
        B, cap, _ = wholes.shape
        gate = gate_b.reshape(B).to(device=wholes.device, dtype=torch.bool)
        entry = torch.stack(
            (whole_b.reshape(B).to(dtype=torch.long, device=wholes.device),
             unit_b.reshape(B).to(dtype=torch.long, device=wholes.device),
             clause_b.reshape(B).to(dtype=torch.long, device=wholes.device)),
            dim=-1).reshape(B, 1, 3)
        if wholes.shape[-1] == 5:
            unit = unit_b.reshape(B, 1, 1)
            entry = torch.cat((entry, unit, unit+1), -1)
        shifted = torch.cat((entry, wholes[:, :cap - 1]), dim=1)
        return torch.where(gate.reshape(B, 1, 1), shifted, wholes)

    @staticmethod
    def functional_wholes_reduce(wholes, applied_b):
        """Fold the two newest slots: the parent keeps a whole (and a clause)
        when both operands shared it, else ``-1``; a fold is no single
        unit.  Rows where ``applied_b`` is off are bit-identical."""
        B, cap, _ = wholes.shape
        if int(cap) < 2:
            return wholes
        gate = applied_b.reshape(B).to(
            device=wholes.device, dtype=torch.bool)
        newer, older = wholes[:, 0], wholes[:, 1]
        same_w = torch.logical_and(newer[:, 0] >= 0, newer[:, 0] == older[:, 0])
        same_c = torch.logical_and(newer[:, 2] >= 0, newer[:, 2] == older[:, 2])
        minus = torch.full_like(newer[:, 0], -1)
        parent = torch.stack(
            (torch.where(same_w, newer[:, 0], minus), minus,
             torch.where(same_c, newer[:, 2], minus)), dim=-1).reshape(B, 1, 3)
        if wholes.shape[-1] == 5:
            low = torch.minimum(newer[:, 3], older[:, 3])
            high = torch.maximum(newer[:, 4], older[:, 4])
            parent = torch.cat((parent, torch.stack((low, high), -1)[:, None]), -1)
        shifted = torch.cat(
            (parent, wholes[:, 2:], torch.full_like(wholes[:, :1], -1)), dim=1)
        return torch.where(gate.reshape(B, 1, 1), shifted, wholes)

    @staticmethod
    def functional_wholes_reset(wholes, gate_b):
        """Clear the provenance of the gated rows (a sentence boundary)."""
        B = int(wholes.shape[0])
        gate = gate_b.reshape(B).to(device=wholes.device, dtype=torch.bool)
        return torch.where(
            gate.reshape(B, 1, 1), torch.full_like(wholes, -1), wholes)

    @staticmethod
    def same_whole(wholes):
        """``[B]`` bool: the two newest slots share a coarser whole at some
        rung above the unit (the same word, or the same clause)."""
        if int(wholes.shape[1]) < 2:
            return torch.zeros(
                int(wholes.shape[0]), dtype=torch.bool, device=wholes.device)
        newer, older = wholes[:, 0], wholes[:, 1]
        same_w = torch.logical_and(newer[:, 0] >= 0, newer[:, 0] == older[:, 0])
        same_c = torch.logical_and(newer[:, 2] >= 0, newer[:, 2] == older[:, 2])
        return torch.logical_or(same_w, same_c)

    @staticmethod
    def shared_whole(wholes):
        """``[B]`` long: the whole the two newest slots share (the word, else
        the clause), ``-1`` when none."""
        B = int(wholes.shape[0])
        if int(wholes.shape[1]) < 2:
            return torch.full((B,), -1, dtype=torch.long, device=wholes.device)
        newer, older = wholes[:, 0], wholes[:, 1]
        same_w = torch.logical_and(newer[:, 0] >= 0, newer[:, 0] == older[:, 0])
        same_c = torch.logical_and(newer[:, 2] >= 0, newer[:, 2] == older[:, 2])
        minus = torch.full_like(newer[:, 0], -1)
        return torch.where(
            same_w, newer[:, 0], torch.where(same_c, newer[:, 2], minus))

    @staticmethod
    def newest_units(wholes):
        """``[B, 2]`` long: (unit of slot 1, unit of slot 0), ``-1`` unknown."""
        B = int(wholes.shape[0])
        if int(wholes.shape[1]) < 2:
            return torch.full((B, 2), -1, dtype=torch.long, device=wholes.device)
        return torch.stack((wholes[:, 1, 1], wholes[:, 0, 1]), dim=-1)

    def note_whole_masked(self, gate_rows, wholes, unit=-1, clauses=None):
        """Eager wrapper: record ``(whole, unit, clause)`` for a slot-0 push
        on the gated rows (tensors or lists; ``unit`` may be one int)."""
        slab = self.ensure_whole_state()
        B = int(slab.shape[0])
        gate = torch.as_tensor(gate_rows, device=slab.device).reshape(B)
        whole = torch.as_tensor(wholes, device=slab.device).reshape(B)
        unit_t = (torch.as_tensor(unit, device=slab.device).reshape(-1)
                  .expand(B) if torch.is_tensor(unit) or isinstance(unit, (list, tuple))
                  else torch.full((B,), int(unit), dtype=torch.long, device=slab.device))
        clause = (torch.as_tensor(clauses, device=slab.device).reshape(B)
                  if clauses is not None
                  else torch.full((B,), -1, dtype=torch.long, device=slab.device))
        self._wholes = self.functional_wholes_push(
            slab, gate, whole, unit_t, clause)

    def note_reduce_wholes(self, reduced_rows):
        """Eager wrapper of :meth:`functional_wholes_reduce`."""
        slab = self.ensure_whole_state()
        gate = torch.as_tensor(reduced_rows, device=slab.device)
        self._wholes = self.functional_wholes_reduce(slab, gate)

    def same_whole_rows(self):
        """Eager wrapper of :meth:`same_whole` on the live slab."""
        return self.same_whole(self.ensure_whole_state())


    def ensure_capacity(self, capacity):
        if int(capacity) > self._init_capacity:
            raise ValueError('STM cannot resize its constructed stmCapacity')

    def push(self, b, idea, order=None, grammar_order=None, concept_row=None, concept_activation=None):
        gate = torch.arange(self._active_batch, device=self._buffer.device) == int(b)
        if self.is_full(b):
            raise RuntimeError('ShortTermMemory.push: the vine is at its bound or the tree holds every node; '
                               'reduce before pushing')
        ideas = idea.to(self._buffer)[None].expand(self._active_batch, -1)
        self.push_step_masked(ideas, gate, order, grammar_order, concept_row, concept_activation)

    def push_step(self, ideas, orders=None, grammar_orders=None, concept_row=None, concept_activation=None):
        self.push_step_masked(ideas, torch.ones(ideas.shape[0], dtype=torch.bool, device=ideas.device),
                              orders, grammar_orders, concept_row, concept_activation)

    def push_step_masked(self, ideas, gate_b_1, orders=None, grammar_orders=None, concept_row=None, concept_activation=None):
        batch = ideas.shape[0]
        self.ensure_batch(batch)
        rows = self._coerce_concept_rows(concept_row, batch, ideas.device)
        state = self.functional_push_step_masked(self.state, ideas, gate_b_1,
            self._coerce_order_rows(orders, batch, ideas.device),
            self._coerce_order_rows(grammar_orders, batch, ideas.device), rows,
            self._coerce_concept_activations(concept_activation, batch, ideas.device, ideas.dtype, rows))
        moved = state[1] > self._depth
        self.set_state(state)
        from ClauseScope import ClauseScope
        self._clause_state = ClauseScope.push(self.ensure_clause_state(), moved, torch.full_like(rows,-1))

    @staticmethod
    def functional_push_step_masked(state, ideas, gate_b_1, inserted_orders, inserted_grammar_orders,
                                    inserted_concept_rows, inserted_concept_activations):
        return STMChunks.deposit(state, ideas, gate_b_1,
            order=inserted_orders, grammar_order=inserted_grammar_orders,
            row=inserted_concept_rows, activation=inserted_concept_activations,
            # A pushed idea is witnessed true: (for, against) = (1, 0).
            truth=torch.eye(2, dtype=state[STMChunks.TRUTH].dtype, device=ideas.device)[0])[0]

    @staticmethod
    def functional_snapshot_mask(buffer, depth, active_rows=None):
        """Return the fixed-capacity STM snapshot and its occupied mask.

        Unlike :meth:`snapshot`, this operation never trims the slot axis
        using a Python high-water mark.  Consumers use the returned mask, so a
        single compiled graph supports every runtime sentence length and
        every independently progressing row in a large batch.
        """
        if buffer.dim() != 3 or depth.dim() != 1:
            raise ValueError(
                "functional STM snapshot expects [B,K,D] and depth [B]")
        B, cap = int(buffer.shape[0]), int(buffer.shape[1])
        if int(depth.shape[0]) != B:
            raise ValueError(
                "functional STM snapshot depth must contain one value per row")
        slots = torch.arange(
            cap, dtype=depth.dtype, device=depth.device).reshape(1, cap)
        occupied = slots < depth.reshape(B, 1)
        if active_rows is not None:
            occupied = torch.logical_and(
                occupied,
                active_rows.reshape(B, 1).to(
                    device=occupied.device, dtype=torch.bool))
        return buffer, occupied

    def push_window_batch(self, ideas, orders=None, grammar_orders=None, concept_rows=None, concept_activations=None):
        for i in range(ideas.shape[1]):
            def item(value):
                return value[:, i] if torch.is_tensor(value) else value
            self.push_step(ideas[:, i], item(orders), item(grammar_orders), item(concept_rows), item(concept_activations))

    def pop(self, b):
        index = STMChunks.at(self.state)
        if int(index[b]) < 0:
            return None
        idea = self._buffer[b, index[b]].clone()
        rows = torch.arange(self._active_batch, device=index.device) == int(b)
        positions = torch.arange(self.nodes, device=index.device)[None]
        self.set_state(STMChunks.clear(self.state, rows[:, None] & (positions == index[:, None])))
        return idea

    def peek(self, b, n=0):
        indices = STMChunks.at(self.state, n)
        if int(indices[b]) < 0:
            return None
        gate = torch.arange(self._active_batch, device=indices.device) == int(b)
        self.set_state(STMChunks.read(self.state, indices, gate))
        return self._buffer[b, indices[b]]

    def snapshot(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = STMChunks.stack_view(self.state)[0][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def snapshot_orders(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = STMChunks.stack_view(self.state)[2][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def snapshot_grammar_orders(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = STMChunks.stack_view(self.state)[3][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def snapshot_concept_rows(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = STMChunks.stack_view(self.state)[4][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def snapshot_concept_activations(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = STMChunks.stack_view(self.state)[5][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def size(self, b):
        return int(self._depth[b].item())

    def is_full(self, b):
        return not bool(STMChunks.room(self.state)[b])

    def is_empty(self, b):
        return self.size(b) == 0

    def m0_fields(self):
        """Slice of batched STM state belonging to M0 (ideas and scalar metadata)."""
        state = self.state
        return {name: state[i] for i, name in enumerate(STMChunks.FIELDS) if name in STMChunks.M0_FIELDS}

    def m1_fields(self):
        """Slice of batched STM state belonging to M1 (tree/vine topology and relations)."""
        state = self.state
        return {name: state[i] for i, name in enumerate(STMChunks.FIELDS) if name in STMChunks.M1_FIELDS}

    @property
    def thought_m0_stores(self):
        return tuple(tuple(row.m0_of(p) for p in range(len(row)) if p in row._made)
                     for row in self._thought_stores[:self._active_batch])

    @property
    def thought_m1_stores(self):
        return tuple(tuple(row.m1_of(p) for p in range(len(row)) if p in row._made)
                     for row in self._thought_stores[:self._active_batch])

    def mark_thought_slot(self, row, index, live=True):
        live_t = self.__dict__.get('_thought_slot_live')
        if live_t is not None and 0 <= int(row) < live_t.shape[0] and 0 <= int(index) < live_t.shape[1]:
            live_t[int(row), int(index)] = bool(live)

    def clear(self, b=None, *, hard=True):
        if hard and hasattr(self, 'strata'):
            self.strata.clear(b)
        if hard:
            contents = list(self._thought_contents)
            live_t = self.__dict__.get('_thought_slot_live')
            for row in range(self._init_batch) if b is None else (b,):
                for store in self._thought_stores[row]:
                    store.expire()
                # Epoch time can repeat in a different chunk seat. Expired
                # views must leave with their stores, not match that new tick.
                contents[row] = (None,) * self.nodes
                if live_t is not None and 0 <= row < live_t.shape[0]:
                    live_t[row].zero_()
            self._thought_contents = tuple(contents)
        gate = torch.ones(self._active_batch, dtype=torch.bool, device=self._buffer.device) if b is None else (
            torch.arange(self._active_batch, device=self._buffer.device) == int(b))
        state = (STMChunks.clear(self.state, gate[:, None].expand_as(self.state[STMChunks.STACK])) if hard
                 else STMChunks.soft_reset_rows(self.state, gate))
        self.set_state(state)
        from ClauseScope import ClauseScope
        self._clause_state = ClauseScope.reset(self.ensure_clause_state(), gate)

    @torch.no_grad()
    def flat_view(self):
        return STMChunks.flat_view(self.state)

    @torch.no_grad()
    def export_m0_m1(self, stream=0, *, capacity=None):
        """Materialize stream ``stream``'s held STMChunks tree as canonical (STM0, STM1)."""
        s = int(stream)
        if not 0 <= s < self._active_batch:
            raise IndexError(f'STM stream {s} out of range [0, {self._active_batch})')
        state = self.state
        held = STMChunks.held(state)[s]
        nodes = [int(n) for n in held.nonzero(as_tuple=False).flatten().tolist()]
        width = int(self._live_buffer.shape[-1])
        cap = max(1, len(nodes)) if capacity is None else max(1, int(capacity))
        dev, dtype = self._live_buffer.device, self._live_buffer.dtype
        stm0 = STM0(width, cap, relation_capacity=max(2, 2 * cap + 2)).to(device=dev, dtype=dtype)
        node_to_name = {}
        for node in nodes:
            pair = self._live_chunk_truth[s, node].detach().tolist()
            ev = (min(1.0, max(0.0, float(pair[0]))), min(1.0, max(0.0, float(pair[1]))))
            row = stm0.append_idea(
                self._live_buffer[s, node].detach(),
                evidence=ev,
                order=int(self._live_orders[s, node]),
            )
            node_to_name[node] = stm0.row_name(row)
        for node in nodes:
            left_node, right_node = (int(x) for x in self._live_chunk_children[s, node].tolist())
            if left_node in node_to_name and right_node in node_to_name:
                stm0.parts.add(
                    (OCCURRENCE, node_to_name[left_node]),
                    (OCCURRENCE, node_to_name[right_node]),
                    truth_plus=1.0,
                )
            elif left_node in node_to_name:
                op = int(self._live_chunk_operator[s, node])
                right_ref = (
                    (SYMBOL, op)
                    if op > 0 and op != NULL_CONCEPT
                    else (OCCURRENCE, node_to_name[node])
                )
                stm0.parts.add((OCCURRENCE, node_to_name[left_node]), right_ref, truth_plus=1.0)
        return stm0, stm0.parts

@dataclass(frozen=True)
class Name:
    token: tuple
    reading: int | None


@dataclass(frozen=True)
class Event:
    occurrence: tuple
    verb: int
    role: int
    when: int
    before: torch.Tensor | None = None
    basis: torch.Tensor | int | None = None
    taught: bool = False
    modifiers: tuple = ()
    modal_taught: bool = False
    case_value: torch.Tensor | None = None
    verb_meaning: torch.Tensor | None = None


class Timeline(NamedTuple):
    events: tuple


@dataclass(frozen=True)
class Token:
    occurrences: tuple
    kind: int | None
    count: int
    when: int
    timelines: tuple
    native: int | None = None
    pending: bool = False
    symbol: int | None = None
    transient: int | None = None
    where: torch.Tensor | None = None
    order: int | None = None
    support: dict = field(default_factory=dict)
    mass: float = 0.
    readings: tuple = ()
    refinement: dict = field(default_factory=dict)



    @property
    def events(self):
        return self.timelines[0].events

    def with_actual(self, *, events=None, **metadata):
        actual = Timeline(self.events if events is None else events)
        return replace(self, timelines=(actual, *self.timelines[1:]), **metadata)


_MISSING = object()


class _StreamClockTensorMap(collections.abc.MutableMapping):
    """Preallocated tensor-backed map from stream key (None or non-neg int) to close tick."""

    def __init__(self, max_streams=64):
        size = int(max_streams) + 1
        self._values = torch.zeros(size, dtype=torch.long, device='cpu')
        self._present = torch.zeros(size, dtype=torch.bool, device='cpu')
        self._py_values = [0] * size
        self._py_present = [False] * size
        self._count = 0

    def _slot(self, key, *, grow=False):
        if key is None:
            return 0
        if isinstance(key, bool) or not isinstance(key, int) or key < 0:
            raise KeyError(key)
        idx = int(key) + 1
        if idx >= self._values.shape[0]:
            if not grow:
                return None
            old_size = self._values.shape[0]
            new_size = max(idx + 1, old_size * 2)
            nv = torch.zeros(new_size, dtype=torch.long, device=self._values.device)
            np_ = torch.zeros(new_size, dtype=torch.bool, device=self._present.device)
            nv[:old_size].copy_(self._values)
            np_[:old_size].copy_(self._present)
            self._values, self._present = nv, np_
            extra = new_size - old_size
            self._py_values.extend([0] * extra)
            self._py_present.extend([False] * extra)
        return idx

    def __contains__(self, key):
        try:
            idx = self._slot(key)
        except KeyError:
            return False
        return idx is not None and self._py_present[idx]

    def get(self, key, default=None):
        try:
            idx = self._slot(key)
        except KeyError:
            return default
        if idx is None or not self._py_present[idx]:
            return default
        return self._py_values[idx]

    def __getitem__(self, key):
        idx = self._slot(key)
        if idx is None or not self._py_present[idx]:
            raise KeyError(key)
        return self._py_values[idx]

    def __setitem__(self, key, value):
        idx = self._slot(key, grow=True)
        iv = int(value)
        if not self._py_present[idx]:
            self._count += 1
        self._py_present[idx] = True
        self._py_values[idx] = iv
        self._values[idx] = iv
        self._present[idx] = True

    def __delitem__(self, key):
        idx = self._slot(key)
        if idx is None or not self._py_present[idx]:
            raise KeyError(key)
        self._count -= 1
        self._py_present[idx] = False
        self._py_values[idx] = 0
        self._present[idx] = False
        self._values[idx] = 0

    def __iter__(self):
        for idx, present in enumerate(self._py_present):
            if present:
                yield None if idx == 0 else idx - 1

    def __len__(self):
        return self._count

    def __bool__(self):
        return self._count > 0

    def replace(self, mapping):
        self._present.zero_()
        self._values.zero_()
        size = len(self._py_present)
        self._py_present = [False] * size
        self._py_values = [0] * size
        self._count = 0
        if mapping:
            for k, v in dict(mapping).items():
                self[k] = v

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)

    def copy(self):
        return dict(self.items())


class _AccessRowView(collections.abc.MutableMapping):
    """Row view of stream -> last-access tick backed by `_AccessClockTensorMap` tensors."""

    def __init__(self, parent, row):
        self._parent = parent
        self._row = row
        self._order = []
        self._py_values = {}

    def __contains__(self, stream):
        return stream in self._py_values

    def get(self, stream, default=None):
        return self._py_values.get(stream, default)

    def __getitem__(self, stream):
        return self._py_values[stream]

    def __setitem__(self, stream, value):
        col = self._parent._col(stream, grow=True)
        iv = int(value)
        if stream not in self._py_values:
            self._order.append(stream)
        self._py_values[stream] = iv
        self._parent._ticks[self._row, col] = iv
        self._parent._present[self._row, col] = True

    def __delitem__(self, stream):
        if stream not in self._py_values:
            raise KeyError(stream)
        col = self._parent._col(stream)
        del self._py_values[stream]
        self._order.remove(stream)
        if col is not None:
            self._parent._present[self._row, col] = False
            self._parent._ticks[self._row, col] = 0

    def __iter__(self):
        return iter(list(self._order))

    def __reversed__(self):
        return reversed(self._order)

    def __len__(self):
        return len(self._py_values)

    def __bool__(self):
        return bool(self._py_values)

    def clear(self):
        self._py_values.clear()
        self._order.clear()
        self._parent._present[self._row].zero_()
        self._parent._ticks[self._row].zero_()

    def copy(self):
        return dict(self._py_values)

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return self._py_values == other


class _AccessClockTensorMap(collections.abc.MutableMapping):
    """Preallocated tensor-backed map from MTM token key -> {stream: last-access tick}."""

    def __init__(self, capacity=64, max_streams=64):
        cap = max(1, int(capacity))
        width = int(max_streams) + 1
        self._ticks = torch.zeros((cap, width), dtype=torch.long, device='cpu')
        self._present = torch.zeros((cap, width), dtype=torch.bool, device='cpu')
        self._key_to_row = {}
        self._rows = {}
        self._free_rows = list(range(cap - 1, -1, -1))

    def _col(self, stream, *, grow=False):
        if stream is None:
            return 0
        if isinstance(stream, bool) or not isinstance(stream, int) or stream < 0:
            raise KeyError(stream)
        idx = int(stream) + 1
        old_w = self._ticks.shape[1]
        if idx >= old_w:
            if not grow:
                return None
            new_w = max(idx + 1, old_w * 2)
            rows = self._ticks.shape[0]
            nt = torch.zeros((rows, new_w), dtype=torch.long, device=self._ticks.device)
            np_ = torch.zeros((rows, new_w), dtype=torch.bool, device=self._present.device)
            nt[:, :old_w].copy_(self._ticks)
            np_[:, :old_w].copy_(self._present)
            self._ticks, self._present = nt, np_
        return idx

    def _alloc_row(self):
        if not self._free_rows:
            old_cap, width = self._ticks.shape
            new_cap = old_cap * 2
            nt = torch.zeros((new_cap, width), dtype=torch.long, device=self._ticks.device)
            np_ = torch.zeros((new_cap, width), dtype=torch.bool, device=self._present.device)
            nt[:old_cap].copy_(self._ticks)
            np_[:old_cap].copy_(self._present)
            self._ticks, self._present = nt, np_
            self._free_rows.extend(range(new_cap - 1, old_cap - 1, -1))
        return self._free_rows.pop()

    def __contains__(self, key):
        return key in self._rows

    def get(self, key, default=None):
        row = self._rows.get(key)
        return default if row is None else row

    def __getitem__(self, key):
        return self._rows[key]

    def __setitem__(self, key, value):
        if not isinstance(value, collections.abc.Mapping):
            raise TypeError('MTM accesses entry must be a mapping')
        view = self._rows.get(key)
        if view is None:
            row = self._alloc_row()
            self._key_to_row[key] = row
            view = _AccessRowView(self, row)
            self._rows[key] = view
        else:
            view.clear()
        for stream, tick in value.items():
            view[stream] = tick

    def setdefault(self, key, default=None):
        view = self._rows.get(key)
        if view is not None:
            return view
        row = self._alloc_row()
        self._key_to_row[key] = row
        view = _AccessRowView(self, row)
        self._rows[key] = view
        if default:
            for stream, tick in default.items():
                view[stream] = tick
        return view

    def __delitem__(self, key):
        row = self._key_to_row.pop(key)
        del self._rows[key]
        self._present[row].zero_()
        self._ticks[row].zero_()
        self._free_rows.append(row)

    def pop(self, key, default=_MISSING):
        view = self._rows.get(key)
        if view is None:
            if default is _MISSING:
                raise KeyError(key)
            return default
        out = view.copy()
        del self[key]
        return out

    def __iter__(self):
        return iter(list(self._rows))

    def __len__(self):
        return len(self._rows)

    def __bool__(self):
        return bool(self._rows)

    def replace(self, mapping):
        self._key_to_row.clear()
        self._rows.clear()
        cap = self._ticks.shape[0]
        self._free_rows = list(range(cap - 1, -1, -1))
        self._present.zero_()
        self._ticks.zero_()
        if mapping:
            for key, uses in dict(mapping).items():
                self[key] = uses

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)

    def copy(self):
        return {k: v.copy() for k, v in self._rows.items()}


LINK_IDENTITY  = 1 << 0
LINK_PENDING   = 1 << 1
LINK_RETRIEVED = 1 << 2
LINK_PERCEPT   = 1 << 3
LINK_SYMBOL    = 1 << 4


class MTMLinks(Memory.Relations):
    """Canonical M1 relation store for MTM identity, retrieved, percept, and symbol links."""

    def __init__(self, capacity=256):
        super().__init__(capacity)
        self.register_buffer('link_kinds', torch.zeros(self.capacity, dtype=torch.int8), persistent=False)
        self._kind_counts = {}
        self._name_records = {}
        self._names_by_token = {}
        self._pending_meta = {}
        self._used_occ_ids = set()
        self._sighting_meta = {}
        self._used_key_ids = set()
        self._placement_meta = {}
        self._used_place_ids = set()
        self._retrieved_meta = {}

    @torch.no_grad()
    def retain(self, indices):
        super().retain(indices)
        kept = indices.numel() if torch.is_tensor(indices) else len(indices)
        if not kept:
            self.link_kinds.zero_()
            self._kind_counts.clear()
            return
        self.link_kinds.masked_fill_(self.ref_kinds[:, 0] == 0, 0)

    def has_link(self, left, right, kind_bit=None):
        row = self.find(left, right)
        if row is None:
            return False
        if kind_bit is None:
            return True
        return bool(int(self.link_kinds[row]) & int(kind_bit))

    def rows_of(self, kind_bit):
        return ((self.link_kinds & int(kind_bit)) != 0).nonzero().flatten()

    def count_of(self, kind_bit):
        return int(((self.link_kinds & int(kind_bit)) != 0).sum())


def _init_mtm0_ledger(ideas):
    ideas._slot_keys = [None] * ideas.capacity
    ideas._slot_values = [None] * ideas.capacity
    ideas.token_rows = {}
    return ideas


def _grow_mtm0(ideas, min_capacity):
    """Allocate a larger CPU/host MTM0 store preserving occupied rows and the shared M1 parts."""
    new_cap = max(int(min_capacity), 2 * ideas.capacity, 1)
    parts = ideas.parts
    grown = MTM0(
        ideas.nDim,
        new_cap,
        percept_width=0,
        relation_capacity=2,
    ).to(device=ideas.slots.device, dtype=ideas.slots.dtype)
    object.__setattr__(grown, 'parts', parts)
    _init_mtm0_ledger(grown)
    n = len(ideas)
    with torch.no_grad():
        if n:
            for col in ('slots', 'trust', 'activity', 'row_names', 'referent'):
                getattr(grown, col)[:n].copy_(getattr(ideas, col)[:n])
            grown._slot_keys[:n] = ideas._slot_keys[:n]
            grown._slot_values[:n] = ideas._slot_values[:n]
            grown.token_rows = dict(ideas.token_rows)
        grown._write_count(n)
        issued = ideas._names_issued_value()
        grown.names_issued.fill_(issued)
        grown._record_names_issued(issued)
    grown.clear_caches()
    return grown


def _grow_links(rel, min_capacity):
    """Allocate a larger MTMLinks ledger preserving handles, kinds, and ledger metadata."""
    new_cap = max(int(min_capacity), 2 * rel.capacity, 2)
    grown = MTMLinks(new_cap).to(device=rel.refs.device, dtype=rel.truth_plus.dtype)
    old_cap = rel.capacity
    n = len(rel)
    with torch.no_grad():
        for col in ('refs', 'ref_kinds', 'truth_plus', 'truth_minus', 'activity', 'link_kinds'):
            getattr(grown, col)[:old_cap].copy_(getattr(rel, col))
        if n:
            grown.relation_order[:n].copy_(rel.relation_order[:n])
        grown._write_count(n)
    grown.clear_caches()
    grown._index()
    grown._sort()
    for attr in ('_kind_counts', '_name_records', '_names_by_token',
                 '_pending_meta', '_used_occ_ids', '_sighting_meta', '_used_key_ids',
                 '_placement_meta', '_used_place_ids', '_retrieved_meta'):
        if attr in rel.__dict__:
            grown.__dict__[attr] = rel.__dict__[attr]
    return grown


def _cache_inc_link(pool, left, right, kind_bit, *, truth_plus=1.0):
    cache = pool.__dict__['_cache']
    rel = cache.parts
    bit = int(kind_bit)
    key = (left, right, bit)
    counts = rel._kind_counts
    prev = counts.get(key, 0)
    counts[key] = prev + 1
    if prev == 0:
        if len(rel) + 2 >= rel.capacity:
            rel = _grow_links(rel, max(rel.capacity * 2, len(rel) * 2 + 16))
            object.__setattr__(cache, 'parts', rel)
        try:
            row = rel.add(left, right, ref_kinds=(left[0], right[0]), truth_plus=truth_plus)
        except OverflowError:
            # _reserved_handle can hold symbol-numbered handles; grow past collisions.
            rel = _grow_links(rel, max(rel.capacity * 2, len(rel) * 2 + 16))
            object.__setattr__(cache, 'parts', rel)
            row = rel.add(left, right, ref_kinds=(left[0], right[0]), truth_plus=truth_plus)
        rel.link_kinds[row] = rel.link_kinds[row] | bit


def _cache_dec_link(pool, left, right, kind_bit):
    rel = pool.__dict__['_cache'].parts
    bit = int(kind_bit)
    key = (left, right, bit)
    counts = rel._kind_counts
    prev = counts.get(key, 0)
    if prev <= 1:
        if key in counts:
            del counts[key]
            row = rel.find(left, right)
            if row is not None:
                rel.link_kinds[row] = rel.link_kinds[row] & ~bit
                if not any((left, right, b) in counts for b in (
                        LINK_IDENTITY, LINK_PENDING, LINK_RETRIEVED, LINK_PERCEPT, LINK_SYMBOL)):
                    rel.remove(left, right)
    else:
        counts[key] = prev - 1


def _cache_clear_kind(pool, kind_bit):
    rel = pool.__dict__['_cache'].parts
    bit = int(kind_bit)
    counts = rel._kind_counts
    for key in [k for k in counts if k[2] == bit]:
        del counts[key]
    rel.link_kinds &= ~bit
    rel._index()
    live_pairs = {(l, r) for (l, r, _b), c in counts.items() if c > 0}
    keep = sorted(rel._pairs[(rel.reference(l), rel.reference(r))] for (l, r) in live_pairs
                  if (rel.reference(l), rel.reference(r)) in rel._pairs)
    if len(keep) < len(rel):
        rel.retain(keep)


def _token_anchor(entry):
    if entry is None:
        return None
    anchor = entry.transient if entry.transient is not None else entry.symbol
    if anchor is None:
        return None
    anchor_id = int(anchor)
    return anchor_id if 0 < anchor_id != NULL_CONCEPT else None


def _token_typed_links(key, entry):
    if entry is None:
        return ()
    anchor_id = _token_anchor(entry)
    links = []
    if anchor_id is not None:
        if entry.kind is not None:
            kind_id = int(entry.kind)
            if 0 < kind_id != NULL_CONCEPT:
                links.append(((SYMBOL, anchor_id), (SYMBOL, kind_id), LINK_IDENTITY))
        if entry.transient is not None and entry.symbol is not None:
            sym_id = int(entry.symbol)
            if 0 < sym_id != NULL_CONCEPT:
                links.append(((SYMBOL, anchor_id), (SYMBOL, sym_id), LINK_IDENTITY))
    members = entry.refinement.get('members', ())
    bp_sources = [key, *entry.occurrences]
    for member in members:
        if isinstance(member, (tuple, list)) and len(member) == 2:
            bp_sources.extend((member[0], member[1]))
    for item in bp_sources:
        if (isinstance(item, tuple) and len(item) == 2 and item[0] == 'bp'
                and isinstance(item[1], int) and not isinstance(item[1], bool) and item[1] >= 0):
            bp_idx = int(item[1])
            target = anchor_id if anchor_id is not None else (bp_idx + 1)
            links.append(((OCCURRENCE, bp_idx), (SYMBOL, target), LINK_PERCEPT))
    if anchor_id is not None:
        sym_sources = list(entry.occurrences)
        for member in members:
            if isinstance(member, (tuple, list)) and len(member) == 2:
                sym_sources.append(member[0])
        for item in sym_sources:
            if (isinstance(item, tuple) and len(item) == 2 and item[0] == 'sym'
                    and isinstance(item[1], int) and not isinstance(item[1], bool)
                    and 0 < item[1] != NULL_CONCEPT):
                links.append(((SYMBOL, int(item[1])), (SYMBOL, anchor_id), LINK_SYMBOL))
    return tuple(dict.fromkeys(links))


def _occ_m1_id(occ_addr):
    if (isinstance(occ_addr, tuple) and len(occ_addr) == 3
            and isinstance(occ_addr[2], int) and not isinstance(occ_addr[2], bool)
            and occ_addr[2] >= 0):
        return int(occ_addr[2])
    return None


class _TokenLedgerView(collections.abc.MutableMapping):
    """MutableMapping view of MTM entries backed directly by (MTM0, MTMLinks)."""

    def __init__(self, pool):
        self._pool = pool

    @property
    def _ideas(self):
        return self._pool.__dict__['_cache']

    @property
    def _rel(self):
        return self._pool.__dict__['_cache'].parts

    @torch.no_grad()
    def _write_row(self, ideas, row_i, entry):
        if torch.is_tensor(entry.where) and entry.where.numel():
            vec = entry.where.detach().to(device=ideas.slots.device, dtype=ideas.slots.dtype).reshape(-1)
            ideas.slots[row_i].zero_()
            take = min(vec.numel(), ideas.nDim)
            ideas.slots[row_i, :take].copy_(vec[:take])
        else:
            ideas.slots[row_i].zero_()
        ideas.trust[row_i] = 0.0 if entry.pending else 1.0
        ideas.activity[row_i] = float(entry.count)
        ideas.row_names[row_i] = row_i
        sym_ref = (entry.kind if (entry.kind is not None and 0 < int(entry.kind) != NULL_CONCEPT)
                   else (entry.symbol if (entry.symbol is not None and 0 < int(entry.symbol) != NULL_CONCEPT) else None))
        ideas.referent[row_i, 0] = SYMBOL if sym_ref is not None else 0
        ideas.referent[row_i, 1] = int(sym_ref) if sym_ref is not None else -1
        ideas._slot_values[row_i] = entry
        ideas.clear_caches()

    def __getitem__(self, key):
        ideas = self._ideas
        row_i = ideas.token_rows.get(key)
        if row_i is None:
            raise KeyError(key)
        return ideas._slot_values[row_i]

    def get(self, key, default=None):
        ideas = self._ideas
        row_i = ideas.token_rows.get(key)
        return default if row_i is None else ideas._slot_values[row_i]

    def __contains__(self, key):
        return key in self._ideas.token_rows

    def __len__(self):
        return len(self._ideas)

    def __iter__(self):
        ideas = self._ideas
        return iter(list(ideas._slot_keys[:len(ideas)]))

    def __setitem__(self, key, entry):
        pool = self._pool
        ideas = self._ideas
        row_i = ideas.token_rows.get(key)
        if row_i is None:
            n = len(ideas)
            if n >= ideas.capacity:
                ideas = _grow_mtm0(ideas, max(ideas.capacity * 2, n + 1))
                object.__setattr__(pool, '_cache', ideas)
            row_i = n
            ideas._write_count(n + 1)
            ideas._slot_keys[row_i] = key
            ideas.token_rows[key] = row_i
            old_entry = None
        else:
            old_entry = ideas._slot_values[row_i]
        self._write_row(ideas, row_i, entry)
        old_links = set(_token_typed_links(key, old_entry))
        new_links = set(_token_typed_links(key, entry))
        for left, right, bit in old_links - new_links:
            _cache_dec_link(pool, left, right, bit)
        for left, right, bit in new_links - old_links:
            _cache_inc_link(pool, left, right, bit, truth_plus=1.0)
        old_anchor = _token_anchor(old_entry)
        new_anchor = _token_anchor(entry)
        if old_anchor != new_anchor:
            rel = self._rel
            for occ_addr in rel._names_by_token.get(key, ()):
                occ_id = _occ_m1_id(occ_addr)
                if occ_id is None:
                    continue
                if old_anchor is not None:
                    _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, old_anchor), LINK_IDENTITY)
                if new_anchor is not None:
                    _cache_inc_link(pool, (OCCURRENCE, occ_id), (SYMBOL, new_anchor), LINK_IDENTITY, truth_plus=1.0)

    def __delitem__(self, key):
        pool = self._pool
        ideas = self._ideas
        row_i = ideas.token_rows.pop(key)
        old_entry = ideas._slot_values[row_i]
        n = len(ideas)
        tail = n - 1
        with torch.no_grad():
            if row_i < tail:
                ideas.slots[row_i:tail].copy_(ideas.slots[row_i + 1:n].clone())
                ideas.trust[row_i:tail].copy_(ideas.trust[row_i + 1:n].clone())
                ideas.activity[row_i:tail].copy_(ideas.activity[row_i + 1:n].clone())
                ideas.referent[row_i:tail].copy_(ideas.referent[row_i + 1:n].clone())
                for dst in range(row_i, tail):
                    moved_key = ideas._slot_keys[dst + 1]
                    ideas._slot_keys[dst] = moved_key
                    ideas._slot_values[dst] = ideas._slot_values[dst + 1]
                    ideas.row_names[dst] = dst
                    ideas.token_rows[moved_key] = dst
            ideas.slots[tail].zero_()
            ideas.trust[tail] = 0.0
            ideas.activity[tail] = 0.0
            ideas.referent[tail, 0] = 0
            ideas.referent[tail, 1] = -1
            ideas.row_names[tail] = 0
            ideas._slot_keys[tail] = None
            ideas._slot_values[tail] = None
            ideas._write_count(tail)
        ideas.clear_caches()
        for left, right, bit in _token_typed_links(key, old_entry):
            _cache_dec_link(pool, left, right, bit)
        old_anchor = _token_anchor(old_entry)
        if old_anchor is not None:
            rel = self._rel
            for occ_addr in rel._names_by_token.get(key, ()):
                occ_id = _occ_m1_id(occ_addr)
                if occ_id is not None:
                    _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, old_anchor), LINK_IDENTITY)

    def pop(self, key, default=_MISSING):
        if key not in self._ideas.token_rows:
            if default is _MISSING:
                raise KeyError(key)
            return default
        val = self[key]
        del self[key]
        return val

    def clear(self):
        self.replace(())

    def replace(self, mapping):
        pool = self._pool
        ideas = self._ideas
        rel = self._rel
        old_n = len(ideas)
        old_items = [(ideas._slot_keys[i], ideas._slot_values[i]) for i in range(old_n) if ideas._slot_keys[i] is not None]
        for old_k, old_entry in old_items:
            for left, right, bit in _token_typed_links(old_k, old_entry):
                _cache_dec_link(pool, left, right, bit)
            old_anchor = _token_anchor(old_entry)
            if old_anchor is not None:
                for occ_addr in rel._names_by_token.get(old_k, ()):
                    occ_id = _occ_m1_id(occ_addr)
                    if occ_id is not None:
                        _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, old_anchor), LINK_IDENTITY)
        items = list(dict(mapping).items()) if mapping else []
        with torch.no_grad():
            for col in ('slots', 'trust', 'activity', 'row_names'):
                getattr(ideas, col).zero_()
            ideas.referent[:, 0] = 0
            ideas.referent[:, 1] = -1
            ideas._write_count(0)
        if len(items) > ideas.capacity:
            ideas = _grow_mtm0(ideas, max(len(items), ideas.capacity))
            object.__setattr__(pool, '_cache', ideas)
        ideas._slot_keys = [None] * ideas.capacity
        ideas._slot_values = [None] * ideas.capacity
        ideas.token_rows = {}
        with torch.no_grad():
            for row_i, (key, entry) in enumerate(items):
                ideas._slot_keys[row_i] = key
                ideas.token_rows[key] = row_i
                self._write_row(ideas, row_i, entry)
            ideas._write_count(len(items))
        ideas.clear_caches()
        for key, entry in items:
            for left, right, bit in _token_typed_links(key, entry):
                _cache_inc_link(pool, left, right, bit, truth_plus=1.0)
        for occ_addr, name_obj in self._rel._name_records.items():
            occ_id = _occ_m1_id(occ_addr)
            anchor = _token_anchor(self.get(name_obj.token))
            if occ_id is not None and anchor is not None:
                _cache_inc_link(pool, (OCCURRENCE, occ_id), (SYMBOL, anchor), LINK_IDENTITY, truth_plus=1.0)

    def copy(self):
        return dict(self.items())

    def __deepcopy__(self, memo):
        return copy.deepcopy(dict(self), memo)

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)


class _NameLedgerView(collections.abc.MutableMapping):
    """MutableMapping view of MTM names backed directly by MTMLinks."""

    def __init__(self, pool):
        self._pool = pool

    @property
    def _rel(self):
        return self._pool.__dict__['_cache'].parts

    def __getitem__(self, occ_addr):
        return self._rel._name_records[occ_addr]

    def get(self, occ_addr, default=None):
        return self._rel._name_records.get(occ_addr, default)

    def __contains__(self, occ_addr):
        return occ_addr in self._rel._name_records

    def __len__(self):
        return len(self._rel._name_records)

    def __iter__(self):
        return iter(list(self._rel._name_records))

    def __setitem__(self, occ_addr, name_obj):
        pool = self._pool
        rel = self._rel
        occ_id = _occ_m1_id(occ_addr)
        old_name = rel._name_records.get(occ_addr)
        if old_name is not None:
            if occ_id is not None:
                old_anchor = _token_anchor(pool._entries_view.get(old_name.token))
                if old_anchor is not None:
                    _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, old_anchor), LINK_IDENTITY)
            bucket = rel._names_by_token.get(old_name.token)
            if bucket is not None:
                bucket.discard(occ_addr)
                if not bucket:
                    del rel._names_by_token[old_name.token]
        rel._name_records[occ_addr] = name_obj
        rel._names_by_token.setdefault(name_obj.token, set()).add(occ_addr)
        if occ_id is not None:
            new_anchor = _token_anchor(pool._entries_view.get(name_obj.token))
            if new_anchor is not None:
                _cache_inc_link(pool, (OCCURRENCE, occ_id), (SYMBOL, new_anchor), LINK_IDENTITY, truth_plus=1.0)

    def __delitem__(self, occ_addr):
        pool = self._pool
        rel = self._rel
        old_name = rel._name_records.pop(occ_addr)
        occ_id = _occ_m1_id(occ_addr)
        if occ_id is not None:
            old_anchor = _token_anchor(pool._entries_view.get(old_name.token))
            if old_anchor is not None:
                _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, old_anchor), LINK_IDENTITY)
        bucket = rel._names_by_token.get(old_name.token)
        if bucket is not None:
            bucket.discard(occ_addr)
            if not bucket:
                del rel._names_by_token[old_name.token]

    def pop(self, occ_addr, default=_MISSING):
        rel = self._rel
        if occ_addr not in rel._name_records:
            if default is _MISSING:
                raise KeyError(occ_addr)
            return default
        val = rel._name_records[occ_addr]
        del self[occ_addr]
        return val

    def clear(self):
        self.replace(())

    def replace(self, mapping):
        pool = self._pool
        rel = self._rel
        old_items = list(rel._name_records.items())
        for occ_addr, old_name in old_items:
            occ_id = _occ_m1_id(occ_addr)
            if occ_id is not None:
                old_anchor = _token_anchor(pool._entries_view.get(old_name.token))
                if old_anchor is not None:
                    _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, old_anchor), LINK_IDENTITY)
        rel._name_records.clear()
        rel._names_by_token.clear()
        if mapping:
            for occ_addr, name_obj in dict(mapping).items():
                self[occ_addr] = name_obj

    def copy(self):
        return dict(self._rel._name_records)

    def __deepcopy__(self, memo):
        return copy.deepcopy(dict(self._rel._name_records), memo)

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)


class _PendingLedgerView(collections.abc.MutableMapping):
    """MutableMapping view of MTM pending grammar backed directly by MTMLinks."""

    def __init__(self, pool):
        self._pool = pool

    @property
    def _rel(self):
        return self._pool.__dict__['_cache'].parts

    def __getitem__(self, ref):
        _, step, meaning = self._rel._pending_meta[ref]
        return (step, meaning)

    def get(self, ref, default=None):
        rec = self._rel._pending_meta.get(ref)
        return default if rec is None else (rec[1], rec[2])

    def __contains__(self, ref):
        return ref in self._rel._pending_meta

    def __len__(self):
        return len(self._rel._pending_meta)

    def __iter__(self):
        return iter(list(self._rel._pending_meta))

    def __setitem__(self, ref, value):
        step, meaning = value
        pool = self._pool
        rel = self._rel
        old = rel._pending_meta.get(ref)
        if old is not None:
            old_occ_id, old_step, _ = old
            _cache_dec_link(pool, (OCCURRENCE, old_occ_id), (SYMBOL, max(1, int(old_step) + 1)), LINK_PENDING)
            rel._used_occ_ids.discard(old_occ_id)
        pref_id = _occ_m1_id(ref)
        if pref_id is not None and pref_id not in rel._used_occ_ids:
            occ_id = pref_id
        else:
            occ_id = max(rel._used_occ_ids, default=-1) + 1
        rel._used_occ_ids.add(occ_id)
        _cache_inc_link(pool, (OCCURRENCE, occ_id), (SYMBOL, max(1, int(step) + 1)), LINK_PENDING, truth_plus=1.0)
        self._rel._pending_meta[ref] = (occ_id, step, meaning)

    def __delitem__(self, ref):
        pool = self._pool
        rel = self._rel
        occ_id, step, _ = rel._pending_meta.pop(ref)
        rel._used_occ_ids.discard(occ_id)
        _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, max(1, int(step) + 1)), LINK_PENDING)

    def pop(self, ref, default=_MISSING):
        rec = self._rel._pending_meta.get(ref)
        if rec is None:
            if default is _MISSING:
                raise KeyError(ref)
            return default
        val = (rec[1], rec[2])
        del self[ref]
        return val

    def clear(self):
        self.replace(())

    def replace(self, mapping):
        pool = self._pool
        rel = self._rel
        _cache_clear_kind(pool, LINK_PENDING)
        rel._pending_meta.clear()
        rel._used_occ_ids.clear()
        if mapping:
            for ref, val in dict(mapping).items():
                self[ref] = val

    def copy(self):
        return {k: (rec[1], rec[2]) for k, rec in self._rel._pending_meta.items()}

    def __deepcopy__(self, memo):
        return copy.deepcopy(self.copy(), memo)

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)


def _sync_sighting_edge(pool, key):
    rel = pool.__dict__['_cache'].parts
    rec = rel._sighting_meta[key]
    key_id, readings, written = rec
    new_count = len(readings)
    if new_count == written:
        return
    if written > 0:
        _cache_dec_link(pool, (SYMBOL, key_id), (SYMBOL, written), LINK_SYMBOL)
    if new_count > 0:
        _cache_inc_link(pool, (SYMBOL, key_id), (SYMBOL, new_count), LINK_SYMBOL, truth_plus=1.0)
    rec[2] = new_count


class _SightingSetView(collections.abc.MutableSet):
    """MutableSet view over MTM sightings entry keeping MTMLinks synced."""

    def __init__(self, pool, key):
        self._pool = pool
        self._key = key

    @property
    def _readings(self):
        return self._pool.__dict__['_cache'].parts._sighting_meta[self._key][1]

    def __contains__(self, item):
        return item in self._readings

    def __iter__(self):
        return iter(self._readings)

    def __len__(self):
        return len(self._readings)

    def __bool__(self):
        return bool(self._readings)

    def add(self, value):
        readings = self._readings
        if value not in readings:
            readings.add(value)
            _sync_sighting_edge(self._pool, self._key)

    def discard(self, value):
        readings = self._readings
        if value in readings:
            readings.discard(value)
            _sync_sighting_edge(self._pool, self._key)

    def clear(self):
        readings = self._readings
        if readings:
            readings.clear()
            _sync_sighting_edge(self._pool, self._key)

    def update(self, *iterables):
        readings = self._readings
        before = len(readings)
        for it in iterables:
            readings.update(it)
        if len(readings) != before:
            _sync_sighting_edge(self._pool, self._key)

    def copy(self):
        return set(self._readings)

    def __deepcopy__(self, memo):
        return copy.deepcopy(set(self._readings), memo)

    def __eq__(self, other):
        if not isinstance(other, (set, frozenset, collections.abc.Set)):
            return NotImplemented
        return self._readings == other


class _SightingLedgerView(collections.abc.MutableMapping):
    """MutableMapping view of MTM sightings backed directly by MTMLinks."""

    def __init__(self, pool):
        self._pool = pool

    @property
    def _rel(self):
        return self._pool.__dict__['_cache'].parts

    def __getitem__(self, key):
        if key not in self._rel._sighting_meta:
            raise KeyError(key)
        return _SightingSetView(self._pool, key)

    def get(self, key, default=None):
        if key not in self._rel._sighting_meta:
            return default
        return _SightingSetView(self._pool, key)

    def __contains__(self, key):
        return key in self._rel._sighting_meta

    def __len__(self):
        return len(self._rel._sighting_meta)

    def __iter__(self):
        return iter(list(self._rel._sighting_meta))

    def __setitem__(self, key, readings):
        rel = self._rel
        vals = set(readings)
        rec = rel._sighting_meta.get(key)
        if rec is None:
            if (isinstance(key, int) and not isinstance(key, bool)
                    and key > 0 and key not in rel._used_key_ids):
                key_id = int(key)
            else:
                key_id = max(rel._used_key_ids, default=0) + 1
            rel._used_key_ids.add(key_id)
            rel._sighting_meta[key] = [key_id, vals, 0]
        else:
            rec[1] = vals
        _sync_sighting_edge(self._pool, key)

    def setdefault(self, key, default=None):
        if key not in self._rel._sighting_meta:
            self[key] = () if default is None else default
        return _SightingSetView(self._pool, key)

    def __delitem__(self, key):
        rel = self._rel
        key_id, _, written = rel._sighting_meta.pop(key)
        rel._used_key_ids.discard(key_id)
        if written > 0:
            _cache_dec_link(self._pool, (SYMBOL, key_id), (SYMBOL, written), LINK_SYMBOL)

    def pop(self, key, default=_MISSING):
        rec = self._rel._sighting_meta.get(key)
        if rec is None:
            if default is _MISSING:
                raise KeyError(key)
            return default
        val = set(rec[1])
        del self[key]
        return val

    def clear(self):
        self.replace(())

    def replace(self, mapping):
        rel = self._rel
        for key_id, _, written in list(rel._sighting_meta.values()):
            if written > 0:
                _cache_dec_link(self._pool, (SYMBOL, key_id), (SYMBOL, written), LINK_SYMBOL)
        rel._sighting_meta.clear()
        rel._used_key_ids.clear()
        if mapping:
            for key, readings in dict(mapping).items():
                self[key] = readings

    def copy(self):
        return {k: set(rec[1]) for k, rec in self._rel._sighting_meta.items()}

    def __deepcopy__(self, memo):
        return copy.deepcopy(self.copy(), memo)

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)


class _PlacementLedgerView(collections.abc.MutableMapping):
    """MutableMapping view of MTM placement contexts backed directly by MTMLinks."""

    def __init__(self, pool):
        self._pool = pool

    @property
    def _rel(self):
        return self._pool.__dict__['_cache'].parts

    def __getitem__(self, batch_idx):
        return self._rel._placement_meta[batch_idx][2]

    def get(self, batch_idx, default=None):
        rec = self._rel._placement_meta.get(batch_idx)
        return default if rec is None else rec[2]

    def __contains__(self, batch_idx):
        return batch_idx in self._rel._placement_meta

    def __len__(self):
        return len(self._rel._placement_meta)

    def __iter__(self):
        return iter(list(self._rel._placement_meta))

    def __setitem__(self, batch_idx, value):
        pool = self._pool
        rel = self._rel
        _ctx, pkey = value
        old = rel._placement_meta.get(batch_idx)
        if old is not None:
            old_occ_id, old_sym_id, _ = old
            _cache_dec_link(pool, (OCCURRENCE, old_occ_id), (SYMBOL, old_sym_id), LINK_SYMBOL)
            rel._used_place_ids.discard(old_occ_id)
        if (isinstance(batch_idx, int) and not isinstance(batch_idx, bool)
                and batch_idx >= 0 and int(batch_idx) not in rel._used_place_ids):
            occ_id = int(batch_idx)
        else:
            occ_id = max(rel._used_place_ids, default=-1) + 1
        sym_id = int(pkey) if (isinstance(pkey, int) and not isinstance(pkey, bool) and 0 < pkey != NULL_CONCEPT) else 1
        rel._used_place_ids.add(occ_id)
        _cache_inc_link(pool, (OCCURRENCE, occ_id), (SYMBOL, sym_id), LINK_SYMBOL, truth_plus=1.0)
        self._rel._placement_meta[batch_idx] = (occ_id, sym_id, value)

    def __delitem__(self, batch_idx):
        pool = self._pool
        rel = self._rel
        occ_id, sym_id, _ = rel._placement_meta.pop(batch_idx)
        rel._used_place_ids.discard(occ_id)
        _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, sym_id), LINK_SYMBOL)

    def pop(self, batch_idx, default=_MISSING):
        rec = self._rel._placement_meta.get(batch_idx)
        if rec is None:
            if default is _MISSING:
                raise KeyError(batch_idx)
            return default
        val = rec[2]
        del self[batch_idx]
        return val

    def clear(self):
        self.replace(())

    def replace(self, mapping):
        pool = self._pool
        rel = self._rel
        for occ_id, sym_id, _ in list(rel._placement_meta.values()):
            _cache_dec_link(pool, (OCCURRENCE, occ_id), (SYMBOL, sym_id), LINK_SYMBOL)
        rel._placement_meta.clear()
        rel._used_place_ids.clear()
        if mapping:
            for batch_idx, value in dict(mapping).items():
                self[batch_idx] = value

    def copy(self):
        return {k: rec[2] for k, rec in self._rel._placement_meta.items()}

    def __deepcopy__(self, memo):
        return copy.deepcopy(self.copy(), memo)

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        return len(self) == len(other) and all(k in other and self[k] == other[k] for k in self)


class ObjectStore(nn.Module):
    """Kahneman Object Store: fixed tensor object files with monotonic timelines per stream."""

    def __init__(self, streams=1, capacity=64, width=0, *, timeline_capacity=16,
                 device=None, dtype=torch.float32):
        super().__init__()
        self.streams = max(1, int(streams))
        self.capacity = max(1, int(capacity))
        self.width = max(0, int(width))
        self.timeline_capacity = max(1, int(timeline_capacity))
        self._alloc_buffers(self.streams, device=device, dtype=dtype)

    def _alloc_buffers(self, batch, *, device=None, dtype=torch.float32):
        B, N, T, D = batch, self.capacity, self.timeline_capacity, self.width
        self.register_buffer('valid', torch.zeros(B, N, dtype=torch.bool, device=device), persistent=False)
        self.register_buffer('object_ids', torch.full((B, N), -1, dtype=torch.long, device=device), persistent=False)
        self.register_buffer('profile', torch.zeros(B, N, D, dtype=dtype, device=device), persistent=False)
        self.register_buffer('activity', torch.zeros(B, N, dtype=dtype, device=device), persistent=False)
        self.register_buffer('timeline_len', torch.zeros(B, N, dtype=torch.long, device=device), persistent=False)
        self.register_buffer('timeline_time', torch.full((B, N, T), -1, dtype=torch.long, device=device), persistent=False)
        self.register_buffer('timeline_concept', torch.full((B, N, T), -1, dtype=torch.long, device=device), persistent=False)
        self.register_buffer('timeline_m0', torch.full((B, N, T), -1, dtype=torch.long, device=device), persistent=False)
        self.register_buffer('timeline_evidence', torch.zeros(B, N, T, 2, dtype=dtype, device=device), persistent=False)
        self.register_buffer('next_id', torch.ones(B, dtype=torch.long, device=device), persistent=False)

    @torch.no_grad()
    def resize_streams(self, batch, device=None):
        batch = max(1, int(batch))
        if batch == self.streams and (device is None or torch.device(device) == self.valid.device):
            return
        dev = self.valid.device if device is None else torch.device(device)
        dt = self.profile.dtype
        self.streams = batch
        self._alloc_buffers(batch, device=dev, dtype=dt)

    @torch.no_grad()
    def reset(self, gate=None):
        if gate is None:
            mask = torch.ones(self.streams, dtype=torch.bool, device=self.valid.device)
        else:
            mask = gate.reshape(self.streams).to(device=self.valid.device, dtype=torch.bool)
        self.valid.masked_fill_(mask[:, None], False)
        self.object_ids.masked_fill_(mask[:, None], -1)
        self.profile.masked_fill_(mask[:, None, None], 0.)
        self.activity.masked_fill_(mask[:, None], 0.)
        self.timeline_len.masked_fill_(mask[:, None], 0)
        self.timeline_time.masked_fill_(mask[:, None, None], -1)
        self.timeline_concept.masked_fill_(mask[:, None, None], -1)
        self.timeline_m0.masked_fill_(mask[:, None, None], -1)
        self.timeline_evidence.masked_fill_(mask[:, None, None, None], 0.)
        self.next_id = torch.where(mask, torch.ones_like(self.next_id), self.next_id)

    @torch.no_grad()
    def attention_summary(self, batch, *, width=None, device=None, dtype=None):
        """Return detached fixed-shape ObjectStore summary ``[B, D_out + 3]`` for attention."""
        B = max(1, int(batch))
        D_out = self.width if width is None else max(0, int(width))
        out_dev = self.profile.device if device is None else torch.device(device)
        out_dt = self.profile.dtype if dtype is None else dtype
        valid = self.valid.to(device=out_dev)
        prof = self.profile.to(device=out_dev, dtype=out_dt)
        act = self.activity.to(device=out_dev, dtype=out_dt)
        tl = self.timeline_len.to(device=out_dev, dtype=out_dt)
        S_b, N = valid.shape
        if S_b < B:
            pad = B - S_b
            valid = F.pad(valid, (0, 0, 0, pad))
            prof = F.pad(prof, (0, 0, 0, 0, 0, pad))
            act = F.pad(act, (0, 0, 0, pad))
            tl = F.pad(tl, (0, 0, 0, pad))
        elif S_b > B:
            valid = valid[:B]
            prof = prof[:B]
            act = act[:B]
            tl = tl[:B]
        valid_f = valid.to(out_dt)
        weights = torch.where(valid, act.clamp_min(0.0), valid_f.new_zeros(()))
        w_sum = weights.sum(dim=1, keepdim=True)
        use_uniform = (w_sum <= 0.0) & (valid_f.sum(dim=1, keepdim=True) > 0.0)
        eff_w = torch.where(use_uniform, valid_f, weights)
        denom = eff_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        if prof.shape[-1] == D_out:
            centroid = (prof * eff_w[..., None]).sum(dim=1) / denom
        elif prof.shape[-1] == 0 or D_out == 0:
            centroid = prof.new_zeros((B, D_out))
        elif prof.shape[-1] < D_out:
            raw_c = (prof * eff_w[..., None]).sum(dim=1) / denom
            centroid = F.pad(raw_c, (0, D_out - prof.shape[-1]))
        else:
            raw_c = (prof * eff_w[..., None]).sum(dim=1) / denom
            centroid = raw_c[:, :D_out]
        v_count = valid_f.sum(dim=1, keepdim=True)
        occ_frac = v_count / float(max(1, N))
        tl_frac = (tl * valid_f).sum(dim=1, keepdim=True) / (v_count.clamp_min(1.0) * float(max(1, self.timeline_capacity)))
        act_mean = (weights * valid_f).sum(dim=1, keepdim=True) / v_count.clamp_min(1.0)
        return torch.cat((centroid, occ_frac, tl_frac, act_mean), dim=-1).detach()

    @torch.no_grad()
    def _append_timeline(self, stream, slot, when, concept_id, m0_ref, evidence):
        T = self.timeline_capacity
        pos = int(self.timeline_len[stream, slot])
        if pos >= T:
            self.timeline_time[stream, slot, :-1] = self.timeline_time[stream, slot, 1:].clone()
            self.timeline_concept[stream, slot, :-1] = self.timeline_concept[stream, slot, 1:].clone()
            self.timeline_m0[stream, slot, :-1] = self.timeline_m0[stream, slot, 1:].clone()
            self.timeline_evidence[stream, slot, :-1] = self.timeline_evidence[stream, slot, 1:].clone()
            pos = T - 1
        else:
            self.timeline_len[stream, slot] = pos + 1
        t = int(when)
        if pos > 0:
            t = max(t, int(self.timeline_time[stream, slot, pos - 1]))
        self.timeline_time[stream, slot, pos] = t
        self.timeline_concept[stream, slot, pos] = int(concept_id)
        self.timeline_m0[stream, slot, pos] = int(m0_ref)
        if evidence is not None:
            ev = torch.as_tensor(evidence, device=self.timeline_evidence.device,
                                 dtype=self.timeline_evidence.dtype).reshape(2)
            self.timeline_evidence[stream, slot, pos] = ev
        else:
            self.timeline_evidence[stream, slot, pos] = self.timeline_evidence.new_tensor((1., 0.))

    @torch.no_grad()
    def open_object(self, stream, *, intension=None, concepts=(), m0_ref=-1, when=0,
                    evidence=None, object_id=None):
        s = int(stream)
        free = (~self.valid[s]).nonzero(as_tuple=False).flatten()
        slot = int(free[0]) if free.numel() else int(self.activity[s].argmin())
        oid = int(self.next_id[s]) if object_id is None else int(object_id)
        if oid >= int(self.next_id[s]):
            self.next_id[s] = oid + 1
        self.valid[s, slot] = True
        self.object_ids[s, slot] = oid
        self.activity[s, slot] = 1.0
        self.timeline_len[s, slot] = 0
        self.timeline_time[s, slot].fill_(-1)
        self.timeline_concept[s, slot].fill_(-1)
        self.timeline_m0[s, slot].fill_(-1)
        self.timeline_evidence[s, slot].zero_()
        if self.width > 0:
            if intension is not None:
                vec = torch.as_tensor(intension, device=self.profile.device, dtype=self.profile.dtype).reshape(-1)
                copy_w = min(self.width, vec.numel())
                self.profile[s, slot].zero_()
                self.profile[s, slot, :copy_w] = vec[:copy_w]
            else:
                self.profile[s, slot].zero_()
        cids = tuple(int(c) for c in concepts) if concepts else ((-1,) if int(m0_ref) >= 0 else ())
        for cid in cids:
            self._append_timeline(s, slot, when, cid, m0_ref, evidence)
        return oid, slot

    @torch.no_grad()
    def update_object(self, stream, object_id, *, concepts=(), m0_ref=-1, when=0,
                      intension=None, evidence=None):
        s, oid = int(stream), int(object_id)
        hits = (self.valid[s] & (self.object_ids[s] == oid)).nonzero(as_tuple=False).flatten()
        if not hits.numel():
            raise KeyError(f'object {oid} not tracked in stream {s}')
        slot = int(hits[0])
        cids = tuple(int(c) for c in concepts) if concepts else ((-1,) if int(m0_ref) >= 0 else ())
        for cid in cids:
            self._append_timeline(s, slot, when, cid, m0_ref, evidence)
        if self.width > 0 and intension is not None:
            vec = torch.as_tensor(intension, device=self.profile.device, dtype=self.profile.dtype).reshape(-1)
            copy_w = min(self.width, vec.numel())
            old = self.profile[s, slot, :copy_w]
            if bool(old.ne(0).any()):
                self.profile[s, slot, :copy_w] = 0.5 * old + 0.5 * vec[:copy_w]
            else:
                self.profile[s, slot, :copy_w] = vec[:copy_w]
        self.activity[s, slot] = 1.0
        return slot

    @torch.no_grad()
    def match_object(self, stream, query_intension=None, *, concept_id=-1):
        s = int(stream)
        v = self.valid[s]
        if not bool(v.any()):
            return 0.0, -1, -1
        scores = self.profile.new_full((self.capacity,), -torch.inf)
        base = self.profile.new_zeros(self.capacity)
        if query_intension is not None and self.width > 0:
            q = torch.as_tensor(query_intension, device=self.profile.device, dtype=self.profile.dtype).reshape(-1)
            w = min(self.width, q.numel())
            if w > 0:
                qn = q[:w] / q[:w].norm().clamp_min(1e-12)
                prof = self.profile[s, :, :w]
                pn = prof / prof.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                base = base + torch.matmul(pn, qn) * prof.ne(0).any(-1).to(base)
        cid = int(concept_id)
        if cid >= 0:
            base = base + 0.5 * (self.timeline_concept[s] == cid).any(-1).to(base)
        scores = torch.where(v, base, scores)
        best_score, best_slot = scores.max(0)
        slot_i = int(best_slot)
        score_f = float(best_score)
        if not math.isfinite(score_f):
            return 0.0, -1, -1
        return score_f, slot_i, int(self.object_ids[s, slot_i])

    @torch.no_grad()
    def bind(self, stream, query_intension=None, *, concept_id=-1, concepts=(),
             m0_ref=-1, when=0, evidence=None, object_id=None, threshold=0.25):
        s = int(stream)
        cids = tuple(int(c) for c in concepts) if concepts else (() if int(concept_id) < 0 else (int(concept_id),))
        if object_id is not None:
            oid = int(object_id)
            hits = (self.valid[s] & (self.object_ids[s] == oid)).nonzero(as_tuple=False).flatten()
            if hits.numel():
                slot = self.update_object(s, oid, concepts=cids, m0_ref=m0_ref, when=when,
                                          intension=query_intension, evidence=evidence)
                return oid, slot, True
        best_score, best_slot, best_oid = self.match_object(
            s, query_intension, concept_id=(cids[0] if cids else -1))
        if best_slot >= 0 and best_score >= float(threshold):
            slot = self.update_object(s, best_oid, concepts=cids, m0_ref=m0_ref, when=when,
                                      intension=query_intension, evidence=evidence)
            return best_oid, slot, True
        new_oid, new_slot = self.open_object(
            s, intension=query_intension, concepts=cids, m0_ref=m0_ref,
            when=when, evidence=evidence, object_id=object_id)
        return new_oid, new_slot, False

    def timeline_of(self, stream, object_id):
        s, oid = int(stream), int(object_id)
        hits = (self.valid[s] & (self.object_ids[s] == oid)).nonzero(as_tuple=False).flatten()
        if not hits.numel():
            return None
        slot = int(hits[0])
        length = int(self.timeline_len[s, slot])
        return dict(
            object_id=oid,
            slot=slot,
            times=self.timeline_time[s, slot, :length].clone(),
            concepts=self.timeline_concept[s, slot, :length].clone(),
            m0_refs=self.timeline_m0[s, slot, :length].clone(),
            evidence=self.timeline_evidence[s, slot, :length].clone(),
            profile=self.profile[s, slot].clone(),
            activity=float(self.activity[s, slot]),
        )


class MediumTermMemory(Memory):
    memory_tier = 'mtm'
    """LTM cache, Kahneman identity object store, and multi-``.state`` STM store.

    Holds retrieved LTM references, object timelines across kept closes, and
    up to ``maxStates`` remembered STM trees keyed by ``.state`` until sentence
    close flushes them to LTM. Implicit Pi/Sigma candidate pools live on
    :class:`Layers.Layer`, not MTM.
    """

    def __init__(self, capacity=64, horizon=16, *, n_vectors=1,
                 field_width=None, match_part=None, mint_count=3,
                 streams=1, concept_dim=0, timeline_capacity=16):
        if capacity < 1:
            raise ValueError('mtmCapacity must be positive')
        if type(horizon) is not int or horizon < 1:
            raise ValueError('mtmHorizon must be positive')
        super().__init__()
        self.capacity = int(capacity)
        self.horizon = horizon
        self._close_ticks = _StreamClockTensorMap()
        self._access_clocks = _AccessClockTensorMap(capacity=self.capacity)
        self.pending_step = 0
        self.field_width = min(256, int(n_vectors)) if field_width is None else int(field_width)
        # The parthood bar (conceptMatchPart) is set by the owner from the
        # model's configuration; a pool without one matches only by the
        # exact proportions of its support and raises where it needs the bar.
        self.match_part = None if match_part is None else float(match_part)
        self.mint_count = int(mint_count)
        if (self.field_width < 1 or self.mint_count < 1
                or (self.match_part is not None and not 0 < self.match_part <= 1)):
            raise ValueError('invalid familiar-tier construction bounds')
        self.candidate_counter = 0
        # One reserved id for each possible unpromoted MTM token. These lie
        # beyond nVectors, never in the codebook, and are reused only after
        # their owner expires or acquires a durable symbol.
        self.register_buffer('transient_ids', torch.arange(int(n_vectors), int(n_vectors)+self.capacity, dtype=torch.long, device='cpu'), persistent=False)
        self.register_buffer('transient_used', torch.zeros(self.capacity, dtype=torch.bool, device='cpu'), persistent=False)
        object.__setattr__(self, '_cache', _init_mtm0_ledger(
            MTM0(max(1, WHERE_WIRES), self.capacity, percept_width=0,
                 relation_capacity=max(128, 8 * self.capacity), relation_type=MTMLinks)))
        self.objects = ObjectStore(
            streams=streams, capacity=self.capacity, width=concept_dim,
            timeline_capacity=timeline_capacity)
        self._remembered_buffer = None
        self._ledger_views()

    def _ledger_views(self):
        self._entries_view = _TokenLedgerView(self)
        self._names_view = _NameLedgerView(self)
        self._pending_view = _PendingLedgerView(self)
        self._sightings_view = _SightingLedgerView(self)
        self._placement_view = _PlacementLedgerView(self)

    def __deepcopy__(self, memo):
        # A ledger is a view of its pool and copies as plain data; the
        # copied pool reads its own ledgers.
        result = super().__deepcopy__(memo)
        result._ledger_views()
        return result

    @property
    def entries(self):
        return self._entries_view

    @entries.setter
    def entries(self, value):
        if value is not self._entries_view:
            self._entries_view.replace(value)

    @property
    def names(self):
        return self._names_view

    @names.setter
    def names(self, value):
        if value is not self._names_view:
            self._names_view.replace(value)

    @property
    def pending(self):
        return self._pending_view

    @pending.setter
    def pending(self, value):
        if value is not self._pending_view:
            self._pending_view.replace(value)

    @property
    def sightings(self):
        return self._sightings_view

    @sightings.setter
    def sightings(self, value):
        if value is not self._sightings_view:
            self._sightings_view.replace(value)

    @property
    def _placement_contexts(self):
        return self._placement_view

    @_placement_contexts.setter
    def _placement_contexts(self, value):
        if value is not self._placement_view:
            self._placement_view.replace(value)

    def _apply(self, fn):
        # Keep host transient bookkeeping tensors pinned to CPU across model.to(device).
        saved = (self._buffers.get('transient_ids'), self._buffers.get('transient_used'))
        self._buffers['transient_ids'] = None
        self._buffers['transient_used'] = None
        try:
            return super()._apply(fn)
        finally:
            self._buffers['transient_ids'] = saved[0]
            self._buffers['transient_used'] = saved[1]

    @property
    def m0(self):
        return self.__dict__.get('_cache')

    @property
    def m1(self):
        cache = self.__dict__.get('_cache')
        return None if cache is None else cache.parts

    @property
    def staged(self):
        return self.__dict__.get('_staged_ideas')

    @property
    def relations(self):
        return self.__dict__.get('_candidate_relations')

    @torch.no_grad()
    def resize_streams(self, batch, device=None):
        if hasattr(self, 'objects'):
            self.objects.resize_streams(batch, device=device)

    @property
    def candidate_growth(self):
        return (self.__dict__.get('_candidate_relations'), self.__dict__.get('_candidate_pairs'))

    @property
    def m1_pairs(self):
        return self.__dict__.get('_candidate_pairs')

    def cache_retrieved(self, reference, *, stream=None):
        """Cache a retrieved LTM occurrence or relation as a LINK_RETRIEVED edge in M1."""
        if not isinstance(reference, tuple):
            return False
        if (len(reference) == 3 and reference[0] == 'ltm' and isinstance(reference[1], str)
                and isinstance(reference[2], int) and not isinstance(reference[2], bool) and reference[2] >= 0):
            left = (OCCURRENCE, int(reference[2]))
        elif (len(reference) == 2 and reference[0] == 'sym'
              and isinstance(reference[1], int) and not isinstance(reference[1], bool)
              and 0 < reference[1] != NULL_CONCEPT):
            left = (SYMBOL, int(reference[1]))
        else:
            return False
        stream_key = None if stream is None else int(stream)
        stream_id = 1 if stream_key is None else stream_key + 1
        right = (SYMBOL, stream_id)
        tick = self.closes.get(stream_key, 0) + 1
        rel = self.__dict__['_cache'].parts
        cache_key = (stream_key, reference)
        if cache_key in rel._retrieved_meta:
            old_left, old_right, _ = rel._retrieved_meta[cache_key]
            rel._retrieved_meta[cache_key] = (old_left, old_right, tick)
            return True
        if len(rel._retrieved_meta) >= self.capacity:
            oldest_key = min(rel._retrieved_meta, key=lambda k: rel._retrieved_meta[k][2])
            old_left, old_right, _ = rel._retrieved_meta.pop(oldest_key)
            _cache_dec_link(self, old_left, old_right, LINK_RETRIEVED)
        _cache_inc_link(self, left, right, LINK_RETRIEVED, truth_plus=1.0)
        self.__dict__['_cache'].parts._retrieved_meta[cache_key] = (left, right, tick)
        return True

    def retrieved(self, stream=None):
        """Return cached retrieved LTM references (all streams or one stream)."""
        stream_key = None if stream is None else int(stream)
        rel = self.__dict__['_cache'].parts
        return tuple(ref for (s, ref) in rel._retrieved_meta if stream is None or s == stream_key)

    def evict_retrieved(self, reference):
        """Remove any LINK_RETRIEVED cache entries naming ``reference``."""
        rel = self.__dict__['_cache'].parts
        for cache_key in [k for k in rel._retrieved_meta if k[1] == reference]:
            left, right, _ = rel._retrieved_meta.pop(cache_key)
            _cache_dec_link(self, left, right, LINK_RETRIEVED)

    def clear_retrieved(self, stream=None):
        """Clear LINK_RETRIEVED entries across all streams or one stream."""
        rel = self.__dict__['_cache'].parts
        if stream is None:
            _cache_clear_kind(self, LINK_RETRIEVED)
            rel._retrieved_meta.clear()
            return
        stream_key = int(stream)
        for cache_key in [k for k in rel._retrieved_meta if k[0] == stream_key]:
            left, right, _ = rel._retrieved_meta.pop(cache_key)
            _cache_dec_link(self, left, right, LINK_RETRIEVED)

    def record_remembered(self, buf):
        """Record the active ``MTMRememberedBuffer`` snapshot (detached) on MTM."""
        if buf is None:
            self._remembered_buffer = None
            return None
        self._remembered_buffer = MTMRememberedBuffer(*(
            t.detach() if torch.is_tensor(t) else t for t in buf
        ))
        return self._remembered_buffer

    def remembered_buffer(self):
        """Return the active ``MTMRememberedBuffer`` held on MTM, if any."""
        return getattr(self, '_remembered_buffer', None)

    def remembered_count(self, stream):
        """Return how many ``.state`` parses are currently remembered for ``stream``."""
        buf = self.remembered_buffer()
        if buf is None:
            return 0
        s = int(stream)
        if s < 0 or s >= int(buf.slot_valid.shape[0]):
            return 0
        return int(buf.slot_valid[s].sum().item())

    def clear_remembered(self):
        """Drop any transient remembered STM snapshots held on MTM."""
        self._remembered_buffer = None

    @torch.no_grad()
    def flush_remembered_to_ltm(
        self,
        ltm,
        *,
        active=None,
        source_event_id=None,
        trust=1.0,
        final_stm=None,
        selected_slot=None,
        clear=True,
    ):
        """Flush at most ONE winning remembered parse (per stream) from MTM to LTM."""
        buf = self.remembered_buffer()
        if buf is None or ltm is None or not bool(buf.slot_valid.any()):
            if clear:
                self._remembered_buffer = None
            return {}
        B, S = buf.slot_valid.shape
        if active is None:
            active_mask = torch.ones((B,), dtype=torch.bool, device=buf.slot_valid.device)
        else:
            active_mask = active.reshape(-1).to(dtype=torch.bool, device=buf.slot_valid.device)
        sel_list = None
        if selected_slot is not None:
            sel_list = (
                [int(v) for v in selected_slot.detach().reshape(-1).tolist()]
                if torch.is_tensor(selected_slot)
                else [int(v) for v in selected_slot]
            )
        table = MTMRememberedBuffer.state_table(S, device=buf.intension.device, dtype=buf.intension.dtype)
        flushed = {}
        for b in range(B):
            if not bool(active_mask[b]) or not bool(buf.slot_valid[b].any()):
                continue
            candidates = []
            for s in range(S):
                if not bool(buf.slot_valid[b, s]):
                    continue
                rk = int(buf.vine[b, s, 0].item()) if buf.vine.shape[-1] > 0 else -1
                if rk >= 0 and bool(buf.valid[b, s, rk]):
                    vec = buf.intension[b, s, rk]
                    ev_t = buf.evidence[b, s, rk]
                    order_i = int(buf.order[b, s, rk].item())
                else:
                    vm = buf.valid[b, s]
                    if not bool(vm.any()):
                        continue
                    vec = buf.intension[b, s, vm].mean(0)
                    ev_t = buf.evidence[b, s, vm].mean(0)
                    order_i = int(buf.order[b, s, vm][0].item())
                candidates.append((s, vec, ev_t, order_i, buf.state_code[b, s]))
            if final_stm is not None:
                s_idx = int(buf.state_index[b].item())
                root_slot = int(STMChunks.root(final_stm)[b].item())
                if root_slot >= 0 and s_idx < S:
                    candidates.append((
                        -1,
                        final_stm[STMChunks.BUFFER][b, root_slot],
                        final_stm[STMChunks.TRUTH][b, root_slot],
                        int(final_stm[STMChunks.ORDERS][b, root_slot].item()),
                        table[s_idx],
                    ))
            if not candidates:
                continue
            chosen = None
            if sel_list is not None and b < len(sel_list):
                wanted = sel_list[b]
                for cand in candidates:
                    if cand[0] == wanted:
                        chosen = cand
                        break
            if chosen is None:
                def _cand_key(cand):
                    sid_c, _v, ev_c, _o, _sc = cand
                    score = float(ev_c[0].item()) - float(ev_c[1].item())
                    recency = S if sid_c < 0 else sid_c
                    return (score, recency)
                chosen = max(candidates, key=_cand_key)
            if len(ltm) + 2 > ltm.capacity or len(ltm) >= ltm.capacity:
                continue
            _sid_c, vec, ev_t, order_i, sc = chosen
            ev_pair = (
                (float(ev_t[0].clamp(0.0, 1.0)), float(ev_t[1].clamp(0.0, 1.0)))
                if float(ev_t.abs().sum()) > 0
                else None
            )
            ev_id = None if source_event_id is None else (source_event_id, b)
            row = ltm.append_idea(
                vec.detach(),
                trust=trust,
                evidence=ev_pair,
                order=order_i,
                state_code=sc,
                dedup_state=True,
                source_event_id=ev_id,
            )
            if row is not None:
                flushed[b] = [int(row)]
                self.cache_retrieved(('ltm', ltm.address_domain, int(row)), stream=b)
        if clear:
            self._remembered_buffer = None
        return flushed

    @property
    def pair_relations(self):
        return self.__dict__.get('_candidate_pairs')

    @property
    def closes(self):
        return self._close_ticks

    @closes.setter
    def closes(self, value):
        self._close_ticks.replace(value)

    @property
    def accesses(self):
        return self._access_clocks

    @accesses.setter
    def accesses(self, value):
        self._access_clocks.replace(value)

    @property
    def candidates(self):
        pairs = self.__dict__.get('_candidate_pairs')
        rels = self.__dict__.get('_candidate_relations')
        if pairs is None or rels is None:
            return None
        return dict(pi=pairs, sigma=rels)

    def placement_contexts(self):
        return self._placement_contexts

    def record_placement_context(self, batch, context, key):
        self._placement_contexts[int(batch)] = (context, key)

    def set_placement_contexts(self, value):
        self._placement_contexts = value

    def idea_store(self, address, durable):
        """Resolve a typed idea to its current owner, including old durable events."""
        staged = self.__dict__.get('_staged_ideas')
        if (staged is not None and isinstance(address, tuple)
                and address[:2] == ('ltm', staged.address_domain) and staged.location(address) is not None):
            return staged
        return durable

    @staticmethod
    def penalty():
        """The one strength of the penalty, shared by both candidate pools."""
        return float(TheXMLConfig.get('architecture.candidatePenalty', default=.2))

    def reserve_relation_pools(self, device):
        """The two candidate pools updated at a retained sentence boundary."""
        base = getattr(self, '_candidate_relations', None)
        if base is not None and base.refs.device == device:
            return
        room = int(TheXMLConfig.get('architecture.candidateCapacity', default=64))
        things = int(TheXMLConfig.get('architecture.candidateThings', default=128))
        # The symbols are read over the concept rows, the first transient id.
        inventory = int(self.transient_ids[0])
        dtype = torch.float32 if device.type == 'mps' else torch.float64
        if base is None:
            object.__setattr__(self, '_candidate_relations', MTM1(room, strength=self.penalty(), inventory=inventory, things=things).to(
                device=device, dtype=dtype))
            object.__setattr__(self, '_candidate_pairs', MTMPairRows(room, strength=self.penalty()).to(device=device, dtype=dtype))
            for pool in (self._candidate_pairs, self._candidate_relations):
                pool._remember_count(0)
        else:
            for pool in (self._candidate_relations, self._candidate_pairs):
                occupied = pool._known_count()
                pool.to(device=device, dtype=dtype)
                if occupied is not None:
                    pool._remember_count(occupied)

    def staging_store(self, durable):
        """Use the native idea layout for values needed across recent observations."""
        staged = self.__dict__.get('_staged_ideas')
        if staged is None:
            staged = StagedIdeas(durable.nDim, durable.capacity, content_width=durable.content_width,
                percept_width=durable.percept_width, relation_capacity=2,
                episodic_concepts=durable.episodic_capacity).to(durable.slots)
            object.__setattr__(self, '_staged_ideas', staged)
        elif ((staged.nDim, staged.percept_width, staged.episodic_capacity) !=
              (durable.nDim, durable.percept_width, durable.episodic_capacity)):
            raise ValueError('staged ideas disagree with the destination layout')
        elif staged.slots.device != durable.slots.device or staged.slots.dtype != durable.slots.dtype:
            staged.to(durable.slots)
        import weakref
        staged.address_domain = durable.address_domain
        staged._destination = weakref.ref(durable)
        staged._concept_owner = durable.__dict__.get('_concept_owner')
        staged._model_present_code = getattr(durable, '_model_present_code', None)
        staged._model_present = getattr(durable, '_model_present', None)
        return staged

    def _close_staged_ideas(self, durable):
        staged = self.__dict__.get('_staged_ideas')
        if staged is None or not len(staged):
            return
        rows = staged.row_names[:0]
        if isinstance(durable, LTM0) and durable.address_domain == staged.address_domain:
            # The existing activity threshold decides consolidation. A full
            # destination leaves the values in MTM for the ordinary forget pass.
            from MemoryConsolidation import eligible_activity
            rows = eligible_activity(staged.activity[:len(staged)], staged.activity_config.promotion,
                                     True).nonzero().flatten()
            rows = rows[:max(0, durable.capacity - len(durable))]
            if rows.numel():
                # The rows keep the activity that promoted them and are
                # offered to consolidation now: one at exactly 1 would be
                # passed over at every later close.
                from MemoryActivity import written_complete
                written_complete(durable, durable.retain_ideas(staged, rows, staged.row_names[rows],
                                                               staged.referent[rows]))
        live = set(self.names) | set(self.pending)
        for token in self.entries.values():
            live.update(token.occurrences)
            live.update(event.occurrence for timeline in token.timelines for event in timeline.events)
        names = staged._occupied_names()[2][:len(staged)]
        keep = [row for row, name in enumerate(names) if ('ltm', staged.address_domain, name) in live]
        selected = set(rows.tolist())
        keep = [row for row in keep if row not in selected]
        if len(keep) != len(staged):
            # The token still points to a promoted name. Compaction here
            # moves storage and must not forget that member of its history.
            owner = staged.__dict__.pop('_concept_owner', None)
            try:
                staged.compact_rows(keep)
            finally:
                staged._concept_owner = owner

    @torch.no_grad()
    def consolidate_idea(self, durable, source, name, pair, referent, episode, surprise):
        """Copy a resolved STM0 idea. Its LTM address and time belong to this close."""
        row = source.index_of_row(name)
        if row is None:
            raise ValueError('the selected STM idea expired before sentence close')
        reference = durable._reference_value(referent)
        return durable._append_point(source.slots[row], pair, reference, episode, surprise, None)

    def consolidate_heads(self, stores, heads, durable):
        """Retain already concluded native heads without an intermediate payload copy."""
        from ReadingMemory import commit
        return commit(stores, heads, durable)

    def read_occurrences(self, store, head):
        """Read live occurrences under one head and resolve their concept in the hierarchy."""
        owner = self._owner()
        rows = []
        for kind, name in store.parts.leaves(head):
            if kind == SYMBOL:
                continue
            if kind != OCCURRENCE:
                raise ValueError('a memory leaf must name a symbol or an occurrence')
            row = store.index_of_row(name)
            if row is None:
                raise ValueError('memory head names an expired occurrence')
            rows.append(row)
        if not rows:
            return
        # A retained head can use one occurrence several times. Gather its
        # native reference pairs in traversal order, including repetitions.
        pairs = store.referent.index_select(0, store.referent.new_tensor(rows))
        for row, (tag, value) in zip(rows, pairs.tolist(), strict=True):
            concept = value if tag == SYMBOL else None
            address = None if concept is None else owner._concept_row_of(concept)
            yield row, concept, address

    def hold_pending(self,reference,meaning):
        marks=dict(meaning.bindings)
        if not (marks.get('_open_references') or marks.get('_forward_references')
                or marks.get('_unresolved_operands')):
            return
        # Pending grammar is working memory; completed provenance is not.
        names=('_open_references','_forward_references','_reference_sites',
               '_bound_roles','_bound_references','_unresolved_operands')
        marks={name:marks[name] for name in names if name in marks}
        if reference not in self.pending and len(self.pending)>=self.capacity:
            del self.pending[min(self.pending,key=lambda key:self.pending[key][0])]
        from Meaning import ConceptualMeaning
        def owned(value):
            # A thought's constituent can be a view of an expiring STM
            # store. Pending grammar owns its values, not that store or
            # the operator modules of a trial's extension tree.
            flags = value.role_mask_flags()
            return ConceptualMeaning(value.roles.detach().clone(),
                flags, **value.metadata(),
                constituents=tuple(owned(child) for child in value.constituents))
        self.pending[reference]=(self.pending_step,owned(meaning).annotated(bindings=marks))

    def pending_meaning(self,reference,value):
        pending=self.pending.get(reference)
        return value if pending is None else pending[1]

    def _allocate_id(self, requested=None):
        available = ~self.transient_used
        if requested is not None:
            available &= self.transient_ids == int(requested)
        seats = available.nonzero().flatten()
        if not len(seats):
            raise RuntimeError('identity transient id pool exhausted or requested id already in use')
        index = int(seats[0])
        self.transient_used[index] = True
        return int(self.transient_ids[index])

    def _release_id(self, entry):
        if entry.transient is not None:
            self.transient_used[self.transient_ids == entry.transient] = False

    @staticmethod
    def _where(where, previous=None):
        if where is None:
            return torch.zeros(WHERE_WIRES) if previous is None else MemoryStore._snapshot_tensor(previous)
        if not torch.is_tensor(where) or where.shape != (WHERE_WIRES,):
            raise ValueError('identity where requires a place\'s finite percept coordinates')
        from Meaning import require_sentence_tensor
        require_sentence_tensor(torch.isfinite(where).all(),
                                'identity where requires a place\'s finite percept coordinates')
        return MemoryStore._snapshot_tensor(where)

    def promote(self, token, symbol):
        key = self.token_of(token)
        if key is None:
            raise ValueError('promotion requires a retained token')
        entry = self.entries[key]
        self._release_id(entry)
        self.entries[key] = replace(entry, symbol=int(symbol), transient=None, pending=False)
        reference = getattr(self, '_owner', None)
        owner = None if reference is None else reference()
        if owner is not None:
            owner._priming_edge_revision = None
            if entry.refinement.get('member_kind') == 'percept':
                # Basic percepts are members of an order-zero concept through
                # its feature table. They are not events or relation rows.
                row = owner._concept_row_of(symbol)
                for _, reference in entry.refinement['members']:
                    if reference[:1] != ('bp',):
                        raise ValueError('a percept collection requires basic percept references')
                    owner.add_concept_feature(row, 'bp', reference[1])
                return
            from MemoryPaths import membership, member
            order = entry.refinement.get('member_order')
            # Re-entering an already known individual does not make that
            # individual a higher-order class of its own references.
            reentry = order is not None and owner._concept_source_order(symbol) == order
            if not reentry:
                for occurrence in entry.occurrences:
                    membership(owner, occurrence, int(symbol))
            from FamiliarTier import class_members
            alloc = owner._concept_allocator
            affected = {parent for occurrence in entry.occurrences
                        for kind, parent in alloc.parts.wholes(member(owner._closed_clause_store(), occurrence)[0])
                        if kind == SYMBOL and parent in alloc.raised}
            for parent in affected:
                members = class_members(owner, parent)
                if members:
                    owner.cover_members(parent, members)

    @staticmethod
    def _value(value):
        from Meaning import require_sentence_tensor
        message = 'an identity requires one finite working value'
        if not torch.is_tensor(value) or value.ndim != 1 or not value.is_floating_point():
            raise ValueError(message)
        require_sentence_tensor(torch.isfinite(value).all(), message)
        return MemoryStore._snapshot_tensor(value)

    def token_of(self, occurrence):
        if occurrence in self.entries:
            return occurrence
        name = self.names.get(occurrence)
        if name is not None:
            return name.token
        if isinstance(occurrence, int):
            candidates = [key for key, entry in self.entries.items() if occurrence in (entry.native, entry.symbol, entry.transient)]
            return candidates[0] if len(candidates) == 1 else None
        return next((key for key, entry in self.entries.items()
                     if any(event.occurrence == occurrence and event.role == 0
                            for timeline in entry.timelines for event in timeline.events)), None)

    def keep_access(self, reference, stream):
        """Mark an actual use at the kept close before another seat is opened."""
        key = self.token_of(reference)
        if key is not None:
            self.accesses.setdefault(key, {})[stream] = self.closes.get(stream, 0) + 1

    def _room(self, retain=()):
        if len(self.entries) >= self.capacity:
            protected = {self.token_of(reference) for reference in retain}
            latest = max(entry.when for entry in self.entries.values())
            def recency(key):
                uses = self.accesses.get(key, {})
                current = any(tick > self.closes.get(stream, 0) for stream, tick in uses.items())
                return current, max(uses.values(), default=-1), self.entries[key].when - latest
            oldest = min((key for key in self.entries if key not in protected), key=recency, default=None)
            if oldest is None:
                raise RuntimeError(f'MTM capacity {self.capacity} exhausted by pending definition operands')
            self._detach(oldest)

    def _support(self, support):
        import math
        if any(type(row) is not int or not 0 <= row < int(self.transient_ids[0])
               or not math.isfinite(float(weight)) or float(weight) < 0 for row, weight in support.items()):
            raise ValueError('candidate support requires nonnegative finite inventory evidence')
        return dict(sorted(((row, float(weight)) for row, weight in support.items() if weight > 0),
                           key=lambda item: (-item[1], item[0]))[:self.field_width])

    def open_candidate(self, key=None, *, order, when, value, support):
        value, support = self._value(value), self._support(support)
        if type(order) is not int or order < 0 or not support:
            raise ValueError('a candidate requires a witnessed order and support')
        expected = ('candidate', self.candidate_counter)
        if key is not None and key != expected:
            raise ValueError('candidate key must use the pool counter')
        self._room()
        self.candidate_counter += 1
        self.entries[expected] = Token((), None, 1, int(when), (Timeline(()),),
            transient=self._allocate_id(), pending=True, where=self._where(None), order=order,
            support=support, mass=sum(support.values()))
        return expected

    def match_candidate(self, order, value, *, value_order, support):
        from FamiliarTier import support_order
        owner = self._owner()
        value = self._value(value)
        # An unplaced member has no geometric direction yet. The same
        # weighted references still identify the same observed collection.
        def proportions(reading):
            mass = sum(reading.values())
            return {row: weight / mass for row, weight in reading.items()}
        wanted = proportions(support)
        for key, entry in self.entries.items():
            if (entry.order == order and entry.symbol is None
                    and 'promoted_percept' not in entry.refinement
                    and proportions(entry.support) == wanted):
                return key
        # Otherwise the same collection by parthood both ways: each holds the
        # other's size by at least the bar. A tie at the greatest identifies neither.
        from FamiliarTier import shared_part
        keys = [key for key, entry in self.entries.items() if entry.order == order
                and support_order(owner, entry.support, entry.order) == value_order
                and entry.symbol is None and 'promoted_percept' not in entry.refinement]
        if not keys:
            return None
        if self.match_part is None:
            raise ValueError('a candidate match by parthood requires conceptMatchPart')
        scored = [(shared_part(owner, value, self.value_of(key)), key) for key in keys]
        best = max(score for score, _ in scored)
        if best < self.match_part:
            return None
        keys = [key for score, key in scored if score == best]
        return keys[0] if len(keys) == 1 else None

    def update_candidate(self, key, *, when, value, support):
        entry = self.entries[key]
        if entry.order is None:
            raise ValueError('candidate update requires a candidate')
        self._value(value)
        support = self._support(support)
        if not support:
            raise ValueError('candidate update requires support')
        mass = sum(support.values())
        merged = dict(entry.support)
        for row, weight in support.items():
            merged[row] = merged.get(row, 0.) + weight
        self.entries[key] = replace(entry, count=entry.count+1, when=int(when),
            mass=entry.mass+mass, support=self._support(merged))
        return key

    def read_candidates(self, owner):
        """A differentiable, sparse read through the current member codes."""
        result = {}
        for key, entry in self.entries.items():
            if entry.order is not None:
                from FamiliarTier import centroid, support_order
                result[key] = centroid(owner, entry.support,
                    order=support_order(owner, entry.support, entry.order))
        return result

    def record_reading(self, key, stream, pair):
        """One two-lane witness per kept-close count, retained within the horizon."""
        entry = self.entries[key]
        count = self.closes.get(stream, 0)+1
        import math
        pair = tuple(float(x) for x in pair)
        if len(pair) != 2 or any(not math.isfinite(x) or x < 0 for x in pair):
            raise ValueError('candidate reading requires two finite nonnegative lanes')
        # Several focal rows can identify one candidate in the same field.
        # Retain both lanes independently; the last focal must not erase one.
        prior = next((item[2:] for item in entry.readings if item[:2] == (stream, count)), (0., 0.))
        pair = tuple(max(a, b) for a, b in zip(pair, prior))
        retained = tuple(item for item in entry.readings
            if item[:2] != (stream, count) and
            self.closes.get(item[0], 0)+1-item[1] <= self.horizon)
        readings = (*retained, (stream, count, *pair))
        self.entries[key] = replace(entry, readings=readings,
            count=len(readings) if entry.order is not None else entry.count)

    def promote_candidates(self, owner):
        from FamiliarTier import promote_candidates
        return promote_candidates(owner)

    def reading_of(self, occurrence):
        name = self.names.get(occurrence)
        return None if name is None else name.reading

    def read_member(self, address, concept=None, *, live=False):
        """Read an entry and its denoted concept; MTM owns neither value."""
        reference = getattr(self, '_owner', None)
        owner = None if reference is None else reference()
        if owner is None:
            raise ValueError('MTM reference read requires its STM/LTM owner')
        from MemberRead import read
        value = read(owner, address, concept)
        return value if live else self._value(value)

    def event_value(self, event, *, live=False):
        return self.read_member(event.occurrence, live=live)

    def member_references(self, reference, *, timeline=0):
        key = None if isinstance(reference, Token) else self.token_of(reference)
        if key is None and not isinstance(reference, Token):
            return ()
        entry = reference if isinstance(reference, Token) else self.entries[key]
        if not 0 <= timeline < len(entry.timelines):
            raise ValueError(f'identity {key!r} has no timeline {timeline}')
        concepts = entry.refinement.get('member_concepts', {})
        members = list(entry.refinement.get('members', ()))
        covered = {address for address, concept in members}
        members.extend((address, concepts.get(address, self.reading_of(address)))
                       for address in entry.occurrences if address not in covered)
        members.extend((event.occurrence, None) for event in entry.timelines[timeline].events
                       if event.role == 0 and event.before is not None)
        # A modal mention can alias this identity without stating its actual
        # value. Its event belongs to its branch, even when the same row also
        # serves as that mention. Old checkpoints retain the event addresses.
        actual = {event.occurrence for event in entry.events}
        alternative = set(entry.refinement.get('alternative_mentions', ()))
        alternative.update(event.occurrence for branch in entry.timelines[1:]
                           for event in branch.events if event.occurrence not in actual)
        if timeline == 0:
            members = [(address, concept) for address, concept in members if address not in alternative]
        members.extend((('sym', cid), cid) for cid in dict.fromkeys(
            cid for cid in (entry.native, entry.symbol) if cid is not None))
        return tuple(dict.fromkeys(members))

    def value_of(self, reference, *, timeline=0, live_candidate=False, references=None):
        """Compute the collection from its member references on every read."""
        token = None if isinstance(reference, Token) else self.token_of(reference)
        if token is None and not isinstance(reference, Token):
            return None
        entry = reference if isinstance(reference, Token) else self.entries[token]
        if entry.order is not None:
            owner = self._owner()
            from FamiliarTier import centroid
            from FamiliarTier import support_order
            value = centroid(owner, entry.support,
                order=support_order(owner, entry.support, entry.order))
            return value if live_candidate else self._value(value)
        members = self.member_references(entry if token is None else token, timeline=timeline)
        # A participation witness without forward operands records an event,
        # but does not replace its participant's state with the whole clause.
        events = [event for event in entry.timelines[timeline].events
                  if event.role == 0 and event.before is not None]
        if events:
            latest = events[-1]
            clock = entry.refinement.get('event_links', {}).get(latest.occurrence)
            eligible = {address for address, concept in members}
            later = () if clock is None or timeline != 0 else tuple((address, self.reading_of(address))
                for address in entry.occurrences if address in eligible
                if entry.refinement.get('mentions', {}).get(address, (None, -1))[1] > clock[1])
            members = ((latest.occurrence, None), *later)
        if references is not None and not events:
            members = tuple(dict.fromkeys((*references, *members)))
        if not members:
            # An identity introduced only under a modal alternative has no
            # actual assertion. Keep its address, but contribute no actual
            # value; reading its alternative still reads that branch normally.
            alternative = set(entry.refinement.get('alternative_mentions', ()))
            alternative.update(event.occurrence for branch in entry.timelines[1:]
                               for event in branch.events)
            if timeline == 0 and entry.occurrences and all(
                    address in alternative for address in entry.occurrences):
                return torch.zeros_like(self.read_member(entry.occurrences[0],
                    live=live_candidate))
            raise ValueError(f'identity {token!r} has no member references')
        values, percepts = [], {}
        for address, concept in members:
            ref = address if concept is None else concept
            if isinstance(ref, tuple) and ref[:1] == ('bp',):
                # Repeated occurrences still participate in the fold. A
                # native percept needs just one read in this collection.
                if ref not in percepts:
                    percepts[ref] = self.read_member(address, concept, live=live_candidate)
                values.append(percepts[ref])
            else:
                values.append(self.read_member(address, concept, live=live_candidate))
        if any(value.shape != values[0].shape for value in values):
            raise ValueError(f'identity {token!r} references have different widths')
        return torch.stack(values).amax(0)

    def record_link(self, reference, occurrence, stream, *, kind=None, order=None):
        """The member's path count is the count of kept closes, not world time."""
        key = self.token_of(reference)
        if key is None:
            raise ValueError('link count requires a retained collection')
        entry = self.entries[key]
        refinement = dict(entry.refinement)
        mentions = dict(refinement.get('mentions', {}))
        mentions[occurrence] = (stream, self.closes.get(stream, 0)+1)
        refinement['mentions'] = mentions
        if kind is not None:
            if refinement.get('member_kind', kind) != kind:
                raise ValueError('a collection cannot mix member kinds')
            refinement.setdefault('member_kind', kind)
        if order is not None:
            if refinement.get('member_order', order) != order:
                raise ValueError('a collection cannot mix member orders')
            refinement.setdefault('member_order', order)
        self.entries[key] = replace(entry, refinement=refinement)
        self.keep_access(key, stream)
        return key

    def alternative_mention(self, occurrence):
        """Retain an alias on an alternative without adding it to actuality."""
        key = self.token_of(occurrence)
        if key is None:
            raise ValueError('an alternative mention requires its retained identity')
        entry = self.entries[key]
        refinement = dict(entry.refinement)
        refinement['alternative_mentions'] = tuple(dict.fromkeys(
            (*refinement.get('alternative_mentions', ()), occurrence)))
        self.entries[key] = replace(entry, refinement=refinement)

    def in_window(self, reference, stream):
        key = self.token_of(reference)
        if key is None:
            return False
        mentions = self.entries[key].refinement.get('mentions', {})
        latest = max((count for member_stream, count in mentions.values()
                      if member_stream == stream), default=None)
        return latest is not None and self.closes.get(stream, 0)+1-latest <= self.horizon

    def open(self, occurrence, *, kind, when, value, reading=None, native=None, pending=None, where=None,
             transient=None, retain=()):
        value = self._value(value)
        previous = self.reading_of(occurrence)
        if previous is not None:
            reading = previous
        pending = kind is None if pending is None else pending
        if type(pending) is not bool or (pending and kind not in (None, NULL_CONCEPT)):
            raise ValueError('a pending identity has no resolved kind other than the null concept')
        if self.token_of(occurrence) != occurrence:
            self._detach(occurrence)
        if occurrence in self.entries:
            entry = self.entries[occurrence]
            self.entries[occurrence] = entry.with_actual(count=entry.count + 1,
                when=when,
                pending=entry.pending and pending, where=self._where(where, entry.where))
            self.names[occurrence] = Name(occurrence, reading)
            return occurrence
        self._room(retain)
        identity = self._allocate_id(transient)
        self.entries[occurrence] = Token((occurrence,), kind, 1, when, (Timeline(()),),
            native=native, pending=pending, transient=identity, where=self._where(where))
        self.names[occurrence] = Name(occurrence, reading)
        return occurrence

    def append_path(self, key, occurrence, *, kind, when, where, stream, order, concept=None):
        """Collections may share a member; a name still has one referent."""
        if key is None:
            key = ('collection', kind, occurrence, concept)
            if key not in self.entries:
                self._room()
                self.entries[key] = Token((), None, 0, when, (Timeline(()),),
                    transient=self._allocate_id(), where=self._where(where))
        entry = self.entries[key]
        members = entry.occurrences if occurrence in entry.occurrences else (*entry.occurrences, occurrence)
        self.entries[key] = replace(entry, occurrences=members, count=entry.count+1,
            when=when, where=self._where(where, entry.where))
        return self.record_link(key, occurrence, stream, kind=kind, order=order)

    def bind(self, antecedent, occurrence, *, kind, when, value=None, reading=None, where=None):
        token = self.token_of(antecedent)
        if token is None:
            # Losing track does not resurrect an evicted introduction.
            return self.open(occurrence, kind=kind, when=when, value=value, reading=reading, where=where)
        # Binding can move a retained occurrence to a new token. Its
        # observed reading belongs to the occurrence, including after a move.
        previous = self.reading_of(occurrence)
        if previous is not None:
            reading = previous
        if self.token_of(occurrence) != token:
            self._detach(occurrence)
        entry = self.entries[token]
        uses = entry.occurrences
        if occurrence not in uses:
            uses += (occurrence,)
        if value is not None:
            self._value(value)
        self.entries[token] = entry.with_actual(occurrences=uses,
            kind=kind if entry.kind is None else entry.kind,
            pending=entry.pending and kind in (None, NULL_CONCEPT),
            count=entry.count + 1, when=when, where=self._where(where, entry.where))
        self.names[occurrence] = Name(token, reading)
        if getattr(self, 'objects', None) is not None and self.objects.streams > 0:
            cid = int(kind) if isinstance(kind, int) and 0 <= kind != NULL_CONCEPT else -1
            m0_ref = (int(occurrence[2]) if isinstance(occurrence, tuple) and len(occurrence) == 3
                      and isinstance(occurrence[2], int) else -1)
            vec = (value if torch.is_tensor(value) and value.ndim == 1
                   and value.shape[-1] == self.objects.width and self.objects.width > 0 else None)
            if vec is not None or cid >= 0 or m0_ref >= 0:
                access = self.accesses.get(token)
                stream_key = next(reversed(access), None) if access else None
                stream = 0 if stream_key is None else max(0, min(self.objects.streams - 1, int(stream_key)))
                when_int = (int(when.reshape(-1)[0]) if torch.is_tensor(when) and when.numel()
                            else (0 if when is None else int(when)))
                obj_hint = entry.symbol if entry.symbol is not None else entry.transient
                seed_concepts = ()
                if obj_hint is not None:
                    hits = (self.objects.valid[stream] & (self.objects.object_ids[stream] == int(obj_hint)))
                    if not bool(hits.any()) and isinstance(entry.kind, int) and 0 <= entry.kind != NULL_CONCEPT:
                        seed_concepts = (int(entry.kind),) if cid < 0 else (int(entry.kind), cid)
                concepts_arg = seed_concepts if seed_concepts else (() if cid < 0 else (cid,))
                self.objects.bind(
                    stream, vec, concepts=concepts_arg, m0_ref=m0_ref,
                    when=when_int, object_id=obj_hint)
        return token

    def alternative(self, token, *, when, before=None):
        """Continue a reference path from the actual prefix, without a value copy."""
        key = self.token_of(token)
        if key is None:
            raise ValueError('an alternative requires a retained identity')
        entry = self.entries[key]
        if len(entry.timelines) == 1:
            self.entries[key] = replace(entry, when=when,
                timelines=(*entry.timelines, Timeline(entry.events)))
        return len(self.entries[key].timelines)-1



    def event(self, token, occurrence, *, verb, role, when, before=None, basis=None,
              modifiers=(), timeline=0, case_value=None, verb_meaning=None):
        key = self.token_of(token)
        if key is None or role not in (0, 2) or type(verb) is not int or verb <= 0:
            raise ValueError('an event requires a retained identity, verb and participant role')
        entry = self.entries[key]
        if type(timeline) is not int or not 0 <= timeline < len(entry.timelines):
            raise ValueError('an event requires a retained timeline')
        old = entry.timelines[timeline]
        if case_value is not None and (self._value(case_value).shape != self.value_of(key).shape or
                                     bool(((case_value < 0) | (case_value > 1)).any())):
            raise ValueError('an event case test requires its native content shape and chart')
        event = Event(occurrence, verb, role, when,
            None if before is None else self._value(before),
            self._value(basis) if torch.is_tensor(basis) else basis,
            modifiers=tuple(self._value(value) for value in modifiers),
            case_value=None if case_value is None else self._value(case_value),
            verb_meaning=None if verb_meaning is None else self._value(verb_meaning))
        previous = next((item for item in old.events
                         if (item.occurrence, item.role) == (occurrence, role)), None)
        if previous is not None:
            event = replace(event, taught=previous.taught, modal_taught=previous.modal_taught)
            events = tuple(event if item is previous else item for item in old.events)
        else:
            events = (*old.events, event)
        refinement = dict(entry.refinement)
        stream = next(reversed(self.accesses.get(key, {})), None)
        links = dict(refinement.get('event_links', {}))
        links[occurrence] = (stream, self.closes.get(stream, 0)+1)
        refinement['event_links'] = links
        self.entries[key] = replace(entry, when=when, refinement=refinement, timelines=tuple(
            Timeline(events if index == timeline else item.events)
            for index, item in enumerate(entry.timelines)))

    def _detach(self, occurrence):
        """Detach a mention; an event with this address has its own owner."""
        if occurrence in self.entries and (self.entries[occurrence].order is not None or occurrence[:1] == ('collection',)):
            self._release_id(self.entries.pop(occurrence))
            self.accesses.pop(occurrence, None)
            return
        name = self.names.pop(occurrence, None)
        if name is not None:
            token, entry = name.token, self.entries[name.token]
            if token == occurrence:
                self._release_id(entry)
                del self.entries[token]
                self.accesses.pop(token, None)
                self.names = {address: name for address, name in self.names.items() if name.token != token}
            else:
                refinement = dict(entry.refinement)
                if 'alternative_mentions' in refinement:
                    refinement['alternative_mentions'] = tuple(member for member in
                        refinement['alternative_mentions'] if member != occurrence)
                self.entries[token] = replace(entry, occurrences=tuple(
                    address for address in entry.occurrences if address != occurrence), refinement=refinement)
    def forget(self, occurrence):
        self._detach(occurrence)
        # One event can witness a subject and an object in different identities.
        for token, entry in tuple(self.entries.items()):
            uses = tuple(member for member in entry.occurrences if member != occurrence)
            if token[:1] == ('collection',) and not uses:
                self._release_id(entry)
                self.entries.pop(token)
                self.accesses.pop(token, None)
                continue
            refinement = dict(entry.refinement)
            refinement['members'] = tuple(member for member in refinement.get('members', ()) if member[0] != occurrence)
            if 'alternative_mentions' in refinement:
                refinement['alternative_mentions'] = tuple(member for member in
                    refinement['alternative_mentions'] if member != occurrence)
            for name in ('mentions', 'event_links', 'member_concepts'):
                if name in refinement:
                    refinement[name] = {key: value for key, value in refinement[name].items() if key != occurrence}
            self.entries[token] = replace(entry, occurrences=uses, refinement=refinement, timelines=tuple(
                Timeline(tuple(event for event in timeline.events if event.occurrence != occurrence))
                for timeline in entry.timelines))
        self.evict_retrieved(occurrence)

    def merge(self, token, into, *, when):
        """Join a pending object without moving the antecedent's existing uses."""
        source, target = self.token_of(token), self.token_of(into)
        if source is None or target is None:
            raise ValueError('MTM merge requires two retained tokens')
        if source == target:
            return target
        previous, antecedent = self.entries[source], self.entries[target]
        for field in ('member_kind', 'member_order'):
            left, right = previous.refinement.get(field), antecedent.refinement.get(field)
            if left is not None and right is not None and left != right:
                raise ValueError(f'a merge cannot mix collection kinds or orders: {field} {left!r} != {right!r}')
        if previous.refinement.get('member_kind') in ('state', 'event', 'percept'):
            from ConceptualMatch import match
            left, right = self.value_of(source), self.value_of(target)
            covered, covers = match(left, right)
            if not bool((covered == 1) | (covers == 1)):
                raise ValueError('a merge requires containment between its collections')
        mentions = {**previous.refinement.get('mentions', {}), **antecedent.refinement.get('mentions', {})}
        members = tuple(dict.fromkeys((*antecedent.occurrences, *previous.occurrences)))
        members = tuple(sorted(members, key=lambda member: mentions.get(member, (None, -1))[1]))
        self.entries[target] = antecedent.with_actual(
            occurrences=members,
            count=antecedent.count + previous.count, when=when,
            kind=previous.kind if antecedent.kind is None else antecedent.kind,
            pending=antecedent.pending and previous.pending,
            events=antecedent.events + tuple(event for event in previous.events
                if not any((other.occurrence, other.role) == (event.occurrence, event.role)
                           for other in antecedent.events)))
        self.entries[target] = replace(self.entries[target], timelines=(
            *self.entries[target].timelines, *previous.timelines[1:]))
        for occurrence, name in tuple(self.names.items()):
            if name.token == source:
                self.names[occurrence] = replace(name, token=target)
        refinement = dict(self.entries[target].refinement)
        refinement['mentions'] = {**previous.refinement.get('mentions', {}),
                                  **refinement.get('mentions', {})}
        refinement['members'] = tuple(dict.fromkeys((*previous.refinement.get('members', ()), *refinement.get('members', ()))))
        if 'alternative_mentions' in previous.refinement or 'alternative_mentions' in refinement:
            refinement['alternative_mentions'] = tuple(dict.fromkeys((
                *previous.refinement.get('alternative_mentions', ()), *refinement.get('alternative_mentions', ()))))
        for field in ('member_concepts', 'event_links'):
            refinement[field] = {**previous.refinement.get(field, {}), **refinement.get(field, {})}
        self.entries[target] = replace(self.entries[target], refinement=refinement)
        for stream, count in self.accesses.pop(source, {}).items():
            retained = self.accesses.setdefault(target, {})
            retained[stream] = max(count, retained.get(stream, 0))
        self._release_id(previous)
        del self.entries[source]
        return target

    def close(self, store, *, stream=None, references=()):
        """Advance once after a kept sentence; staging and reads never call this."""
        self.pending_step += 1
        self.pending={key:value for key,value in self.pending.items()
            if self.pending_step-value[0] <= self.horizon}
        count = self.closes.get(stream, 0) + 1
        self.closes[stream] = count
        for key, entry in self.entries.items():
            if entry.order is None:
                self.accesses.setdefault(key, {stream: count})
        for reference in references:
            key = self.token_of(reference)
            if key is not None:
                self.accesses.setdefault(key, {})[stream] = count
                entry = self.entries[key]
                if entry.order is None and reference in self.names:
                    refinement = dict(entry.refinement)
                    mentions = {address: seen for address, seen in refinement.get('mentions', {}).items()
                                if self.closes.get(seen[0], 0)-seen[1] <= self.horizon}
                    mentions.setdefault(reference, (stream, count))
                    refinement['mentions'] = mentions
                    self.entries[key] = replace(entry, refinement=refinement)
        for key, accesses in tuple(self.accesses.items()):
            if stream in accesses and count - accesses[stream] > self.horizon:
                del accesses[stream]
                if not accesses:
                    self._detach(key)
        for key, entry in tuple(self.entries.items()):
            readings = tuple(item for item in entry.readings
                if self.closes.get(item[0], 0)-item[1] <= self.horizon)
            if readings != entry.readings:
                self.entries[key] = replace(entry, readings=readings,
                    count=len(readings) if entry.order is not None else entry.count)
        rel = self.__dict__['_cache'].parts
        for cache_key in [k for k, rec in rel._retrieved_meta.items()
                          if k[0] == stream and count - rec[2] > self.horizon]:
            left, right, _ = rel._retrieved_meta.pop(cache_key)
            _cache_dec_link(self, left, right, LINK_RETRIEVED)

        self._close_staged_ideas(store)

    def state(self):
        """Checkpoint only committed values; export owns every tensor copy."""
        def snapshot(value):
            return self._snapshot_tensor(value, cpu=True) if torch.is_tensor(value) else value
        def event_state(event):
            return (event.occurrence, event.verb, event.role, event.when,
                snapshot(event.before), snapshot(event.basis), event.taught,
                tuple(map(snapshot, event.modifiers)), event.modal_taught,
                snapshot(event.case_value), snapshot(event.verb_meaning))
        staged = self.__dict__.get('_staged_ideas')
        staged_state = {} if staged is None else {'staged_ideas': staged.snapshot()}
        return dict(version=14 if staged_state else 13, **staged_state, pending=copy.deepcopy(self.pending), pending_step=self.pending_step, candidate_counter=self.candidate_counter, field_width=self.field_width,
            transient_ids=snapshot(self.transient_ids), transient_used=snapshot(self.transient_used),
            closes=tuple(self.closes.items()),
            accesses=tuple((key, tuple(value.items())) for key, value in self.accesses.items()),
            entries=tuple(dict(key=key, occurrences=entry.occurrences,
            kind=entry.kind, count=entry.count, when=entry.when,
            native=entry.native, pending=entry.pending, symbol=entry.symbol, transient=entry.transient, where=snapshot(entry.where),
            order=entry.order, support=dict(entry.support), mass=entry.mass,
            readings=entry.readings, refinement=copy.deepcopy(entry.refinement),
            timelines=tuple(tuple(map(event_state, timeline.events))
                            for timeline in entry.timelines)) for key, entry in self.entries.items()),
            names=tuple((mention, name.token, name.reading) for mention, name in self.names.items()),
            sightings=tuple((key, tuple(readings)) for key, readings in self.sightings.items()),
            word_pool=None if getattr(self, 'word_pool', None) is None else dict(
                threshold=self.word_pool.threshold,
                tensors={name: snapshot(value) for name, value in self.word_pool.state_dict().items()}),
            word_ties=None if getattr(self, 'word_ties', None) is None else self.word_ties.state())

    def sight(self, key, reading):
        """Record one reading of a form not yet nominated; the number of
        distinct readings of it."""
        readings = self.sightings.setdefault(key, set())
        readings.add(reading)
        return len(readings)

    def restore(self, state, *, device=None):
        """Validate a complete pool before replacing its current context."""
        held_pool = None if state is None else state.get('word_pool')
        if held_pool is None:
            self.__dict__.pop('word_pool', None)
        else:
            from WordConceptPool import WordConceptPool
            tensors = held_pool['tensors']
            self.word_pool = WordConceptPool(len(tensors['words']), tensors['symbols'],
                                             threshold=held_pool['threshold'])
            self.word_pool.load_state_dict(tensors)
            self.word_pool.to(device=device)
        self.sightings = {} if state is None else {
            key: set(readings) for key, readings in state.get('sightings', ())}
        held = None if state is None else state.get('word_ties')
        if held is None:
            self.__dict__.pop('word_ties', None)
        else:
            from WordTies import WordTies
            self.word_ties = WordTies.restored(held)
        if state is None:
            self.__dict__.pop('_staged_ideas', None)
            self._remembered_buffer = None
            self.entries, self.names, self.pending = {}, {}, {}
            self.pending_step = 0
            self.closes, self.accesses = {}, {}
            self.transient_used.zero_()
            self.candidate_counter = 0
            self.clear_retrieved()
            return
        if not isinstance(state, dict) or state.get('version') not in (8, 9, 10, 11, 12, 13, 14):
            raise ValueError('unsupported MTM transient pool version')
        counter = state.get('candidate_counter', 0)
        if type(counter) is not int or counter < 0 or state.get('field_width', self.field_width) != self.field_width:
            raise ValueError('candidate checkpoint disagrees with construction')
        ids, used = state.get('transient_ids'), state.get('transient_used')
        if (not torch.is_tensor(ids) or ids.dtype != torch.long or not torch.equal(ids.cpu(), self.transient_ids)
                or not torch.is_tensor(used) or used.dtype != torch.bool or used.shape != self.transient_used.shape):
            raise ValueError('identity transient pool disagrees with construction')
        if state['version'] >= 6 and 'documents' in state:
            raise ValueError('identity checkpoint contains retired document provenance')
        def address(value):
            return (isinstance(value, tuple) and len(value) == 3 and value[0] == 'ltm'
                    and isinstance(value[1], str) and type(value[2]) is int)
        def percept(value):
            return (state['version'] >= 13 and isinstance(value, tuple) and len(value) == 2
                    and value[0] == 'bp' and type(value[1]) is int and value[1] >= 0)
        def occurrence(value):
            return address(value) or percept(value)
        def symbol(value):
            return value is None or type(value) is int and value > 0
        def sentence(value):
            return address(value) or (isinstance(value, tuple) and len(value) == 2
                and value[0] == 'sym' and type(value[1]) is int and value[1] > 0)
        if not all(isinstance(state.get(field), (tuple, list)) for field in ('entries', 'names')):
            raise ValueError('identity checkpoint requires entries and names')
        entries, names = {}, {}
        for record in state['entries']:
            required = ('timelines',) if state['version'] >= 5 else ('value', 'events')
            if not isinstance(record, dict) or not set(('key', 'occurrences', 'kind', 'count',
                    'when', 'native', *required)) <= record.keys():
                raise ValueError('incomplete identity checkpoint entry')
            key, uses = record['key'], tuple(record['occurrences'])
            collection = (isinstance(key, tuple) and len(key) in (3, 4) and key[0] == 'collection'
                          and (sentence(key[2]) or percept(key[2])))
            candidate = (isinstance(key, tuple) and len(key) == 2 and key[0] == 'candidate'
                         and type(key[1]) is int and 0 <= key[1] < counter)
            if (key in entries or (candidate and uses) or (not candidate and
                    (not (occurrence(key) or collection)
                     or not all((sentence(use) or percept(use)) if collection else occurrence(use) for use in uses)
                     or (not collection and key not in uses)
                     or len(set(uses)) != len(uses)))):
                raise ValueError('invalid identity checkpoint membership')
            order, support = record.get('order'), self._support(record.get('support', {}))
            if (candidate and (type(order) is not int or order < 0 or not support)
                    or not candidate and (order is not None or support)
                    or len(support) != len(record.get('support', {}))):
                raise ValueError('invalid candidate checkpoint support')
            if (not symbol(record['kind']) or not symbol(record['native']) or
                    type(record['count']) is not int or record['count'] < len(uses) or
                    type(record['when']) is not int):
                raise ValueError('invalid identity checkpoint metadata')
            pending = record['kind'] is None if state['version'] == 1 else record.get('pending')
            if type(pending) is not bool or (pending and record['kind'] not in (None, NULL_CONCEPT)):
                raise ValueError('invalid identity checkpoint pending state')
            saved = record['timelines'] if state['version'] >= 5 else ((record['events'], record['value']),)
            if not isinstance(saved, (tuple, list)) or not saved:
                raise ValueError('identity checkpoint requires an actual timeline')
            timelines = []
            for timeline in saved:
                if state['version'] < 12:
                    if not isinstance(timeline, (tuple, list)) or len(timeline) != 2:
                        raise ValueError('invalid identity checkpoint timeline')
                    history, _retired_value = timeline
                    history = tuple((*event[:7], *event[8:]) for event in history)
                else:
                    history = timeline
                if not isinstance(history, (tuple, list)) or any(
                        not isinstance(event, (tuple, list)) or len(event) not in (10, 11) for event in history):
                    raise ValueError('invalid identity checkpoint event')
                events = tuple(Event(*event) for event in history)
                for event in events:
                    if event.case_value is not None and bool(((event.case_value < 0) | (event.case_value > 1)).any()):
                        raise ValueError('invalid identity event case test')
                    if (type(event.taught) is not bool or type(event.modal_taught) is not bool
                            or not isinstance(event.modifiers, (tuple, list))
                            or (event.basis is not None and not torch.is_tensor(event.basis)
                                and (type(event.basis) is not int or event.basis < -1))):
                        raise ValueError('invalid identity event basis or teacher metadata')
                    snapshots = [value for value in (event.before, event.case_value, event.verb_meaning,
                                 *event.modifiers) if value is not None]
                    if snapshots and any(self._value(value).shape != snapshots[0].shape for value in snapshots):
                        raise ValueError('invalid identity event snapshot')
                def move(value):
                    value = self._value(value)
                    return value if device is None else value.to(device)
                events = tuple(replace(event,
                    before=None if event.before is None else move(event.before),
                    case_value=None if event.case_value is None else move(event.case_value),
                    verb_meaning=None if event.verb_meaning is None else move(event.verb_meaning),
                    modifiers=tuple(move(item) for item in event.modifiers),
                    basis=move(event.basis) if torch.is_tensor(event.basis) else event.basis)
                    for event in events)
                if (any(not sentence(event.occurrence) or event.role not in (0, 2) or
                        type(event.verb) is not int or event.verb <= 0 or type(event.when) is not int
                        for event in events) or len({(event.occurrence, event.role) for event in events}) != len(events)):
                    raise ValueError('invalid identity checkpoint event')
                timelines.append(Timeline(events))
            refinement = record.get('refinement', {})
            if not isinstance(refinement, dict):
                raise ValueError('invalid identity checkpoint refinement')
            if any(member not in uses for member in refinement.get('alternative_mentions', ())):
                raise ValueError('invalid identity checkpoint alternative mention')
            if percept(key) and (refinement.get('promoted_percept') != key[1]
                                or record.get('transient') is not None):
                raise ValueError('a retained basic percept requires its native reference, not a transient identity')
            for member in refinement.get('members', ()):
                if (not isinstance(member, (tuple, list)) or len(member) != 2 or member[0] not in uses
                        or not (symbol(member[1]) or isinstance(member[1], tuple) and len(member[1]) == 2
                            and member[1][0] == 'bp' and type(member[1][1]) is int and member[1][1] >= 0)):
                    raise ValueError('invalid identity checkpoint member reference')
            entries[key] = Token(uses, record['kind'], record['count'], record['when'],
                                 tuple(timelines), record['native'], pending, record.get('symbol'),
                                 record.get('transient'), self._where(record.get('where')),
                                 order, support, float(record.get('mass', 0.)),
                                 tuple(record.get('readings', ())), copy.deepcopy(record.get('refinement', {})))
            if not symbol(record.get('symbol')):
                raise ValueError('invalid identity checkpoint promoted symbol')
        for mention, token, reading in state['names']:
            if (not occurrence(mention) or not occurrence(token)
                    or not symbol(reading) or mention in names or token not in entries
                    or mention not in entries[token].occurrences):
                raise ValueError('invalid identity checkpoint name')
            names[mention] = Name(token, reading)
        if (len(entries) > self.capacity or len(names) != sum(len(entry.occurrences)
                for key, entry in entries.items() if key[:1] != ('collection',))):
            raise ValueError('identity checkpoint exceeds capacity or omits a name')
        clocks, accesses = {}, {}
        if state['version'] >= 3:
            try:
                clocks = dict(state['closes'])
                accesses = {key: dict(value) for key, value in state['accesses']}
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError('invalid identity checkpoint expiry metadata') from error
            if (any((stream is not None and (type(stream) is not int or stream < 0)) or
                    type(clock) is not int or clock < 0 for stream, clock in clocks.items())
                    or any(key not in entries or not value or any(
                        (stream is not None and (type(stream) is not int or stream < 0)) or
                        type(clock) is not int or not 0 <= clock <= clocks.get(stream, 0)+1
                        for stream, clock in value.items()) for key, value in accesses.items())):
                raise ValueError('invalid identity checkpoint expiry metadata')
        claimed = [entry.transient for entry in entries.values() if entry.symbol is None
                   and 'promoted_percept' not in entry.refinement]
        if (any(type(identity) is not int or identity not in self.transient_ids.tolist() for identity in claimed)
                or len(claimed) != len(set(claimed))
                or any(entry.transient is not None for entry in entries.values() if entry.symbol is not None)
                or not torch.equal(used.cpu(), torch.tensor([int(identity) in claimed for identity in self.transient_ids], device='cpu'))):
            raise ValueError('identity checkpoint transient assignments are inconsistent')
        staged = (StagedIdeas.restored(state.get('staged_ideas'), self.__dict__.get('_owner'), device)
                  if state['version'] == 14 else None)
        object.__setattr__(self, '_staged_ideas', staged)
        self.transient_used.copy_(used.cpu())
        self.clear_retrieved()
        self.entries, self.names = entries, names
        self.pending = copy.deepcopy(state.get('pending', {}))
        self.pending_step = int(state.get('pending_step', 0))
        self.closes, self.accesses = clocks, accesses
        self.candidate_counter = counter
        self.migration_report = dict(source=state['version'], target=12,
            dropped_values=sum(len(record['timelines']) for record in state['entries']) if state['version'] < 12 else 0,
            dropped_event_after=sum(len(timeline[0]) for record in state['entries'] for timeline in record['timelines']) if state['version'] < 12 else 0)

    @torch.no_grad()
    def demote_check(self, sparse_layers=(), *, min_abs_weight: float = 1e-3):
        """Run dormant sparse-entry demotion across ``sparse_layers`` that support it."""
        removed = {}
        for idx, layer in enumerate(sparse_layers):
            demote = getattr(layer, 'demote_rows', None)
            if callable(demote):
                removed[idx] = int(demote(min_abs_weight=min_abs_weight))
        return removed

    @torch.no_grad()
    def pack_free_transient_ids(self, device=None):
        """Pack unused transient MTM identities to the front, padded with ``-1``."""
        avail = ~self.transient_used
        order = avail.long().argsort(descending=True, stable=True)
        packed = torch.where(
            avail.index_select(0, order),
            self.transient_ids.index_select(0, order),
            -1,
        )
        n_free = avail.sum() if torch.compiler.is_compiling() else int(avail.sum().item())
        if device is not None:
            packed = packed.to(device=device)
        return packed, n_free

    def trial_overlay(self):
        """Create a trial-local dynamic ``M0`` identity overlay without mutating MTM."""
        return MTMTrialOverlay(self)


class MTMTrialOverlay:
    """Mid-sentence dynamic ``M0`` identity overlay for explore/exploit branches.

    Sentence composition explores and forks identity bindings (``bind()``) and
    dynamic ``M0`` definitions without mutating MTM mid-sentence; closing commits
    resolved trial updates into :class:`MediumTermMemory` once.
    """

    def __init__(self, mtm: MediumTermMemory):
        self.mtm = mtm
        self.identities: dict[int, dict] = {}
        self.bindings: list[tuple[int, object]] = []

    def bind(self, identity: int, value=None, *, kind=None, when: int = 0, occurrence=None):
        """Record a trial-local dynamic ``M0`` value/binding for ``identity``."""
        key = int(identity)
        record = dict(self.identities.get(key) or {})
        if value is not None:
            record['value'] = value.detach().clone() if torch.is_tensor(value) else value
        if kind is not None:
            record['kind'] = kind
        record['when'] = int(when)
        if occurrence is not None:
            record['occurrence'] = occurrence
            self.bindings.append((key, occurrence))
        self.identities[key] = record
        return record

    def lookup(self, identity: int):
        """Return trial-local definition first, falling back to MTM's cached entry."""
        key = int(identity)
        if key in self.identities:
            return self.identities[key]
        for occ_key, entry in self.mtm.entries.items():
            if entry.symbol == key or entry.transient == key:
                return dict(key=occ_key, entry=entry, kind=entry.kind, when=entry.when)
        return None

    def fork(self) -> 'MTMTrialOverlay':
        """Return an independent trial overlay for a departing explore/exploit fork."""
        child = MTMTrialOverlay(self.mtm)
        child.identities = {
            k: {fk: (fv.clone() if torch.is_tensor(fv) else fv) for fk, fv in rec.items()}
            for k, rec in self.identities.items()
        }
        child.bindings = list(self.bindings)
        return child

    def commit(self, mtm: MediumTermMemory | None = None, *, when: int | None = None) -> int:
        """Commit dynamic trial identity updates into ``mtm`` at sentence close."""
        target = self.mtm if mtm is None else mtm
        committed = 0
        for occ_key, entry in list(target.entries.items()):
            ident = entry.symbol if entry.symbol is not None else entry.transient
            if ident is None or int(ident) not in self.identities:
                continue
            rec = self.identities[int(ident)]
            updated = entry.with_actual(
                kind=rec.get('kind', entry.kind) if rec.get('kind') is not None else entry.kind,
                when=entry.when if when is None else int(when),
            )
            target.entries[occ_key] = updated
            committed += 1
        return committed


class LTM0(Memory, Memory.Ideas):
    memory_tier = 'ltm'
    """One immutable signed claim, typed referent and flat extension per row,
    named by a count and stamped with the present."""
    address_domain='name-v1'

    @property
    def m0(self):
        return self

    @property
    def m1(self):
        return self.parts

    def __init__(self,nDim,capacity=1024,content_width=None,*,percept_width=None,
                 relation_capacity=8192,read_capacity=None,episodic_concepts=0):
        super().__init__(nDim,capacity,content_width=content_width,
            percept_width=nDim if percept_width is None else percept_width,
            relation_capacity=relation_capacity,read_capacity=read_capacity,
            episodic_concepts=episodic_concepts)
        if self.when_start is None:
            raise ValueError('LTM0 requires the native percept time band')
        self._writes_deferred = False
        self._pending_writes = None
        self.parts._ltm_write_owner = weakref.ref(self)

    @property
    def writes_deferred(self):
        return bool(self.__dict__.get('_writes_deferred', False))

    @property
    def pending_writes(self):
        pending = self.__dict__.get('_pending_writes')
        return () if not pending else tuple(pending)

    def _defer_ltm0_op(self, op, *args, **kwargs):
        if not self.__dict__.get('_writes_deferred', False):
            return False
        self.queue_write('ltm0', op, *args, **kwargs)
        return True

    def defer_writes(self, enabled=True):
        flag = bool(enabled)
        self._writes_deferred = flag
        parts = self.__dict__.get('parts')
        if parts is not None:
            parts._writes_deferred = flag
            parts._ltm_write_owner = weakref.ref(self)

    def queue_write(self, target, op, *args, **kwargs):
        pending = self.__dict__.get('_pending_writes')
        if pending is None:
            pending = self._pending_writes = []
        pending.append(
            LTMWriteRecord(target, op, _detach_ltm_arg(args), _detach_ltm_arg(kwargs))
        )

    @contextmanager
    def read_only_sentence(self):
        """Hold LTM read-only during sentence processing; queued writes flush at Reset()."""
        previous = self.writes_deferred
        self.defer_writes(True)
        try:
            yield self
        finally:
            self.defer_writes(previous)

    @torch.no_grad()
    def flush_pending_writes(self):
        """Apply all deferred LTM modifications at sentence reset / document boundary."""
        pending = self.__dict__.get('_pending_writes')
        if not pending:
            self._pending_writes = None
            return 0
        records = list(pending)
        self._pending_writes = None
        previous = self.writes_deferred
        self.defer_writes(False)
        try:
            import MemoryActivity
            last_retained = None
            for rec in records:
                if rec.target == 'ltm0':
                    res = getattr(self, rec.op)(*rec.args, **rec.kwargs)
                    if rec.op in ('retain_idea_batch', 'retain_ideas') and res is not None:
                        last_retained = res
                elif rec.target == 'ltm1':
                    getattr(self.parts, rec.op)(*rec.args, **rec.kwargs)
                elif rec.target == 'activity':
                    is_parts = rec.kwargs.get('is_parts', False)
                    store = self.parts if is_parts else self
                    if rec.op == 'apply_effects':
                        counts = rec.args[0]
                        MemoryActivity._apply_store_effects(store, counts)
                    elif rec.op == 'decay':
                        MemoryActivity.decay(store, rec.args[0])
                    elif rec.op == 'written_complete':
                        rows_arg = rec.args[0]
                        if not is_parts and len(rows_arg) == 0 and last_retained is not None:
                            rows_arg = last_retained
                            last_retained = None
                        MemoryActivity.written_complete(store, rows_arg)
                else:
                    raise ValueError(f'unknown LTM write target {rec.target!r}')
        finally:
            self.defer_writes(previous)
        return len(records)

    @torch.no_grad()
    def _write_point(self,row,point):
        from RowTime import name_row,present_stamp,write_time
        self.slots[row].copy_(point)
        write_time(self,row,present_stamp(self))
        self._write_name(row, name_row(self))

    def retain_ideas(self, source, rows, names, referents):
        """Copy STM rows as they stand, including their time and graded evidence."""
        return self.retain_idea_batch([(source, rows, names, referents)])

    @torch.no_grad()
    def retain_idea_batch(self, selections, *, written=False):
        """Publish one contiguous block for the retained occurrences of every stream,
        and return its rows. ``written``: the rows are new writes of this
        store, so they start at the default activity, as an appended idea
        does. The caller offers the rows to consolidation
        (``MemoryActivity.written_complete``) once their relations are
        written too."""
        if self._defer_ltm0_op('retain_idea_batch', selections, written=written):
            return range(0)
        selections = [entry for entry in selections if entry[1].numel()]
        if not selections:
            return range(0)
        first = len(self)
        end = first + sum(rows.numel() for _, rows, _, _ in selections)
        if end > self.capacity:
            raise OverflowError('LTM0 construction capacity exhausted')
        names = torch.cat([names for _, _, names, _ in selections])
        referents = torch.cat([refs for _, _, _, refs in selections])
        for column in ('slots', 'trust', 'activity', 'order', 'episodic_concepts', 'episodic_values'):
            values = [getattr(source, column).index_select(0, rows) for source, rows, _, _ in selections]
            getattr(self, column)[first:end].copy_(torch.cat(values))
        self.referent[first:end].copy_(referents)
        self.row_names[first:end].copy_(names)
        new_issued = max(self._names_issued_value(), int(names.amax().item()))
        self.names_issued.clamp_min_(new_issued)
        self._record_names_issued(new_issued)
        if written:
            self.activity[first:end] = self.activity_config.default
        self._write_count(end)
        self.__dict__.pop('_trust_host_cache', None)
        self.__dict__.pop('_activity_host_cache', None)
        return range(first, end)

    @torch.no_grad()
    def keep_transitions(self, stream, before):
        """Link each idea kept since ``before`` (the row names held then), in
        the order kept, to the idea kept before it in ``stream``: "this
        followed that" (``architecture.ideaTransitions``). The link is a
        relation of this store over two of its rows. The last idea of each
        stream is held across sentences and batches until the stream's hard
        reset (``end_transitions``) or until that idea is forgotten."""
        if self._defer_ltm0_op('keep_transitions', stream, before):
            return
        names = self.row_names[:len(self)]
        kept = names[~torch.isin(names, before.to(names))].tolist()
        if not kept:
            return
        last = self.__dict__.setdefault('_transitions_last', _StreamClockTensorMap())
        previous = last.get(stream)
        if previous is not None and self.location(('ltm', self.address_domain, previous)) is None:
            previous = None
        for name in kept:
            if previous is not None and previous != name:
                self.parts.add_transition(previous, name)
            previous = name
        last[stream] = previous

    def end_transitions(self, stream=None):
        """Begin a new chain in ``stream``, or in every stream when None."""
        for key in ('_transitions_last', '_percept_openings'):
            last = self.__dict__.get(key)
            if last:
                if stream is None:
                    last.clear()
                else:
                    last.pop(stream, None)

    def _idea_description(self, index, reference):
        value = super()._idea_description(index, reference)
        owner = self.owner()
        return value if owner is None else owner.mtm.pending_meaning(self.occurrence_of(index), value)

    def closing_metadata(self, indices):
        """Read the selected roots' native references and signed trust once per batch."""
        unique = list(dict.fromkeys(i for i in indices if isinstance(i, int)))
        if not unique:
            return {}
        seats = self.referent.new_tensor(unique)
        references = self.referent.index_select(0, seats).tolist()
        weights = self.trust.index_select(0, seats).tolist()
        return {i: (self._decode_referent(*reference), weight)
                for i, reference, weight in zip(unique, references, weights, strict=True)}

    def validate_checkpoint(self, state, prefix):
        """A checkpoint of rows named by their time, kept before rows were
        named by a count, is refused."""
        version=int(state.get(prefix+'truth_schema',-1))
        if version != int(self.truth_schema):
            raise ValueError('LTM0 checkpoint layout of before the one clock is refused')
        if state[prefix+'slots'].shape != self.slots.shape:
            raise ValueError('LTM0 checkpoint capacity/width differs from construction')
        self.validate_referents(state, prefix, state[prefix+'row_names'])

    def prepare_checkpoint(self,state,prefix):
        import warnings
        self.validate_checkpoint(state,prefix)
        allowed={*self.columns,*self.auxiliary}
        for key in tuple(state):
            if key.startswith(prefix) and key[len(prefix):] not in allowed:
                state.pop(key)
                warnings.warn('LTM0 checkpoint: dropped retired field or cache '+key[len(prefix):])
        if prefix + 'order' not in state:
            state[prefix + 'order'] = torch.full_like(self.order, -1)
        for name in self.columns:
            value,target=state.get(prefix+name),getattr(self,name)
            if value is None or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError('LTM0 checkpoint column differs from construction: '+name)
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                raise ValueError('nonfinite idea checkpoint column: '+name)
        if bool((state[prefix+'trust'].abs()>1).any()) or bool(((state[prefix+'activity']<0)|(state[prefix+'activity']>1)).any()):
            raise ValueError('invalid idea trust or activity')
    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        self.prepare_checkpoint(state,prefix)
        super()._load_from_state_dict(state,prefix,*args,**kwargs)
        self.clear_caches()





LongTermMemory = LTM0
class StagedIdeas(LTM0):
    memory_tier = 'mtm'
    """Native idea rows owned by MTM until their last referring token expires."""
    def __init__(self, width, capacity, **layout):
        # An isolated semantic store can have no perceptual clock coordinates.
        IdeaRows.__init__(self, width, capacity, **layout)

    def _defer_ltm0_op(self, op, *args, **kwargs):
        return False

    def snapshot(self):
        return dict(domain=self.address_domain, width=self.nDim, capacity=self.capacity,
            content_width=self.content_width, percept_width=self.percept_width,
            episodic_concepts=self.episodic_capacity, issued=int(self.names_issued),
            columns={name: getattr(self, name)[:len(self)].detach().cpu().clone() for name in self.columns})

    @classmethod
    def restored(cls, saved, owner_ref, device):
        if not isinstance(saved, dict) or not isinstance(saved.get('domain'), str):
            raise ValueError('invalid staged idea checkpoint')
        columns = saved.get('columns')
        if not isinstance(columns, dict) or set(columns) not in (set(cls.columns), set(cls.columns) - {'order'}):
            raise ValueError('invalid staged idea checkpoint columns')
        columns = dict(columns)
        if 'order' not in columns:
            columns['order'] = torch.full((len(columns['slots']),), -1, dtype=torch.int8)
        layout = ('width', 'capacity', 'content_width', 'percept_width', 'episodic_concepts', 'issued')
        if any(type(saved.get(key)) is not int or saved[key] < 0 for key in layout):
            raise ValueError('invalid staged idea checkpoint dimensions')
        owner = None if owner_ref is None else owner_ref()
        durable = None if owner is None else owner._closed_clause_store()
        if durable is not None and (durable.nDim, durable.capacity, durable.content_width,
                durable.percept_width, durable.episodic_capacity) != tuple(saved[k] for k in layout[:-1]):
            raise ValueError('staged idea checkpoint differs from destination layout')
        staged = cls(saved['width'], saved['capacity'], content_width=saved['content_width'],
                     percept_width=saved['percept_width'], relation_capacity=2,
                     episodic_concepts=saved['episodic_concepts']).to(device=device, dtype=columns['slots'].dtype)
        staged.address_domain = saved['domain']
        staged._concept_owner = owner_ref
        n = len(columns['slots'])
        if n > staged.capacity:
            raise ValueError('staged idea checkpoint exceeds capacity')
        packed = staged.state_dict()
        for name, value in columns.items():
            target = packed[name][:n]
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f'invalid staged idea column {name}')
            target.copy_(value)
        names = columns['row_names']
        if n and (saved['issued'] < int(names.max()) or bool((names < 0).any()) or len(names.unique()) != n):
            raise ValueError('invalid staged idea occurrence names')
        packed['count'].fill_(n)
        packed['names_issued'].fill_(saved['issued'])
        staged.load_state_dict(packed)
        return staged

    @torch.no_grad()
    def _write_point(self, row, point):
        from RowTime import name_row, present_stamp, write_time
        durable = self._destination()
        self.slots[row].copy_(point)
        write_time(self, row, present_stamp(durable))
        if isinstance(durable, STM0):
            # STM counts the next free name; LTM counts names already issued.
            name = durable._names_issued_value() if hasattr(durable, '_names_issued_value') else int(durable.names_issued)
            durable.names_issued.add_(1)
            if hasattr(durable, '_record_names_issued'):
                durable._record_names_issued(name + 1)
            # STM also keeps its next name on the host; a name issued here
            # is not that store's to issue again.
            if durable.__dict__.get('_next_row_name') is not None:
                durable._next_row_name = max(durable._next_row_name, name + 1)
        else:
            name = name_row(durable)
        self._write_name(row, name)
        self.names_issued.fill_(name)
        self._record_names_issued(name)



class MTM0(StagedIdeas):
    """Canonical MTM idea store (M0) for both staged ideas and token ledgers."""
    memory_tier = 'mtm'
class MTM1(LTM1):
    """Provisional kind-to-symbol entries in native relation slots.

    The pool that reads the symbols (:meth:`read_symbols`) holds, over the
    concept rows, ``kinds``, ``orders`` and ``names``; what each symbol
    covers is read off the symbols' Pi (:meth:`members`). A look reads its
    offers from them for what is present.
    """
    def __init__(self, capacity, *, strength, hold=3, inventory=0, things=0):
        # As in STM1, zero is reserved. The two ordered coordinates are
        # a kind and an entry in its symbol table.
        super().__init__(capacity + 1)
        self.strength, self.hold = float(strength), int(hold)
        from struct import pack, unpack
        self.strength_high, = unpack('f', pack('f', self.strength))
        self.strength_low = self.strength - self.strength_high
        for name in ('entered_at', 'read_count', 'held'):
            self.register_buffer(name, self.refs.new_zeros(self.capacity), persistent=False)
        self.register_buffer('gathered', torch.zeros_like(self.activity), persistent=False)
        self.register_buffer('gathered_low', torch.zeros_like(self.activity), persistent=False)
        self.register_buffer('totals', self.refs.new_zeros(3), persistent=False)
        # Concept rows and symbols share the inventory's extent.
        inventory = int(inventory)
        self.register_buffer('kinds', self.refs.new_full((inventory,), -1), persistent=False)
        self.register_buffer('orders', self.refs.new_full((inventory,), -1), persistent=False)
        self.register_buffer('names', self.refs.new_full((inventory,), -1), persistent=False)
        self.register_buffer('_active_kind_rows', self.refs.new_empty(0), persistent=False)
        self._active_kind_count = 0
        self.register_buffer('_seat_arange', torch.arange(self.capacity - 1, dtype=torch.long), persistent=False)
        self._symbols_read = None
        # The most things present at one look whose offers are read.
        self.thing_width = int(things)
        # Upper bound on held[1:][used] across observed looks to elide empty publish() syncs.
        self._max_possible_held = 0

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        self._max_possible_held = None
        return super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def read_symbols(self, owner):
        """``kinds``: the concept on each row able to be a kind (order one
        or more), else -1; ``orders``: each occupied row's order, else -1;
        ``names``: the concept each row's symbol is named by (symbol r is
        row r), else -1."""
        alloc = owner._concept_allocator
        store, table = alloc.layer(0), alloc.symbol_table()
        if store._thing_columns:
            # The Pi's entries by symbol, laid out here for :meth:`members`.
            store._symbol_members(self.names.device)
        stamp = (table.revision, len(store._tensor_row_keys))
        if self._symbols_read == stamp:
            return
        kinds = torch.full(self.kinds.shape, -1, dtype=torch.long)
        orders = torch.full(self.orders.shape, -1, dtype=torch.long)
        active_kinds = []
        for row in store._tensor_row_keys:
            # A column's raised rows hold its concept; a concept made for
            # room holds none of a name.
            concept = store.concept_of_row(row)
            if concept is None:
                continue
            orders[row] = owner._row_order(row)
            if alloc.order_of(concept) >= 1:
                kinds[row] = concept
                active_kinds.append(int(row))
        active_kinds.sort()
        named = torch.tensor(table.brought[:len(self.names)], dtype=torch.long)
        names = torch.full(self.names.shape, -1, dtype=torch.long)
        names[:len(named)] = named
        self.kinds.copy_(kinds)
        self.orders.copy_(orders)
        self.names.copy_(names)
        self._active_kind_rows = self.kinds.new_tensor(active_kinds)
        self._active_kind_count = len(active_kinds)
        self._symbols_read = stamp

    def members(self, owner):
        """What each symbol covers, ``[room, K]``, read off the symbols' Pi
        (:meth:`Layers.ConceptStore._symbol_members`): the concept named by
        each row its entries are on, the principal first; ``-2 - concept``
        where the entry reads the row's against lane and the store keeps
        both lanes; ``-1`` past the entries, on a row that names no concept,
        and across the whole of a symbol whose own row names none (a
        ladder's rung or a tied concept is offered as no thing)."""
        store = owner._concept_allocator.layer(0)
        device = self.names.device
        if not store._thing_columns:
            # A store over no things has no symbols' Pi to read.
            from Symbols import SymbolTable
            return self.names.new_full((len(store.symbol_table), SymbolTable.ENTRIES_PER_ROW), -1)
        rows, entries, _ = store._symbol_members(device)
        names = torch.cat((self.names, self.names.new_full((1,), -1)))
        concepts = names[torch.where((rows >= 0) & (rows < len(self.names)), rows, len(self.names))]
        named = (concepts >= 0) & (concepts[:, :1] >= 0)
        pi = store.symbol_table.pi
        against = ((entries >= 0) & (pi.lane_sources.to(device)[entries.clamp_min(0), 0] == 1)
                   if not store.negation.scale else torch.zeros_like(named))
        return torch.where(named, torch.where(against, -2 - concepts, concepts), -1)

    def publish(self, promoted):
        """Return new edges and record the remaining extent and held bound in one transfer."""
        live = promoted[:, 0] != -1
        used = self.ref_kinds[1:, 0] != 0
        peak_held = (self.held[1:] * used).amax().reshape(())
        count, n_promo, peak = torch.stack((self.count.reshape(()), live.sum(), peak_held)).tolist()
        self._remember_count(count)
        self._max_possible_held = 0 if count == 0 else int(peak)
        if not n_promo:
            return []
        return [tuple(pair) for pair in promoted[live].tolist()]

    def offer_pairs(self, offers):
        """Admit in nomination order. Tied weakest entries expire oldest first."""
        refs, used = self.refs[1:], self.ref_kinds[1:, 0] != 0
        age, steps = self.entered_at[1:], self.read_count[1:]
        weight = self.activity[1:]
        seats = torch.arange(len(refs), device=refs.device)
        for pair in offers.unbind(0):
            new = (pair[0] >= 0) & ~((refs == pair).all(-1) & used).any()
            magnitude = weight.abs()
            weakest = magnitude == magnitude.amin()
            weakest &= steps == steps.masked_fill(~weakest, torch.iinfo(steps.dtype).max).amin()
            eviction = age.masked_fill(~weakest, torch.iinfo(age.dtype).max).argmin()
            free = seats.masked_fill(used, len(refs)).amin()
            take = new & (seats == torch.where(free < len(refs), free, eviction))
            self.totals[2].add_((take & used).any())
            self.totals[0].add_(new)
            refs.copy_(torch.where(take[:, None], pair, refs))
            age.copy_(torch.where(take, self.totals[0], age))
            for values in (weight, steps, self.held[1:], self.gathered[1:], self.gathered_low[1:]):
                values.masked_fill_(take, 0)
            used = used | take
        self.ref_kinds[1:].copy_(torch.where(used[:, None], SYMBOL, 0))

    def offer_magnitudes(self):
        return self.activity[1:].abs()

    def offer_read_pairs(self, offers):
        """Seat this look's distinct nominations, each backed by a read symbol.

        Every old candidate has already taken a step. Within one look fresh
        candidates have zero weight and zero steps until all offers are in.
        Once the free seats fill, eviction therefore cycles through those
        seats in insertion order. A pool that started full reuses its weakest
        seat, including a later nomination of the occupant it just evicted.
        """
        if not torch.compiler.is_compiling() and offers.device.type == 'cpu' and len(offers) > self.capacity:
            # The field pads rejected nominations with -1. On CPU keep just
            # the real offers; device tensors run fixed-shape to avoid nonzero syncs.
            offers = offers[offers[:, 0] != -1]
        if not len(offers):
            return
        refs = self.refs[1:]
        used = self.ref_kinds[1:, 0] != 0
        C = len(refs)
        weight, steps, age = self.offer_magnitudes(), self.read_count[1:], self.entered_at[1:]
        weakest = weight == weight.amin()
        weakest &= steps == steps.masked_fill(~weakest, torch.iinfo(steps.dtype).max).amin()
        victim = age.masked_fill(~weakest, torch.iinfo(age.dtype).max).argmin().view(1)
        free = (~used).long().sum()
        seats = self._seat_arange
        seat_rank = ((~used).long().cumsum(0) - 1).clamp_min(0)
        receiving = ~used | ((free == 0) & (seats == victim))
        free_clamped = free.clamp_min(1)
        if torch.compiler.is_compiling() or len(offers) * C <= 1 << 18:
            matches = (offers[:, None] == refs).all(-1) & used
            absent = (offers[:, 0] != -1) & ~matches.any(-1)
            reenter = (free == 0) & matches.index_select(1, victim)[:, 0] & (absent.long().cumsum(0) > 0)
            new = absent | reenter
            rank = new.long().cumsum(0) - 1
            assigned = rank.remainder(free_clamped)
            write = new & receiving[:, None] & (assigned == seat_rank[:, None])
            order = torch.arange(1, len(offers) + 1, device=refs.device)
            last = torch.where(write, order, 0).amax(-1)
            number = new.long().sum()
        else:
            chunk = max(1, (1 << 18) // max(1, C))
            any_match_chunks, vic_match_chunks = [], []
            victim_pair = refs.index_select(0, victim)[0]
            vic_used = used.index_select(0, victim)[0]
            for off in offers.split(chunk, dim=0):
                m = (off[:, None] == refs).all(-1) & used
                any_match_chunks.append(m.any(-1))
                vic_match_chunks.append(((off == victim_pair).all(-1)) & vic_used)
            absent = (offers[:, 0] != -1) & ~torch.cat(any_match_chunks, dim=0)
            reenter = (free == 0) & torch.cat(vic_match_chunks, dim=0) & (absent.long().cumsum(0) > 0)
            new = absent | reenter
            rank = new.long().cumsum(0) - 1
            assigned = rank.remainder(free_clamped)
            number = new.long().sum()
            last = refs.new_zeros(C)
            order_full = torch.arange(1, len(offers) + 1, device=refs.device)
            for new_c, asg_c, ord_c in zip(new.split(chunk), assigned.split(chunk), order_full.split(chunk)):
                w_c = new_c & receiving[:, None] & (asg_c == seat_rank[:, None])
                last = torch.maximum(last, torch.where(w_c, ord_c, 0).amax(-1))
        take = last > 0
        index = (last - 1).clamp_min(0)
        refs.copy_(torch.where(take[:, None], offers[index], refs))
        age.copy_(torch.where(take, self.totals[0] + rank[index] + 1, age))
        self.totals[0].add_(number)
        self.totals[2].add_((number - free).clamp_min(0))
        for column in (self.activity, self.read_count, self.held, self.gathered, self.gathered_low):
            column[1:].masked_fill_(take, 0)
        self.ref_kinds[1:].copy_(torch.where((used | take)[:, None], SYMBOL, 0))

    @staticmethod
    def _sum_with_remainder(a, b):
        total = a + b
        carried = total - a
        return total, (a - (total - carried)) + (b - carried)

    @staticmethod
    def _product_with_remainder(a, b):
        # Dekker splitting at 12 mantissa bits. Evidence and weights are
        # bounded; the split retains the roundoff of a binary32 product.
        def split(value):
            expanded = 4097. * value
            high = expanded - (expanded - value)
            return high, value - high
        ah, al = split(a)
        bh, bl = split(b)
        product = a * b
        return product, (((ah * bh - product) + ah * bl) + al * bh) + al * bl

    def observe(self, offers, kinds, expected, symbols, presence, *, observed=None, read_pairs=False):
        """One look's Sigma update, including promotions, on the device."""
        if read_pairs:
            self.offer_read_pairs(offers)
        else:
            self.offer_pairs(offers)
        refs = self.refs[1:]
        used = self.ref_kinds[1:, 0] != 0
        # Each kind and symbol occurs once in its respective input.
        kind_match = refs[:, :1] == kinds
        expected = (kind_match * expected).sum(-1)
        observed = (kind_match * observed).sum(-1) if observed is not None else torch.zeros_like(expected)
        match = refs[:, 1:] == symbols
        seen = used & match.any(-1)
        level = (match * presence).sum(-1)
        gathered, steps, held, value = self.gathered[1:], self.read_count[1:], self.held[1:], self.activity[1:]
        steps.add_(seen)
        n = steps.clamp_min(1).to(value.dtype)
        if gathered.dtype == torch.float64:
            gathered.add_(torch.where(seen, -(expected - observed).clamp_min(0) * level, 0.))
            excess = -gathered / n - self.strength
        else:
            # Keep the low part on Metal, which lacks binary64 arithmetic.
            # A nominal equality after binary32 rounding can still promote.
            deficit, tail = self._sum_with_remainder(expected, -observed)
            product, residual = self._product_with_remainder(deficit.clamp_min(0), level)
            total, carry = self._sum_with_remainder(gathered, -product)
            tail = self.gathered_low[1:] + carry - residual - torch.where(deficit > 0, tail * level, 0.)
            high, low = self._sum_with_remainder(total, tail)
            gathered.copy_(torch.where(seen, high, gathered))
            self.gathered_low[1:].copy_(torch.where(seen, low, self.gathered_low[1:]))
            threshold, residual = self._product_with_remainder(n, torch.full_like(n, self.strength_high))
            margin, carry = self._sum_with_remainder(-gathered, -threshold)
            excess = (margin + (carry - self.gathered_low[1:] - residual - n * self.strength_low)) / n
        value.copy_(torch.where(seen, excess.clamp_min(0), value))
        held.add_(seen & (value != 0))
        promote = seen & (value != 0) & (held >= self.hold)
        forget = seen & (value == 0) & (held > 0)
        self.totals[1].add_(promote.sum())
        self.totals[2].add_(forget.sum())
        used = used & ~(promote | forget)
        self.ref_kinds[1:].copy_(torch.where(used[:, None], SYMBOL, 0))
        self.count.copy_(used.sum())
        if not torch.compiler.is_compiling() and self._max_possible_held is not None:
            self._max_possible_held += 1
        # Promotion order is the original insertion order even after a seat
        # has been reused. Invalid entries follow all the promoted ones.
        order = self.entered_at[1:].masked_fill(~promote, torch.iinfo(steps.dtype).max).argsort(stable=True)
        return torch.where(promote[order, None], refs[order], -1)

    def counts(self):
        entered, promoted, forgotten = self.totals.tolist()
        return dict(entered=entered, promoted=promoted, forgotten=forgotten, held=int(self.count))

    def diagnostic_entries(self):
        live = self.ref_kinds[:, 0] != 0
        pairs = self.refs[live].tolist()
        values = torch.stack((self.activity, self.held, self.read_count, self.gathered), 1)[live].tolist()
        return {str(tuple(pair)): dict(value=value, held=int(held), steps=int(steps), gathered=gathered)
                for pair, (value, held, steps, gathered) in zip(pairs, values, strict=True)}


class MTMPairRows(MTM1):
    """Two symbols seen together, with their meeting and marginal masses in MTM.

    ``pair_rows[:pair_count]``: the pairs promoted, in promotion order; the
    spread reads them as symbols (:func:`ConceptSpread.structure`).
    """
    def __init__(self, capacity, *, strength, hold=3):
        super().__init__(capacity, strength=strength, hold=hold)
        room = 16 * capacity
        # The most names whose pairs the tallies can hold.
        self.binding_width = (1 + math.isqrt(1 + 8 * room)) // 2
        self.register_buffer('pair_rows', self.refs.new_full((room, 2), -1), persistent=False)
        self.pair_count = 0
        self.register_buffer('tally_refs', self.refs.new_full((room, 2), -1), persistent=False)
        self.register_buffer('tally_time', self.refs.new_zeros(room), persistent=False)
        self.register_buffer('tally_clock', self.refs.new_zeros(()), persistent=False)
        import struct
        threshold, = struct.unpack('=q', struct.pack('=d', self.strength))
        self.register_buffer('penalty_bits', self.refs.new_tensor(threshold), persistent=False)
        # A double on CPU and its IEEE bits on Metal occupy the same bytes.
        # Keep the entries integral so moving the model never casts them.
        self.register_buffer('mass_bits', self.refs.new_zeros(room, 3), persistent=False)
        self.register_buffer('gradient_bits', self.refs.new_zeros(self.capacity - 1), persistent=False)
        self.register_buffer('value_bits', self.refs.new_zeros(self.capacity - 1), persistent=False)
        self.register_buffer('_retained_pairs', self.refs.new_empty(0, self.capacity - 1, 2), persistent=False)
        self.register_buffer('_room_arange', torch.arange(room, dtype=torch.long), persistent=False)
        self.register_buffer('_pending_pairs', self.refs.new_full((max(2048, room), 2), -1), persistent=False)
        self._pending_staged = 0

    def begin_pending(self, min_calls=0):
        """Prepare the preallocated pending-promotion slab and return the call budget per flush."""
        width = max(1, self.capacity - 1)
        need = max(1, int(min_calls)) * width
        if len(self._pending_pairs) < need:
            cap = max(len(self._pending_pairs), 1 << (need - 1).bit_length())
            self._pending_pairs = self.refs.new_full((cap, 2), -1)
        else:
            self._pending_pairs.fill_(-1)
        self._pending_staged = 0
        return max(1, len(self._pending_pairs) // width)

    def pending_prior(self):
        """Slice of pending promotions staged since the last flush, or None when empty."""
        if self._pending_staged <= 0:
            return None
        return self._pending_pairs[:self._pending_staged * max(1, self.capacity - 1)]

    def stage_pending(self, promoted):
        """Copy one look's promoted slice ``[capacity - 1, 2]`` into the pending slab without host sync."""
        width = max(1, self.capacity - 1)
        start = self._pending_staged * width
        end = start + len(promoted)
        if end > len(self._pending_pairs):
            self.flush_pending()
            start = 0
            end = len(promoted)
        self._pending_pairs[start:end].copy_(promoted)
        self._pending_staged += 1

    def flush_pending(self):
        """Flush staged promotions into ``pair_rows`` with one combined device-to-host read."""
        if self._pending_staged <= 0:
            return 0
        width = max(1, self.capacity - 1)
        staged = self._pending_pairs[:self._pending_staged * width]
        used = self.ref_kinds[1:, 0] != 0
        peak_held = (self.held[1:] * used).amax().reshape(())
        count, number, peak = torch.stack((
            self.count.reshape(()),
            (staged[:, 0] != -1).sum(),
            peak_held,
        )).tolist()
        self._remember_count(count)
        self._max_possible_held = 0 if count == 0 else int(peak)
        if number:
            self.append_pairs(staged, number)
        staged.fill_(-1)
        self._pending_staged = 0
        return number

    def reserve_publication(self, observations):
        """One promotion row per seat per retained look, in publication order."""
        if len(self._retained_pairs) < observations:
            self._retained_pairs = self.refs.new_empty(observations, self.capacity - 1, 2)
        return self._retained_pairs[:observations]

    def _reserve_promoted_pairs(self, count):
        # The candidate tallies bound a single look. Its accepted pairs also
        # survive subsequent looks, so their journal has a separate extent.
        if count > len(self.pair_rows):
            grown = self.refs.new_full((1 << (count - 1).bit_length(), 2), -1)
            grown[:self.pair_count].copy_(self.promoted_pairs())
            self.pair_rows = grown

    def append_pairs(self, promoted, number):
        """Write ``number`` promotions (``promoted``'s valid rows, in order)
        after the pairs already promoted."""
        if not number:
            return
        start = self.pair_count
        self._reserve_promoted_pairs(start + number)
        valid = promoted[:, 0] != -1
        first = (~valid).to(torch.uint8).argsort(stable=True)[:number]
        self.pair_rows[start:start + number] = promoted.index_select(0, first)
        self.pair_count = start + number

    def promoted_pairs(self):
        return self.pair_rows[:self.pair_count]

    def offer_magnitudes(self):
        return self.value_bits.abs()

    @staticmethod
    def _double(bits):
        return torch.where(bits < 0, -bits.abs().view(torch.float64), bits.abs().view(torch.float64))

    @staticmethod
    def _bits(value):
        return torch.where(value < 0, -value.abs().view(torch.long), value.abs().view(torch.long))

    def diagnostic_tallies(self):
        active = self.tally_time > 0
        ordered = self.tally_time[active].argsort()
        pairs = self.tally_refs[active][ordered].tolist()
        masses = self._double(self.mass_bits[active][ordered].cpu()).tolist()
        return {str(tuple(pair)): values for pair, values in zip(pairs, masses, strict=True)}

    def diagnostic_entries(self):
        live = self.ref_kinds[1:, 0] != 0
        pairs = self.refs[1:][live].tolist()
        bits = torch.stack((self.value_bits, self.gradient_bits), -1)[live].cpu()
        counts = torch.stack((self.held[1:], self.read_count[1:]), -1)[live].tolist()
        return {str(tuple(pair)): dict(value=v, held=h, steps=n, gathered=g)
                for pair, (v, g), (h, n) in zip(pairs, self._double(bits).tolist(), counts, strict=True)}

    def _tally_seats(self, read):
        """Resolve all reads in admission order, including a re-read after LRU eviction."""
        pairs = self.refs[1:]
        match = (pairs[:, None] == self.tally_refs).all(-1) & (self.tally_time > 0)
        known = match.any(1)
        old_seat = match.long().argmax(1)
        touched = (match & read[:, None]).any(0)
        age = self.tally_time[old_seat]
        # Between two reads of a key, the LRU keeps it exactly while fewer
        # than room distinct other keys were touched. Count prior occupants
        # newer than this one, plus earlier reads outside that set.
        prior = self.entered_at[1:, None] > self.entered_at[None, 1:]
        extra = prior & read & (~known | (age <= age[:, None]))
        newer = (self.tally_time > age[:, None]).sum(-1)
        survives = known & (newer + extra.sum(-1) < len(self.tally_time))
        new = read & ~known
        insertion = self.entered_at[1:].argsort(stable=True)
        number = (new[insertion].long().cumsum(0) - 1).clamp_min(0)
        priority = self.tally_time.masked_fill(touched, torch.iinfo(age.dtype).max)
        spare = priority.argsort(stable=True)
        new_seat = torch.empty_like(insertion).scatter(0, insertion, spare[number])
        seats = torch.where(known, old_seat, new_seat)
        # Invert the assignment with a fixed shape. Inactive candidates
        # cannot overwrite a live seat even when their default seat is zero.
        take = read[:, None] & (seats[:, None] == self._room_arange)
        source = take.long().argmax(0)
        occupied = take.any(0)
        times = torch.empty_like(insertion).scatter(0, insertion, read[insertion].long().cumsum(0))
        updated_time = self.tally_clock + times[source]
        self.tally_clock.add_(read.sum())
        self.tally_refs.copy_(torch.where(occupied[:, None], pairs[source], self.tally_refs))
        return seats, survives, source, occupied, updated_time

    def observe_pairs(self, offers, symbols, presence):
        """Step the candidates and their co-occurrence tallies as one device operation."""
        age = self.entered_at[1:].clone()
        self.offer_read_pairs(offers)
        used = self.ref_kinds[1:, 0] != 0
        pairs = self.refs[1:]
        left, right = ((pairs[..., None] == symbols) * presence).sum(-1).unbind(-1)
        read = used & ((left > 0) | (right > 0))
        seats, survives, source, occupied, updated_time = self._tally_seats(read)
        observation = torch.stack((torch.minimum(left, right), left, right), -1)
        old = torch.where(survives[:, None], self.mass_bits[seats], 0)
        fresh = age != self.entered_at[1:]
        value = self.value_bits.masked_fill(fresh, 0)
        gathered = self.gradient_bits.masked_fill(fresh, 0)
        steps, held = self.read_count[1:], self.held[1:]
        steps.add_(read)
        if presence.device.type != 'mps':
            masses = self._double(old) + observation.double()
            meet, a, b = masses.unbind(-1)
            denominator = torch.maximum(a, b)
            ratio = meet / torch.where(denominator > 0, denominator, 1.)
            grad = self._double(value) - (2 * ratio - 1).clamp_min(0.)
            total = self._double(gathered) + grad
            mean = total / steps.clamp_min(1).double()
            size = (mean.abs() - self.strength).clamp_min(0.)
            updated = self._bits(torch.where(mean > 0, -size, size))
            masses, total = self._bits(masses), self._bits(total)
        else:
            from MetalNumerics import pair_statistics
            outputs = pair_statistics(old, observation, value, gathered, steps, self.penalty_bits)
            masses, total, updated = outputs[:, :3], outputs[:, 3], outputs[:, 4]
        self.mass_bits.copy_(torch.where(occupied[:, None], masses[source], self.mass_bits))
        self.gradient_bits.copy_(torch.where(read, total, gathered))
        value = torch.where(read, updated, value)
        self.value_bits.copy_(value)
        held.add_(read & (value != 0))
        promoted = read & (value != 0) & (held >= self.hold)
        forgotten = read & (value == 0) & (held > 0)
        kept_time = torch.where(promoted.index_select(0, source), 0, updated_time)
        self.tally_time.copy_(torch.where(occupied, kept_time, self.tally_time))
        self.totals[1].add_(promoted.sum())
        self.totals[2].add_(forgotten.sum())
        used = used & ~(promoted | forgotten)
        self.ref_kinds[1:].copy_(torch.where(used[:, None], SYMBOL, 0))
        self.count.copy_(used.sum())
        if not torch.compiler.is_compiling() and self._max_possible_held is not None:
            self._max_possible_held += 1
        order = self.entered_at[1:].masked_fill(~promoted, torch.iinfo(steps.dtype).max).argsort(stable=True)
        return torch.where(promoted[order, None], pairs[order], -1)


class STM1(LTM1):
    """Ordered working branches, with LTM1's storage and tagged-reference reads.

    A pair of two constituents holds the delimiter units read between them
    (``between`` ``[capacity, architecture.delimiterRun]``, percept rows,
    ``-1`` past the last); the sentence holds those read before its first
    leaf and after its last (``edges`` ``[2, delimiterRun]``). A delimiter
    is no leaf: it rides between leaves and is said there again."""
    def __init__(self, capacity=8192):
        super().__init__(capacity)
        run = int(TheXMLConfig.get('architecture.delimiterRun'))
        # Percept rows fit in 32 bits: the runs held cost half.
        self.register_buffer('between', torch.full((self.capacity, run), -1, dtype=torch.int32), persistent=False)
        self.register_buffer('edges', torch.full((2, run), -1, dtype=torch.int32), persistent=False)

    def _held(self, run):
        """A run as a row of ``between``: its first units, ``-1`` after."""
        out = self.between.new_full((self.between.shape[1],), -1)
        run = tuple(run or ())[:len(out)]
        if run:
            out[:len(run)] = out.new_tensor(run)
        return out

    @torch.no_grad()
    def hold_between(self, row, run):
        self.between[int(row)] = self._held(run)

    @torch.no_grad()
    def hold_edges(self, before, after):
        self.edges.copy_(torch.stack((self._held(before), self._held(after))))

    def add(self, *args, **kwargs):
        row = super().add(*args, **kwargs)
        self.between[row] = -1
        return row

    def runs_after(self, head):
        """The runs said around the occurrences of ``head`` in the order
        :meth:`leaves` reads them: ``(before, between, after)``: the
        sentence's run before its first leaf, ``between[i]`` the run held
        after occurrence ``i`` by the pairs it ends, and the sentence's run
        after its last leaf."""
        table = self.between.tolist()
        edges = [tuple(row for row in run if row >= 0) for run in self.edges.tolist()]
        after, pending = [], [] if head is None else [(False, head)]
        while pending:
            marker, item = pending.pop()
            if marker:
                if after:
                    after[-1] = after[-1] + item
                continue
            kind, name = item
            if kind == RELATION:
                left, right = self.references(name)
                run = tuple(row for row in table[name] if row >= 0)
                pending.extend(((False, right), (True, run), (False, left)))
            elif kind == OCCURRENCE:
                after.append(())
        return edges[0], after, edges[1]

    @torch.no_grad()
    def write_tree_pairs(self, pairs, between=None):
        """Seat a working tree together. Relation operands index earlier pairs;
        ``between``, aligned with ``pairs``, the run each pair holds."""
        if not pairs:
            return []
        handles = self._write_tree_pairs(pairs)
        for at, handle in enumerate(handles):
            self.hold_between(handle, between[at] if between else None)
        return handles

    def _write_tree_pairs(self, pairs):
        handles = []
        def resolve(ref):
            kind, value = ref
            if kind == RELATION:
                if not 0 <= value < len(handles):
                    raise ValueError('tree operand must precede its parent')
                return RELATION, handles[value]
            ref = self.reference(ref)
            if ref == (SYMBOL, NULL_CONCEPT):
                raise ValueError('a null-concept cannot be a relation endpoint')
            return ref

        # Ordinary parsings target an expired trial and use each operand once.
        # Other writers can intern a repeated pair or supply an allocating store.
        if len(self) or self.allocate is not None or len(set(pairs)) != len(pairs):
            for left, right in pairs:
                handles.append(self.add(resolve(left), resolve(right), truth_plus=1.))
            return handles

        self._index()
        entries = []
        named = set()
        seat = 1
        for left, right in pairs:
            left, right = resolve(left), resolve(right)
            while seat < self.capacity and (seat in named or self._reserved_handle(seat)):
                seat += 1
            if seat == self.capacity:
                raise OverflowError('LTM1 capacity exhausted; forgetting is required')
            entries.append((seat, left[0], right[0], left[1], right[1]))
            handles.append(seat)
            named.update(value for kind, value in (left, right) if kind == SYMBOL)
            seat += 1

        # One transfer contains all physical addresses, tags and endpoints.
        # Both working and durable readers continue to use the native columns.
        records = self.refs.new_tensor(entries)
        rows = records[:, 0].contiguous()
        self.refs.index_copy_(0, rows, records[:, 3:])
        self.ref_kinds.index_copy_(0, rows, records[:, 1:3].to(self.ref_kinds))
        self.truth_plus.index_fill_(0, rows, 1.)
        self.activity.index_fill_(0, rows, self.activity_config.default)
        self.relation_order[:len(entries)].copy_(rows)
        self._write_count(len(entries))
        for seat, left_kind, right_kind, left_name, right_name in entries:
            self._index_pair(seat, (left_kind, left_name), (right_kind, right_name))
            if right_kind == SYMBOL and (left_kind == SYMBOL or right_name in getattr(self, '_class_rows', ())):
                self._symbol_epoch += 1
        self._index_version = self._order_revision = self._topology_revision
        return handles

    @torch.no_grad()
    def append_occurrence(self, head, occurrence, between=None):
        """Extend a live temporal chain. Its head stays stable after the first
        pair. ``between``: the run read between the last occurrence and this."""
        leaf = self.reference(occurrence, OCCURRENCE)
        if leaf[0] != OCCURRENCE:
            raise ValueError('a temporal arrival must be an occurrence')
        if head is None:
            return leaf
        if head[0] == OCCURRENCE:
            row = self.add(head, leaf, truth_plus=1.)
            self.hold_between(row, between)
            return RELATION, row
        cursor = head
        while True:
            _, tail = self.references(cursor[1])
            if tail[0] != RELATION:
                break
            cursor = tail
        extension = self.add(tail, leaf, truth_plus=1.)
        self.hold_between(extension, between)
        self.refs[cursor[1], 1] = extension
        self.ref_kinds[cursor[1], 1] = RELATION
        # The tensor versions invalidate both the pair index and dependency order.
        return head

    def expire(self):
        self.retain(())
        self.between.fill_(-1)
        self.edges.fill_(-1)


class _WorkingSlotView(collections.abc.MutableMapping):
    """Dict-compatible view over preallocated slot-indexed ``STM0._working_slots``."""

    def __init__(self, store):
        self._store = store

    def __getitem__(self, key):
        seat = self._store.index_of_row(key)
        if seat is not None:
            val = self._store._working_slots[seat]
            if val is not None:
                return val
        if key in self._store._working_overflow:
            return self._store._working_overflow[key]
        raise KeyError(key)

    def get(self, key, default=None):
        seat = self._store.index_of_row(key)
        if seat is not None:
            val = self._store._working_slots[seat]
            if val is not None:
                return val
        return self._store._working_overflow.get(key, default)

    def __setitem__(self, key, value):
        seat = self._store.index_of_row(key)
        if seat is not None:
            self._store._working_slots[seat] = value
            self._store._working_overflow.pop(key, None)
        else:
            self._store._working_overflow[key] = value

    def __delitem__(self, key):
        seat = self._store.index_of_row(key)
        if seat is not None and self._store._working_slots[seat] is not None:
            self._store._working_slots[seat] = None
            return
        if key in self._store._working_overflow:
            del self._store._working_overflow[key]
            return
        raise KeyError(key)

    def __iter__(self):
        store = self._store
        n = len(store)
        seen = set()
        for row in range(n):
            if store._working_slots[row] is not None:
                name = store.row_name(row)
                seen.add(name)
                yield name
        for key in list(store._working_overflow):
            if key not in seen:
                yield key

    def __len__(self):
        store = self._store
        count = sum(1 for row in range(len(store)) if store._working_slots[row] is not None)
        return count + len(store._working_overflow)

    def clear(self):
        slots = self._store._working_slots
        for i in range(len(slots)):
            slots[i] = None
        self._store._working_overflow.clear()

    def copy(self):
        return dict(self.items())

    def __deepcopy__(self, memo):
        return copy.deepcopy(dict(self.items()), memo)


class STM0(IdeaRows):
    """Transient ideas and syntax, without LTM0's durable time contract."""
    address_domain='stm-v1'

    def __init__(self,width,capacity,*,percept_width=0,relation_capacity=2,episodic_concepts=0):
        super().__init__(width,capacity,percept_width=percept_width,episodic_concepts=episodic_concepts,
            relation_capacity=relation_capacity,read_capacity=capacity,relation_type=STM1)
        self._working_slots = [None] * self.capacity
        self._working_overflow = {}
        self.generation=0
        self._next_row_name=0

    @property
    def working(self):
        return _WorkingSlotView(self)

    @working.setter
    def working(self, mapping):
        self._working_slots = [None] * self.capacity
        self._working_overflow = {}
        if mapping:
            view = self.working
            for key, value in mapping.items():
                view[key] = value

    def _write_point(self,row,point):
        # Functional replacement retains the live graph of the pinned tree.
        with torch.enable_grad():
            self.slots=self.slots.index_copy(0,self.count.new_full((1,),row),point[None])
        name = self.__dict__.get('_next_row_name')
        if name is None:
            name = self._names_issued_value()
        self._write_name(row, name)
        new_issued = max(self._names_issued_value(), name + 1)
        self.names_issued.clamp_min_(name + 1)
        self._record_names_issued(new_issued)
        self._next_row_name = name + 1

    def _keep_working(self,row,meaning,reference):
        super()._keep_working(row,meaning,reference)
        reference=self._decode_referent(*reference)
        self.working[self.row_name(row)]=replace(meaning,
            role_refs=(reference,*meaning.role_refs[1:]),
            sentence_kind=meaning.sentence_kind or 'idea').metadata()

    def raw_meaning_of(self,index):
        if isinstance(index,tuple):
            return self.part_row(index[1])['meaning']
        value=replace(super().raw_meaning_of(index),
            **self.working.get(self.row_name(index),{}))
        owner=self.owner()
        return value if owner is None else owner.mtm.pending_meaning(self.occurrence_of(index),value)

    def _reserve_idea_name(self, name):
        if name is not None:
            if type(name) is not int or name < 0 or self.index_of_row(name) is not None:
                raise ValueError('working occurrence name must be fresh and nonnegative')
            self._next_row_name = name

    def append_meaning(self,meaning,*,name=None,**kwargs):
        saved_next = self.__dict__.get('_next_row_name') if name is not None else None
        self._reserve_idea_name(name)
        try:
            return super().append_meaning(meaning,**kwargs)
        finally:
            if name is not None:
                if saved_next is None:
                    self.__dict__.pop('_next_row_name', None)
                else:
                    self._next_row_name = max(saved_next, self.__dict__.get('_next_row_name', saved_next))

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if int(state[prefix+'truth_schema']) != int(self.truth_schema):
            raise ValueError('STM0 checkpoint layout of before the one clock is refused')
        self.validate_referents(state, prefix, state[prefix+'row_names'])
        if prefix + 'order' not in state:
            state[prefix + 'order'] = torch.full_like(self.order, -1)
        self.__dict__.pop('_next_row_name', None)
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def compact_rows(self,keep):
        if torch.is_tensor(keep):
            indices = sorted(int(r) for r in keep.tolist()) if keep.numel() else []
            keep_arg = indices
        else:
            indices = sorted(int(r) for r in keep)
            keep_arg = indices
        keys = {self.row_name(row) for row in indices}
        kept_slots = [self._working_slots[row] for row in indices]
        kept_overflow = {k: v for k, v in self._working_overflow.items() if k in keys}
        super().compact_rows(keep_arg)
        self._working_slots[:] = [None] * self.capacity
        self._working_slots[:len(kept_slots)] = kept_slots
        self._working_overflow = kept_overflow

    def expire(self):
        if len(self):
            self.slots=self.slots.detach().clone()
        self.reset()
        self.working.clear()
        self.parts.expire()
        self.generation+=1
        self._next_row_name=0
