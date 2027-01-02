"""STM, MTM and LTM share one commit boundary: the kept close.

Trial-local STM updates are functional; a discarded trial changes no retained
store. The kept close retains STM's working set, commits MTM's identities and
writes LTM's durable ideas and relations. State keys and layouts do not depend
on this module path. ParseFrontier shares canonical OCCURRENCE, SYMBOL, and RELATION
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

from RoundTensors import index_range
import torch
from architecture import STATE_WIRES, WHERE_WIRES
from torch import nn

OCCURRENCE, SYMBOL, RELATION, IDENTITY = 1, 2, 3, 4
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
    recency: torch.Tensor = None
    remembered: torch.Tensor = None
    region: torch.Tensor = None
    negated: torch.Tensor = None
    rails: torch.Tensor = None

    @property
    def logic(self):
        from FieldLogic import logic_lanes
        beta = 1. if self.negated is None else 1 - 2 * self.negated
        return logic_lanes(self.state, beta=beta)

    def speaker_alignment(self, attention):
        from FieldLogic import speaker_alignment
        return speaker_alignment(self.state, attention)


def memory_scores(query, points, sq_norm):
    """Negative squared distance, omitting the query-only constant."""
    with torch.autocast(query.device.type, enabled=False):
        return 2. * (query.float() @ points.float().T) - sq_norm.float()[None]


def order_boundaries(codes, capacities):
    """Refresh at brick opening from the current codebook blocks."""
    norms = codes.detach().float().square().sum(-1)
    start, centers = 0, []
    for width in capacities:
        block = norms[start:start + width]
        if block.numel():
            centers.append(block.sort().values[(block.numel() - 1) // 2])
        start += width
    if len(centers) < 2:
        return norms[:0]
    levels = torch.stack(centers).sort().values
    return (levels[1:] + levels[:-1]) * .5


def infer_order(code, boundaries):
    return torch.bucketize(code.float().square().sum(-1), boundaries)


def memory_candidates(query, bank, memory):
    """Read the incoming bank without depending on a policy decision."""
    norms, points, rows, parent, truth, boundaries, capacity, valid = bank
    weight, resident = memory
    scores = memory_scores(query, points, norms).masked_fill(~valid, -torch.inf)
    resident = resident & valid
    weight = weight.masked_fill(~valid, 0.)
    if boundaries.numel():
        same = infer_order(query, boundaries)[:, None] == torch.bucketize(norms, boundaries)[None]
        scores = torch.where(same, scores, scores - 1.)
    # A constituent contributes to its containing relation, once per cue.
    index = torch.arange(points.size(0), device=query.device)
    target = torch.where(parent >= 0, parent, index)
    match = torch.full_like(scores, -torch.inf).scatter_reduce(
        1, target[None].expand_as(scores), scores, reduce='amax')
    eligible = valid & (match > -torch.inf)
    # A prior hit gates affect transfer, never the next content read.
    best_remote, remote_row = match.max(-1)
    available = best_remote > -torch.inf
    proposed = resident | (index == remote_row[:, None])
    return match, eligible, index, weight, resident, proposed, remote_row, available


def commit_recall(resident, proposed, available, selected):
    pull = selected & available
    return torch.where(pull[:, None], proposed, resident), pull


def prime_memory(query, bank, memory, remember, forget, recall=None):
    """One scan tick. Residency and evidence belong to each lane independently.

    ``recall`` returns the best MTM match without modifying ``weight``.
    ``remember`` and ``forget`` only adjust activity/weight on already-resident
    MTM rows.
    """
    match, eligible, index, weight, resident, proposed, remote_row, available = memory_candidates(
        query, bank, memory)
    if recall is None:
        recall = torch.zeros_like(remember)
    resident, pull = commit_recall(resident, proposed, available, recall)
    # remember / forget: MTM-only activity/weight modifiers over resident rows.
    distance = (query.float().square().sum(-1, keepdim=True) - match).clamp_min(0)
    gain = torch.exp(-distance)
    local = (match + weight).masked_fill(~(resident & eligible), -torch.inf)
    best_local, local_row = local.max(-1)
    penalty = gain + (index == local_row[:, None]) * weight
    weight = (weight + (remember[:, None] & resident) * gain -
              (forget[:, None] & resident) * penalty).clamp_min(0.)
    after_local = (match + weight).masked_fill(~(resident & eligible), -torch.inf)
    best_after, after_row = after_local.max(-1)
    best = torch.where(pull, remote_row, after_row)
    hit = pull | (remember & (best_after > -torch.inf))
    return (weight, resident), best, hit


class ParseFrontier:
    """Grammar provenance in MTM's tree bank, indexed by ordered root links.

    These records retain operand edges, lexical witnesses and references for
    clause publication and binding. They have no time axis. The only live
    short-term activations and points are CognitiveState.trace and focus.
    """

    BUFFER, DEPTH, RULE, BLOCK_ENDS, ROWS, ACTIVATIONS = range(6)
    REFS, IDENTITY, TIMELINE, RESERVED, READ, WHERE, WHEN = range(6, 13)
    TRUTH = 13
    HEADS = 14
    # The percepts a look returned (plan §9.17.5.10, 3): each chunk's rows
    # of the first Pi (``-1`` none) and their activity. A pump sizes these
    # at opening from the native rows that can share an extent.
    PERCEPTS, PERCEPT_ACTIVITY = 15, 16
    # The tree: each node's left and right child; whether a node holds its
    # identity's value.
    CHILDREN, NAMED = 17, 18
    ROOTS = VINE = 19  # [streams, stmCapacity], -1 for spare places
    # The operator that made a rule's node: its concept (``-1`` for a leaf).
    # The operator is a node of the tree; no trace beside the tree names it.
    OPERATOR = 20
    # Reserved checkpoint column for pre-ring snapshots. Never used for scheduling.
    RECENCY = 21
    # Whether ``remember`` has recorded the node as a clause (``[B, C]``, 0 or
    # 1). Set on the root alone; a node a rule or an arrival makes is cleared
    # when it is allocated, so a root rebuilt from the same parts is new.
    REMEMBERED = 22
    SCOPE_WIDTH = 14
    SCOPE = 24  # flags, reference, and twelve head/provenance coordinates
    REGION = 23  # half-open native interval, empty [0, 0)
    # Four-place evidence provenance and syntax orientation.
    STATE = 25  # OA (t,f), FA (t,f)
    NEGATED = 26  # Cached syntax orientation for Boolean tie bias.
    # Optional read-only columns in a WFF round. Not checkpoint fields.
    INTENSION = 27  # [B, nodes, D, 2], POS/NEG independent of TRUTH.
    # The fixed-schedule tuple uses these two positions exclusively for
    # provenance. Dense FIELDS remain the checkpoint/interchange contract.
    SOURCES, GAINS = BUFFER, INTENSION
    TYPES, REACH, IDEA, READY = 28, 29, 30, 31
    OCCURRENCE, SYMBOL, RELATION = OCCURRENCE, SYMBOL, RELATION
    IDENTITY_REF, ACTION = 4, 5
    FIELDS =('buffer', 'depth', 'rule', 'block_ends', 'concept_rows',
              'concept_activations', 'chunk_refs', 'chunk_identity', 'chunk_timeline',
              'reserved', 'chunk_read', 'chunk_where', 'chunk_when', 'chunk_truth',
              'chunk_heads', 'chunk_percepts', 'chunk_percept_activity',
              'chunk_children', 'chunk_named', 'chunk_vine',
              'chunk_operator', 'chunk_recency', 'chunk_remembered', 'chunk_region', 'chunk_scope', 'chunk_state', 'chunk_negated', 'chunk_intension')
    # Partition of batched STM fields into Idea (content/metadata) and
    # Relation (tree topology, vine stack, and relational structure) tensors.
    IDEA_FIELDS = ('buffer', 'rule', 'block_ends', 'concept_rows',
                   'concept_activations', 'chunk_identity', 'chunk_timeline',
                   'chunk_where', 'chunk_when', 'chunk_truth', 'chunk_percepts',
                   'chunk_percept_activity', 'chunk_named', 'chunk_operator',
                   'chunk_recency', 'chunk_remembered', 'chunk_region', 'chunk_scope', 'chunk_state', 'chunk_negated', 'chunk_intension')
    RELATION_FIELDS = ('chunk_refs', 'chunk_heads', 'chunk_children', 'reserved',
                       'chunk_read', 'chunk_vine', 'depth')
    M0_FIELDS = IDEA_FIELDS
    M1_FIELDS = RELATION_FIELDS
    # Fields whose empty value is -1; the rest are zero.
    _MINUS = (RULE, ROWS, IDENTITY, PERCEPTS, CHILDREN, OPERATOR)
    # Fields that are not one value for each node of the tree.
    _ROW_FIELDS = (DEPTH, VINE, BLOCK_ENDS, RESERVED, TYPES, REACH, IDEA, READY)


    @staticmethod
    def empty(batch, capacity, width, *, percepts=None, device=None, dtype=torch.float32, nodes=None, order_caps=()):
        """Construction only: B streams × stmCapacity chunks × conceptual width.

        Each chunk has two tagged references, two four-coordinate percept
        bands, the ``percepts`` occurrences a look returned
        (``attendedPercepts`` where not given) and its two children; each row
        has its place. Neither a word count nor a journal length can enlarge
        this set. ``nodes``: the places of the pool (``2 * capacity`` where
        not given, and never fewer).
        """
        shape = (int(batch), max(ParseFrontier.nodes(capacity), int(nodes or 0)))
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
                longs(fill=-1), ParseFrontier.block_ends(batch, order_caps, device), longs(fill=-1), floats(),
                longs((2, 2)), longs(fill=-1), longs(),
                torch.empty((shape[0], 0), dtype=torch.long, device=device), longs(),
                floats((WHERE_WIRES,)), floats((4,)), floats((2,)), longs((2,)),
                torch.full((*shape, int(percepts)), -1, dtype=torch.int32, device=device), floats((int(percepts),)),
                longs((2,), fill=-1), longs(),
                torch.full((shape[0], int(capacity)), -1, dtype=torch.long, device=device),
                longs(fill=-1),
                floats(),
                longs(), longs((2,)), torch.cat((longs((1,)), longs((1,), -1), longs((12,))), -1), floats((STATE_WIRES,)), longs(), floats((int(width), 2)))

    @staticmethod
    def upgrade(state):
        """Migrate old snapshots once. Phase was never perception or attention."""
        if len(state) == len(ParseFrontier.FIELDS) and state[ParseFrontier.INTENSION].ndim == 4:
            return state
        if len(state) not in (26, 28, 29) or state[21].shape != state[ParseFrontier.TRUTH].shape:
            raise ValueError("invalid STM snapshot layout")
        state = (*state[:21], *state[22:])
        if len(state) == ParseFrontier.STATE:
            from FieldLogic import node_state
            evidence = node_state(state[ParseFrontier.TRUTH]) * ParseFrontier.held(state)[..., None]
            state = (*state, evidence, torch.zeros_like(state[ParseFrontier.ROWS]))
        if len(state) == ParseFrontier.INTENSION:
            from Intensions import positive
            state = (*state, positive(state[ParseFrontier.BUFFER]).packed())
        return state

    @staticmethod
    def block_ends(batch, caps, device):
        """Inventory geometry shared by every node, including empty blocks."""
        ends = torch.tensor(tuple(caps), dtype=torch.long, device=device).cumsum(0)
        return ends[None].repeat(int(batch), 1)

    @staticmethod
    def orders(state):
        """Resolve current seats and then the finite operand graph.

        RULE is the grammar operator, never its result. No tick's
        expression order survives in the tree or in its checkpoint.
        """
        return ParseFrontier.types(state)[0]

    @staticmethod
    def types(state):
        if len(state) > ParseFrontier.TYPES:
            return state[ParseFrontier.TYPES].unbind(-1)
        from OrderContract import tree_types
        return tree_types(state)

    @staticmethod
    def nodes(capacity):
        """The fewest places a row's tree is stored in for a vine of
        ``capacity`` entries: a binary tree over them has ``2 * capacity - 1``
        nodes. A model's pool is ``stmNodes`` (:attr:`ShortTermMemory.nodes`)."""
        return 2 * int(capacity)

    @staticmethod
    def entries(state):
        """The vine's bound, ``stmCapacity``: the width of ``VINE``."""
        return state[ParseFrontier.VINE].shape[1]

    @staticmethod
    def room(state):
        """``[B]`` bool: a push can be placed, the vine short of its bound and
        a place free in the tree."""
        return (state[ParseFrontier.DEPTH] < ParseFrontier.entries(state)) & ~ParseFrontier.held(state).all(-1)

    @staticmethod
    def held(state):
        """``[B, C]`` bool: the nodes of each row's tree, those on the vine and
        every child of a held node."""
        from TemporaryPools import BindSymbolLinks
        roots = ParseFrontier.vine(state)
        if state[ParseFrontier.RESERVED].size(1):
            roots = torch.cat((roots, state[ParseFrontier.RESERVED]), 1)
        return BindSymbolLinks.tree_references(roots, state[ParseFrontier.CHILDREN]) > 0

    @staticmethod
    def parents(state):
        """A deterministic representative parent for prefix presentation.
        Ownership and clause traversal use all edges, including shared ones.
        """
        children = state[ParseFrontier.CHILDREN]
        B, C = children.shape[:2]
        slots = torch.arange(C, device=children.device)[None, :, None].expand(B, C, 2)
        out = torch.full((B, C + 1), -1, dtype=torch.long, device=children.device)
        target = torch.where(children >= 0, children, C)
        return out.scatter_reduce(1, target.flatten(1), slots.flatten(1), reduce='amin', include_self=False)[:, :C]

    @staticmethod
    def vine(state):
        """Ordered pass-through indices relative to MTM's tree bank."""
        return state[ParseFrontier.ROOTS]

    @staticmethod
    def positions(state):
        """Transient node-to-position view. The root array is authoritative."""
        roots = ParseFrontier.vine(state)
        B, N = state[ParseFrontier.ROWS].shape
        positions = index_range(roots.shape[1], roots.device)[None].expand_as(roots)
        return roots.new_full((B, N + 1), -1).scatter(
            1, torch.where(roots >= 0, roots, N), positions)[:, :N]

    @staticmethod
    def root_mask(state):
        return ParseFrontier.positions(state) >= 0

    @staticmethod
    def with_roots(state, roots):
        """Install the ordered root array and its occupied length."""
        result = list(state)
        result[ParseFrontier.ROOTS] = roots.reshape(-1).view_as(roots)
        result[ParseFrontier.DEPTH] = (roots >= 0).sum(1)
        return tuple(result)

    @staticmethod
    def resume(state, node, gate):
        """Select a suspended root or retain a shared operand as a new root.

        Move it to the grammar's application end, preserving all other
        roots in order. A full array still allows an existing root to move.
        """
        roots = ParseFrontier.vine(state)
        node = node.reshape(-1)
        held = ParseFrontier.held(state)
        exists = (node >= 0) & (node < held.shape[1])
        held_here = held.gather(1, node.clamp(0, held.shape[1]-1)[:, None])[:, 0]
        match = roots == node[:, None]
        depth = state[ParseFrontier.DEPTH]
        last = depth - match.any(-1).long()
        take = gate.reshape(-1).bool() & exists & held_here & (last < roots.shape[1])
        indices = index_range(roots.shape[1], roots.device)[None]
        move = (match.long().cumsum(1) > 0) & (indices < last[:, None])
        shifted = torch.where(move, roots.roll(-1, 1), roots)
        selected = torch.where(indices == last[:, None], node[:, None], shifted)
        return ParseFrontier.with_roots(state, torch.where(take[:, None], selected, roots))

    @staticmethod
    def flat_view(state):
        """Compact all held tree nodes ``[B, C]`` into fixed width ``K = 2 * stmCapacity``."""
        held = ParseFrontier.held(state)
        B, C = held.shape
        K = min(C, ParseFrontier.nodes(ParseFrontier.entries(state)))
        slots = torch.arange(C, device=held.device)[None].expand_as(held)
        nodes = torch.where(held, slots, C).sort(-1).values[:, :K]
        valid = nodes < C
        safe = nodes.clamp_max(C - 1)
        idx_k = torch.arange(K, device=held.device)[None].expand(B, K)
        inv = torch.full((B, C + 1), -1, dtype=torch.long, device=held.device).scatter(
            1, torch.where(valid, safe, C), idx_k)
        gather = ParseFrontier.gather
        intension = gather(state[ParseFrontier.BUFFER], safe) * valid[..., None]
        evidence = gather(state[ParseFrontier.TRUTH], safe) * valid[..., None]
        order = torch.where(valid, gather(ParseFrontier.orders(state), safe), -1)
        concept = torch.where(valid, gather(state[ParseFrontier.ROWS], safe), -1)
        identity = torch.where(valid, gather(state[ParseFrontier.IDENTITY], safe), -1)
        activity = gather(state[ParseFrontier.ACTIVATIONS], safe) * valid
        where = gather(state[ParseFrontier.WHERE], safe) * valid[..., None]
        when = gather(state[ParseFrontier.WHEN], safe) * valid[..., None]
        raw_children = gather(state[ParseFrontier.CHILDREN], safe)
        children = torch.where(
            valid[..., None] & (raw_children >= 0),
            inv.gather(1, raw_children.clamp(0, C - 1).flatten(1)).reshape(B, K, 2),
            -1,
        )
        refs = torch.where(valid[..., None, None], gather(state[ParseFrontier.REFS], safe), 0)
        op = torch.where(valid, gather(state[ParseFrontier.OPERATOR], safe), -1)
        recency = gather(state[ParseFrontier.RECENCY], safe) * valid if len(state) > ParseFrontier.RECENCY else None
        remembered = (gather(state[ParseFrontier.REMEMBERED], safe) * valid
                      if len(state) > ParseFrontier.REMEMBERED else None)
        raw_vine = ParseFrontier.vine(state)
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
            depth=state[ParseFrontier.DEPTH],
            state=gather(state[ParseFrontier.STATE], safe) * valid[..., None],
            negated=gather(state[ParseFrontier.NEGATED], safe) * valid,
            recency=recency,
            remembered=remembered,
            region=gather(state[ParseFrontier.REGION], safe) * valid[..., None],
        )

    @staticmethod
    def set_attention(state, slot, attention, gate):
        current = ParseFrontier.gather(state[ParseFrontier.STATE], slot.clamp_min(0))
        value = torch.cat((current[..., :2], attention.to(current)), -1)
        result = list(state)
        result[ParseFrontier.STATE] = ParseFrontier.write(state[ParseFrontier.STATE], slot, value, gate & (slot >= 0))
        return tuple(result)

    @staticmethod
    def attend(state, symbols):
        """Read this pass's FA at node addresses, without rewriting their OA."""
        rows = state[ParseFrontier.ROWS]
        valid = (rows >= 0) & (rows < symbols.size(1)) & ParseFrontier.held(state)
        attention = symbols.gather(1, rows.clamp(0, symbols.size(1)-1)[..., None].expand(-1, -1, 2))
        attention = torch.where(state[ParseFrontier.NEGATED][..., None].bool(), attention.flip(-1), attention)
        old = state[ParseFrontier.STATE]
        updated = torch.cat((old[..., :2], torch.where(valid[..., None], attention.to(old), old[..., 2:])), -1)
        result = list(state)
        result[ParseFrontier.STATE] = updated
        return tuple(result)

    @staticmethod
    def logic_lanes(state, *, mode='not-both', beta=1., negate=False):
        from FieldLogic import logic_lanes
        bias = (1 - 2 * state[ParseFrontier.NEGATED]) * beta
        return logic_lanes(state[ParseFrontier.STATE], mode=mode, beta=bias, negate=negate)

    @staticmethod
    def named(state):
        """``[B, C]`` bool: the held nodes that hold their identity's value."""
        return ParseFrontier.held(state) & (state[ParseFrontier.NAMED] > 0)

    @staticmethod
    def leaf_order(state, value=None):
        """Each row's leaves in the order a preorder walk meets them (root,
        then left, then right), ``[B, C]`` slots (``-1`` after them): every
        vine entry's subtree in the vine's order, each rule node's left
        before its right. A leaf is a held node with no child.
        Each node's count of leaves, then the place of its first leaf, by
        rounds of relaxation over the children and the vine; a write that
        lands nowhere goes to a spare column."""
        children, stack = state[ParseFrontier.CHILDREN], ParseFrontier.positions(state)
        B, C = stack.shape
        held = ParseFrontier.held(state)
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
        target = ParseFrontier.at(state, torch.where(kind == 2, choice.position, 0))
        made = ParseFrontier.gather(state[ParseFrontier.CHILDREN][..., 0], target.clamp_min(0)[:, None])[:, 0] >= 0
        result = list(state)
        result[ParseFrontier.OPERATOR] = ParseFrontier.write(
            state[ParseFrontier.OPERATOR], target, operator.to(target.device), active & (target >= 0) & made)
        contract = getattr(choice, 'rule_id', None)
        if contract is not None:
            result[ParseFrontier.RULE] = ParseFrontier.write(
                state[ParseFrontier.RULE], target, contract, active & (target >= 0) & made)
        referent_row = getattr(choice, 'referent_row', None)
        if referent_row is not None:
            seat = referent_row.to(target.device)
            result[ParseFrontier.ROWS] = ParseFrontier.write(
                state[ParseFrontier.ROWS], target, seat, active & (target >= 0) & made & (seat >= 0))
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
        children, stack, depth = state[ParseFrontier.CHILDREN], ParseFrontier.positions(state), state[ParseFrontier.DEPTH]
        B, C = stack.shape
        rounds = max(1, C.bit_length())
        if parent is None:
            parent = ParseFrontier.parents(state)
        # The prefix reader visits each seat once. Give active roots
        # precedence, then choose a deterministic parent for shared nodes.
        parent = torch.where(stack >= 0, -1, parent)
        held = (stack >= 0) | (parent >= 0)
        left, right = children[..., 0], children[..., 1]
        here = torch.arange(C, device=stack.device)[None]
        left = torch.where(parent.gather(1, left.clamp_min(0)) == here, left, -1)
        right = torch.where((right != left) & (parent.gather(1, right.clamp_min(0)) == here), right, -1)
        only_right = (left < 0) & (right >= 0)
        left, right = torch.where(only_right, right, left), torch.where(only_right, -1, right)
        if right_first is not None:
            # A pending operator may have only one child. Visit whichever
            # child is present without changing the stored grammatical roles.
            reverse = (right_first | (left < 0)) & (right >= 0)
            left, right = torch.where(reverse, right, left), torch.where(reverse, left, right)
        slots = torch.arange(C, device=stack.device)[None].expand(B, C)
        above = parent.clamp_min(0)
        sibling = right.gather(1, above)
        direct = (parent >= 0) & (left.gather(1, above) == slots) & (sibling >= 0)
        vine = ParseFrontier.vine(state)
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
        node): what ``act``, ``apply`` and ``dequeue`` remove."""
        return torch.where(state[ParseFrontier.DEPTH] > 0, ParseFrontier.vine(state)[:, 0], -1)

    @staticmethod
    def remembered(state, *, root=None):
        """``[B]`` bool: whether each row's root has been recorded by
        ``remember`` as it stands (false with no root)."""
        root = ParseFrontier.root(state) if root is None else root
        flag = state[ParseFrontier.REMEMBERED].gather(1, root.clamp_min(0)[:, None])[:, 0]
        return (root >= 0) & (flag > 0)

    @staticmethod
    def mark_remembered(state, gate, *, root=None):
        """Set the flag on each gated row's root. Nothing else of STM changes."""
        root = ParseFrontier.root(state) if root is None else root
        result = list(state)
        result[ParseFrontier.REMEMBERED] = ParseFrontier.write(
            state[ParseFrontier.REMEMBERED], root, torch.ones_like(root), gate.reshape(-1).bool() & (root >= 0))
        return tuple(result)

    @staticmethod
    def conjoin(state, gate, left, right, *, op_concept=-1, rule=-1, order=1):
        """Link two remembered clause roots under a new S1 ``conjunction`` node in STM.

        Used when ``parallel_wff`` is enabled and a sentence calls ``remember()``
        multiple times so the single STM WFF tree holds one conjoined sentence.
        """
        free = (~ParseFrontier.held(state)).any(-1)
        live = gate.reshape(-1).bool() & (left >= 0) & (right >= 0) & (left != right) & free
        if not bool(live.any()):
            return state, torch.where(gate.reshape(-1).bool(), right, -1)
        state, conj = ParseFrontier.allocate_chunk(state, live)
        result = list(state)
        pair = torch.stack((left.clamp_min(0), right.clamp_min(0)), -1)
        result[ParseFrontier.CHILDREN] = ParseFrontier.write(state[ParseFrontier.CHILDREN], conj, pair, live)
        if op_concept >= 0:
            op_val = torch.full_like(conj, int(op_concept))
            result[ParseFrontier.OPERATOR] = ParseFrontier.write(state[ParseFrontier.OPERATOR], conj, op_val, live)
        if rule >= 0:
            rule_val = torch.full_like(conj, int(rule))
            result[ParseFrontier.RULE] = ParseFrontier.write(state[ParseFrontier.RULE], conj, rule_val, live)
        l_buf = ParseFrontier.gather(state[ParseFrontier.INTENSION], left.clamp_min(0)[:, None])[:, 0]
        r_buf = ParseFrontier.gather(state[ParseFrontier.INTENSION], right.clamp_min(0)[:, None])[:, 0]
        result = ParseFrontier.put(result, conj, {ParseFrontier.INTENSION: 0.5 * (l_buf + r_buf)}, live)
        l_truth = ParseFrontier.gather(state[ParseFrontier.TRUTH], left.clamp_min(0)[:, None])[:, 0]
        r_truth = ParseFrontier.gather(state[ParseFrontier.TRUTH], right.clamp_min(0)[:, None])[:, 0]
        c_truth = torch.stack((torch.minimum(l_truth[:, 0], r_truth[:, 0]),
                               torch.maximum(l_truth[:, 1], r_truth[:, 1])), -1)
        result[ParseFrontier.TRUTH] = ParseFrontier.write(state[ParseFrontier.TRUTH], conj, c_truth, live)
        # Conjoin OA and FA separately. Relational truth may have been measured.
        lhs = ParseFrontier.gather(state[ParseFrontier.STATE], left.clamp_min(0))
        rhs = ParseFrontier.gather(state[ParseFrontier.STATE], right.clamp_min(0))
        paired = torch.stack((torch.minimum(lhs[:, ::2], rhs[:, ::2]),
                              torch.maximum(lhs[:, 1::2], rhs[:, 1::2])), -1)
        result[ParseFrontier.STATE] = ParseFrontier.write(state[ParseFrontier.STATE], conj, paired.flatten(1), live)
        result[ParseFrontier.REMEMBERED] = ParseFrontier.write(state[ParseFrontier.REMEMBERED], conj, torch.ones_like(conj), live)
        roots = ParseFrontier.vine(tuple(result))
        depth = result[ParseFrontier.DEPTH]
        # Replace left/right on the vine with conj at the head if present, keeping a single conjoined root.
        pos = torch.arange(roots.shape[1], device=conj.device)[None]
        keep = (roots >= 0) & (roots != left[:, None]) & (roots != right[:, None])
        kept = torch.where(keep, roots, -1)
        # Compact kept entries after conj at position 0.
        order_idx = (~keep).long() * roots.shape[1] + pos
        compacted = kept.gather(1, order_idx.argsort(1))
        new_roots = torch.cat((conj[:, None], compacted[:, :-1]), 1)
        result[ParseFrontier.ROOTS] = torch.where(live[:, None], new_roots, roots)
        new_depth = (keep.sum(-1) + 1).clamp_max(roots.shape[1])
        result[ParseFrontier.DEPTH] = torch.where(live, new_depth, depth)
        return tuple(result), torch.where(live, conj, right)

    @staticmethod
    def closed(state, *, pending=None, modifier=None, under=None, root=None):
        """``[B]`` bool: whether each row's root is a clause that can be
        remembered: there is a root, and no node at or under it holds an
        operator without an operand. A leaf is closed.

        ``pending``: the operator of an application that waits for its
        operand (``PartsOfSpeech`` ``pending``), a concept, ``None`` where
        the grammar has none. Such a node holds its cue as its child, so it
        has a child and still waits: it is closed only once a ``modifier``
        (that operator's concept) holds it on the right and its operand,
        the head, on the left."""
        root = ParseFrontier.root(state) if root is None else root
        slots = torch.arange(state[ParseFrontier.ROWS].shape[1], device=root.device)[None]
        if under is None:
            under = ParseFrontier.under(state, (root >= 0)[:, None] & (slots == root[:, None]))
        operator, children = state[ParseFrontier.OPERATOR], state[ParseFrontier.CHILDREN]
        waiting = (operator >= 0) & (children[..., 0] < 0)
        if pending is not None:
            cue = (operator == pending) & (pending >= 0)
            if modifier is not None:
                # A pending root is still open even if another root
                # has consumed it. Check each use within this clause.
                left, right = children.unbind(-1)
                takes = (operator == modifier) & (modifier >= 0) & (left >= 0)
                bad_left = (left >= 0) & cue.gather(1, left.clamp_min(0))
                bad_right = (right >= 0) & cue.gather(1, right.clamp_min(0)) & ~takes
                cue = (cue & (slots == root[:, None])) | bad_left | bad_right
            waiting = waiting | cue
        return (root >= 0) & ~(under & waiting).any(-1)

    @staticmethod
    def clause(state, *, root=None):
        """The tree at each row's root, as ``remember`` records it: the nodes
        at and under the root (``held`` ``[B, C]``), the root's slot ``[B]``,
        and for every node its intension, children, operator, order,
        evidence, place and time, zero or ``-1`` off the tree. Children are
        slots of the same record."""
        root = ParseFrontier.root(state) if root is None else root
        slots = torch.arange(state[ParseFrontier.ROWS].shape[1], device=root.device)[None]
        held = ParseFrontier.under(state, (root >= 0)[:, None] & (slots == root[:, None]))
        def keep(field, fill=0):
            value = state[field]
            mask = held.reshape(*held.shape, *([1] * (value.ndim - 2)))
            return torch.where(mask, value, fill)
        return dict(held=held, root=root, nodes=keep(ParseFrontier.BUFFER), children=keep(ParseFrontier.CHILDREN, -1),
                    operator=keep(ParseFrontier.OPERATOR, -1), orders=torch.where(held, ParseFrontier.orders(state), -1),
                    rows=keep(ParseFrontier.ROWS, -1), rule=keep(ParseFrontier.RULE, -1),
                    refs=keep(ParseFrontier.REFS), identity=keep(ParseFrontier.IDENTITY, -1), heads=keep(ParseFrontier.HEADS),
                    truth=keep(ParseFrontier.TRUTH), where=keep(ParseFrontier.WHERE), when=keep(ParseFrontier.WHEN))

    @staticmethod
    def spoken(state, gate):
        """The nodes ``act`` speaks under each gated row's root, in the order
        a preorder walk meets them (:meth:`prefix`), so the surface order is
        the tree's: each node that holds percepts, and each leaf that holds a
        value alone (a part a reverse rule left, :meth:`split`). Returns the
        nodes ``[B, K]`` and which are present ``[B, K]``, ``K`` at most two
        for each entry of the vine. A node with children and no percepts is
        never one: it is spoken by its leaves."""
        root = ParseFrontier.root(state)
        C = state[ParseFrontier.ROWS].shape[1]
        slots = torch.arange(C, device=root.device)[None]
        at = (gate.reshape(-1).bool() & (root >= 0))[:, None] & (slots == root[:, None])
        speaks = ParseFrontier.under(state, at) & ((state[ParseFrontier.PERCEPTS] >= 0).any(-1)
                                               | (state[ParseFrontier.CHILDREN][..., 0] < 0))
        order = ParseFrontier.prefix(state)
        chosen = (order >= 0) & speaks.gather(1, order.clamp_min(0))
        K = min(C, ParseFrontier.nodes(ParseFrontier.entries(state)))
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
        nodes, present = ParseFrontier.spoken(state, gate)
        percepts = ParseFrontier.gather(state[ParseFrontier.PERCEPTS], nodes)
        held = present[..., None] & (percepts >= 0)
        holds = held.any(-1, keepdim=True)
        return (torch.where(held, percepts, -1),
                ParseFrontier.gather(state[ParseFrontier.PERCEPT_ACTIVITY], nodes) * held,
                ParseFrontier.gather(state[ParseFrontier.WHERE], nodes) * holds)

    @staticmethod
    def unspoken(state, gate):
        """The leaves under each gated row's root that hold a value and no
        percepts, in the columns of :meth:`act`: their values ``[B, K, D]``,
        their ``.where`` bands ``[B, K, wires]`` and which columns they are
        ``[B, K]``."""
        nodes, present = ParseFrontier.spoken(state, gate)
        alone = present & ~(ParseFrontier.gather(state[ParseFrontier.PERCEPTS], nodes) >= 0).any(-1)
        return (ParseFrontier.gather(state[ParseFrontier.BUFFER], nodes) * alone[..., None],
                ParseFrontier.gather(state[ParseFrontier.WHERE], nodes) * alone[..., None], alone)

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
        under it: ``dequeue`` compiles/retires it, ``act`` and ``apply`` remove it
        after using it. The entry after it is the root."""
        root = ParseFrontier.root(state)
        slots = torch.arange(state[ParseFrontier.ROWS].shape[1], device=root.device)[None]
        return ParseFrontier.clear(state, (gate.reshape(-1).bool() & (root >= 0))[:, None] & (slots == root[:, None]))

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
        root = ParseFrontier.root(state)
        binary = binary.reshape(-1).bool()
        slots = torch.arange(state[ParseFrontier.ROWS].shape[1], device=root.device)[None]
        at = (root >= 0)[:, None] & (slots == root[:, None])
        parts = 1 + binary.long()
        free = (~ParseFrontier.held(state) | ParseFrontier.released(state, at)).sum(-1)
        live = (gate.reshape(-1).bool() & (root >= 0) & (free >= parts)
                & (~binary | (state[ParseFrontier.DEPTH] < ParseFrontier.entries(state))))
        split_state = ParseFrontier.gather(state[ParseFrontier.STATE], root.clamp_min(0))
        state = ParseFrontier.clear(state, at & live[:, None])
        made = []
        # Each part is allocated at the end of the vine, so that the second
        # allocation cannot take the first's place; then the parts move to
        # the head, preserving the split root's ``.state``.
        for take, value in ((live, left), (live & binary, right)):
            depth = state[ParseFrontier.DEPTH]
            state, node = ParseFrontier.allocate_chunk(state, take)
            result = list(state)
            result[ParseFrontier.ROOTS] = ParseFrontier.write(ParseFrontier.vine(state), depth, node, take)
            from Intensions import Intension, collapse_edge
            if isinstance(value, Intension):
                # Binary inverses return graph coordinates, which may be signed.
                point = torch.where(binary[:, None], value.pos, collapse_edge(value))
                members = {ParseFrontier.BUFFER: point.to(state[ParseFrontier.BUFFER]),
                           ParseFrontier.INTENSION: value.packed().to(state[ParseFrontier.INTENSION])}
            else:
                members = {ParseFrontier.BUFFER: value.to(state[ParseFrontier.BUFFER])}
            result = ParseFrontier.put(result, node, members, take)
            result[ParseFrontier.STATE] = ParseFrontier.write(result[ParseFrontier.STATE], node, split_state, take)
            result[ParseFrontier.DEPTH] = depth + take.long()
            state = tuple(result)
            made.append(node)
        first, second = made
        roots = ParseFrontier.vine(state)
        pos = torch.arange(roots.shape[1], device=root.device)[None]
        source = (pos - parts[:, None]).clamp_min(0)
        ordered = torch.where(pos == 0, first[:, None],
                              torch.where((pos == 1) & binary[:, None], second[:, None],
                                          roots.gather(1, source)))
        valid = live[:, None] & (pos < state[ParseFrontier.DEPTH][:, None])
        state = ParseFrontier.with_roots(state, torch.where(valid, ordered, roots))
        return ParseFrontier.read(state, torch.stack((first, second), -1), torch.stack((live, live & binary), -1))

    @staticmethod
    def binary_roots(state):
        """All live binary subtrees, including those below a vine root."""
        return ParseFrontier.held(state) & (state[ParseFrontier.CHILDREN][..., 1] >= 0)

    @staticmethod
    def swap_node(state, query):
        """The node a swap acts on, ``[B]`` (``-1`` none): of the held nodes a
        binary rule made, the one whose value best matches ``query`` ``[B, D]``,
        a score for each node as the bind menu scores chunks."""
        value = state[ParseFrontier.BUFFER]
        width = min(value.shape[-1], query.shape[-1])
        score = (value[..., :width] * query[:, None, :width].to(value)).sum(-1)
        binary = ParseFrontier.binary_roots(state)
        score = score.detach().masked_fill(~binary, -torch.inf)
        return torch.where(binary.any(-1), score.argmax(-1), -1)


    @staticmethod
    def locate(state, where, *, band=WHERE):
        """Resolve an occupied chunk by an exact where or when band."""
        if band not in (ParseFrontier.WHERE, ParseFrontier.WHEN):
            raise ValueError('chunk lookup requires the WHERE or WHEN band')
        where = (where.to(state[band]) if torch.is_tensor(where) else
                 torch.as_tensor(where, device=state[band].device, dtype=state[band].dtype))
        where = where.expand(state[band].shape[0], state[band].shape[-1])
        match = (state[band] == where[:, None]).all(-1) & (state[ParseFrontier.READ] > 0)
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
        streams = index_range(value.shape[0], device=indices.device)
        return value[streams.reshape(-1, *([1] * (indices.ndim - 1))), indices]


    @staticmethod
    def at(state, position=0):
        """The node at a newest-first vine position (0 the end); -1 when absent."""
        depth = state[ParseFrontier.DEPTH]
        if isinstance(position, int):
            place = depth - (1 + position)
        elif torch.is_tensor(position) and position.device == depth.device:
            place = depth - 1 - position
        else:
            place = depth - 1 - torch.as_tensor(position, device=depth.device)
        roots = ParseFrontier.vine(state)
        idx = roots.gather(1, place.clamp(0, roots.shape[1]-1)[:, None])[:, 0]
        return torch.where((place >= 0) & (place < roots.shape[1]), idx, -1)

    @staticmethod
    def stack_indices(state):
        """Active symbols from the application end, padded with -1."""
        roots = ParseFrontier.vine(state)
        place = state[ParseFrontier.DEPTH][:, None] - 1 - index_range(roots.shape[1], roots.device)[None]
        return torch.where(place >= 0, roots.gather(1, place.clamp_min(0)), -1)

    @staticmethod
    def scope(state):
        """Newest-first clause view of the physical nodes, padded for the chooser."""
        C = ParseFrontier
        ids = C.stack_indices(state)
        bank = state[C.SCOPE]
        ids = torch.nn.functional.pad(ids, (0, bank.size(1) - ids.size(1)), value=-1)
        empty = torch.cat((torch.zeros_like(bank[:, :1, :1]), -torch.ones_like(bank[:, :1, :1]),
                           torch.zeros_like(bank[:, :1, 2:])), -1)
        return torch.where((ids >= 0)[..., None], C.gather(bank, ids.clamp_min(0)), empty)

    @staticmethod
    def set_head_scope(state, value, gate):
        """A deposit or a reduction initializes only its newly allocated root."""
        C = ParseFrontier
        out = list(state)
        out[C.SCOPE] = C.write(state[C.SCOPE], C.at(state), value, gate)
        return tuple(out)

    @staticmethod
    def with_scope(state, scope):
        """Scatter only roots. Internal operands retain their original provenance."""
        C = ParseFrontier
        out = list(state)
        bank = state[C.SCOPE]
        ids = C.stack_indices(state)
        dest = torch.where(ids >= 0, ids, bank.size(1))
        src = scope[:, :ids.size(1)]
        out[C.SCOPE] = torch.cat((bank, bank[:, :1]), 1).scatter(
            1, dest[..., None].expand_as(src), src)[:, :bank.size(1)]
        return tuple(out)

    @staticmethod
    def push_head(state, word, gate):
        index = ParseFrontier.at(state)
        if not torch.is_tensor(word) or word.device != index.device:
            word = torch.as_tensor(word, device=index.device)
        word = word.expand_as(index)
        head = torch.stack((torch.full_like(index, OCCURRENCE), word), -1)
        result = list(state)
        result[ParseFrontier.HEADS] = ParseFrontier.write(state[ParseFrontier.HEADS], index, head, gate.reshape(-1))
        return tuple(result)

    @staticmethod
    def record_arrival(events, position, order, depth, committed):
        """One parse address per source position, even for several percepts.

        An operator already refers to the first arrival. Replacing its stamp
        would move its operand past the operator in program().
        """
        seen = events[..., 0] >= 0
        first = committed & ~seen.gather(1, position[:, None]).squeeze(1)
        stamp = torch.stack((order.amax(-1) + 1, seen.sum(-1), depth), -1)
        return ParseFrontier.write(events, position, stamp, first)

    @staticmethod
    def stamp_head(state, position, column, applied, active, order):
        """A swap advances the clock without allocating a relation."""
        C = ParseFrontier
        col = column.expand_as(applied)
        order = C.write(order, col, order.amax(-1) + 1, applied)
        head = torch.stack((torch.full_like(col, RELATION), 2 * col + 1), -1)
        out = list(state)
        out[C.HEADS] = C.write(state[C.HEADS], C.at(state, position), head, active)
        return tuple(out), order

    @staticmethod
    def parse_roots(state):
        ids = ParseFrontier.vine(state)
        heads = ParseFrontier.gather(state[ParseFrontier.HEADS], ids.clamp_min(0))
        return torch.where((ids >= 0)[..., None], heads, 0)

    @staticmethod
    def pairs(state, width):
        """Project the final physical links once, including swaps and shared operands."""
        C = ParseFrontier
        heads, links, op = state[C.HEADS], state[C.CHILDREN], state[C.OPERATOR]
        left = C.gather(heads, links[..., 0].clamp_min(0))
        right = C.gather(heads, links[..., 1].clamp_min(0))
        addr = heads[..., 1]
        live = (heads[..., 0] == RELATION) & (links[..., 0] >= 0) & (addr < width) & (addr >= 0)
        binary = live & (links[..., 1] >= 0)
        operand = torch.where(binary[..., None],
                              torch.stack((torch.full_like(addr, RELATION), addr - 1), -1), left)
        parent = torch.stack((torch.stack((torch.full_like(op, SYMBOL), op), -1), operand), -2)
        rows = torch.cat((torch.stack((left, right), -2), parent), 1)
        dest = torch.cat((torch.where(binary, addr - 1, width), torch.where(live, addr, width)), 1)
        table = heads.new_zeros(heads.size(0), width + 1, 2, 2)
        return table.scatter(1, dest[..., None, None].expand_as(rows), rows)[:, :width]

    @staticmethod
    def by_node(state, positional):
        """A newest-first vine view ``[B, stmCapacity, ...]`` laid on the
        tree's places ``[B, C, ...]``: each position's value at its node,
        zero at every node off the vine."""
        indices = ParseFrontier.stack_indices(state)
        B, C = state[ParseFrontier.ROWS].shape
        out = positional.new_zeros(B, C + 1, *positional.shape[2:])
        target = torch.where(indices >= 0, indices, C)
        target = target.reshape(*target.shape, *([1] * (positional.ndim - 2))).expand_as(positional)
        return out.scatter(1, target, positional)[:, :C]

    @staticmethod
    def stack_view_with_indices(state, *, orders=None):
        """Return ``(stack_view, stack_indices)`` while computing stack indices once."""
        indices = ParseFrontier.stack_indices(state)
        result = []
        # Keep the six-field read interface used by the chooser and checkpoints.
        # The grammar reads the same live order as the conceptual operand.
        if orders is None:
            orders = ParseFrontier.orders(state)
        for field, value in enumerate((*state[:2], orders, orders, *state[4:6])):
            if field == ParseFrontier.DEPTH:
                result.append(value)
                continue
            member = ParseFrontier.gather(value, indices.clamp_min(0))
            mask = (indices >= 0).reshape(*indices.shape, *([1]*(value.ndim-2)))
            result.append(torch.where(mask, member, -1 if field in (2, 3, ParseFrontier.ROWS) else 0))
        return tuple(result), indices

    @staticmethod
    def buffer_stack_view(state):
        """A read-only positional view of only ``ParseFrontier.BUFFER``."""
        indices = ParseFrontier.stack_indices(state)
        value = state[ParseFrontier.BUFFER]
        member = ParseFrontier.gather(value, indices.clamp_min(0))
        mask = (indices >= 0).reshape(*indices.shape, *([1] * (value.ndim - 2)))
        return torch.where(mask, member, 0)

    @staticmethod
    def stack_view(state):
        """A read-only positional view for grammar and legacy stack consumers."""
        return ParseFrontier.stack_view_with_indices(state)[0]

    @staticmethod
    def parse_table_empty(state, width: int, *, dtype=torch.float32, fill=0):
        """``[B, stmNodes, width]`` parse table indexed by STM tree node slot."""
        B, C = state[ParseFrontier.ROWS].shape
        return state[ParseFrontier.BUFFER].new_full((B, C, int(width)), fill, dtype=dtype)

    @staticmethod
    def parse_write(table, physical, values, gate):
        """Write ``values`` ``[B, width]`` at node ``physical`` ``[B]`` where ``gate`` ``[B]``."""
        return ParseFrontier.write(table, physical, values.to(table), gate)

    @staticmethod
    def parse_read(table, physical):
        """Gather ``[B, width]`` from node ``physical`` ``[B]`` (zeros where ``physical < 0``)."""
        valid = physical >= 0
        gathered = ParseFrontier.gather(table, physical.clamp_min(0)[:, None])[:, 0]
        return torch.where(valid.reshape(-1, *([1] * (gathered.ndim - 1))), gathered, 0)


    @staticmethod
    def request_width(capacity, width):
        """The width of :meth:`request_view` for a stack of ``capacity``
        entries of ``width`` values: each entry's value and six scalars, and
        the depth."""
        return int(capacity) * (int(width) + 6) + 1 if int(capacity) else 0

    @staticmethod
    def request_view(state):
        """The whole stack as ``look`` reads it, ``[B, capacity * (width +
        6) + 1]``, detached. Entries are taken newest first by stack
        position; for each, its value (BUFFER), its occupancy (one where an
        entry is at that position), its order and grammar order (each plus
        one, so that none is zero), its activation and the kinds of its two
        references (REFS); a position with no entry is all zeros. The
        depth closes it."""
        state = tuple(value.detach() for value in state)
        view, indices = ParseFrontier.stack_view_with_indices(state)
        present = indices >= 0
        kinds = ParseFrontier.gather(state[ParseFrontier.REFS][..., 0], indices.clamp_min(0))      # [B, C, 2]
        kinds = torch.where(present[..., None], kinds, 0)
        buffer = view[ParseFrontier.BUFFER]
        scalars = torch.stack((present.to(buffer), (view[2] + 1).to(buffer),
                               (view[3] + 1).to(buffer), view[ParseFrontier.ACTIVATIONS].to(buffer),
                               *kinds.to(buffer).unbind(-1)), -1)
        entries = torch.cat((buffer, scalars), -1).flatten(1)
        return torch.cat((entries, view[ParseFrontier.DEPTH].to(buffer)[:, None]), -1)


    @staticmethod
    def seat(size, indices, gate):
        """``[B, size]``: the one place ``indices`` names in each gated row."""
        positions = index_range(size, device=indices.device)[None]
        return gate.reshape(-1, 1) & (indices[:, None] >= 0) & (positions == indices[:, None])

    @staticmethod
    def write(value, indices, member, gate):
        mask = ParseFrontier.seat(value.shape[1], indices, gate)
        return torch.where(mask.reshape(*mask.shape, *([1]*(value.ndim-2))), member[:, None], value)

    @staticmethod
    def put(state, indices, members, gate):
        """Write each field's member at one node, ``members`` by field."""
        from Intensions import Intension, positive, collapse_edge
        state = list(state)
        members = dict(members)
        if ParseFrontier.INTENSION in members:
            if ParseFrontier.BUFFER not in members:
                members[ParseFrontier.BUFFER] = collapse_edge(Intension.from_packed(members[ParseFrontier.INTENSION]))
        elif ParseFrontier.BUFFER in members:
            buf = members[ParseFrontier.BUFFER]
            if isinstance(buf, Intension):
                members[ParseFrontier.INTENSION] = buf.packed()
                members[ParseFrontier.BUFFER] = collapse_edge(buf)
            else:
                members[ParseFrontier.INTENSION] = torch.stack((buf, torch.zeros_like(buf)), -1)
        if members:
            mask = ParseFrontier.seat(state[ParseFrontier.ROWS].shape[1], indices, gate)
            for field, member in members.items():
                value = state[field]
                state[field] = torch.where(mask.reshape(*mask.shape, *([1]*(value.ndim-2))), member[:, None], value)
        return state


    @staticmethod
    def under(state, mask):
        """All descendants including the starting nodes, following both edges."""
        from TemporaryPools import BindSymbolLinks
        return BindSymbolLinks.reachable(state[ParseFrontier.CHILDREN], mask)

    @staticmethod
    def released(state, mask):
        """A parent or another root can still hold any of the selected nodes."""
        from HostReads import free
        from TemporaryPools import BindSymbolLinks
        starts = ParseFrontier.root_mask(state) & ~mask
        if free(mask):
            return ParseFrontier.under(state, mask) & ~ParseFrontier.under(state, starts)
        closure = BindSymbolLinks.closure(state[ParseFrontier.CHILDREN])
        return BindSymbolLinks.below(closure, mask) & ~BindSymbolLinks.below(closure, starts)

    @staticmethod
    def clear(state, mask):
        """Release roots and reclaim only nodes with no remaining owner."""
        roots = ParseFrontier.vine(state)
        kept = (roots >= 0) & ~mask.gather(1, roots.clamp_min(0))
        # Stable compaction. Discarded entries all write the spare column.
        K = roots.shape[1]
        dst = torch.where(kept, kept.long().cumsum(1) - 1, K)
        compact = roots.new_full((len(roots), K + 1), -1).scatter(1, dst, roots)
        result = ParseFrontier._initialize_nodes(state, ParseFrontier.released(state, mask))
        return ParseFrontier.with_roots(result, compact[:, :K])

    @staticmethod
    def _initialize_nodes(state, mask, members=None):
        """Initialize selected nodes once, clearing every unspecified field."""
        result = list(state)
        masks = {}
        for field, value in enumerate(state):
            if field in ParseFrontier._ROW_FIELDS:
                continue
            ndim = value.ndim
            selected = masks.get(ndim)
            if selected is None:
                selected = masks[ndim] = mask.reshape(*mask.shape, *([1] * (ndim - 2)))
            fill = -1 if field in ParseFrontier._MINUS else 0
            if field == ParseFrontier.SCOPE:
                fill = -(torch.arange(value.size(-1), device=value.device) == 1).long()
            if members is not None and field in members:
                fill = members[field][:, None]
            result[field] = torch.where(selected, fill, value)
        return tuple(result)

    @staticmethod
    def allocate_chunk(state, gate):
        """Reserve one free pass-through seat without disturbing live edges."""
        from TemporaryPools import BindSymbolLinks
        index = BindSymbolLinks.reserve_tree(ParseFrontier.held(state), state[ParseFrontier.READ], gate)
        mask = torch.arange(state[ParseFrontier.BUFFER].shape[1], device=index.device)[None] == index[:, None]
        return ParseFrontier._initialize_nodes(state, mask), index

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
        count = state[ParseFrontier.READ].amax(-1)+1 if count is None else torch.as_tensor(count, device=indices.device).expand(indices.shape[0])
        positions = index_range(state[ParseFrontier.ROWS].shape[1], device=indices.device)[None, :, None]
        touched = ((positions == indices[:, None]) & gate[:, None] & (indices[:, None] >= 0)).any(-1)
        result = list(state)
        result[ParseFrontier.READ] = torch.where(touched, count[:, None], state[ParseFrontier.READ])
        return tuple(result)


    @staticmethod
    def deposit(state, value, gate, *, order=None, grammar_order=None, row=None,
                activation=None, refs=None, identity=None, timeline=None,
                where=None, when=None, truth=None, count=None, named=False,
                perception=None, attention=None, node_state=None, replace_oldest=False,
                region=None, percepts=None, percept_activity=None):
        """Push one arrival at the end of the vine; optionally replace the oldest syntax root when full."""
        from Intensions import Intension, collapse_edge
        if isinstance(value, Intension):
            pair_packed = value.packed()
            value = collapse_edge(value)
        else:
            pair_packed = torch.stack((value, torch.zeros_like(value)), -1)
        gate_b = gate.reshape(-1).bool()
        if replace_oldest:
            need_evict = gate_b & ~ParseFrontier.room(state) & (state[ParseFrontier.DEPTH] > 0)
            victim = ParseFrontier.root(state)
            slots = torch.arange(state[ParseFrontier.ROWS].shape[1], device=victim.device)[None]
            evict_mask = (need_evict & (victim >= 0))[:, None] & (slots == victim[:, None])
            state = ParseFrontier.clear(state, evict_mask)
        from TemporaryPools import BindSymbolLinks
        # reserve_tree already checks physical space. Only the vine limit
        # is independent of its ownership scan.
        depth = state[ParseFrontier.DEPTH]
        index = BindSymbolLinks.reserve_tree(ParseFrontier.held(state), state[ParseFrontier.READ],
                                             gate_b & (depth < ParseFrontier.entries(state)))
        active = index >= 0
        b = value.shape[0]
        defaults = {ParseFrontier.BUFFER:value, ParseFrontier.INTENSION:pair_packed, ParseFrontier.ROWS:row,
                    ParseFrontier.ACTIVATIONS:activation, ParseFrontier.REFS:refs, ParseFrontier.IDENTITY:identity,
                    ParseFrontier.TIMELINE:timeline, ParseFrontier.WHERE:where, ParseFrontier.WHEN:when, ParseFrontier.TRUTH:perception if truth is None else truth,
                    ParseFrontier.STATE:node_state, ParseFrontier.REGION:region,
                    ParseFrontier.PERCEPTS:percepts, ParseFrontier.PERCEPT_ACTIVITY:percept_activity}
        if state[ParseFrontier.INTENSION].ndim == 3:
            # A new leaf is its own positive source. Zero is the null pole.
            source = torch.stack((index + 1, torch.zeros_like(index)), -1)
            defaults[ParseFrontier.BUFFER] = source
            defaults[ParseFrontier.INTENSION] = (source > 0).to(value)
        members = {field: (member.to(state[field]) if torch.is_tensor(member) else
                           torch.as_tensor(member, device=state[field].device, dtype=state[field].dtype)
                           ).expand(b, *state[field].shape[2:])
                   for field, member in defaults.items() if member is not None}
        if node_state is None:
            from FieldLogic import node_state as evidence_state
            perceived = (value.new_zeros(b, 2) if perception is None else
                         torch.as_tensor(perception, device=value.device, dtype=value.dtype).expand(b, 2))
            members[ParseFrontier.STATE] = evidence_state(perceived, attention)
        members[ParseFrontier.NAMED] = torch.full_like(index, int(named))
        members[ParseFrontier.READ] = (state[ParseFrontier.READ].amax(-1) + 1 if count is None else
                                   torch.as_tensor(count, device=index.device).expand_as(index))
        mask = index_range(state[ParseFrontier.ROWS].size(1), device=index.device)[None] == index[:, None]
        result = list(ParseFrontier._initialize_nodes(state, mask, members))
        result[ParseFrontier.ROOTS] = ParseFrontier.write(ParseFrontier.vine(state), depth, index, active)
        result[ParseFrontier.DEPTH] = depth + active.long()
        # The captured loop must own the remaining two row fields too.
        result[ParseFrontier.BLOCK_ENDS] = state[ParseFrontier.BLOCK_ENDS].clone()
        result[ParseFrontier.RESERVED] = state[ParseFrontier.RESERVED].clone()
        return tuple(result), index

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
        state[ParseFrontier.PERCEPTS] = ParseFrontier.write(state[ParseFrontier.PERCEPTS], slot,
            percepts.to(state[ParseFrontier.PERCEPTS]), live)
        state[ParseFrontier.PERCEPT_ACTIVITY] = ParseFrontier.write(state[ParseFrontier.PERCEPT_ACTIVITY], slot,
            activity.to(state[ParseFrontier.PERCEPT_ACTIVITY]), live)
        return tuple(state), torch.where(live, slot, -1)

    @staticmethod
    def response_layout(state, width):
        """Resize sentence-local responses without changing the STM node axis."""
        out = list(state)
        for field, fill in ((ParseFrontier.PERCEPTS, -1), (ParseFrontier.PERCEPT_ACTIVITY, 0)):
            old = state[field]
            if old.size(-1) < width:
                out[field] = torch.nn.functional.pad(old, (0, width - old.size(-1)), value=fill)
            elif old.size(-1) > width:
                out[field] = old[..., :width].clone()
        return tuple(out)

    @staticmethod
    def restore_responses(before, after, present):
        """A narrower bank must not truncate responses in lanes without input."""
        old = before[ParseFrontier.PERCEPTS].size(-1)
        if old <= after[ParseFrontier.PERCEPTS].size(-1):
            return after
        out = list(ParseFrontier.response_layout(after, old))
        for field in (ParseFrontier.PERCEPTS, ParseFrontier.PERCEPT_ACTIVITY):
            out[field] = torch.where(present[:, None, None], out[field], before[field])
        return tuple(out)

    @staticmethod
    def forget_percepts(state, gate):
        """At a sentence's opening, in the rows ``gate``: the percepts the
        last sentence's pushes kept go; they are of another bank."""
        gate = gate.reshape(-1).bool()
        state = list(state)
        state[ParseFrontier.PERCEPTS] = torch.where(gate[:, None, None], -1, state[ParseFrontier.PERCEPTS])
        state[ParseFrontier.PERCEPT_ACTIVITY] = torch.where(
            gate[:, None, None], 0., state[ParseFrontier.PERCEPT_ACTIVITY])
        return tuple(state)

    @staticmethod
    def held_percepts(state, only=None):
        """Each chunk's rows of the first Pi, their activity and its ``.where``
        band, ``[B, chunks, A]``, ``[B, chunks, A]`` and ``[B, chunks,
        wires]`` (``-1``, nothing, where none): a chunk that leaves STM, or
        that an arrival takes, is cleared, and its percepts with it.
        ``only`` ``[B, C]`` bool: the nodes read (every node where not
        given)."""
        percepts = state[ParseFrontier.PERCEPTS]
        held = (percepts >= 0).any(-1)
        if only is not None:
            held = held & only
        activity = state[ParseFrontier.PERCEPT_ACTIVITY] * (percepts >= 0)
        where = state[ParseFrontier.WHERE] * held[..., None]
        # The chunks that hold percepts, side by side: the readings do not
        # grow with the pool. At most two for each entry of the vine, the
        # first by place.
        C = held.shape[1]
        columns = min(C, ParseFrontier.nodes(ParseFrontier.entries(state)))
        slots = torch.arange(C, device=held.device)[None].expand_as(held)
        nodes = torch.where(held, slots, C).sort(-1).values[:, :columns]
        present = nodes < C
        nodes = nodes.clamp_max(C - 1)
        return (torch.where(present[..., None], ParseFrontier.gather(percepts, nodes), -1),
                ParseFrontier.gather(activity, nodes) * present[..., None],
                ParseFrontier.gather(where, nodes) * present[..., None])

    @staticmethod
    def resolve_top_reference(state, value, row, order, activation, gate):
        index = ParseFrontier.at(state)
        gate = gate.reshape(-1).bool() & (index >= 0) & (row.reshape(-1) >= 0)
        result = list(state)
        result = ParseFrontier.put(result, index, {ParseFrontier.BUFFER: value, ParseFrontier.ROWS: row,
            ParseFrontier.RULE: torch.full_like(row, -1), ParseFrontier.ACTIVATIONS: activation}, gate)
        return tuple(result)


    @staticmethod
    def soft_reset_rows(state, gate):
        """A sentence's end: each gated row's tree cleared."""
        # A lane reset removes *all* its roots. Every child has an
        # incoming edge and is already in held, including shared children.
        # No surviving root in that lane can keep one of them alive.
        lanes = gate.reshape(-1, 1).bool()
        selected = lanes & ParseFrontier.held(state)
        if not torch.compiler.is_compiling() and selected.device.type == 'mps':
            from BrickBreak import lanes as reset
            indices = [i for i in range(len(state)) if i not in ParseFrontier._ROW_FIELDS]
            fills = [-2 if i == ParseFrontier.SCOPE else -int(i in ParseFrontier._MINUS) for i in indices]
            updates = reset([state[i] for i in indices], selected, fills)
            result = list(state)
            for i, value in zip(indices, updates):
                result[i] = value
        else:
            result = ParseFrontier._initialize_nodes(state, selected)
        return ParseFrontier.with_roots(result, ParseFrontier.vine(state).masked_fill(lanes, -1))


    @staticmethod
    def keep_close(state, gate, *, refs, value=None, when=None):
        """The kept close: the end of the vine becomes the tree's one node, its
        idea, and every other node is cleared."""
        top = ParseFrontier.at(state)
        active = gate.reshape(-1).bool() & (top >= 0)
        positions = torch.arange(state[ParseFrontier.ROWS].shape[1], device=top.device)[None]
        # The surviving idea no longer owns its operand edges.
        cut = list(state)
        cut[ParseFrontier.CHILDREN] = ParseFrontier.write(
            state[ParseFrontier.CHILDREN], top, top.new_full((len(top), 2), -1), active)
        result = list(ParseFrontier.clear(tuple(cut), active[:, None] & ParseFrontier.held(state) & (positions != top[:, None])))
        result = ParseFrontier.put(result, top, {field: member for field, member in
            ((ParseFrontier.REFS,refs), (ParseFrontier.BUFFER,value), (ParseFrontier.WHEN,when)) if member is not None}, active)
        return ParseFrontier.read(tuple(result), top, active)


    @staticmethod
    def identity_sources(state, identities, timelines, *, exclude=None):
        """Locate the named node of the tree that holds an identity and
        timeline (:attr:`NAMED`), one that names the identity first; never
        the node ``exclude`` (the reader itself) where it is given."""
        match = ((identities[..., None] == state[ParseFrontier.IDENTITY][:, None])
                 & (timelines[..., None] == state[ParseFrontier.TIMELINE][:, None])
                 & ParseFrontier.named(state)[:, None] & (identities[..., None] >= 0))
        if exclude is not None:
            slots = torch.arange(match.shape[-1], device=match.device)
            match = match & (slots != exclude[..., None])
        field = match & ((state[ParseFrontier.REFS][:,None,:,0,0] == ParseFrontier.SYMBOL)
                         | (state[ParseFrontier.REFS][:,None,:,0,0] == ParseFrontier.IDENTITY_REF))
        match = torch.where(field.any(-1)[...,None],field,match)
        return match.long().argmax(-1), match.any(-1)


    @staticmethod
    def refresh(state, indices, gate=None, *, witness=False):
        """Read the current value of a bound identity/timeline from the tree."""
        identities = ParseFrontier.gather(state[ParseFrontier.IDENTITY], indices.clamp_min(0))
        timelines = ParseFrontier.gather(state[ParseFrontier.TIMELINE], indices.clamp_min(0))
        sources, available = ParseFrontier.identity_sources(state, identities, timelines, exclude=indices)
        available = available & (indices >= 0)
        if gate is not None:
            available &= gate
        values = torch.where(available[..., None], ParseFrontier.gather(state[ParseFrontier.BUFFER], sources),
                             ParseFrontier.gather(state[ParseFrontier.BUFFER], indices.clamp_min(0)))
        state = ParseFrontier.read(state, torch.where(available, sources, -1), available)
        result = ParseFrontier.read(state, indices, gate), values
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
        named = ParseFrontier.named(state) & (state[ParseFrontier.IDENTITY] >= 0)
        C = named.shape[1]
        columns = min(C, ParseFrontier.nodes(ParseFrontier.entries(state)))
        slots = torch.arange(C, device=named.device)[None].expand_as(named)
        nodes = torch.where(named, slots, C).sort(-1).values[:, :columns]
        present = nodes < C
        nodes = nodes.clamp_max(C - 1)
        values = torch.cat((values, ParseFrontier.gather(state[ParseFrontier.BUFFER], nodes).to(mention)), 1)
        offered = torch.cat((ids >= 0, present), 1)
        ids = torch.cat((ids, torch.where(present, state[ParseFrontier.IDENTITY].gather(1, nodes), -1)), 1)
        ranks = torch.cat((ranks, torch.where(present, ParseFrontier.orders(state).gather(1, nodes), -1)), 1)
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
        if exclusions is not None and exclusions.ndim == 3:
            # A witnessed conflict needs one exclusive coordinate on each side.
            # Contract one order at a time without expanding a square per candidate.
            size = min(width, exclusions.size(-1))
            a, b = own[..., :size] >= .3, candidates[..., :size] >= .3
            left, right = (a & ~b).float(), b & ~a
            for order, mask in enumerate(exclusions):
                opposed = (left @ mask[:size, :size].float()) > 0
                available = available & ~((opposed & right).any(-1) & (ranks[:, None] == order))
        elif exclusions is not None:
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
    def apply_choice(state, choice, *, operand_actions=None, contracts=None):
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
        newest, older = ParseFrontier.at(state), ParseFrontier.at(state, 1)
        chosen = torch.where(bind, newest, ParseFrontier.at(state, choice.position))
        head = torch.ones_like(newest) if choice.head_role is None else choice.head_role
        source = torch.where(binary, torch.where(head == 2, newest, older), chosen)
        first = torch.where(binary, older, chosen)
        contract = getattr(choice, 'rule_id', None)
        if contract is not None:
            from OrderContract import permits
            legal = permits(state, contract, first, torch.where(binary, newest, -1), bind, contracts=contracts)
            binary, unary = binary & legal, unary & legal
        state, fresh = ParseFrontier.allocate_chunk(state, (binary & (older >= 0)) | (unary & (chosen >= 0)))
        node = fresh
        binary = binary & (older >= 0) & (fresh >= 0)
        unary = unary & (chosen >= 0) & (fresh >= 0)
        valid = binary | unary
        state = ParseFrontier.read(state, torch.stack((newest, first), -1),
                     torch.stack((valid, valid), -1))
        result = list(state)
        # What this application states itself is written below, once.
        stated = (ParseFrontier.CHILDREN, ParseFrontier.BUFFER, ParseFrontier.INTENSION, ParseFrontier.OPERATOR, ParseFrontier.ROWS,
                  ParseFrontier.ACTIVATIONS, ParseFrontier.RULE, ParseFrontier.REMEMBERED)
        origin = source.clamp_min(0)[:, None]
        result = ParseFrontier.put(state, node, {
            field: ParseFrontier.gather(value, origin)[:, 0] for field, value in enumerate(state)
            if field not in ParseFrontier._ROW_FIELDS and field not in stated
            and field not in (ParseFrontier.READ, ParseFrontier.PERCEPTS, ParseFrontier.PERCEPT_ACTIVITY)}, valid)
        if len(state) > ParseFrontier.REGION:
            regions = state[ParseFrontier.REGION]
            a = ParseFrontier.gather(regions, older.clamp_min(0))
            b = ParseFrontier.gather(regions, newest.clamp_min(0))
            lo = torch.minimum(torch.where(a[:, 1] > a[:, 0], a[:, 0], b[:, 0]),
                               torch.where(b[:, 1] > b[:, 0], b[:, 0], a[:, 0]))
            span = torch.stack((lo, torch.maximum(a[:, 1], b[:, 1])), 1)
            result[ParseFrontier.REGION] = ParseFrontier.write(result[ParseFrontier.REGION], node, span, binary)
        truth_action = getattr(choice, 'truth_action', None)
        if truth_action is not None:
            from FieldLogic import scoped_truth, TRUTH_ACTION
            source_state = ParseFrontier.gather(state[ParseFrontier.STATE], source.clamp_min(0))
            parity = ParseFrontier.gather(state[ParseFrontier.NEGATED], source.clamp_min(0))
            negating = (truth_action == TRUTH_ACTION['not']) | (truth_action == TRUTH_ACTION['is_not'])
            attention = torch.where(negating[:, None], source_state[..., 2:].flip(-1), source_state[..., 2:])
            result[ParseFrontier.STATE] = ParseFrontier.write(result[ParseFrontier.STATE], node,
                torch.cat((source_state[..., :2], attention), -1), unary)
            result[ParseFrontier.NEGATED] = ParseFrontier.write(result[ParseFrontier.NEGATED], node,
                torch.where(negating, 1-parity, parity), unary)
            poles = ParseFrontier.gather(state[ParseFrontier.TRUTH], source.clamp_min(0)[:, None])[:, 0]
            result[ParseFrontier.TRUTH] = ParseFrontier.write(result[ParseFrontier.TRUTH], node,
                scoped_truth(poles, truth_action,
                    source_state, beta=1-2*parity), unary)
        # Keep a shared identity available to the other parent.
        named = ParseFrontier.write(result[ParseFrontier.NAMED], node, torch.zeros_like(node), valid)
        shared = ParseFrontier.parents(state).gather(1, chosen.clamp_min(0)[:, None])[:, 0] >= 0
        result[ParseFrontier.NAMED] = ParseFrontier.write(named, chosen, torch.zeros_like(node), unary & ~shared)
        place = state[ParseFrontier.DEPTH] - 1 - torch.where(binary, 1, torch.where(bind, 0, choice.position))
        result[ParseFrontier.DEPTH] = state[ParseFrontier.DEPTH] - binary.long()
        roots = ParseFrontier.write(ParseFrontier.vine(state), place, node, valid)
        result[ParseFrontier.ROOTS] = ParseFrontier.write(roots, result[ParseFrontier.DEPTH], torch.full_like(node, -1), binary)
        children = torch.stack((first, torch.where(binary, newest, -1)), -1)
        target = node
        # The node is its operator: the operator's concept where the choice
        # names it, and never its head's.
        operator = getattr(choice, 'operator', None)
        seat = getattr(choice, 'referent_row', None)
        if seat is None:
            seat = torch.full_like(newest, -1)
        none = torch.full_like(node, -1)
        from Intensions import positive
        candidate_intension = getattr(choice, 'candidate_intension', None)
        if candidate_intension is None:
            candidate_intension = positive(choice.candidate).packed()
            if truth_action is not None:
                source_pair = ParseFrontier.gather(state[ParseFrontier.INTENSION], source.clamp_min(0))
                candidate_intension = torch.where((unary & negating)[:, None, None],
                                                  source_pair.flip(-1), candidate_intension)
        result = ParseFrontier.put(result, target, {
            ParseFrontier.INTENSION: candidate_intension,
            ParseFrontier.CHILDREN: children, ParseFrontier.REMEMBERED: torch.zeros_like(node),
            ParseFrontier.BUFFER: choice.candidate, ParseFrontier.OPERATOR: none if operator is None else operator,
            ParseFrontier.RULE: none if contract is None else contract, ParseFrontier.ROWS: seat,
            ParseFrontier.ACTIVATIONS: state[ParseFrontier.ACTIVATIONS].new_zeros(len(newest))}, valid)
        # SYMBOL/IDENTITY and reference-free compressed values are resolved.
        # ACTION records remain only until both operands can be compressed.
        unresolved = (state[ParseFrontier.REFS][..., 0] == ParseFrontier.ACTION).any(-1)
        unresolved = ParseFrontier.gather(unresolved, torch.stack((older, newest), -1).clamp_min(0)).any(-1)
        references = state[ParseFrontier.REFS].new_zeros(len(newest), 2, 2)
        if operand_actions is not None:
            references = torch.stack((torch.full_like(operand_actions,ParseFrontier.ACTION), operand_actions), -1)
            references = torch.where(unresolved[:, None, None], references, 0)
        result[ParseFrontier.REFS] = ParseFrontier.write(result[ParseFrontier.REFS], target, references, binary)
        if choice.identity is not None:
            result[ParseFrontier.IDENTITY] = ParseFrontier.write(result[ParseFrontier.IDENTITY], target, choice.identity, bind & valid)
        if choice.chunk is not None:
            selected = choice.chunk.clamp_min(0)
            timeline = ParseFrontier.gather(state[ParseFrontier.TIMELINE], selected[:, None])[:, 0]
            result[ParseFrontier.TIMELINE] = ParseFrontier.write(result[ParseFrontier.TIMELINE], target, timeline, bind & valid & (choice.chunk >= 0))
            result = list(ParseFrontier.read(tuple(result), choice.chunk, bind & valid & (choice.chunk >= 0)))
        held_bind = getattr(choice, 'held_bind', None)
        if held_bind is not None:
            # A referent of the discourse gives its timeline (identity, timeline).
            result[ParseFrontier.TIMELINE] = ParseFrontier.write(result[ParseFrontier.TIMELINE], target, held_bind[:, 2],
                                                         bind & valid & (held_bind[:, 1] >= 0))
        result = list(ParseFrontier.read(tuple(result), node, valid))
        # Swap exchanges the two sides of the chosen binary root.
        swapped = getattr(choice, 'swapped_node', None)
        if swapped is None:
            swapped = ParseFrontier.swap_node(state, choice.candidate)
        transpose = active & (choice.kind == 3) & (swapped >= 0)
        sides = ParseFrontier.gather(state[ParseFrontier.CHILDREN], swapped.clamp_min(0)[:, None])[:, 0]
        result[ParseFrontier.CHILDREN] = ParseFrontier.write(result[ParseFrontier.CHILDREN], swapped, sides.flip(-1), transpose)
        swapped_value = getattr(choice, 'swapped_value', None)
        if swapped_value is not None:
            result = ParseFrontier.put(result, swapped, {ParseFrontier.BUFFER: swapped_value}, transpose)
        return tuple(result)


# Import compatibility for old snapshot and grammar clients. This name
# owns no bank, recency logic, activation, or memory operators.
STMChunks = ParseFrontier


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
    """The clock STM reads, and what the active sentence's looks cost. The
    clock is the environment's (:class:`Environment.Clock`), presented here by
    reference. The state carried from step to step is proprioception's
    (:class:`Proprioception.CarriedState`, ``stm.proprioception``)."""
    def __init__(self, clock):
        super().__init__()
        # Read here, owned outside: it is no submodule and is not saved here.
        self.__dict__['clock'] = clock
        self.look_costs = None
        self.opening_concept_cost = None

    def _apply(self, fn, recurse=True):
        self.clock._apply(fn, recurse)
        return super()._apply(fn, recurse)

    @property
    def when_time(self):
        return self.clock.when_time

    @property
    def when_code(self):
        return self.clock.when_code

    @when_code.setter
    def when_code(self, value):
        self.clock.when_code = value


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


class _WorkingSlotView(collections.abc.MutableMapping):
    """Dict-compatible view over preallocated slot-indexed ``Ideas._working_slots``."""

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


class Memory(MemoryStore, nn.Module):
    """Common base class for all model memories (STM, MTM, LTM).

    Canonical reference tags and the shared ``Ideas`` and
    ``Relations`` data structures are defined within this scope.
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

    class Ideas(ClauseRows, EntryRead, _CountedRows, MemoryStore, Layer):
        """The common idea store across orders; durability and working syntax have separate owners."""
        address_domain = 'name-v1'
        columns = ('slots', 'episodic_concepts', 'episodic_values', 'trust', 'referent', 'activity', 'use_count', 'row_names')
        caches = ('_observation_revision', '_coordinate_counts', '_coordinate_joint')
        auxiliary = {'count': 'occupied seats', 'names_issued': 'row names issued',
            'percept_layout': 'construction geometry', 'truth_schema': 'checkpoint layout',
            'forget_passes': 'pass count', 'forget_pending': 'unfinished pass'}

        def __init__(self, width, capacity, *, percept_width=0, episodic_concepts=0,
                     relation_capacity=8192, read_capacity=None, content_width=None,
                     relation_type=None, address_domain='name-v1', working=False):
            super().__init__(width, width)
            self.nDim, self.capacity = int(width), int(capacity)
            self.percept_width, self.episodic_capacity = int(percept_width), int(episodic_concepts)
            if self.capacity <= 0 or not 0 <= self.percept_width <= self.nDim or self.episodic_capacity < 0:
                raise ValueError('invalid idea construction')
            self.address_domain = str(address_domain)
            self._working_mode = bool(working)
            self.content_width = self.nDim if content_width is None else int(content_width)
            self.when_start = self.percept_width-4 if self.percept_width >= WHERE_WIRES+4 else None
            self.ltm_window = int(TheXMLConfig.get('architecture.ltmWindow', default=1024) if read_capacity is None else read_capacity)
            if self.ltm_window <= 0:
                raise ValueError('ltmWindow must be positive')
            self.register_buffer('slots', torch.zeros(self.capacity,self.nDim))
            self.register_buffer('_slot_sq_norm', torch.zeros(self.capacity, dtype=torch.float32), persistent=False)
            self.register_buffer('weight', torch.ones(self.capacity, dtype=torch.float32), persistent=False)
            self.register_buffer('parent_r', torch.full((self.capacity,), -1, dtype=torch.long), persistent=False)
            self._slot_sq_norm_stamp = (id(self.slots), self.slots._version)
            self.register_buffer('episodic_concepts', torch.full((self.capacity,self.episodic_capacity),-1,dtype=torch.long))
            self._mark_empty_episodes()
            self.register_buffer('episodic_values', torch.zeros(self.capacity,self.episodic_capacity))
            self.register_buffer('trust', torch.zeros(self.capacity))
            self.register_buffer('referent', torch.stack((torch.zeros(self.capacity,dtype=torch.long),
                torch.full((self.capacity,),-1,dtype=torch.long)), -1))
            self.register_buffer('activity', torch.zeros(self.capacity))
            self.register_buffer('use_count', torch.zeros(self.capacity, dtype=torch.long))
            self._init_count()
            # A row is named by a count of the names issued. Its time is what
            # the idea holds of its percepts' own; the store writes none.
            self.register_buffer('row_names',torch.full((self.capacity,),-1,dtype=torch.long))
            self.register_buffer('names_issued', torch.tensor(0,dtype=torch.long))
            self.register_buffer('percept_layout', torch.tensor(self.percept_width,dtype=torch.long))
            self.register_buffer('truth_schema', torch.tensor(19,dtype=torch.long))
            self.register_buffer('forget_passes',torch.tensor(0,dtype=torch.long))
            self.register_buffer('forget_pending',torch.tensor(False))
            from MemoryActivity import Activity
            self.activity_config = Activity.from_xml()
            import weakref
            object.__setattr__(self,'parts',(Memory.Relations if relation_type is None else relation_type)(relation_capacity))
            self.parts._occurrence_store = weakref.ref(self)
            if self._working_mode:
                self._working_slots = [None] * self.capacity
                self._working_overflow = {}
                self.generation = 0
                self._next_row_name = 0
            self.clear_caches()
            self._record_names_issued(0)

        def _apply(self, fn, recurse=True):
            res = super()._apply(fn, recurse=recurse)
            # The matching bank remains float32 even when coordinates are cast.
            self._slot_sq_norm = self._slot_sq_norm.float()
            self.weight = self.weight.float()
            self._sync_slot_sq_norm(len(self))
            parts = self.__dict__.get('parts')
            if recurse and parts is not None:
                parts._apply(fn, recurse=True)
            return res

        def _mark_empty_episodes(self):
            column = self.episodic_concepts
            self._empty_episode_version = None if torch.compiler.is_compiling() or column.is_inference() else (weakref.ref(column), column._version)

        def empty_episodes(self):
            """Whether the cleared inventory has had no writes since reset."""
            if not self.episodic_capacity:
                return True
            if torch.compiler.is_compiling():
                return False
            empty = self._empty_episode_version
            column = self.episodic_concepts
            return (empty is not None and empty[0]() is column
                    and not column.is_inference() and empty[1] == column._version)

        def _episode_reserves(self, symbol):
            """A freshly cleared episode bank cannot reserve a relation name."""
            if not self.episodic_capacity or not len(self):
                return False
            column = self.episodic_concepts
            n = len(self)
            if not torch.compiler.is_compiling() and not column.is_inference():
                if self.empty_episodes():
                    return False
                present_cache = self.__dict__.get('_episode_present_cache')
                if (present_cache is not None and present_cache[0] is column
                        and present_cache[1] == column._version and present_cache[2] == n):
                    return symbol in present_cache[3]
                present = frozenset(v for v in column[:n].reshape(-1).tolist() if v >= 0)
                self._episode_present_cache = (column, column._version, n, present)
                return symbol in present
            return bool(column[:n].eq(symbol).any())

        def _known_names_issued(self):
            """Only a value already published for this tensor version."""
            cached = self.__dict__.get('_names_issued_cache')
            if (not torch.compiler.is_compiling() and not self.names_issued.is_inference()
                    and cached is not None and cached[0] is self.names_issued
                    and cached[1] == self.names_issued._version):
                return cached[2]
            return None

        def _names_issued_value(self) -> int:
            known = self._known_names_issued()
            if known is not None:
                return known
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
                    and cached[0] is column and cached[1] == column._version and len(cached[2]) == n):
                return cached
            # A count-only rollback also invalidates the reverse seats.
            names = column[:n].tolist() if n else []
            index = {}
            for seat, name in enumerate(names):
                index.setdefault(name, seat)
            cached = (column, None if torch.compiler.is_compiling() or column.is_inference() else column._version, names, index)
            self._name_cache = cached
            return cached

        def _write_name(self, row, name):
            column, _, names, index = self._occupied_names()
            if getattr(self, '_resident_counter', False):
                column[row].copy_(self.names_issued)
            else:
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
            if seat is not None and seat < len(self):
                return seat
            if '_requests' in self.__dict__:
                from MemoryCache import request
                request(self, lambda store, name=int(reference):
                        () if store.index_of_row(name) is None else (store.index_of_row(name),))
            return None

        def clear_caches(self):
            for name in self.caches:
                setattr(self, name, None)
            self.__dict__.pop('_referent_cache', None)
            self.__dict__.pop('_next_row_name', None)
            self.__dict__.pop('_names_issued_cache', None)
            self.__dict__.pop('_name_cache', None)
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
            # A fresh working store owns its supplied references. Preserve
            # that prefix for a subsequent typed read, but never download
            # historical rows merely to append one more.
            column = self.referent
            supplied = None
            if not torch.compiler.is_compiling() and not column.is_inference():
                old = self.__dict__.get('_referent_cache')
                if row == 0 and self._known_count() == 0:
                    supplied = []
                elif (old is not None and old[0] is column and old[1] == column._version
                      and row == len(old[2])):
                    supplied = old[2]
            column[row] = column.new_tensor(reference)
            if supplied is not None:
                supplied.append(list(reference))
                self._referent_cache = (column, column._version, supplied)

        def rebuild_caches(self):
            self._ensure_observations()

        def rebuild_after_publication(self):
            """The columns were replaced as a block: derive nothing from before."""
            issued = self._names_issued_value()
            self.clear_caches()
            self._record_names_issued(issued)
            self._empty_episode_version = None
            self._ensure_observations()

        @property
        def working(self):
            slots = self.__dict__.get('_working_slots')
            if slots is None:
                self._working_slots = [None] * self.capacity
                self._working_overflow = {}
            return _WorkingSlotView(self)

        @working.setter
        def working(self, mapping):
            self._working_slots = [None] * self.capacity
            self._working_overflow = {}
            if mapping:
                view = self.working
                for key, value in mapping.items():
                    view[key] = value

        @property
        def _idea_revision(self):
            # A masked append owns the new extent on device. Tensor
            # identity and version suffice to invalidate all observations.
            return (id(self.slots), self.slots._version, id(self.referent), self.referent._version,
                    id(self.count), self.count._version)

        def _order_at(self, row):
            return self.order_of_row(row)

        @property
        def order(self):
            """Compatibility view. No per-pointer order column is persisted."""
            n = len(self)
            result = self.referent.new_full((self.capacity,), -1)
            result[:n] = self.referent.new_tensor([self._order_at(i) for i in range(n)])
            return result

        def _resolved_orders(self):
            return self.referent.new_tensor([self.order_of_row(row) for row in range(len(self))])

        def _import_legacy_orders(self, state, prefix):
            legacy = state.pop(prefix + 'order', None)
            refs = state[prefix + 'referent']
            if legacy is not None and (legacy.shape != refs.shape[:1] or legacy.dtype != torch.int8):
                raise ValueError('invalid legacy idea order column')
            # The zero tag has no referent. Its payload is the grammatical
            # order of a free idea, or -1 for a legacy unknown. A real
            # referent always wins over the obsolete parallel order column.
            if legacy is not None:
                unknown = (refs[:, 0] == 0) & (refs[:, 1] == -1) & (legacy >= 0)
                state[prefix + 'referent'] = torch.stack(
                    (refs[:, 0], torch.where(unknown, legacy.to(refs), refs[:, 1])), 1)

        def _ensure_observations(self):
            if self._observation_revision == self._idea_revision:
                return
            n = len(self)
            support = (self.slots[:n].detach() >= .3).float()
            owner = self.owner()
            resolved = [max(0, self.order_of_row(row)) for row in range(n)]
            count = max(1 if owner is None else len(owner._order_caps()), max(resolved, default=0) + 1)
            orders = self.referent.new_tensor(resolved)
            separate = support[None] * (torch.arange(count, device=support.device)[:, None] == orders)[..., None]
            self._coordinate_counts = separate.sum(1)
            self._coordinate_joint = separate.transpose(1, 2) @ separate
            self._observation_revision = self._idea_revision

        def prepare_observations(self):
            """Resolve retained idea orders before a resident page defers tensor reads."""
            # Two disjoint sets of eight require at least sixteen ideas.
            known = self._known_count()
            if known is not None and known < 16:
                return False
            self._ensure_observations()
            return True

        def coordinate_exclusion_mask(self, start=0, *, order=None):
            """Pairs with eight disjoint observations on each side, in the owner's coordinates."""
            if not self.prepare_observations():
                return None
            if order is not None and not 0 <= order < len(self._coordinate_counts):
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
                order = max(0, self.order_of_row(row))
                if order >= len(self._coordinate_counts):
                    self._observation_revision = None
                    return
                support = (self.slots[row].detach() >= .3).float()
                self._coordinate_counts[order].add_(support)
                self._coordinate_joint[order].add_(support[:, None] * support[None, :])
                self._observation_revision = self._idea_revision

        def validate_referents(self, state, prefix, names):
            count = int(state[prefix+'count'])
            refs = state[prefix+'referent']
            if not 0 <= count <= self.capacity or refs.shape != self.referent.shape:
                raise ValueError('invalid idea referent checkpoint column')
            kinds, values = refs[:count].unbind(-1)
            valid = ((values >= -1) & (values <= 127) & (kinds == 0)) | ((kinds == SYMBOL) & (values > 0))
            valid |= (kinds == IDENTITY) & (values >= 0)
            valid |= (kinds == OCCURRENCE) & torch.isin(values, names[:count].to(values))
            if not bool(valid.all()):
                raise ValueError('idea referent names an unavailable occurrence or concept')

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

        def episode_order(self, concepts):
            """Order of a primitive collection from its seated members."""
            alloc = self.owner()._concept_allocator
            return max((alloc.order_of(cid) for cid in concepts.tolist() if cid >= 0), default=-1) + 1

        def order_of_row(self, row, seen=None, *, reference=Ellipsis):
            if self.__dict__.get('_has_trees', False) and int(self.tree_links[row, 0]):
                try:
                    return self.tree_reading(row).order
                except ValueError:
                    return -1
            if reference is Ellipsis:
                reference = self.referent_of(row)
            if reference is None:
                tag, level = self._occupied_referents()[2][int(row)]
                if tag == 0 and level >= 0:
                    return level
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
                idx = int(row)
                if 0 <= idx < len(self):
                    if owner is not None and self.episodic_capacity:
                        return self.episode_order(self.episodic_concepts[idx])
                return 0
            seen = set() if seen is None else set(seen)
            name = ('occurrence', self.address_domain, self.row_name(row))
            if name in seen:
                return -1
            seen.add(name)
            if reference[0] == 'ltm':
                target = self.location(reference)
                return -1 if target is None else self.order_of_row(target,seen)
            return -1 if owner is None else owner._concept_allocator.order_of(reference[1], seen)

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
            value = self._idea_description(index, self.referent_of(index))
            if self.__dict__.get('_working_mode', False) and self.__dict__.get('_working_slots') is not None:
                value = replace(value, **self.working.get(self.row_name(index), {}))
                owner = self.owner()
                if owner is not None:
                    value = owner.mtm.pending_meaning(self.occurrence_of(index), value)
            return value

        def _idea_description(self, index, reference):
            order = self.order_of_row(index, reference=reference) if reference is None else None
            return ConceptualMeaning.from_description(self.slots[int(index)].detach(),
                role_refs=(reference, None, None), sentence_kind='idea',
                order=order if order is not None and order >= 0 else None)

        def meaning_of(self, index):
            value = self.raw_meaning_of(index)
            return self.read_reference_bindings(index,value)

        @staticmethod
        def _idea_evidence(value):
            if torch.is_tensor(value):
                return value.clamp_min(0), (-value).clamp_min(0)
            return max(value, 0.), max(-value, 0.)

        def evidence_of(self, index):
            return self._idea_evidence(float(self.trust[index]))

        def sentence_row(self, index):
            """The retained meaning, order and evidence consumed at sentence close."""
            if isinstance(index, tuple):
                return self.part_row(index[1])
            trust = float(self.trust[index])
            return dict(trust=trust, evidence=self._idea_evidence(trust),
                        order=self.order_of_row(index), meaning=self.meaning_of(index))

        def row(self, index):
            if isinstance(index, tuple):
                return self.part_row(index[1])
            return dict(self.sentence_row(index), point=self.slots[int(index)],
                        referent=self.referent_of(index),
                        activity=float(self.activity[index]),
                        row_id=self.row_name(index), time=self.entry_time(index).clone(),
                        occurrence=self.occurrence_of(index))

        def ideas(self):
            return torch.arange(len(self),device=self.slots.device)

        def _fit(self, value):
            from Intensions import collapse_edge
            value = collapse_edge(value)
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

        def _defer_idea_op(self, op, *args, **kwargs):
            return False

        _defer_ltm0_op = _defer_idea_op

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
                             where=None, order=None, active_only=True,
                             use_count_weight=0.25, record_hits=False):
            """Squared-distance matching over idea intensions, optionally filtered by order.

            The legacy normalize argument is accepted for existing callers. Both
            settings use the same raw score and the stored squared norms.

            A temporal cue is matched through the whole intension: the time
            a query holds is among the wires of the inner product, and no
            band of time is scored on its own. When ``use_count`` is nonzero and
            ``use_count_weight > 0``, scores incorporate ``1 + use_count_weight * log1p(use_count)``
            so repeated vague queries triangulate onto shared individuals."""
            if not torch.is_tensor(query):
                query = torch.as_tensor(query, device=self.slots.device, dtype=self.slots.dtype)
            squeezed = query.ndim == 1
            q = query[None] if squeezed else query
            if q.ndim != 2 or q.shape[-1] != self.nDim:
                raise ValueError(f'Idea intension recall requires [D] or [B, D] query of width {self.nDim}')
            n = len(self)
            k = n if top_k is None else max(0, min(int(top_k), n))
            q = q.to(device=self.slots.device, dtype=self.slots.dtype)
            resident_hit_names = set()
            if k == 0:
                if '_requests' in self.__dict__:
                    from MemoryCache import GATHERED, request
                    cue = q.detach().clone()
                    def search(store):
                        scores, rows = store.recall_intension(
                            cue, top_k=GATHERED, min_score=min_score, normalize=normalize,
                            where=where, order=order, active_only=active_only,
                            use_count_weight=use_count_weight, record_hits=record_hits)
                        return rows[(rows >= 0) & (scores > 0)].tolist()
                    request(self, search)
                empty_s = self.slots.new_empty(0 if squeezed else (q.shape[0], 0))
                empty_i = self.row_names.new_empty(0 if squeezed else (q.shape[0], 0))
                return empty_s, empty_i
            scores = memory_scores(q, self.slots[:n], self._slot_sq_norm[:n])
            if self.when_start is not None and where is not None:
                scores = scores * self.place_match(where, q.shape[0])
            live = self.row_names[:n] >= 0
            if active_only:
                live = live & (self.activity[:n] > 0)
            if order is not None:
                live = live & (self._resolved_orders() == int(order))
            scores = torch.where(live[None], scores, -torch.inf)
            scores = torch.where(scores >= float(min_score), scores, -torch.inf)
            if float(use_count_weight) > 0.0 and hasattr(self, 'use_count'):
                boost = 1.0 + float(use_count_weight) * torch.log1p(self.use_count[:n].to(scores.dtype))
                scores = torch.where(torch.isfinite(scores), scores * boost[None], scores)
            top_scores, top_idx = torch.topk(scores, k, dim=-1)
            valid = torch.isfinite(top_scores)
            top_scores = torch.where(valid, top_scores, 0.)
            top_idx = torch.where(valid, top_idx, -1)
            if record_hits and hasattr(self, 'use_count'):
                hit_rows = top_idx[(top_idx >= 0) & (top_scores > 0)].unique()
                if hit_rows.numel() > 0:
                    self.use_count.index_add_(0, hit_rows, torch.ones_like(hit_rows, dtype=self.use_count.dtype))
                    resident_hit_names.update(int(self.row_names[r].item()) for r in hit_rows.tolist())
            if '_requests' in self.__dict__:
                from MemoryCache import GATHERED, request
                cue = q.detach().clone()
                already = frozenset(resident_hit_names)
                def search(store):
                    s_scores, s_rows = store.recall_intension(
                        cue, top_k=GATHERED, min_score=min_score, normalize=normalize,
                        where=where, order=order, active_only=active_only,
                        use_count_weight=use_count_weight, record_hits=False)
                    matched = s_rows[(s_rows >= 0) & (s_scores > 0)].unique()
                    if record_hits and matched.numel() > 0 and hasattr(store, 'use_count'):
                        fresh = [r for r in matched.tolist() if int(store.row_names[r].item()) not in already]
                        if fresh:
                            idx = store.row_names.new_tensor(fresh, dtype=torch.long)
                            store.use_count.index_add_(0, idx, torch.ones_like(idx, dtype=store.use_count.dtype))
                    return s_rows[(s_rows >= 0) & (s_scores > 0)].tolist()
                request(self, search)
            return (top_scores[0], top_idx[0]) if squeezed else (top_scores, top_idx)

        def row_by_content(self, point, tol=1e-4):
            """The first live row whose idea equals ``point``, or ``None``:
            the whole intension, since a row is the intension it was given.
            A read only: no write reuses a row it finds (Alec, 2026-12-11)."""
            n = len(self)
            if n == 0:
                return None
            point_f = self._fit(point)
            diffs = (self.slots[:n] - point_f[None]).abs().amax(-1)
            mask = (self.row_names[:n] >= 0) & (diffs <= tol)
            hits = mask.nonzero(as_tuple=False).flatten()
            return int(hits[0].item()) if hits.numel() else None

        def _reserve_idea_name(self, name):
            if name is not None:
                if type(name) is not int or name < 0 or self.index_of_row(name) is not None:
                    raise ValueError('working occurrence name must be fresh and nonnegative')
                self._next_row_name = name

        def append_meaning(self, meaning, *, trust=0., evidence=None, surprise=-1., referent=None,
                           entry=None, order=-1, name=None, source_event_id=None):
            if self._defer_idea_op(
                'append_meaning', meaning, trust=trust, evidence=evidence,
                surprise=surprise, referent=referent, entry=entry, order=order, name=name,
                source_event_id=source_event_id,
            ):
                return None
            saved_next = self.__dict__.get('_next_row_name') if name is not None else None
            if name is not None:
                self._reserve_idea_name(name)
            try:
                if not isinstance(meaning, ConceptualMeaning) or meaning.roles.shape[-1] != self.nDim:
                    raise ValueError('idea width differs from its store')
                from Meaning import require_sentence_tensor
                require_sentence_tensor(meaning.role_mask.sum() == 1,
                    'LongTermMemory (LTM0) stores one idea; write semantic pairs through write_clause')
                self._validate_local_references(meaning)
                if evidence is None:
                    if not math.isfinite(float(trust)):
                        raise ValueError('idea trust must be finite')
                    trust = max(-1., min(1., float(trust)))
                pair = (max(float(trust), 0.), max(-float(trust), 0.)) if evidence is None else tuple(map(float, evidence))
                # Absent roles are zero and cannot carry references. Preserve
                # the single occupied role's value and exact gradient route.
                slot = meaning.role_mask.long().argmax().reshape(1)
                if referent is None:
                    referent = next((ref for ref in meaning.role_refs if ref is not None), None)
                    referent = referent or dict(meaning.bindings).get('_identity')
                reference = self._reference_value(referent)
                if order < 0 and meaning.order is not None:
                    order = meaning.order
                if entry is None and isinstance(self, LongTermMemory) and meaning.extension:
                    from EpisodicMemory import for_meaning
                    entry = for_meaning(self, meaning)
                row = self._append_point(meaning.roles.index_select(0, slot)[0], pair, reference, entry,
                                         surprise, meaning, order=order)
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
            finally:
                if name is not None:
                    if saved_next is None:
                        self.__dict__.pop('_next_row_name', None)
                    else:
                        self._next_row_name = max(saved_next, self.__dict__.get('_next_row_name', saved_next))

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
            if reference[0] == 0 and order >= 0:
                if order > 127:
                    raise ValueError('idea order exceeds the checkpoint range')
                reference = (0, int(order))
            first=len(self)
            for value in values:
                row=len(self)
                cache = self._append_cache_state()
                self._write_point(row,point)
                self.trust[row]=value
                self._write_referent(row, reference)
                self._write_count(row + 1)
                if entry is not None:
                    for name,data in zip(('episodic_concepts','episodic_values'),entry):
                        getattr(self,name)[row].copy_(data.detach())
                self._append_cached(row, cache, reference)
                from MemoryActivity import written
                written(self,row,surprise)
                if meaning is not None:
                    self._keep_working(row,meaning,reference)
            from MemoryActivity import written_complete
            written_complete(self, range(first,len(self)))
            return first

        def append_idea(self,point,**kwargs):
            return self.append_meaning(ConceptualMeaning.from_description(self._fit(point)),**kwargs)

        @torch.no_grad()
        def consolidate_idea(self, source, name, pair, referent, episode, surprise):
            """Copy a resolved working idea into this Ideas store."""
            row = source.index_of_row(name)
            if row is None:
                raise ValueError('the selected STM idea expired before sentence close')
            reference = self._reference_value(referent)
            row_order = source._order_at(row)
            return self._append_point(source.slots[row], pair, reference, episode, surprise, None, order=row_order)

        def refresh_parents(self, edges=None):
            """Resolve stable occurrence names to current seats after writes or compaction."""
            n = len(self)
            parents = [-1] * n
            if n and hasattr(self, 'tree_links'):
                from RecalledTrees import LEFT, RIGHT
                names = {name: i for i, name in enumerate(self._occupied_names()[2])}
                if getattr(self, '_has_trees', False):
                    for head, record in enumerate(self.tree_links[:n].tolist()):
                        if record[0] > 0:
                            for child in record[LEFT:RIGHT+1]:
                                if child in names:
                                    parents[names[child]] = head
                parts = self.parts
                from BrickBreak import parents as resolve_parents
                refs, live = parts.occurrence_masked_rows() if edges is None else edges
                base = self.parent_r.new_tensor(parents)
                result = resolve_parents(self.row_names[:n], refs.to(base.device), live.to(base.device), base)
                self.parent_r[:n].copy_(result)
            else:
                self.parent_r[:n].fill_(-1)
            return self.parent_r[:n]

        def _slots_stamp(self):
            if self.slots.is_inference():
                return None
            return (id(self.slots), self.slots._version)

        def _slot_sq_norm_current(self):
            stamp = self._slots_stamp()
            return stamp is not None and self.__dict__.get('_slot_sq_norm_stamp') == stamp

        def _sync_slot_sq_norm(self, n):
            stamp = self._slots_stamp()
            if stamp is not None and self.__dict__.get('_slot_sq_norm_stamp') == stamp:
                return
            if n > 0:
                raw = self.slots[:n].detach().to(device=self._slot_sq_norm.device, dtype=self._slot_sq_norm.dtype)
                self._slot_sq_norm[:n].copy_(raw.square().sum(-1))
            self._slot_sq_norm_stamp = stamp

        def _write_point(self, row, point):
            if self.__dict__.get('_working_mode', False) or getattr(point, 'requires_grad', False):
                # Functional replacement retains the live graph of working trees.
                with torch.enable_grad():
                    self.slots = self.slots.index_copy(0, self.count.new_full((1,), row), point[None])
                name = self.__dict__.get('_next_row_name')
                if name is None:
                    name = self._names_issued_value()
                self._write_name(row, name)
                new_issued = max(self._names_issued_value(), name + 1)
                self.names_issued.clamp_min_(name + 1)
                self._record_names_issued(new_issued)
                self._next_row_name = name + 1
            else:
                from RowTime import name_row
                # The row is the intension it was given: no time is written
                # over what the idea holds of its percepts' own.
                self.slots[row].copy_(point)
                self._write_name(row, name_row(self))
            self._set_norm_row(row, point)

        def _set_norm_row(self, row, point):
            self.weight[row] = 1.
            self.parent_r[row] = -1
            p = point.detach().to(device=self._slot_sq_norm.device, dtype=self._slot_sq_norm.dtype)
            self._slot_sq_norm[row].copy_(p.square().sum())
            self._slot_sq_norm_stamp = self._slots_stamp()

        def _set_norm_slice(self, first, end, points):
            self.weight[first:end] = 1.
            self.parent_r[first:end] = -1
            raw = points.detach().to(device=self._slot_sq_norm.device, dtype=self._slot_sq_norm.dtype)
            self._slot_sq_norm[first:end].copy_(raw.square().sum(-1))
            self._slot_sq_norm_stamp = self._slots_stamp()

        def _keep_working(self, row, meaning, reference):
            owner = self.owner()
            if owner is not None:
                owner.mtm.hold_pending(self.occurrence_of(row), meaning)
            if self.__dict__.get('_working_mode', False):
                reference = self._decode_referent(*reference)
                self.working[self.row_name(row)] = replace(
                    meaning,
                    role_refs=(reference, *meaning.role_refs[1:]),
                    sentence_kind=meaning.sentence_kind or 'idea',
                ).metadata()

        def append_relation(self,part,whole,*,truth_plus=0.,truth_minus=0.,surprise=-1.,position=None):
            return ('sym',self.parts.add(part,whole,truth_plus=truth_plus,truth_minus=truth_minus,surprise=surprise,
                                         position=position))

        def places_of(self, part, whole):
            """The places ``part`` holds among the operands of ``whole``:
            ``(0,)`` the first, ``(1,)`` the second, ``(0, 1)`` both (one idea
            given twice), and ``()`` where the pair is unordered or absent.
            Each is an idea's reference (:meth:`occurrence_reference`)."""
            row = self.parts.find(part, whole)
            if row is None:
                return ()
            return ((), (0,), (1,), (0, 1))[int(self.parts.position[row])]

        def position_of(self, part, whole):
            """The first place ``part`` holds among the operands of ``whole``
            (:meth:`places_of`), or ``None`` where it holds none."""
            places = self.places_of(part, whole)
            return places[0] if places else None

        def occurrence_reference(self, row):
            """The reference a relation holds for the idea at ``row``."""
            return (OCCURRENCE, self.row_name(row))

        def write_wff(self, clauses, *, trust=1., limit=1, owner=None, witnesses=None, experience=None):
            """Write the sentence as one tree, including clauses joined in STM.

            ``clauses``: a sequence, each a mapping of one clause's record
            (:meth:`ParseFrontier.clause` for one stream): ``held`` ``[C]``,
            ``root`` (a slot), ``nodes`` ``[C, D]``, ``children`` ``[C, 2]``,
            ``rows``, ``rule``, ``operator`` and ``truth`` ``[C, 2]``.

            Only unique memories are stored: an existing live row with the same
            content, referent/order, evidence/trust, syntax/bands (when tracked),
            and operands is reused and its activation is increased
            (:func:`MemoryActivity.accessed`) rather than allocating a duplicate
            row. Distinct content, operands, referent/order, or evidence/trust
            still allocate a new row. Within this one WFF a node two clauses
            share, the same content over the same operands, is one idea with
            two wholes. Each operand is one relation from it to its node, with
            its place, and an idea given as both operands holds both places. The
            sentence quota defaults to one. Higher limits keep independent roots
            and introduce no synthetic conjunction.

            A node of two-lane evidence holds two rows, its for row and its
            against row. The against row is a part of the for row, by a
            relation of against evidence alone, so the two are kept and
            forgotten together.

            The write is planned before a row is touched. Returns ``roots``
            (the row of the sentence's root); ``None`` and nothing written where
            the store has not the room."""
            if self._defer_idea_op('write_wff', clauses, trust=trust, limit=limit, owner=owner, witnesses=witnesses, experience=experience):
                return None
            from RecalledTrees import describe, validate_admission, CONCEPT, LEFT
            if owner is None:
                owner = self.owner()
            made = []
            def planned(clause, slot, memo):
                if slot in memo:
                    if memo[slot] is None:
                        raise ValueError('cyclic structural operands')
                    return memo[slot]
                memo[slot] = None
                held = clause['held']
                if slot >= len(held) or not bool(held[slot]):
                    raise ValueError('dangling structural operand')
                left, right = clause['children'][slot].tolist()
                if left < 0 <= right:
                    raise ValueError('missing first operand')
                kids = [planned(clause, c, memo) for c in (left, right) if c >= 0]
                point = clause['nodes'][slot].detach()
                pair = tuple(float(v) for v in clause['truth'][slot].detach().clamp(0., 1.).tolist())
                syntax = describe(clause, slot, owner)
                # Legacy callers provide only truth. Missing spatial and temporal
                # evidence has the same zero initialization as an empty STM.
                from architecture import WHERE_WIRES
                bands = torch.cat((clause['truth'][slot],
                                   clause['where'][slot] if 'where' in clause else point.new_zeros(WHERE_WIRES),
                                   clause['when'][slot] if 'when' in clause else point.new_zeros(4))).detach()
                # Equal vectors at different concept identities never alias.
                for index, (other, other_pair, other_syntax, other_kids, other_bands) in enumerate(made):
                    if (other_kids == kids and other_pair == pair and syntax == other_syntax
                            and torch.equal(bands, other_bands) and torch.equal(point, other)):
                        memo[slot] = index
                        return index
                made.append((point, pair, syntax, kids, bands))
                memo[slot] = len(made) - 1
                return memo[slot]

            roots, selected = [], []
            for position, clause in enumerate(clauses):
                root = int(clause['root'])
                if root >= 0 and bool(clause['held'].bool()[root]):
                    index = planned(clause, root, {})
                    if index not in roots:
                        roots.append(index)
                        selected.append(position)
            if len(roots) > limit:
                raise NotImplementedError('WFF exceeds memoriesPerSentence')
            validate_admission(made, roots, owner)

            def _find_existing(point, pair, syntax, kids_rows, bands):
                n = len(self)
                if n == 0:
                    return None
                if any(pair):
                    values = ([pair[0]] if pair[0] else []) + ([-pair[1]] if pair[1] else [])
                else:
                    clamped = max(-1., min(1., float(trust)))
                    ev = (max(clamped, 0.), max(-clamped, 0.))
                    values = ([ev[0]] if ev[0] else []) + ([-ev[1]] if ev[1] else []) or [0.]
                if len(values) != 1:
                    return None
                with torch.no_grad():
                    point_f = self._fit(point)
                    mask = (self.row_names[:n] >= 0) & ((self.slots[:n] - point_f[None]).abs().amax(-1) <= 1e-4)
                    ref = ('sym', syntax[CONCEPT]) if syntax[CONCEPT] > 0 else None
                    reference = self._reference_value(ref)
                    mask &= (self.referent[:n, 0] == reference[0]) & (self.referent[:n, 1] == reference[1])
                    mask &= (self.trust[:n] - values[0]).abs() <= 1e-4
                    if hasattr(self, 'tree_links') and getattr(self, '_has_trees', False):
                        links = list(syntax)
                        for place, kid_row in enumerate(kids_rows):
                            links[LEFT + place] = self.row_name(kid_row)
                        expected_links = self.tree_links.new_tensor(links)
                        mask &= (self.tree_links[:n] == expected_links[None]).all(-1)
                        mask &= (self.tree_bands[:n] - bands.to(self.tree_bands)[None]).abs().amax(-1) <= 1e-4
                    hits = mask.nonzero(as_tuple=False).flatten().tolist()
                expected_ops = tuple(kids_rows) + (None,) * (2 - len(kids_rows))
                for cand in hits:
                    if self.operands_of(cand) == expected_ops:
                        return int(cand)
                return None

            planned_rows = []
            for point, pair, syntax, kids, bands in made:
                kids_rows = [planned_rows[kid] for kid in kids]
                if any(row is None for row in kids_rows):
                    planned_rows.append(None)
                else:
                    planned_rows.append(_find_existing(point, pair, syntax, kids_rows, bands))

            rows_needed = sum(
                max(1, sum(1 for v in pair if v))
                for (_, pair, *_), existing in zip(made, planned_rows)
                if existing is None
            )
            links_needed = sum(
                len(set(kids)) + int(all(pair))
                for (_, pair, _, kids, _), existing in zip(made, planned_rows)
                if existing is None
            )
            if (len(self) + rows_needed > self.capacity
                    or len(self.parts) + links_needed >= self.parts.capacity):
                return None

            from MemoryActivity import accessed
            written = []
            for (point, pair, syntax, kids, bands), existing in zip(made, planned_rows):
                if existing is not None:
                    accessed(self, existing)
                    written.append(existing)
                    continue
                before = len(self)
                ref = ('sym', syntax[CONCEPT]) if syntax[CONCEPT] > 0 else None
                row = self.append_idea(point, trust=float(trust),
                                       evidence=pair if any(pair) else None, referent=ref)
                whole = self.occurrence_reference(row)
                for sibling in range(before, len(self)):
                    if sibling != row:
                        self.parts.add(self.occurrence_reference(sibling), whole, truth_minus=1.)
                for place, kid in enumerate(kids):
                    self.parts.add(self.occurrence_reference(written[kid]), whole, truth_plus=1., position=place)
                if hasattr(self, 'tree_links'):
                    links = list(syntax)
                    for place, kid in enumerate(kids):
                        links[LEFT + place] = self.row_name(written[kid])
                    self.tree_links[row:len(self)] = self.tree_links.new_tensor(links)
                    self.tree_bands[row:len(self)] = bands.to(self.tree_bands)
                    self._has_trees = True
                    self._observation_revision = None
                written.append(row)
            seats = tuple(written[index] for index in roots)
            if experience is not None:
                self.episodic_ucs[list(seats)] = experience[selected].detach().to(self.episodic_ucs)
            if witnesses is not None and hasattr(self, 'ltm_settled'):
                self.ltm_choose_witness.write(seats, witnesses[selected])
                self.ltm_settled[list(seats)] = False
            return dict(roots=seats)

        def operands_of(self, row):
            """The rows of the operands of the idea at ``row``, by position:
            ``(first, second)``, each ``None`` where there is none."""
            whole = self.occurrence_reference(row)
            out = [None, None]
            for ref in self.parts.parts(whole):
                index = self.index_of_row(ref[1]) if ref[0] == OCCURRENCE else None
                if index is not None:
                    for place in self.places_of(ref, whole):
                        out[place] = int(index)
            return tuple(out)

        def _load_from_state_dict(self, state, prefix, *args, **kwargs):
            if self.__dict__.get('_working_mode', False):
                if int(state[prefix + 'truth_schema']) != int(self.truth_schema):
                    raise ValueError('Ideas checkpoint layout of before the one clock is refused')
                self.validate_referents(state, prefix, state[prefix + 'row_names'])
                self._import_legacy_orders(state, prefix)
                self.__dict__.pop('_next_row_name', None)
            super()._load_from_state_dict(state, prefix, *args, **kwargs)
            # Loading slots is a bulk write. Rebuild the derived squared norms
            # here, never lazily inside a compiled recall.
            self._sync_slot_sq_norm(len(self))
            if 'weight' in self._non_persistent_buffers_set:
                self.weight.fill_(1.)

        def expire(self):
            if len(self):
                self.slots = self.slots.detach().clone()
            # A private tree expires as a unit. Release its edges first
            # so resetting the ideas never scans a discarded topology.
            working = self.__dict__.get('_working_mode', False)
            if working:
                self.parts.expire()
            self.reset()
            if self.__dict__.get('_working_slots') is not None:
                self.working.clear()
            if not working:
                self.parts.expire()
            if self.__dict__.get('_working_mode', False):
                self.generation = getattr(self, 'generation', 0) + 1
                self._next_row_name = 0

        @torch.no_grad()
        def compact_rows(self,keep):
            if self._defer_idea_op('compact_rows', keep):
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
            if self.__dict__.get('_tree_holders'):
                from RecalledTrees import protected
                if any(self.index_of_row(name) not in kept_set for name in protected(self)):
                    raise ValueError('cannot compact a pinned tree occurrence')
            working_slots = self.__dict__.get('_working_slots')
            if working_slots is not None:
                kept_keys = {self.row_name(row) for row in keep_sorted}
                kept_working = [working_slots[row] for row in keep_sorted]
                kept_overflow = {k: v for k, v in self._working_overflow.items() if k in kept_keys}
            owner = self.owner()
            if owner is not None:
                removed = [self.occurrence_of(row) for row in range(n_before) if row not in kept_set]
            if len(keep_sorted) < n_before:
                if hasattr(self, 'ltm_settled'):
                    from IdentityCredit import settle_birth
                    settle_birth(self, [i for i in range(n_before) if i not in kept_set], used=False)
                self._forget_transitions(keep)
            temporal = self.__dict__.get('_temporal_owner')
            if temporal is not None and temporal() is not None and len(keep_sorted) < n_before:
                temporal().forget_heads(self.row_names[keep], relations=False)
            if hasattr(self, 'ltm_settled'):
                births = self.ltm_choose_witness
                births.remap(births, torch.arange(len(keep), device=keep.device), keep, reset=True)
            prev_names_cache = self.__dict__.get('_name_cache') if not torch.compiler.is_compiling() else None
            prev_ref_cache = self.__dict__.get('_referent_cache') if not torch.compiler.is_compiling() else None
            self.weight[:len(keep_sorted)].copy_(self.weight.index_select(0, keep))
            self.weight[len(keep_sorted):n_before].fill_(1.)
            for name in self.columns:
                value = getattr(self, name)
                retained = value.index_select(0, keep) if keep.numel() else None
                value.fill_(-1 if name == 'episodic_concepts' else int(name == 'ltm_settled'))
                if name == 'referent':
                    value[:, 1] = -1
                if retained is not None:
                    value[:len(keep_sorted)].copy_(retained)
            self._write_count(len(keep_sorted))
            if n_before:
                retained_norms = self._slot_sq_norm.index_select(0, keep) if keep.numel() else None
                if n_before > len(keep_sorted):
                    self._slot_sq_norm[len(keep_sorted):n_before].zero_()
                if retained_norms is not None:
                    self._slot_sq_norm[:len(keep_sorted)].copy_(retained_norms)
                self._slot_sq_norm_stamp = self._slots_stamp()
            if working_slots is not None:
                working_slots[:] = [None] * self.capacity
                working_slots[:len(kept_working)] = kept_working
                self._working_overflow = kept_overflow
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
            if n_before:
                self.parent_r[:n_before].fill_(-1)
                self.refresh_parents()
            if owner is not None:
                for reference in removed:
                    owner.mtm.pending.pop(reference,None)
                    owner.mtm.forget(reference)

        @torch.no_grad()
        def _forget_transitions(self, keep):
            """Drop the transitions that name a row not in ``keep``, and the last
            idea of a stream when it is such a row: a forgotten idea leaves no
            link behind."""
            # A working point has no incident relations. Resetting its
            # store must not enumerate the entire transition slab.
            transitions = () if self.parts._known_count() == 0 else self.parts.transition_rows()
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
                    self.parts.retain([row for row in self.parts.indices().tolist() if row not in drop])
            if openings:
                for stream in [i for i, opening in openings.items() if opening[-1] in gone]:
                    del openings[stream]
            if last:
                for stream in [stream for stream, name in last.items() if name in gone]:
                    del last[stream]

        @torch.no_grad()
        def reset(self):
            self.compact_rows(())
            for attr in ('_source_event_map', '_source_event_of_row', '_source_event_evidence'):
                d = getattr(self, attr, None)
                if isinstance(d, dict):
                    d.clear()
            self.forget_passes.zero_()
            self.forget_pending.zero_()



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
        columns = ('refs', 'ref_kinds', 'truth_plus', 'truth_minus', 'activity', 'position')
        # The pair, part, whole and reference indices are the device columns
        # ``refs``/``ref_kinds`` themselves, with the ``transition`` mark: every
        # lookup is a masked comparison over the fixed-capacity table. The
        # Python views (``_endpoints``, ``_pairs``, ``_parts``, ``_wholes``,
        # ``_references``) are cold reads for checkpoints, tests and reports.
        caches = ('relation_order', '_order_revision', 'effective_plus',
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
            # A part's place among its whole's operands: 0 none, 1 the first,
            # 2 the second. Zero is the empty value, as for every column.
            self.register_buffer('position', torch.zeros(self.capacity, dtype=torch.int8))
            self._init_count()
            self.register_buffer('layout_version', torch.tensor(VERSION, dtype=torch.long))
            self.register_buffer('relation_order', torch.full((self.capacity,), -1, dtype=torch.long), persistent=False)
            # These are physical relation and concept seats. Logical names in refs
            # retain their full width. Every candidate Relations reserves this workspace.
            address_dtype = torch.int32 if self.capacity <= 2**31 else torch.int64
            self.register_buffer('_effective_addresses', self.refs.new_zeros(
                self.capacity, 3, dtype=address_dtype), persistent=False)
            for name in ('effective_plus', 'effective_minus'):
                self.register_buffer(name, torch.zeros(self.capacity), persistent=False)
            # A row's transition mark (:meth:`add_transition`), and the flag
            # growth sets when the table is full (:meth:`_overflowed`).
            self.register_buffer('transition', torch.zeros(self.capacity, dtype=torch.bool), persistent=False)
            self.register_buffer('overflow', torch.zeros((), dtype=torch.bool), persistent=False)
            # Symbol-epoch increments a device mutation decided without a read.
            self.register_buffer('_symbol_bumps', torch.zeros((), dtype=torch.long), persistent=False)
            from MemoryActivity import Activity
            self.activity_config = Activity.from_xml()
            self._concept_owner = None
            self._symbol_epoch_host, self._symbol_pending = 0, False
            # Full rebuilds of the derived caches (load); a write never rebuilds.
            self._index_version = 0
            # Upper bound on the rows with a relation operand: no dependency
            # chain is longer, so closures take this many device steps.
            self._nonleaf_bound = 0
            # The last pair of each temporal chain this store extended.
            self._chain_tails = {}
            self._writes_deferred = False
            self._pending_writes = None
            self._ltm_write_owner = None
            self.clear_caches()

        def _defer_ltm_op(self, op, *args, **kwargs):
            if not self.__dict__.get('_writes_deferred', False):
                return False
            record = LTMWriteRecord('relations', op, _detach_ltm_arg(args), _detach_ltm_arg(kwargs))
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

        # -- symbol epoch ---------------------------------------------------
        @property
        def _symbol_epoch(self):
            if self.__dict__.get('_symbol_pending'):
                self._symbol_epoch_host += int(self._symbol_bumps)
                self._symbol_bumps.zero_()
                self._symbol_pending = False
            return self._symbol_epoch_host

        @_symbol_epoch.setter
        def _symbol_epoch(self, value):
            self._symbol_epoch_host = int(value)

        def _bump_symbol(self, changed):
            """Advance the symbol epoch by a device bool; it is read when consulted."""
            self._symbol_bumps.add_(changed.to(self._symbol_bumps.dtype))
            self._symbol_pending = True

        # -- device table ---------------------------------------------------
        def _occupied(self):
            return self.ref_kinds[:, 0].ne(0)

        def _end(self, column, reference):
            kind, value = reference
            return self.ref_kinds[:, column].eq(kind) & self.refs[:, column].eq(value)

        def match_rows(self, left, right):
            """``[capacity]`` bool: the row holding the tagged pair, if any."""
            return self._end(0, left) & self._end(1, right)

        def referencing_mask(self, reference):
            """``[capacity]`` bool: the non-transition rows with this operand."""
            return (self._end(0, reference) | self._end(1, reference)) & ~self.transition

        def _parents_of(self, rows):
            """``[capacity]`` bool: the rows with a relation operand in ``rows``."""
            held = self.ref_kinds.eq(RELATION)
            child = torch.where(held, self.refs, 0).clamp(0, self.capacity - 1)
            return (rows[child] & held).any(-1)

        def _compact_order(self, keep):
            """Drop the rows outside ``keep`` from the dependency order, in place."""
            order = self.relation_order
            valid = order.ge(0) & keep[order.clamp_min(0)]
            perm = torch.argsort((~valid).long(), stable=True)
            self.relation_order.copy_(torch.where(valid[perm], order[perm], -1))

        def _erase(self, erase):
            for name in self.columns:
                column = getattr(self, name)
                column.masked_fill_(erase.view(-1, *(1,) * (column.ndim - 1)), -1 if name == 'refs' else 0)
            self.transition.masked_fill_(erase, False)
            self._chain_tails.clear()

        def _overflowed(self):
            """The table is full. Inside a brick the overflow is held in
            ``overflow`` and raised at the break, leaving the brick unsound;
            outside one it raises where it stands."""
            from BreakPacket import current
            message = 'LTM1 capacity exhausted; forgetting is required'
            self.overflow.fill_(True)
            packet = None if torch.compiler.is_compiling() else current()
            if packet is None or packet.eager or packet.device is None:
                raise OverflowError(message)
            packet.require(~self.overflow, message, OverflowError)
            return None

        # -- cold views -------------------------------------------------------
        @property
        def _endpoints(self):
            """Cold view ``{row: (left, right)}`` of the occupied rows."""
            return self._read_pairs(self.refs, self.ref_kinds, self.indices())

        @property
        def _pairs(self):
            return {pair: row for row, pair in self._endpoints.items()}

        def _cold_index(self):
            marks = self.transition_rows()
            parts, wholes, references = {}, {}, {}
            for row, (left, right) in self._endpoints.items():
                if row in marks:
                    continue
                parts.setdefault(right, []).append(left)
                wholes.setdefault(left, []).append(right)
                for end in {left, right}:
                    references.setdefault(end, []).append(row)
            return parts, wholes, references

        @property
        def _parts(self):
            return self._cold_index()[0]

        @property
        def _wholes(self):
            return self._cold_index()[1]

        @property
        def _references(self):
            return self._cold_index()[2]

        def clear_caches(self):
            self._order_revision = None
            self.relation_order.fill_(-1)
            self._effective_source = None
            self._effective_levels = None
            self.effective_plus.zero_()
            self.effective_minus.zero_()

        def rebuild_caches(self):
            self._index_version += 1
            self._nonleaf_bound = int((self.ref_kinds.eq(RELATION).any(-1) & self._occupied()).sum())
            self._chain_tails.clear()
            self._sort()
            self._online_occurrence_edges = {}
            self._online_pair_occurrences = {}
            for row, pair in self._endpoints.items():
                self._index_online_pair(row, pair)
            self.refresh_effective()

        def _reserved_handle(self, row, referenced=None):
            if self.handle_reserved is not None and self.handle_reserved(row):
                return True
            if self.rows_referencing(SYMBOL, row) if referenced is None else referenced:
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
        def refresh_effective(self, handles=None):
            """Read endpoint confidence in dependency order, without evidential access.

            The source pair is unchanged. An allocated concept contributes its
            for-lane radius, and a relation endpoint its stronger effective lane.
            Operators contribute no factor.
            """
            owner = None if self._concept_owner is None else self._concept_owner()
            trust = None if owner is None else owner.similarity_codebook.trust
            if handles is not None:
                # Online consolidation follows only this suffix's dependency
                # closure. It never refreshes or enumerates historical edges.
                selected = set(handles)
                seen = set()
                def refresh(row):
                    if row in seen:
                        return
                    seen.add(row)
                    scale = 1.
                    for kind, value in self.references(row):
                        if kind == RELATION:
                            if value in selected:
                                refresh(value)
                            scale = min(scale, float(torch.maximum(
                                self.effective_plus[value], self.effective_minus[value])))
                        elif kind == SYMBOL and owner is not None and trust is not None:
                            seat = owner.symbol_seat(value)
                            if seat is not None and bool(trust.allocated[seat]):
                                scale = min(scale, float(trust.lengths[seat, 0]))
                    self.effective_plus[row] = self.truth_plus[row] * scale
                    self.effective_minus[row] = self.truth_minus[row] * scale
                for row in handles:
                    refresh(row)
                return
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
            # One cold read of the table, made only when a revision moved.
            endpoints = self._endpoints
            seats = {}
            if owner is not None:
                marks = self.transition_rows()
                symbols = {value for row, pair in endpoints.items() if row not in marks
                           for kind, value in pair if kind == SYMBOL}
                for value in sorted(symbols):
                    if value in owner._concept_allocator.concepts:
                        row = owner._concept_row_of(value)
                        if row is not None:
                            seats[value] = row
            revision = self._topology_revision
            saved = self._effective_levels
            if saved is None or saved[:2] != (revision, seats):
                from graphlib import TopologicalSorter
                graph = TopologicalSorter({row: [value for kind, value in pair if kind == RELATION]
                                           for row, pair in endpoints.items()})
                graph.prepare()
                records, sizes = [], []
                while graph.is_active():
                    level = graph.get_ready()
                    sizes.append(len(level))
                    records.extend((row, *(seats.get(value, -1) if kind == SYMBOL else -1
                                           for kind, value in endpoints[row])) for row in level)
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
            self._sentence_handles = self._occupied().clone()
            try:
                yield
            finally:
                self._sentence_handles = None

        def handle_mask(self):
            """``[capacity]`` bool: the rows that can denote a relation now,
            the presentation's handles (:meth:`sentence_handles`) when open."""
            handles = self.__dict__.get('_sentence_handles')
            return self._occupied() if handles is None else handles

        def protected_references(self, rows=None):
            """The references the relations hold. A transition is not one: it is
            dropped with the idea it names, which it does not keep."""
            if rows is None:
                pending = (self._occupied() & ~self.transition).nonzero().flatten().tolist()
            else:
                pending = list(rows)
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
            if row is not None:
                # A transition is neither a part nor a kind: the mark keeps it
                # out of :meth:`parts`, :meth:`wholes` and :meth:`rows_referencing`.
                self.transition[row] = True
            return row

        def occurrence_masked_rows(self):
            return self.refs, ~self.transition & (self.ref_kinds == OCCURRENCE).all(1)

        def transition_rows(self):
            """The handles of the transitions recorded by ``add_transition``."""
            return frozenset(self.transition.nonzero().flatten().tolist())

        def transitions_into(self, reference):
            """The transitions ending at ``reference``, in row order.
            :meth:`rows_referencing` leaves every transition out."""
            return tuple((self._end(1, self.reference(reference)) & self.transition).nonzero().flatten().tolist())

        def leaves(self, head):
            """Follow a typed head left to right, preserving repeated occurrences."""
            pending = [] if head is None else [head]
            endpoints = None
            while pending:
                kind, name = pending.pop()
                if kind == RELATION:
                    if endpoints is None:
                        endpoints = self._endpoints
                    if name not in endpoints:
                        raise IndexError('unavailable relation')
                    left, right = endpoints[name]
                    pending.extend((right, left))
                else:
                    yield kind, name

        def add(self, part, whole, *, ref_kinds=(SYMBOL, SYMBOL), truth_plus=0., truth_minus=0.,
                surprise=-1., symbol=None, position=None):
            """``position``: the part's place among the whole's operands, 0 the
            first and 1 the second; not given, the pair is unordered. A part
            added at both places holds both (the column reads 3)."""
            if self._defer_ltm_op(
                'add', part, whole, ref_kinds=ref_kinds,
                truth_plus=truth_plus, truth_minus=truth_minus, surprise=surprise, symbol=symbol,
                position=position,
            ):
                return None
            if position is not None and int(position) not in (0, 1):
                raise ValueError('a relation position is the first or the second operand')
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
                    # Preserve first-free order, including holes left by retention.
                    row = self._first_free()
                    if row is None:
                        return self._overflowed()
                else:
                    row = int(self.allocate())
                if not 0 < row < self.capacity:
                    raise OverflowError('LTM1 handle exceeds its constructed capacity')
                if self.contains(row):
                    raise RuntimeError('a live relation cannot be reassigned')
                self.refs[row] = self.refs.new_tensor((left[1], right[1]))
                self.ref_kinds[row] = self.ref_kinds.new_tensor((left[0], right[0]))
                self.position[row] = 0 if position is None else int(position) + 1
                self.relation_order[len(self)] = row
                self._write_count(len(self) + 1)
                self._order_revision = self._topology_revision
                self._nonleaf_bound += RELATION in (left[0], right[0])
            elif symbol is not None and int(symbol) != row:
                raise ValueError('a tagged pair already has a different handle')
            elif position is not None and int(self.position[row]) not in (int(position) + 1, 3):
                # A part that holds the other place too is one idea given as
                # both operands: one relation, both places.
                self.position[row] = int(position) + 1 if int(self.position[row]) == 0 else 3
            if right[0] == SYMBOL and (left[0] == SYMBOL or right[1] in getattr(self, '_class_rows', ())):
                # The topology cache compares the original scalar observation
                # before rounding it into the trust columns.
                if new or truth_plus > float(self.truth_plus[row]) or truth_minus > float(self.truth_minus[row]):
                    self._symbol_epoch += 1
            if left[0] == right[0] == OCCURRENCE and position is not None:
                owner = getattr(self, '_ltm_write_owner', None)
                store = owner() if owner is not None else None
                if store is not None:
                    child, head = store.index_of_row(left[1]), store.index_of_row(right[1])
                    if child is not None and head is not None:
                        store.parent_r[child] = head
            self._index_online_pair(row, (left, right))
            self.truth_plus[row].clamp_min_(truth_plus)
            self.truth_minus[row].clamp_min_(truth_minus)
            from MemoryActivity import written, accessed
            if new:
                written(self, row, surprise)
                handles = self.__dict__.get('_sentence_handles')
                if handles is not None:
                    handles[row] = True
                if self.__dict__.get('_buffers', {}).get('between') is not None:
                    self.between[row] = -1
            else:
                accessed(self, row)
            return row

        def _first_free(self):
            """The first row neither occupied nor reserved as a handle."""
            free = ~self._occupied()
            free[0] = False
            named = self.ref_kinds.eq(SYMBOL) & self.refs.gt(0) & self.refs.lt(self.capacity)
            free.index_fill_(0, torch.where(named, self.refs, 0).flatten(), False)
            for cid in free.nonzero().flatten().tolist():
                if not self._reserved_handle(cid, referenced=False):
                    return cid
            return None

        @torch.no_grad()
        def retain(self, indices):
            """Keep the rows ``indices`` and erase the rest, on the device.

            The selection and its closure under relation operands are checked
            as sentence tensors (:func:`Meaning.require_sentence_tensor`); the
            columns, order, count and symbol epoch change without a host read.
            """
            if self._defer_ltm_op('retain', indices):
                return
            from Meaning import require_sentence_tensor
            dev = self.refs.device
            if torch.is_tensor(indices):
                kept = indices.to(device=dev, dtype=torch.long).flatten()
            else:
                kept = torch.tensor([int(i) for i in indices], dtype=torch.long, device=dev)
            n = kept.numel()
            source = getattr(self, '_occurrence_store', None)
            source = None if source is None else source()
            temporal = getattr(source, '_temporal_owner', None)
            temporal = None if temporal is None else temporal()
            occupied = self._occupied()
            if not n:
                if temporal is not None:
                    temporal.forget_heads(kept, relations=True)
                # An expiring trial has no retained dependencies. Reset the
                # physical rows and publish the known empty order directly.
                self._bump_symbol((occupied & self.ref_kinds[:, 1].eq(SYMBOL)).any())
                for name in self.columns:
                    getattr(self, name).fill_(-1 if name == 'refs' else 0)
                self.transition.zero_()
                self._chain_tails.clear()
                self._write_count(0)
                self.relation_order.fill_(-1)
                self._order_revision = self._topology_revision
                self._nonleaf_bound = 0
                return
            inside = (kept > 0) & (kept < self.capacity)
            seat = torch.where(inside, kept, 0)
            keep = torch.zeros(self.capacity, dtype=torch.bool, device=dev).index_fill_(0, seat, True)
            keep[0] = False
            require_sentence_tensor(inside.all() & self.ref_kinds[seat].ne(0).all() & keep.sum().eq(n),
                                    'invalid LTM1 retention selection')
            held = self.ref_kinds.eq(RELATION)
            child = torch.where(held, self.refs, 0).clamp(0, self.capacity - 1)
            require_sentence_tensor(~(keep[:, None] & held & ~keep[child]).any(),
                                    'cannot discard a retained relation dependency')
            if temporal is not None and n < len(self):
                temporal.forget_heads(kept, relations=True)
            self._sort()
            erase = occupied & ~keep
            self._bump_symbol((erase & self.ref_kinds[:, 1].eq(SYMBOL)).any())
            self._erase(erase)
            self._write_count(n)
            self._compact_order(keep)
            self._order_revision = self._topology_revision

        def _save_to_state_dict(self, destination, prefix, keep_vars):
            """The relations' state, and the marks of the transitions
            (:meth:`add_transition`), ``transitions`` ``[capacity]``: true at
            each relation row that is a transition."""
            super()._save_to_state_dict(destination, prefix, keep_vars)
            destination[prefix + 'transitions'] = self.transition.detach().clone()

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
            allowed = {*self.columns, 'count', 'layout_version'}
            for key in tuple(state):
                if key.startswith(prefix) and key[len(prefix):] not in allowed:
                    state.pop(key)
                    warnings.warn('LTM1 checkpoint: dropped retired field or cache '+key[len(prefix):])
            state[prefix+'layout_version'] = self.layout_version.clone()
            if prefix+'position' not in state:
                # A checkpoint of before positions holds unordered pairs.
                state[prefix+'position'] = torch.zeros_like(self.position)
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
            # A transition is indexed as neither a part nor a kind.
            restored = (torch.zeros_like(occupied) if marks is None else
                        marks.to(device=occupied.device, dtype=torch.bool) & occupied)
            super()._load_from_state_dict(state, prefix, *args, **kwargs)
            self.transition.copy_(restored.to(self.transition.device))
            self.clear_caches()
            self._symbol_epoch += 1
            self.rebuild_caches()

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
            """Keep the constructed order slab in dependency order; handles stay stable.

            Writes keep it current on the device (:meth:`add` appends,
            removal compacts); only an in-place topology edit reads it anew."""
            if self._order_revision == self._topology_revision:
                return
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

        def _admitted(self, handles):
            """``[n]`` bool: which handles name an occupied row."""
            seat = handles.clamp(0, self.capacity - 1)
            return (handles > 0) & (handles < self.capacity) & self.ref_kinds[seat].ne(0).all(-1)

        def _handles(self, rows):
            if torch.is_tensor(rows):
                return rows.to(device=self.refs.device, dtype=torch.long).flatten()
            return torch.tensor([int(i) for i in rows], dtype=torch.long, device=self.refs.device)

        def reference_pairs(self, rows):
            """Read the requested handles, preserving their order, including after reuse."""
            handles = self._handles(rows)
            seat = handles.clamp(0, self.capacity - 1)
            packed = torch.cat((handles[:, None], self._admitted(handles).long()[:, None],
                                self.ref_kinds[seat].long(), self.refs[seat]), dim=1)
            pairs = {}
            for row, live, ka, kb, a, b in packed.tolist():
                if not live:
                    raise IndexError('unavailable relation')
                pairs[row] = (ka, a), (kb, b)
            return pairs

        def reference_if_present(self, row):
            """A bounded traversal may reach a symbol that is not a relation."""
            row = int(row)
            if not 0 < row < self.capacity:
                return None
            ka, kb, a, b = torch.cat((self.ref_kinds[row].long(), self.refs[row])).tolist()
            return None if not (ka and kb) else ((ka, a), (kb, b))

        def references(self, row):
            pair = self.reference_if_present(row)
            if pair is None:
                raise IndexError('unavailable relation')
            return pair

        def indices(self):
            return self.ref_kinds[:, 0].ne(0).nonzero().flatten()

        def contains_mask(self, rows):
            """``[n]`` bool on the device: which of ``rows`` are live relations."""
            return self._admitted(self._handles(rows))

        def contains_rows(self, rows):
            return self.contains_mask(rows).tolist()

        def contains(self, row):
            row = int(row)
            return 0 < row < self.capacity and bool(self.ref_kinds[row].ne(0).all())

        def find_rows(self, refs, kinds):
            """Tagged [..., 2] requests to stable handles, -1 on a miss.

            Match both tags even when a symbol and a relation share a
            numeric handle. No topology cache or variable-length result.
            """
            match = (self.ref_kinds.ne(0).all(-1)
                     & (self.refs == refs.unsqueeze(-2)).all(-1)
                     & (self.ref_kinds == kinds.unsqueeze(-2)).all(-1))
            return torch.where(match.any(-1), match.long().argmax(-1), -1)

        def read_pairs(self, refs, kinds):
            """Return the handle and both independent stored trust lanes."""
            rows = self.find_rows(refs, kinds)
            seats = rows.clamp_min(0)
            return rows, torch.stack((self.truth_plus[seats], self.truth_minus[seats]), -1)

        def find(self, part, whole, *, ref_kinds=(SYMBOL, SYMBOL)):
            hit = self.match_rows(self.reference(part, ref_kinds[0]), self.reference(whole, ref_kinds[1]))
            row = int(torch.where(hit.any(), hit.long().argmax(), 0))
            return row or None

        def _cold_operands(self, rows, column):
            """The tagged operand ``column`` of the rows of a mask, in row order."""
            rows = rows.nonzero().flatten()
            packed = torch.stack((self.ref_kinds[rows, column].long(), self.refs[rows, column]), 1)
            return tuple(map(tuple, packed.tolist()))

        def parts(self, whole):
            reference = self.reference(whole)
            values = self._cold_operands(self._end(1, reference) & ~self.transition, 0)
            return values if isinstance(whole, tuple) else tuple(v for k, v in values if k == SYMBOL)


        def wholes(self, part):
            reference = self.reference(part)
            values = self._cold_operands(self._end(0, reference) & ~self.transition, 1)
            return values if isinstance(part, tuple) else tuple(v for k, v in values if k == SYMBOL)


        def _index_online_pair(self, row, pair):
            index = self.__dict__.setdefault('_online_occurrence_edges', {})
            previous = self.__dict__.setdefault('_online_pair_occurrences', {})
            names = {value for kind, value in pair if kind == OCCURRENCE}
            for value in previous.get(int(row), set()) - names:
                index[value].discard(int(row))
                if not index[value]:
                    del index[value]
            for value in names:
                index.setdefault(value, set()).add(int(row))
            previous[int(row)] = names

        def occurrence_edges(self, names):
            index = self.__dict__.get('_online_occurrence_edges', {})
            result = set()
            names = set(names)
            for name in names:
                for row in index.get(name, ()):
                    pair = self.reference_if_present(row)
                    if pair is not None and any(k == OCCURRENCE and v in names for k, v in pair):
                        result.add(row)
            return tuple(sorted(result))

        def rows_referencing(self, kind, value):
            return tuple(self.referencing_mask(self.reference(value, kind)).nonzero().flatten().tolist())


        def stratum(self, row):
            return 2 if any(kind == RELATION for kind, _ in self.references(row)) else 1


        @torch.no_grad()
        def remove(self, part, whole):
            """Erase one tagged pair on the device; absent, nothing changes."""
            if self._defer_ltm_op('remove', part, whole):
                return
            from Meaning import require_sentence_tensor
            left, right = self.reference(part), self.reference(whole)
            hit = self.match_rows(left, right)
            require_sentence_tensor(~self._parents_of(hit).any(),
                                    'cannot discard a retained relation dependency')
            source = getattr(self, '_occurrence_store', None)
            source = None if source is None else source()
            temporal = getattr(source, '_temporal_owner', None)
            if temporal is not None and temporal() is not None:
                self.retain((self._occupied() & ~hit).nonzero().flatten())
                return
            self._sort()
            if right[0] == SYMBOL:
                self._bump_symbol(hit.any())
            self._erase(hit)
            self.count.sub_(hit.sum())
            self._compact_order(~hit)
            self._order_revision = self._topology_revision


        def remove_symbol(self, symbol):
            """Erase the rows naming ``symbol``, the row it names, and every
            relation over them, on the device."""
            if self._defer_ltm_op('remove_symbol', symbol):
                return
            occupied = self._occupied()
            removed = self.referencing_mask(self.reference(symbol, SYMBOL))
            symbol = int(symbol)
            if 0 < symbol < self.capacity:
                removed[symbol] = removed[symbol] | occupied[symbol]
            # No dependency chain is longer than the rows with a relation operand.
            for _ in range(min(self._nonleaf_bound, self.capacity)):
                removed = removed | (self._parents_of(removed) & occupied)
            self.retain((occupied & ~removed).nonzero().flatten())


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

        def _ensure_delimiters(self):
            bufs = self.__dict__.get('_buffers', {})
            between = bufs.get('between')
            edges = bufs.get('edges')
            if between is None or edges is None or between.device != self.refs.device:
                run = int(TheXMLConfig.get('architecture.delimiterRun'))
                dev = self.refs.device
                between = torch.full((self.capacity, run), -1, dtype=torch.int32, device=dev)
                edges = torch.full((2, run), -1, dtype=torch.int32, device=dev)
                self.register_buffer('between', between, persistent=False)
                self.register_buffer('edges', edges, persistent=False)
            return between, edges

        def _held(self, run):
            """A run as a row of ``between``: its first units, ``-1`` after."""
            between, _ = self._ensure_delimiters()
            out = between.new_full((between.shape[1],), -1)
            run = tuple(run or ())[:len(out)]
            if run:
                out[:len(run)] = out.new_tensor(run)
            return out

        @torch.no_grad()
        def hold_between(self, row, run):
            between, _ = self._ensure_delimiters()
            between[int(row)] = self._held(run)

        @torch.no_grad()
        def hold_edges(self, before, after):
            _, edges = self._ensure_delimiters()
            edges.copy_(torch.stack((self._held(before), self._held(after))))

        def runs_after(self, head):
            """The runs said around the occurrences of ``head`` in tree order."""
            between, edges_buf = self._ensure_delimiters()
            table = between.tolist()
            edges = [tuple(row for row in run if row >= 0) for run in edges_buf.tolist()]
            endpoints = self._endpoints
            after, pending = [], [] if head is None else [(False, head)]
            while pending:
                marker, item = pending.pop()
                if marker:
                    if after:
                        after[-1] = after[-1] + item
                    continue
                kind, name = item
                if kind == RELATION:
                    if name not in endpoints:
                        raise IndexError('unavailable relation')
                    left, right = endpoints[name]
                    run = tuple(row for row in table[name] if row >= 0)
                    pending.extend(((False, right), (True, run), (False, left)))
                elif kind == OCCURRENCE:
                    after.append(())
            return edges[0], after, edges[1]

        @torch.no_grad()
        def write_tree_pairs(self, pairs, between=None):
            """Seat a working tree together. Relation operands index earlier pairs."""
            if not pairs:
                return []
            handles = self._write_tree_pairs(pairs)
            for handle in handles:
                self._index_online_pair(handle, self.references(handle))
            if between is not None:
                for at, handle in enumerate(handles):
                    self.hold_between(handle, between[at])
            elif self.__dict__.get('_buffers', {}).get('between') is not None:
                for handle in handles:
                    self.between[int(handle)] = -1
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

            if len(self) or self.allocate is not None or len(set(pairs)) != len(pairs):
                for left, right in pairs:
                    handles.append(self.add(resolve(left), resolve(right), truth_plus=1.))
                return handles

            entries = []
            named = set()
            reserved_src = getattr(self.handle_reserved, '__self__', None)
            if (self.handle_reserved is not None
                    and getattr(self.handle_reserved, '__func__', None) is type(self).contains
                    and isinstance(reserved_src, type(self))):
                # Two new symbol names per edge can disqualify at most
                # two additional seats. An empty parent reserves none.
                limit = min(self.capacity, reserved_src.capacity)
                needed = min(limit - 1, len(pairs) * 3 + 1)
                if reserved_src._known_count() == 0:
                    candidate_seats = range(1, needed + 1)
                else:
                    taken = reserved_src._occupied()[1:limit]
                    seats = torch.arange(1, limit, device=taken.device)
                    free = torch.where(taken, limit, seats).sort().values[:needed]
                    candidate_seats = [seat for seat in free.tolist() if seat < limit]
                seat_pos = 0
                for left, right in pairs:
                    left, right = resolve(left), resolve(right)
                    while seat_pos < len(candidate_seats) and candidate_seats[seat_pos] in named:
                        seat_pos += 1
                    if seat_pos >= len(candidate_seats):
                        self._overflowed()
                        return []
                    seat = candidate_seats[seat_pos]
                    seat_pos += 1
                    entries.append((seat, left[0], right[0], left[1], right[1]))
                    handles.append(seat)
                    named.update(value for kind, value in (left, right) if kind == SYMBOL)
            else:
                seat = 1
                for left, right in pairs:
                    left, right = resolve(left), resolve(right)
                    # The table is empty: no relation names a handle yet.
                    while seat < self.capacity and (seat in named or self._reserved_handle(seat, referenced=False)):
                        seat += 1
                    if seat == self.capacity:
                        # Inside a brick the break reports the overflow, and
                        # explains whatever fails for want of these handles.
                        self._overflowed()
                        return []
                    entries.append((seat, left[0], right[0], left[1], right[1]))
                    handles.append(seat)
                    named.update(value for kind, value in (left, right) if kind == SYMBOL)
                    seat += 1

            records = self.refs.new_tensor(entries)
            rows = records[:, 0].contiguous()
            self.refs.index_copy_(0, rows, records[:, 3:])
            self.ref_kinds.index_copy_(0, rows, records[:, 1:3].to(self.ref_kinds))
            self.truth_plus.index_fill_(0, rows, 1.)
            self.activity.index_fill_(0, rows, self.activity_config.default)
            self.relation_order[:len(entries)].copy_(rows)
            self._write_count(len(entries))
            handles_mask = self.__dict__.get('_sentence_handles')
            if handles_mask is not None:
                handles_mask.index_fill_(0, rows, True)
            for seat, left_kind, right_kind, left_name, right_name in entries:
                self._nonleaf_bound += RELATION in (left_kind, right_kind)
                if right_kind == SYMBOL and (left_kind == SYMBOL or right_name in getattr(self, '_class_rows', ())):
                    self._symbol_epoch += 1
            self._order_revision = self._topology_revision
            return handles

        @torch.no_grad()
        def append_occurrence(self, head, occurrence, between=None):
            """Extend a live temporal chain. Its head stays stable after the first pair."""
            leaf = self.reference(occurrence, OCCURRENCE)
            if leaf[0] != OCCURRENCE:
                raise ValueError('a temporal arrival must be an occurrence')
            if head is None:
                return leaf
            if head[0] == OCCURRENCE:
                row = self.add(head, leaf, truth_plus=1.)
                if between is not None:
                    self.hold_between(row, between)
                if row is not None:
                    self._chain_tails[row] = row, leaf
                return RELATION, row
            # The store wrote each extension, so it knows the last pair of the
            # chain without walking the table.
            known = self._chain_tails.get(head[1])
            if known is not None:
                cursor, tail = (RELATION, known[0]), known[1]
            else:
                cursor = head
                while True:
                    _, tail = self.references(cursor[1])
                    if tail[0] != RELATION:
                        break
                    cursor = tail
            before = len(self)
            extension = self.add(tail, leaf, truth_plus=1.)
            if extension is None:
                return head
            if between is not None:
                self.hold_between(extension, between)
            self.refs[cursor[1], 1] = extension
            self.ref_kinds[cursor[1], 1] = RELATION
            # The extension has no relation operand, so it may lead the
            # dependency order, ahead of the chain that now holds it.
            count = len(self)
            if count == before + 1:
                self.relation_order[:count] = self.relation_order[:count].roll(1)
                self._order_revision = self._topology_revision
            self._nonleaf_bound += 1
            self._chain_tails[head[1]] = extension, leaf
            return head

        def expire(self):
            self.retain(())
            bufs = self.__dict__.get('_buffers', {})
            if bufs.get('between') is not None:
                self.between.fill_(-1)
            if bufs.get('edges') is not None:
                self.edges.fill_(-1)

Ideas = Memory.Ideas
Relations = Memory.Relations
IdeaRows = Memory.Ideas
LTM1 = Memory.Relations


class ShortTermMemory(Memory, Layer):
    memory_tier = 'stm'
    """Runtime idea stack plus shift/reduce scorer for ConceptualSpace.

    Newest ideas live at slot 0; capacity defaults to 8 and is configurable
    via ``<ConceptualSpace><stmCapacity>``. See ``doc/STM.md``.
    """

    DEFAULT_CAPACITY = 8

    @torch.no_grad()
    def reserve_pending_ids(self, pool_capacity, device=None):
        cap = int(pool_capacity)
        dev = self._live_buffer.device if device is None else torch.device(device)
        if self.pending_ids.ndim != 1 or self.pending_ids.shape[0] < cap or self.pending_ids.device != dev:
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

    def __init__(self, batch=1, capacity=None, concept_dim=0, nodes=None, order_caps=()):
        super().__init__(nInput=0, nOutput=0)
        from Proprioception import CarriedState
        self.proprioception = CarriedState()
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
        if TheXMLConfig.get("architecture.parallelWff", default=False):
            nodes = max(256, int(nodes))
        self._init_nodes = max(ParseFrontier.nodes(self._init_capacity), int(nodes))
        self._order_caps = tuple(order_caps)
        self._response_width = 0
        for name, value in zip(ParseFrontier.FIELDS, ParseFrontier.empty(
                batch, self._init_capacity, concept_dim, nodes=self._init_nodes,
                percepts=self._response_width, order_caps=self._order_caps)):
            self.register_buffer('_live_'+name, value, persistent=False)
        self._live_capacity = self._init_capacity
        self._live_max_depth_host = 0
        # Scope reserves 2 clause flags/references + 12 journal head fields;
        # whole provenance reserves 3 indices + 2 span endpoints. Prefix
        # views may expose the legacy widths, never shrink these owners.
        self._scope_columns, self._whole_columns = 2, 3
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
        for name, value in zip(ParseFrontier.FIELDS, ParseFrontier.empty(
                batch, self._init_capacity, self._init_concept_dim, nodes=self._init_nodes,
                percepts=self._response_width, order_caps=self._order_caps)):
            self.register_buffer('_live_' + name, value.to(dev), persistent=False)
        self._init_batch = self._active_batch = batch
        self._live_max_depth_host = 0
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
    def roots(self):
        """The only per-stream handles needed to address the working trees."""
        return self._live_chunk_vine[:self._active_batch]

    @property
    def state(self):
        return tuple(getattr(self, '_live_'+name)[:self._active_batch] for name in ParseFrontier.FIELDS)

    def set_state(self, state):
        state = ParseFrontier.upgrade(state)
        if len(state) != len(ParseFrontier.FIELDS):
            raise ValueError('STM requires the complete shared chunk state')
        if state[ParseFrontier.PERCEPTS].shape != state[ParseFrontier.PERCEPT_ACTIVITY].shape:
            raise ValueError('STM percept IDs and activity must have the same layout')
        batch = state[0].shape[0]
        self.ensure_batch(batch)
        compiling = torch.compiler.is_compiling()
        for name, value in zip(ParseFrontier.FIELDS, state):
            previous = getattr(self, '_live_'+name)
            if value.shape[1:] != previous.shape[1:]:
                if (name not in ('chunk_percepts', 'chunk_percept_activity')
                        or value.ndim != 3 or value.size(1) != previous.size(1)):
                    raise ValueError('STM chunk shape exceeds its construction')
                if batch < self._init_batch:
                    width = max(value.size(-1), previous.size(-1))
                    fill = -1 if name == 'chunk_percepts' else 0
                    previous = torch.nn.functional.pad(previous, (0, width - previous.size(-1)), value=fill)
                    value = torch.nn.functional.pad(value, (0, width - value.size(-1)), value=fill)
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
            context = self.__dict__.get('_recalled_from')
            if context is not None:
                store, mtm = (ref() for ref in context)
                if store is not None and mtm is not None:
                    mtm.sync_recalled(self.state, store)

    def recall(self, store, mtm, **selection):
        """Publish one ranked recall transaction at an STM tick boundary."""
        state = self.state
        updated = store.recall_into(state, mtm, **selection)
        if updated is not state:
            self._recalled_from = weakref.ref(store), weakref.ref(mtm)
            self.set_state(updated)
        return updated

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
        from Intensions import positive
        self._assign_live(self, '_live_chunk_intension', positive(full).packed())

    @property
    def _depth(self):
        return self._live_depth[:self._active_batch]

    @_depth.setter
    def _depth(self, value):
        self._set_member('depth', value)

    def set_window_depth(self, depth):
        """A flat word window stores the newest slot at zero."""
        slots = torch.arange(self.capacity, device=depth.device)
        roots = (depth[:, None] - 1 - slots).clamp_min(-1)
        self._set_member('chunk_vine', roots)
        from Intensions import positive
        self._set_member('chunk_intension', positive(self._buffer).packed())
        self._depth = depth

    def configure_inventory(self, caps):
        self._order_caps = tuple(caps)
        self._live_block_ends = ParseFrontier.block_ends(self._init_batch, caps, self._live_buffer.device)

    @property
    def _rule(self):
        return self._live_rule[:self._active_batch]

    @_rule.setter
    def _rule(self, value):
        self._set_member('rule', value)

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
    def _live_clause_state(self):
        """Compatibility view of physical slots, including inactive streams."""
        return self._live_chunk_scope

    @property
    def _clause_state(self):
        return ParseFrontier.scope(self.state)[..., :self._scope_columns]

    @_clause_state.setter
    def _clause_state(self, value):
        if value.ndim != 3 or value.shape[-1] not in (2,14):
            raise ValueError('STM clause scope exceeds its constructed provenance width')
        columns = value.shape[-1]
        padded = torch.nn.functional.pad(value,(0,14-columns))
        physical = ParseFrontier.with_scope(self.state, padded)[ParseFrontier.SCOPE]
        self._set_member('chunk_scope', torch.where((self._depth == 0)[:, None, None], padded, physical))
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
        return max(self._init_nodes, ParseFrontier.nodes(self.capacity))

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
        for name in ParseFrontier.FIELDS:
            value = getattr(self, '_live_'+name)
            target = dtype if value.is_floating_point() and dtype is not None else value.dtype
            self._assign_live(self, '_live_'+name, value.detach().to(device=device, dtype=target))
        gate = torch.ones(batch, dtype=torch.bool, device=self._buffer.device)
        self.set_state(ParseFrontier.soft_reset_rows(self.state, gate))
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
        self.set_state(state)

    @staticmethod
    def functional_push_step_masked(state, ideas, gate_b_1, inserted_orders, inserted_grammar_orders,
                                    inserted_concept_rows, inserted_concept_activations):
        return ParseFrontier.deposit(state, ideas, gate_b_1,
            order=inserted_orders, grammar_order=inserted_grammar_orders,
            row=inserted_concept_rows, activation=inserted_concept_activations,
            # A pushed idea is witnessed true: (for, against) = (1, 0).
            truth=torch.eye(2, dtype=state[ParseFrontier.TRUTH].dtype, device=ideas.device)[0])[0]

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
        index = ParseFrontier.at(self.state)
        if int(index[b]) < 0:
            return None
        idea = self._buffer[b, index[b]].clone()
        rows = torch.arange(self._active_batch, device=index.device) == int(b)
        positions = torch.arange(self.nodes, device=index.device)[None]
        self.set_state(ParseFrontier.clear(self.state, rows[:, None] & (positions == index[:, None])))
        return idea

    def peek(self, b, n=0):
        indices = ParseFrontier.at(self.state, n)
        if int(indices[b]) < 0:
            return None
        gate = torch.arange(self._active_batch, device=indices.device) == int(b)
        self.set_state(ParseFrontier.read(self.state, indices, gate))
        return self._buffer[b, indices[b]]

    def snapshot(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = ParseFrontier.stack_view(self.state)[0][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def snapshot_orders(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = ParseFrontier.stack_view(self.state)[2][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def snapshot_grammar_orders(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = ParseFrontier.stack_view(self.state)[3][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def snapshot_concept_rows(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = ParseFrontier.stack_view(self.state)[4][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def snapshot_concept_activations(self, detach=False):
        width = min(int(self._max_depth_host), self.capacity)
        if width <= 0:
            return None
        value = ParseFrontier.stack_view(self.state)[5][:, :width]
        return self._snapshot_tensor(value, detach=detach)

    def size(self, b):
        return int(self._depth[b].item())

    def is_full(self, b):
        return not bool(ParseFrontier.room(self.state)[b])

    def is_empty(self, b):
        return self.size(b) == 0

    def idea_fields(self):
        """Slice of batched STM state belonging to ideas and scalar metadata."""
        state = self.state
        return {name: state[i] for i, name in enumerate(ParseFrontier.FIELDS) if name in ParseFrontier.IDEA_FIELDS}

    def relation_fields(self):
        """Slice of batched STM state belonging to tree/vine topology and relations."""
        state = self.state
        return {name: state[i] for i, name in enumerate(ParseFrontier.FIELDS) if name in ParseFrontier.RELATION_FIELDS}

    m0_fields = idea_fields
    m1_fields = relation_fields

    @property
    def thought_idea_stores(self):
        return tuple(tuple(row.ideas_of(p) for p in range(len(row)) if p in row._made)
                     for row in self._thought_stores[:self._active_batch])

    @property
    def thought_relation_stores(self):
        return tuple(tuple(row.relations_of(p) for p in range(len(row)) if p in row._made)
                     for row in self._thought_stores[:self._active_batch])

    thought_m0_stores = thought_idea_stores
    thought_m1_stores = thought_relation_stores

    @contextmanager
    def boundary_rows(self):
        """Coalesce per-space scratch resets once all boundary callbacks finish."""
        if '_boundary_rows' in self.__dict__:
            yield
            return
        rows = self.__dict__['_boundary_rows'] = set()
        try:
            yield
        finally:
            del self.__dict__['_boundary_rows']
            if rows:
                self.clear(sorted(rows), hard=False)

    def clear(self, b=None, *, hard=True):
        rows = self.__dict__.get('_boundary_rows')
        if rows is not None and not hard:
            rows.update(range(self._active_batch) if b is None else b if isinstance(b, list) else [b])
            return
        if hard and hasattr(self, 'strata'):
            self.strata.clear(b)
        if hard:
            contents = list(self._thought_contents)
            for row in range(self._init_batch) if b is None else (b,):
                for store in self._thought_stores[row]:
                    store.expire()
                # Epoch time can repeat in a different chunk seat. Expired
                # views must leave with their stores, not match that new tick.
                contents[row] = (None,) * self.nodes
            self._thought_contents = tuple(contents)
        if not hard and isinstance(b, list):
            selected = set(b)
            gate = torch.tensor([row in selected for row in range(self._active_batch)],
                                device=self._buffer.device, dtype=torch.bool)
        else:
            gate = torch.ones(self._active_batch, dtype=torch.bool, device=self._buffer.device) if b is None else (
                torch.arange(self._active_batch, device=self._buffer.device) == int(b))
        state = (ParseFrontier.clear(self.state, gate[:, None].expand_as(self.state[ParseFrontier.ROWS])) if hard
                 else ParseFrontier.soft_reset_rows(self.state, gate))
        self.set_state(state)
        from ClauseScope import ClauseScope
        self._clause_state = ClauseScope.reset(self.ensure_clause_state(), gate)

    @torch.no_grad()
    def flat_view(self):
        return ParseFrontier.flat_view(self.state)

    @torch.no_grad()
    def export_ideas_relations(self, stream=0, *, capacity=None):
        """Materialize stream ``stream``'s held ParseFrontier tree as canonical ``(Ideas, Relations)``."""
        s = int(stream)
        if not 0 <= s < self._active_batch:
            raise IndexError(f'STM stream {s} out of range [0, {self._active_batch})')
        state = self.state
        held = ParseFrontier.held(state)[s]
        nodes = [int(n) for n in held.nonzero(as_tuple=False).flatten().tolist()]
        width = int(self._live_buffer.shape[-1])
        cap = max(1, len(nodes)) if capacity is None else max(1, int(capacity))
        dev, dtype = self._live_buffer.device, self._live_buffer.dtype
        ideas_store = Memory.Ideas(
            width, cap, percept_width=0, relation_capacity=max(2, 2 * cap + 2),
            address_domain='stm-v1', working=True,
        ).to(device=dev, dtype=dtype)
        node_to_name = {}
        orders = ParseFrontier.orders(state)[s]
        for node in nodes:
            pair = self._live_chunk_truth[s, node].detach().tolist()
            ev = (min(1.0, max(0.0, float(pair[0]))), min(1.0, max(0.0, float(pair[1]))))
            row = ideas_store.append_idea(
                self._live_buffer[s, node].detach(),
                evidence=ev,
                order=int(orders[node]),
            )
            node_to_name[node] = ideas_store.row_name(row)
        for node in nodes:
            left_node, right_node = (int(x) for x in self._live_chunk_children[s, node].tolist())
            if left_node in node_to_name and right_node in node_to_name:
                ideas_store.parts.add(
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
                ideas_store.parts.add((OCCURRENCE, node_to_name[left_node]), right_ref, truth_plus=1.0)
        return ideas_store, ideas_store.parts

    export_m0_m1 = export_ideas_relations

from ReferenceLedger import (
    Event,
    Name,
    ReferenceLedger,
    Timeline,
    Token,
    _AccessClockTensorMap,
    _AccessRowView,
    _StreamClockTensorMap,
)

_REFERENCE_LEDGER_ATTRS = frozenset({
    'open', 'promote', 'forget', 'event', 'value_of', 'open_candidate',
    'update_candidate', 'read_candidates', 'record_reading', 'hold_pending',
    'pending_meaning', 'state', 'token_of', 'keep_access', 'reading_of',
    'read_member', 'event_value', 'member_references', 'record_link', 'retained_references',
    'alternative_mention', 'in_window', 'append_path', 'alternative',
    'pack_free_transient_ids', '_detach', '_room', '_support',
    '_allocate_id', '_release_id', '_where',
    'live_keys', 'tokens_at', 'names_of', 'table_report',
})


class MediumTermMemory(Memory):
    memory_tier = 'mtm'
    """Unified temporary concept & pass-through symbol manager plus ReferenceLedger bridge.

    Manages the shared per-stream temporary concept & pass-through symbol table
    (:class:`TemporaryPools.BindSymbolLinks`, alias ``TemporaryConceptLinks``)
    used by both ``bind()`` and ``apply()`` / ``dequeue()``, surfaced in reserved
    tail seats of :class:`CognitiveState`. Legacy host reference/candidate/pending
    bookkeeping lives in the quarantined :class:`ReferenceLedger.ReferenceLedger`
    submodule. Implicit Pi/Sigma candidate pools live on :class:`Layers.Layer`,
    and ``recall()`` caches retrieved LTM references in MTM.
    """

    def __init__(self, capacity=64, horizon=16, *, n_vectors=1,
                 field_width=None, match_part=None,
                 streams=1, concept_dim=0, timeline_capacity=16):
        del timeline_capacity
        super().__init__()
        self.reference_ledger = ReferenceLedger(
            capacity=capacity,
            horizon=horizon,
            n_vectors=n_vectors,
            field_width=field_width,
            match_part=match_part,
        )
        object.__setattr__(self, 'idea_cache', None)
        self.resident_rows = int(TheXMLConfig.space('SymbolSpace', 'residentIdeas', default=4096))
        from MTMSuperposition import MTMIdentitySuperposition
        self.identity = MTMIdentitySuperposition(
            batch_size=max(1, int(streams)), bind_slots=min(8, max(2, int(capacity))),
            where_wires=WHERE_WIRES, max_chains=min(16, max(4, int(capacity))),
            max_participants=8, width=max(1, int(concept_dim)))

        # Non-owning module alias. Release before recycling a ledger ID.
        object.__setattr__(self.reference_ledger, '_binding_roots', self.bind_links)

    _value = staticmethod(ReferenceLedger._value)

    @property
    def _owner(self):
        return self.reference_ledger._owner

    @_owner.setter
    def _owner(self, value):
        self.reference_ledger._owner = value

    @property
    def _close_ticks(self):
        return self.reference_ledger._close_ticks

    @property
    def _access_clocks(self):
        return self.reference_ledger._access_clocks

    @property
    def capacity(self):
        return self.reference_ledger.capacity

    @property
    def horizon(self):
        return self.reference_ledger.horizon

    @horizon.setter
    def horizon(self, value):
        self.reference_ledger.horizon = value

    @property
    def field_width(self):
        return self.reference_ledger.field_width

    @property
    def match_part(self):
        return self.reference_ledger.match_part

    @match_part.setter
    def match_part(self, value):
        self.reference_ledger.match_part = value

    @property
    def transient_ids(self):
        return self.reference_ledger.transient_ids

    @property
    def transient_used(self):
        return self.reference_ledger.transient_used

    @property
    def entries(self):
        return self.reference_ledger.entries

    @entries.setter
    def entries(self, value):
        self.reference_ledger.entries = value

    @property
    def names(self):
        return self.reference_ledger.names

    @names.setter
    def names(self, value):
        self.reference_ledger.names = value

    @property
    def pending(self):
        return self.reference_ledger.pending

    @pending.setter
    def pending(self, value):
        self.reference_ledger.pending = value

    @property
    def pending_step(self):
        return self.reference_ledger.pending_step

    @pending_step.setter
    def pending_step(self, value):
        self.reference_ledger.pending_step = value

    @property
    def candidate_counter(self):
        return self.reference_ledger.candidate_counter

    @candidate_counter.setter
    def candidate_counter(self, value):
        self.reference_ledger.candidate_counter = value

    @property
    def migration_report(self):
        return self.reference_ledger.migration_report

    @migration_report.setter
    def migration_report(self, value):
        self.reference_ledger.migration_report = value

    @property
    def closes(self):
        return self.reference_ledger.closes

    @closes.setter
    def closes(self, value):
        self.reference_ledger.closes = value

    @property
    def accesses(self):
        return self.reference_ledger.accesses

    @accesses.setter
    def accesses(self, value):
        self.reference_ledger.accesses = value

    @property
    def bind_links(self):
        owner = self._owner() if getattr(self, '_owner', None) is not None else None
        if owner is not None and getattr(owner, 'bind_links', None) is not None:
            return owner.bind_links
        return self.identity

    @property
    def superposition(self):
        owner = self._owner() if getattr(self, '_owner', None) is not None else None
        if owner is not None and getattr(owner, 'bind_links', None) is not None:
            return owner.bind_links
        return self.identity

    @torch.no_grad()
    def resize_streams(self, batch, device=None):
        self.bind_links.resize_streams(batch, device=device)

    def query(self, model, cue, *, top_k=None, min_score=0.0, normalize=True,
              where=None, order=None, active_only=True,
              use_count_weight=0.25, record_hits=True):
        """Query MTM's resident cache immediately and dispatch an LTM lookup for the next brick.

        Inside ``with mtm.resident_ideas(model):``, searches the resident MTM store
        without touching durable LTM and queues a brick-boundary LTM search that
        increments ``use_count`` on matched rows for multi-brick triangulation.
        """
        store = self.ideas(model)
        return store.recall_intension(
            cue, top_k=top_k, min_score=min_score, normalize=normalize,
            where=where, order=order, active_only=active_only,
            use_count_weight=use_count_weight, record_hits=record_hits)

    def summit_coactivate(self, cog_state, *, gain=1.0):
        """Co-activate stitched ``S_0`` participants of active ``S_1`` chains at summit."""
        sup = getattr(self, 'superposition', None)
        return cog_state if sup is None else sup.coactivate_at_summit(cog_state, gain=gain)

    def match_candidate(self, order, value, *, value_order, support):
        return self.reference_ledger.match_candidate(order, value, value_order=value_order, support=support)

    def merge(self, token, into, *, when):
        return self.reference_ledger.merge(token, into, when=when)

    def bind(self, antecedent, occurrence, *, kind, when, value=None, reading=None, where=None):
        token = self.reference_ledger.bind(
            antecedent, occurrence, kind=kind, when=when,
            value=value, reading=reading, where=where,
        )
        if getattr(self, 'bind_links', None) is not None and self.bind_links.batch_size > 0:
            cid = int(kind) if isinstance(kind, int) and 0 <= kind != NULL_CONCEPT else -1
            m0_ref = (int(occurrence[2]) if isinstance(occurrence, tuple) and len(occurrence) == 3
                      and isinstance(occurrence[2], int) else -1)
            vec = (value if torch.is_tensor(value) and value.ndim == 1
                   and self.bind_links.width > 0 else None)
            if vec is not None or cid >= 0 or m0_ref >= 0:
                entry = self.reference_ledger.entries.get(token)
                access = self.reference_ledger.accesses.get(token)
                stream_key = next(reversed(access), None) if access else None
                stream = 0 if stream_key is None else max(0, min(self.bind_links.batch_size - 1, int(stream_key)))
                from TemporaryPools import _as_vec
                links = self.bind_links
                dev = links.sigma_occ.device
                batch = links.batch_size
                dtype = links.sigma_intension.dtype
                identity = entry.transient if entry.transient is not None else entry.symbol
                if identity is not None:
                    tick = torch.as_tensor(0 if when is None else when, device=dev, dtype=torch.long)
                    links.bind_batch(
                        torch.arange(batch, device=dev) == stream,
                        torch.as_tensor(identity, device=dev, dtype=links.sigma_occ.dtype).expand(batch),
                        links.sigma_occ.new_full((batch,), m0_ref if m0_ref >= 0 else abs(hash(occurrence)) % 1_000_000_000),
                        _as_vec(vec, links.width, device=dev, dtype=dtype).expand(batch, -1),
                        _as_vec(entry.where, links.where_wires, device=dev, dtype=dtype).expand(batch, -1),
                        tick.reshape(-1)[:1].expand(batch))
        return token

    @contextmanager
    def training_closes(self, enabled):
        """Resolve payloads, expiry and tombstones after packet acceptance.

        Run before releasing resident rows. An exception or rejected
        packet discards the ordered requests together with the trial.
        """
        if not enabled or '_close_queue' in self.__dict__:
            yield
            return
        queue = self._close_queue = []
        try:
            yield
        finally:
            del self._close_queue
        for store, stream, references in queue:
            self.close(store, stream=stream, references=references)

    def ideas(self, model):
        """Read and write the same working rows for the lifetime of a brick."""
        cache = self.idea_cache
        return cache.store if cache is not None and cache.open else model.ltm

    def resident_ideas(self, model):
        """One brick answered from MTM's resident rows of LTM (:mod:`MemoryCache`)."""
        from MemoryCache import IdeaCache
        if model.__dict__.get('ltm') is None and 'ltm' not in model._modules:
            from contextlib import nullcontext
            return nullcontext()
        if self.idea_cache is None:
            object.__setattr__(self, 'idea_cache', IdeaCache(model, self.resident_rows))
        return self.idea_cache.brick()

    def __deepcopy__(self, memo):
        # The resident rows are a copy of LTM: the copied model reads its own.
        cache, self.__dict__['idea_cache'] = self.idea_cache, None
        try:
            result = object.__new__(type(self))
            memo[id(self)] = result
            for key, value in self.__dict__.items():
                object.__setattr__(result, key, copy.deepcopy(value, memo))
            return result
        finally:
            self.__dict__['idea_cache'] = cache

    def sync_recalled(self, state, store):
        """Update durable pins once a functional root view is committed."""
        from RecalledTrees import sync
        sync(self, state, store)

    def retained_references(self, namespace):
        result = self.reference_ledger.retained_references(namespace)
        source = self.__dict__.get('_tree_store')
        if source is not None and source() is not None and source().address_domain == namespace:
            result.update(('ltm', namespace, name) for name in self._tree_pins)
        return result

    def pin_count(self, name):
        return self.__dict__.get('_tree_pins', {}).get(int(name), 0)

    def close(self, store, *, stream=None, references=()):
        queue = self.__dict__.get('_close_queue')
        if queue is not None:
            queue.append((store, stream, tuple(references)))
            return
        self.reference_ledger.close(store, stream=stream, references=references)
        if getattr(self, 'bind_links', None) is not None:
            self.bind_links.sweep_deleted(stream)

    def state(self):
        saved = self.reference_ledger.state()
        snapshot = self.bind_links.snapshot()
        saved['identity_graph'] = snapshot.pop('buffers')
        saved['identity_metadata'] = snapshot
        return saved

    def restore(self, state, *, device=None):
        graph = None if state is None else state.get('identity_graph')
        legacy = (state or {}).get('mtm_superposition') or {}
        metadata = (state or {}).get('identity_metadata', legacy)
        if graph is not None:
            graph = {**legacy.get('buffers', {}), **graph}
            for key, buf in self.bind_links.named_buffers():
                if key == 'link_dispute' and key not in graph:
                    graph[key] = torch.zeros_like(graph['sigma_weight'], dtype=buf.dtype)
                if key not in graph and key.startswith(('chain_', 'part_')) and not metadata:
                    graph[key] = buf.new_full((len(graph['sigma_weight']), *buf.shape[1:]), self.bind_links._empty(key))
                if key not in graph or graph[key].shape[1:] != buf.shape[1:] or graph[key].dtype != buf.dtype:
                    raise ValueError('invalid identity graph column ' + key)
            if any(len(value) != len(graph['sigma_weight']) for value in graph.values()):
                raise ValueError('different stream counts in identity graph')
        self.__dict__.pop('_tree_pins', None)
        self.__dict__.pop('_tree_store', None)
        self.reference_ledger.restore(state, device=device)
        if graph is None:
            self.bind_links.reset()
        else:
            self.bind_links.resize_streams(len(graph['sigma_weight']), device)
            self.bind_links.restore(dict(token_chain=[], handles=[], mentions=[]) | metadata | {'buffers': graph})
            if legacy:
                for stream in range(self.bind_links.batch_size):
                    for chain in range(self.bind_links.max_chains):
                        self.bind_links._seat_prototype(stream, chain)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        modules = self.__dict__.get('_modules')
        ledger = None if modules is None else modules.get('reference_ledger')
        if ledger is not None and name in _REFERENCE_LEDGER_ATTRS:
            return getattr(ledger, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class LongTermMemory(Memory, Memory.Ideas):
    memory_tier = 'ltm'
    """One immutable signed claim, typed referent and flat extension per row,
    named by a count. The row is the intension it was given."""
    address_domain='name-v1'
    columns = (*Memory.Ideas.columns, 'tree_links', 'tree_bands', 'episodic_ucs')
    auxiliary = {**Memory.Ideas.auxiliary, 'tree_schema': 'ordered syntax version'}

    def host_resident(self):
        """Keep durable idea columns and admission state on the host."""
        if hasattr(self, 'residence'):
            return
        # Construction can run under torch.set_default_device('mps').
        for key, value in self._buffers.items():
            if value is not None:
                self._buffers[key] = value.cpu()
        self._sync_slot_sq_norm(len(self))
        # Columns are durable name, last recall, resident rank, pin, waiting rank.
        self.register_buffer('residence', torch.zeros(self.capacity, 5, dtype=torch.long, device='cpu'))
        self.register_buffer('break_number', torch.zeros((), dtype=torch.long, device='cpu'))
        self._non_persistent_buffers_set.discard('weight')
        self.auxiliary = dict(self.auxiliary, residence='MTM admission', break_number='accepted bricks',
                              weight='priming')

    def _apply(self, fn, recurse=True):
        if not hasattr(self, 'residence'):
            return super()._apply(fn, recurse)
        if recurse:
            self.parts._apply(fn)
        return self

    def reset(self):
        super().reset()
        if hasattr(self, 'residence'):
            self.residence.zero_()
            self.break_number.zero_()

    def tree_reading(self, row, *, owner=None):
        """Derive the current reading and containment of one durable tree."""
        from RecalledTrees import resolve
        name = self.row_name(row)
        return resolve(self, (name,), self.owner() if owner is None else owner)[name]

    def recall_into(self, state, mtm, **selection):
        from RecalledTrees import install
        return install(self, state, mtm, **selection)

    def __init__(self,nDim,capacity=1024,content_width=None,*,percept_width=None,
                 relation_capacity=8192,read_capacity=None,episodic_concepts=0):
        super().__init__(nDim,capacity,content_width=content_width,
            percept_width=nDim if percept_width is None else percept_width,
            relation_capacity=relation_capacity,read_capacity=read_capacity,
            episodic_concepts=episodic_concepts)
        if self.when_start is None:
            raise ValueError('LongTermMemory requires the native percept time band')
        from RecalledTrees import LINKS, BANDS, SCHEMA
        self.register_buffer('tree_schema', self.row_names.new_tensor(SCHEMA))
        self.register_buffer('tree_links', self.row_names.new_zeros(self.capacity, LINKS))
        self.register_buffer('tree_bands', self.slots.new_zeros(self.capacity, BANDS))
        # Episode evidence and outstanding return, never part of the idea key.
        self.register_buffer('episodic_ucs', self.slots.new_zeros(self.capacity, 3))
        self._has_trees = False
        self.unresolved_trees = ()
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

    def _defer_idea_op(self, op, *args, **kwargs):
        if not self.__dict__.get('_writes_deferred', False):
            return False
        self.queue_write('ideas', op, *args, **kwargs)
        return True

    _defer_ltm0_op = _defer_idea_op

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
            for rec in records:
                if rec.target in ('ideas', 'ltm0'):
                    getattr(self, rec.op)(*rec.args, **rec.kwargs)
                elif rec.target in ('relations', 'ltm1'):
                    getattr(self.parts, rec.op)(*rec.args, **rec.kwargs)
                elif rec.target == 'activity':
                    is_parts = rec.kwargs.get('is_parts', False)
                    store = self.parts if is_parts else self
                    if rec.op == 'apply_effects':
                        counts = rec.args[0]
                        MemoryActivity._apply_store_effects(store, counts)
                    elif rec.op == 'decay':
                        MemoryActivity.decay(store, rec.args[0])
                else:
                    raise ValueError(f'unknown LTM write target {rec.target!r}')
        finally:
            self.defer_writes(previous)
        return len(records)

    @torch.no_grad()
    def _write_point(self,row,point):
        from RowTime import name_row
        self.slots[row].copy_(point)
        self.episodic_ucs[row].zero_()
        if hasattr(self, 'use_count'):
            self.use_count[row] = 0
        if hasattr(self, 'ltm_settled'):
            self.ltm_choose_witness.slots[row] = 0
            self.ltm_settled[row] = True
        self._write_name(row, name_row(self))
        self._set_norm_row(row, point)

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
        if self._defer_idea_op('retain_idea_batch', selections, written=written):
            return range(0)
        selections = [entry for entry in selections if entry[1].numel()]
        if not selections:
            return range(0)
        first = len(self)
        end = first + sum(rows.numel() for _, rows, _, _ in selections)
        if end > self.capacity:
            raise OverflowError('LTM0 construction capacity exhausted')
        if hasattr(self, 'ltm_settled'):
            self.ltm_choose_witness.slots[first:end].zero_()
            self.ltm_settled[first:end] = True
        names = torch.cat([names for _, _, names, _ in selections])
        referents = torch.cat([refs for _, _, _, refs in selections])
        self.episodic_ucs[first:end] = torch.cat([
            source.episodic_ucs.index_select(0, rows) if hasattr(source, 'episodic_ucs')
            else self.episodic_ucs.new_zeros(len(rows), 3) for source, rows, _, _ in selections])
        for column in ('slots', 'trust', 'activity', 'episodic_concepts', 'episodic_values'):
            values = [getattr(source, column).index_select(0, rows) for source, rows, _, _ in selections]
            packed = torch.cat(values)
            getattr(self, column)[first:end].copy_(packed)
            if column == 'slots':
                self._set_norm_slice(first, end, packed)
        if hasattr(self, 'use_count'):
            self.use_count[first:end].zero_()
        self.referent[first:end].copy_(referents)
        self.referent[first:end, 1].masked_fill_(referents[:, 0] == 0, -1)
        self.row_names[first:end].copy_(names)
        new_issued = max(self._names_issued_value(), int(names.amax().item()))
        self.names_issued.clamp_min_(new_issued)
        self._record_names_issued(new_issued)
        if written:
            self.activity[first:end] = self.activity_config.default
        self._write_count(end)
        return range(first, end)

    @torch.no_grad()
    def keep_transitions(self, stream, before):
        """Link each idea kept since ``before`` (the row names held then), in
        the order kept, to the idea kept before it in ``stream``: "this
        followed that" (``architecture.ideaTransitions``). The link is a
        relation of this store over two of its rows. The last idea of each
        stream is held across sentences and batches until the stream's hard
        reset (``end_transitions``) or until that idea is forgotten."""
        if self._defer_idea_op('keep_transitions', stream, before):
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
        prior = self.__dict__.get('_referent_cache')
        if (prior is not None and prior[0] is self.referent and not self.referent.is_inference()
                and prior[1] == self.referent._version and max(unique) < len(prior[2])):
            references = [prior[2][i] for i in unique]
        else:
            references = self.referent.index_select(0, seats).tolist()
        weights = self.trust.detach().index_select(0, seats).unbind()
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
        if prefix+'tree_schema' not in state:
            # Old checkpoints identify existing concepts via the ordinary
            # tagged reference. An absent operator is never guessed.
            state[prefix+'tree_schema'] = self.tree_schema.clone()
            state[prefix+'tree_links'] = torch.zeros_like(self.tree_links)
            state[prefix+'tree_bands'] = torch.zeros_like(self.tree_bands)
            refs = state[prefix+'referent']
            missing = (refs[:, 0] == 0) & (refs[:, 1] >= 0)
            if prefix+'order' in state:
                missing |= (refs[:, 0] == 0) & (state[prefix+'order'] >= 0)
            state[prefix+'tree_links'][missing, 0] = -1
        elif int(state[prefix+'tree_schema']) != int(self.tree_schema):
            raise ValueError('unsupported durable tree schema')
        self._import_legacy_orders(state, prefix)
        if prefix+'use_count' not in state:
            state[prefix+'use_count'] = torch.zeros_like(self.use_count)
        if hasattr(self, 'ltm_settled') and prefix+'ltm_settled' not in state:
            state[prefix+'ltm_settled'] = torch.ones_like(self.ltm_settled)
        state.setdefault(prefix+'episodic_ucs', torch.zeros_like(self.episodic_ucs))
        if hasattr(self, 'residence'):
            state.setdefault(prefix+'residence', torch.zeros_like(self.residence))
            state.setdefault(prefix+'break_number', torch.zeros_like(self.break_number))
            state.setdefault(prefix+'weight', torch.ones_like(self.weight))
        allowed={*self.columns,*self.auxiliary}
        if hasattr(self, 'ltm_settled'):
            self.ltm_choose_witness.prepare(state, prefix+'ltm_choose_witness', state[prefix+'ltm_settled'])
            allowed.update(('ltm_choose_witness.slots', 'ltm_choose_witness.values'))
        for key in tuple(state):
            if key.startswith(prefix) and key[len(prefix):] not in allowed:
                state.pop(key)
                warnings.warn('LTM0 checkpoint: dropped retired field or cache '+key[len(prefix):])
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
        from RecalledTrees import resolve
        statuses = self.tree_links[:len(self), 0]
        self._has_trees = bool(statuses.ne(0).any())
        self.refresh_parents()
        unresolved = []
        for row in statuses.ne(0).nonzero().flatten().tolist():
            name = self.row_name(row)
            try:
                resolve(self, (name,), self.owner(), verify_edges=False)
            except ValueError:
                unresolved.append(name)
        self.unresolved_trees = tuple(unresolved)





LTM0 = LongTermMemory
