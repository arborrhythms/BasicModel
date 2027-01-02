"""Bounded prefix phrases. Addresses are logical generations, never model features."""
from typing import NamedTuple

import torch

DEPTH = 8
# Grammar nodes have at most two direct operands. Deeper phrases link by generation.
WIDTH = 32
VERSION = 1


def take(bank, slot):
    lanes = torch.arange(len(slot), device=slot.device)
    index = lanes.reshape(-1, *([1]*(slot.ndim-1))) * bank.size(1) + slot.clamp_min(0)
    return bank.flatten(0, 1).index_select(0, index.flatten()).reshape(*slot.shape, *bank.shape[2:])


def mask_rows(mask, yes, no):
    return torch.where(mask.reshape(*mask.shape, *([1]*(yes.ndim-mask.ndim))), yes, no)


class Forest(NamedTuple):
    points: torch.Tensor       # B,8,N,D+1
    evidence: torch.Tensor     # B,8,N,2
    nodes: torch.Tensor        # role, prefix span (zero = empty), child generation
    slots: torch.Tensor        # generation, world_stamp, pump_stamp, syntax+1
    clock: torch.Tensor        # completed observations, live pumps, pinned generation, error
    heads: torch.Tensor        # transient requests, never appended as nodes
    address: torch.Tensor      # parser address + 1, or negative frozen occurrence

    @classmethod
    def empty(cls, field, dim, heads=1, width=WIDTH):
        if width < 3:
            raise ValueError('A binary phrase needs a root and two arguments')
        b = len(field)
        def zeros(*shape, integer=False):
            return field.new_zeros(b, *shape, dtype=torch.long if integer else torch.float32)
        return cls(zeros(DEPTH, width, dim+1), zeros(DEPTH, width, 2),
                   zeros(DEPTH, width, 3, integer=True), zeros(DEPTH, 4, integer=True),
                   zeros(4, integer=True), zeros(heads, dim+1), zeros(integer=True))

    def detached(self):
        return Forest(*(v.detach() for v in self))

    def reset(self, hard):
        return Forest(*(mask_rows(hard, torch.zeros_like(v), v) for v in self))

    def resize(self, field):
        b = len(field)
        def fit(t):
            t = t.to(field.device)
            if b <= len(t):
                return t[:b]
            return torch.cat((t, t.new_zeros(b-len(t), *t.shape[1:])))
        return Forest(*(fit(t) for t in self))

    def check(self):
        if bool(self.clock[:, 3].any()):
            lane = int(self.clock[:, 3].argmax())
            raise RuntimeError(f'Compact STM failed (1 capacity, 2 unresolved or oversized phrase) '
                               f'lane={lane}, clock={self.clock[lane].tolist()}, '
                               f'slots={self.slots[lane].tolist()}, links={self.nodes[lane, :, :, 2].tolist()}')

        links = self.nodes[..., 2].flatten(1)
        if bool(((links > 0) & (self.resolve(links) < 0)).any()):
            raise ValueError('stale STM reference')

    def previous(self):
        generation = self.slots[..., 0]
        return (generation > 0) & (generation == self.clock[:, 2:3])

    def activation(self, decay=True):
        age = (self.clock[:, None, :2] - self.slots[..., 1:3]).clamp_min(0).float()
        return 1. / (1. + age) if decay else torch.ones_like(age)

    def resolve(self, generation):
        eq = (self.slots[:, :, 0][:, None] == generation[..., None]) & (generation > 0)[..., None]
        return torch.where(eq.any(-1), eq.long().argmax(-1), -1)

    def follow(self, generation):
        slot = self.resolve(generation)
        if bool((slot < 0).any()):
            raise ValueError('stale STM reference')
        return slot

    def linked(self, children):
        gen, world, _, addr = self.slots.unbind(-1)
        match = ((children[..., None]+1 == addr[:, None]) & (children >= 0)[..., None]
                 & (world == self.clock[:, :1])[:, None])
        best = torch.where(match, gen[:, None], 0)
        return torch.where(best.amax(-1) > 0, best.argmax(-1), -1)

    def recent(self, rank=0):
        g = self.slots[..., 0]
        for _ in range(rank):
            g = torch.where(g < g.amax(1, keepdim=True), g, 0)
        return torch.where(g.amax(1) > 0, g.argmax(1), -1)

    def nearest(self, cue, decay=True, blocked=False):
        # The same geometry and features apply to every occurrence. A reference
        # is queried at its own root, never twice through the parent's copy.
        keys = self.points[..., :-1]
        role, span, link = self.nodes.unbind(-1)
        live = (span > 0) & (link == 0)
        if blocked:
            live = torch.zeros_like(live)
        root = role == 0
        aw, ak = self.activation(decay).unbind(-1)
        score = (keys * (2*cue[:, None, None]-keys)).sum(-1)
        score = score + (aw + ak)[..., None] + root.float() * self.previous()[..., None].float()
        score = torch.where(live, score, -torch.inf)
        # Resolve equal scores by generation, then prefix traversal order.
        best, node = score.max(2)
        winners = best == best.amax(1, keepdim=True)
        slot = torch.where(winners, self.slots[..., 0], 0).argmax(1)
        return slot + DEPTH*take(node, slot), live.flatten(1).any(1)

    def read(self, key):
        if isinstance(key, int):
            key = self.recent(key)
        slot = key.clamp_min(0) % DEPTH
        node = key.clamp_min(0) // DEPTH
        index = slot * self.points.size(2) + node
        point = take(self.points.flatten(1, 2), index)
        truth = take(self.evidence.flatten(1, 2), index)
        info = take(self.slots, slot)
        valid = (key >= 0) & (info[:, 0] > 0)
        live = (node == 0) & (info[:, 1] == self.clock[:, 0]) & (info[:, 3] > 0)
        # Frozen branches have no live parser address. A negative logical
        # handle below -1 survives physical permutation and parser reuse.
        span = take(self.nodes[..., 1].flatten(1), index)
        frozen = -(info[:, 0]*self.points.size(2) + node + 2)
        syntax = torch.where(valid & live, info[:, 3]-1, torch.where(valid & (span > 1), frozen, -1))
        return mask_rows(valid, point, 0.), mask_rows(valid, truth, 0.), syntax

    def arguments(self, handle):
        """Resolve a frozen occurrence into two ordered requests and branch keys."""
        width = self.points.size(2)
        offset = (-handle-2).clamp_min(0)
        home = self.resolve((offset // width)[:, None])[:, 0]
        role, span, link = take(self.nodes, home).unbind(-1)
        wanted = (offset % width)[:, None]*2 + torch.arange(1, 3, device=home.device)
        matches = (role[:, None] == wanted[..., None]) & (span > 0)[:, None]
        position = matches.long().argmax(-1)
        target = take(link, position)
        resident = self.resolve(target)
        valid = (home >= 0)[:, None] & matches.any(-1)
        inline = (target == 0)
        valid = valid & (inline | (resident >= 0))
        child_span = torch.where(inline, take(span, position), take(self.nodes[:, :, 0, 1], resident))
        branch = valid & (child_span > 1)
        key = torch.where(inline, home[:, None]+DEPTH*position, resident)
        points = take(take(self.points, home), position)
        return points, valid & ~branch, torch.where(branch, key, -1)

    def write(self, point, truth, active, syntax, *, children=None, inline=False, decay=True, witnesses=None):
        """One parser acquisition or contraction. Defer errors to the scan boundary."""
        gen, world, pump, addr = self.slots.unbind(-1)
        w, k, previous, error = self.clock.unbind(-1)
        width = self.points.size(2)
        count = torch.ones_like(k)
        invalid = torch.zeros_like(active)
        child_ids = self.nodes[..., 2].flatten(1)
        protected = ((gen[:, :, None] == child_ids[:, None]) & (gen > 0)[..., None]).any(-1)
        # Inline leaves remain available in the parser. Protect linked children,
        # the active occurrence and the last completed root.
        current = (addr == self.address[:, None]) & (addr > 0) & (world == w[:, None])
        latest = torch.where(current, gen, 0).amax(1, keepdim=True)
        held = (-self.address-1).clamp_min(0) // width
        protected = protected | ((held[:, None] == gen) & (gen > 0))
        protected = protected | self.previous() | (current & (gen == latest))
        protected = protected | ((gen == gen.amax(1, keepdim=True)) & (gen > 0))
        if witnesses is not None:
            values, evidence, metadata, invalid = witnesses
            refs = metadata[..., 2]
            protected = protected | ((gen[:, :, None] == refs[:, None]) & (gen > 0)[..., None]).any(2)
        else:
            values, evidence = point[:, None], truth[:, None]
            tail = self.nodes.new_zeros(len(point), 0, 3)
            if children is not None:
                ids = self.linked(children)
                valid = children >= 0
                invalid = ((ids < 0) & valid).any(1)
                links = take(gen, ids)
                child = take(self.points[:, :, 0], ids)
                poles = take(self.evidence[:, :, 0], ids)
                count = count + valid.long().sum(1)
                roles = torch.arange(1, 3, device=point.device)[None].expand_as(ids)
                if inline:
                    invalid = invalid | ((take(self.nodes[:, :, 0, 1], ids) > 1) & valid).any(1)
                    links = torch.zeros_like(links)
                protected = protected | ((gen[:, :, None] == links[:, None]) &
                                         valid[:, None] & (gen > 0)[..., None]).any(-1)
                tail = torch.stack((roles, torch.ones_like(ids), links), -1)
                values = torch.cat((values, mask_rows(valid, child, 0.)), 1)
                evidence = torch.cat((evidence, mask_rows(valid, poles, 0.)), 1)
                tail = mask_rows(valid, tail, 0)
            root = torch.stack((torch.zeros_like(k), count, torch.zeros_like(k)), -1)
            metadata = torch.cat((root[:, None], tail), 1)
        # Both ages increase monotonically with generation distance. The
        # oldest eligible record has the lowest activation and wins ties
        # with decay disabled. Empty slots (generation zero) go first.
        eligible = ~protected
        slot = torch.where(eligible, gen, gen.amax(1, keepdim=True)+1).argmin(1)
        failed = active & (~eligible.any(1) | invalid)
        write = active & ~failed
        select = write[:, None] & (torch.arange(DEPTH, device=gen.device) == slot[:, None])
        def store(bank, record):
            if record.size(1) < width:
                record = torch.cat((record, record.new_zeros(len(point), width-record.size(1), record.size(2))), 1)
            return mask_rows(select, record[:, None], bank)
        stamp = torch.stack((k+1, w, k, syntax+1), 1)
        return self._replace(points=store(self.points, values), evidence=store(self.evidence, evidence),
                             nodes=store(self.nodes, metadata), slots=mask_rows(select, stamp[:, None], self.slots),
                             clock=torch.stack((w, k, previous, torch.maximum(error, failed.long() * (1 + invalid.long()))), 1))

    def tick(self, active, points, syntax):
        w, k, prev, error = self.clock.unbind(-1)
        return self._replace(clock=torch.stack((w, k+active.long(), prev, error), 1),
                             heads=mask_rows(active, points, self.heads),
                             address=torch.where(active, syntax+1, self.address))

    def finish(self, finish, hard=None):
        w, k, prev, error = self.clock.unbind(-1)
        gen, world, _, _ = self.slots.unbind(-1)
        root = torch.where(world == w[:, None], gen, 0).amax(1)
        clock = torch.stack((w+finish.long(), k, torch.where(finish, root, prev), error), 1)
        result = self._replace(clock=clock, heads=mask_rows(finish, torch.zeros_like(self.heads), self.heads),
                               address=torch.where(finish, 0, self.address))
        if hard is not None:
            result = result.reset(hard)
            result = result._replace(clock=result.clock.index_copy(1, torch.zeros_like(error[:1])+3, error[:, None]))
        return result


def polarize(field, evidence):
    """A negative occurrence exchanges poles. Unasserted points still guide attention."""
    positive, negative = evidence.unbind(-1)
    positive = torch.where((positive == 0) & (negative == 0), 1., positive)
    return field * positive[:, None, None] + field.flip(-1) * negative[:, None, None]


LATTICE = ('union', 'intersection', 'complement', 'overlap', 'part')


def apply_basic(name, a, b):
    """Aligned perceptual coordinates. Part returns b to the degree a is included."""
    if name == 'union':
        return torch.maximum(a, b)
    if name == 'intersection':
        return torch.minimum(a, b)
    if name == 'complement':
        return a*(1.-b)
    if name == 'overlap':
        return (a*b).sqrt()
    if name == 'part':
        return b * (1.-(a-b).relu().amax(-1, keepdim=True))
    raise ValueError(name)


def basic_basis(owner, bank):
    """Use the same basic row addresses and wire ordering as the sensory Pi."""
    from BasicPercepts import muxed_with_state
    pi = owner.basic_percepts
    codes = bank.codes
    where, when = pi._entries(bank.row_ids, codes)
    if pi.state_entries is None:
        from BasicPercepts import STATE_WIRES
        state = codes.new_zeros(len(codes), STATE_WIRES, 2)
    else:
        state = pi._state_entries(bank.row_ids, codes)
    return muxed_with_state(codes, torch.cat((where, when), 1), state).detach()


def descend_pair(reader, state, operation, children=None):
    """Two simultaneous projections inside the current descent, without symbol creation."""
    net = reader._walk_state.attention_network
    forest = state.forest
    left, right = forest.recent(1), forest.recent()
    if children is not None:
        ids = forest.linked(children)
        left = torch.where(children[:, 0] >= 0, ids[:, 0], left)
        right = torch.where(children[:, 1] >= 0, ids[:, 1], right)
    l, lp, _ = forest.read(left)
    r, rp, _ = forest.read(right)
    ideas, orders = state.unpack_point(torch.stack((l, r), 1))
    field = net.downward.project_heads(ideas.float(), orders.clamp(0, net.downward.orders-1),
                                       reader._downward_basis)
    poles = torch.stack((lp, rp), 1)
    field = polarize(field.flatten(0, 1), poles.flatten(0, 1)).reshape_as(field)
    pair = net.encoding._geometry.expand_rows(field.permute(2, 0, 1, 3), state.effective_base)
    return pair, torch.where((left >= 0) & (right >= 0), operation, 0)


def finish_pair(reader, down, operation):
    import Salience
    s = reader._walk_state
    owner = s.owner
    weights = Salience.visualize(owner, down, s.bank.row_ids, present_only=True)
    votes = (weights[..., 0]-weights[..., 1]).relu().permute(1, 2, 0).float()
    coords = (votes @ s.basic_basis.float()) / votes.sum(-1, keepdim=True).clamp_min(1.)
    a, b = coords.clamp(0., 1.).unbind(1)
    result = torch.zeros_like(a)
    for i, name in enumerate(LATTICE, 1):
        if name in s.basic_ops:
            result = torch.where((operation == i)[:, None], apply_basic(name, a, b), result)
    valid = operation > 0
    return torch.cat((result, valid[:, None].float()), 1)


def ascend_basic(owner, bank, pending, percepts):
    """Feed the internal percept into the basic Pi and Sigma on the next live pump."""
    from BasicPercepts import held_at
    table = pending[:, None, :-1]
    pi = owner.basic_percepts
    part, whole = held_at(bank, table)
    strength = part * whole * pi.place_factor(table, bank.rows)
    presence = torch.stack((strength, torch.zeros_like(strength)), -1)
    if pi.full:
        presence = pi.read_where(presence, bank.rows, where_meta=getattr(bank, 'where_meta', None))
    # Change the conceptual reading only. Keep sensory events and physical
    # reconstruction witnesses intact. The normal ascent owns the sole Sigma
    # sample, including on native scans with bounded local learning.
    from dataclasses import replace
    current = percepts.values
    values = torch.where((pending[:, -1] > 0)[None, :, None, None], presence.to(current), current)
    return replace(percepts, values=values)
