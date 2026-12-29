"""Order-preserving graph reads for STM ideas. All graph fields here are [B,V,2]."""
from typing import NamedTuple

import torch
import torch.nn.functional as F

from HostReads import free


def _neighbors(idea, codes, valid, budget):
    """Cosine on each pole separately. Preserve the strength of a weak pole."""
    width = min(idea.size(1), codes.size(1))
    with torch.autocast(idea.device.type, enabled=False):
        poles = idea[:, :width].float()
        basis = F.normalize(codes[:, :width].float(), dim=1)
        similarity = F.normalize(poles, dim=1).transpose(1, 2) @ basis.T
        score = similarity.transpose(1, 2).clamp(0., 1.) * poles.abs().amax(1, keepdim=True)
        score = score.masked_fill(~valid[..., None], 0.)
        weight, row = score.topk(min(budget, codes.size(0)), dim=1)
        return torch.zeros_like(score).scatter(1, row, weight).to(idea)


def project(idea, codes, orders, occupied, order, *, seat=None, truth=None, budget=4, streaming=False):
    """Project an exact [B,D,2] operand. A known result seat bypasses search.

    Pass only result addresses as seats. A grammatical operator row never
    identifies its result. The same immutable operand remains available in STM.
    """
    if budget < 1:
        raise ValueError('projection needs at least one neighbor')
    valid = occupied & (orders == order[:, None]) & (order[:, None] >= 0)
    if seat is None:
        return _neighbors(idea, codes, valid, budget)
    if truth is None:
        truth = idea.abs().amax(1)
    named = (seat[:, None] == torch.arange(len(codes), device=idea.device)) & valid
    exact = named[..., None] * truth[:, None].to(idea)
    known = named.any(1)
    if torch.compiler.is_compiling():
        # Keep the decision on device. A batch of known seats needs no
        # similarity matrix or top-k kernel in the compiled graph.
        def lookup():
            return exact.clone()
        def search():
            return torch.where(known[:, None, None], exact, _neighbors(idea, codes, valid, budget))
        return torch.cond(known.all(), lookup, search)
    # A standalone eager request promises to bypass the search. On MPS
    # this costs one scalar read. The live stream must never wait on it.
    if (free(known) or (not streaming and known.device.type == 'mps')) and known.all():
        return exact
    return torch.where(known[:, None, None], exact, _neighbors(idea, codes, valid, budget))


def symbolize(field, names):
    """Decode one projected field at the host boundary, preserving polarity."""
    return tuple(tuple(names[i] for i in pole.argsort(descending=True).tolist()
                       if pole[i] > 0 and names[i] is not None) for pole in field.unbind(-1))


def combine(left, right, operation, *, boundary=None, bearers=None):
    """Operate on aligned profiles after selecting the witness order."""
    from CodeMereology import identity, complement
    from IntensionProcess import graph_intersection, graph_union
    if operation == 'complement':
        return complement(left, right)
    if operation in ('internalIdentity', 'externalIdentity', 'referentialIdentity'):
        if bearers is None:
            raise ValueError('identity requires the original bearer field')
        return identity(left, right)[:, None] * bearers.amax(-1, keepdim=True)
    if operation in ('union', 'disjunction'):
        return graph_union(left, right).squeeze(2)
    if operation not in ('intersection', 'conjunction', 'overlap', 'underlap', 'whole', 'part', 'connected'):
        raise ValueError(operation)
    shared = graph_intersection(left, right).squeeze(2)
    if operation == 'connected' and boundary is not None:
        joined = graph_union(shared, boundary).squeeze(2)
        contact = torch.where(shared.ne(0).any(-1, keepdim=True), joined, boundary)
        return torch.where(boundary.ne(0).any(-1, keepdim=True), contact, shared)
    return shared


class ExtensionCarry(NamedTuple):
    left: torch.Tensor
    pending: torch.Tensor

    @classmethod
    def empty(cls, like):
        return cls(torch.zeros_like(like), torch.zeros_like(like[:, 0, 0], dtype=torch.bool))

    def reset(self, lanes):
        return ExtensionCarry(self.left.masked_fill(lanes[:, None, None], 0.), self.pending & ~lanes)

    def advance(self, profile, live, operation, *, boundary=None, bearers=None):
        """Accept one operand from the current descent. Idle lanes hold their left."""
        ready = self.pending & live
        left = torch.where(live[:, None, None], profile, self.left)
        result = combine(self.left, profile, operation, boundary=boundary, bearers=bearers)
        return (ExtensionCarry(left.masked_fill(ready[:, None, None], 0.), self.pending ^ live),
                result.masked_fill(~ready[:, None, None], 0.), ready)


class Surface(NamedTuple):
    field: torch.Tensor
    simulated: torch.Tensor


def imagine(projected, direct, descend, explicit, *, alpha=1.):
    """Use a separate simulated surface only for a description without witnesses."""
    from SensoryField import combine_top_down
    if alpha <= 0:
        raise ValueError('imagination requires positive attachment')
    empty = ~direct[..., 0].gt(0).any(1)
    live = empty & projected.ne(0).any((1, 2))
    defaults = descend(projected)
    # An asserted property owns both poles, including explicit contradiction.
    asked = torch.where(explicit.ne(0).any(-1, keepdim=True), explicit.to(defaults), defaults)
    field = combine_top_down(torch.zeros_like(asked), asked, alpha=alpha)
    return Surface(field.masked_fill(~live[:, None, None], 0.), live)


def examine(surface, ascend, direct):
    """Re-read only into a hypothetical extension. New observations supersede it."""
    live = surface.simulated & ~direct[..., 0].gt(0).any(1)
    return Surface(torch.where(live[:, None, None], ascend(surface.field), direct), live)


def prepare_contacts(owner, names, n):
    """Compact variable length geometry at the brick boundary before Page recording."""
    from Extension import boundary_edges
    edges = boundary_edges(owner, names)
    contacts = None
    if len(edges):
        seats = owner._concept_allocator.layer(0).concept_rows(edges.flatten()).reshape(-1, 2)
        contacts = seats[((seats >= 0) & (seats < n)).all(1)]
    owner._projection_contacts = contacts
    return contacts


class Inventory(NamedTuple):
    codes: torch.Tensor
    orders: torch.Tensor
    occupied: torch.Tensor
    denotation: torch.Tensor
    contacts: torch.Tensor | None = None

    @classmethod
    def open(cls, owner, current, codes, ends):
        from FieldProjection import seated_names
        n = current.size(1)
        names, live = seated_names(owner._concept_allocator, n, current)
        occupied = live & (names[:n] >= 0)
        rows = torch.arange(n, device=current.device)
        orders = (rows[:, None] >= ends[0]).sum(1)
        # Homonyms can have different referents on simultaneous streams.
        ids = torch.stack([owner.interpret.denoted_ids(names[:n], batch=i)
                           for i in range(len(current))])
        objects = owner._concept_allocator.layer(0).concept_rows(ids)
        objects = torch.where(occupied & (objects >= 0) & (objects < n), objects, rows)
        if hasattr(owner, '_projection_contacts'):
            contacts = owner._projection_contacts
        else:
            contacts = prepare_contacts(owner, names, n)
        return cls(codes[:n], orders, occupied, objects, contacts)

    def recall(self, store, indices, *, budget=4):
        """Project recalled LTM ideas at their own orders, including free terms."""
        indices = tuple(indices)
        if any(i < 0 or i >= len(store) for i in indices):
            raise IndexError('recall requires occupied ideas')
        levels = self.orders.new_tensor([store.order_of_row(i) for i in indices])
        points = store.slots.index_select(0, store.referent.new_tensor(indices)).to(self.codes)
        idea = torch.stack((points.clamp_min(0), (-points).clamp_min(0)), -1)
        return project(idea, self.codes, self.orders, self.occupied, levels, budget=budget)

    def boundary(self, left, right):
        if self.contacts is None:
            return None
        a, b = self.contacts.unbind(1)
        x, y = left.index_select(1, a), right.index_select(1, b)
        weight = combine(x, y, 'intersection')
        valid = x.ne(0).any(-1) & y.ne(0).any(-1)
        pos = self.contacts.flatten().expand(len(left), -1)
        # Missing contact is neutral for the Against minimum, distinct from
        # a known face whose opposing support really is zero.
        lanes = []
        for i, (missing, fold) in enumerate(((-1., 'amax'), (2., 'amin'))):
            values = torch.where(valid, weight[..., i], missing).repeat_interleave(2, dim=1)
            out = torch.full_like(left[..., i], missing).scatter_reduce(1, pos, values, fold)
            lanes.append(torch.where(out == missing, 0., out))
        return torch.stack(lanes, -1)

    def typed(self, tree):
        """Read a typed object tree without changing any lexical occurrence."""
        from Memory import ParseFrontier as C
        from OrderContract import _resolve_tree_types
        rows = tree[C.ROWS]
        leaf = (tree[C.CHILDREN][..., 0] < 0) & (rows >= 0) & (rows < len(self.codes))
        mapped = self.denotation.expand(len(rows), -1).gather(1, rows.clamp(0, len(self.codes)-1))
        translated = torch.where(leaf, mapped, rows)
        obj = list(tree[:C.TYPES])
        obj[C.ROWS] = translated
        free_orders = None
        if len(tree) > C.TYPES:
            levels, kinds = C.types(tree)
            free_orders = torch.where((rows < 0) & (kinds == 1), levels, -1)
        orders, _ = _resolve_tree_types(tuple(obj), free_orders=free_orders)
        return translated, orders

    def describe(self, field):
        """An object can have several forms on the flat lexical surface."""
        names = self.denotation != torch.arange(len(self.codes), device=field.device)
        seats = self.denotation.expand(len(field), -1)
        return field.gather(1, seats[..., None].expand_as(field)) * names[..., None]


# Tree commands have no compose grammar row. Keep their addresses distinct
# from an unknown grammar rule (-1) and all registered nonnegative rows.
FIELD_INTERSECTION = -2
FIELD_UNION = -3


class Query(NamedTuple):
    """The next operand is frozen before moving STM on to another edit."""
    left: torch.Tensor
    right: torch.Tensor
    bearers: torch.Tensor
    operation: torch.Tensor
    order: torch.Tensor
    pending: torch.Tensor

    @classmethod
    def empty(cls, like):
        missing = torch.full_like(like[:, 0, 0], -1, dtype=torch.long)
        return cls(torch.zeros_like(like), torch.zeros_like(like), torch.zeros_like(like),
                   missing, missing.clone(), missing >= 0)

    def reset(self, mask):
        return Query(*(torch.where(mask[:, None, None], 0., x) for x in self[:3]),
                     torch.where(mask, -1, self.operation), torch.where(mask, -1, self.order),
                     self.pending & ~mask)


class Read(NamedTuple):
    source: torch.Tensor
    active: torch.Tensor
    projected: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    query: Query


def _named(tree, node, rows, like):
    from Memory import ParseFrontier as C
    at = node.clamp_min(0)
    row = C.gather(rows, at)
    is_name = (C.gather(tree[C.CHILDREN], at)[:, 0] < 0) | (C.gather(tree[C.NAMED], at) > 0)
    valid = (node >= 0) & is_name & (row >= 0) & (row < like.size(1))
    poles = C.gather(tree[C.TRUTH], at).to(like)
    return torch.where(valid, row, -1), poles


def request(inventory, tree, node, query, extend, imagining, *, witness_order=None):
    """Select one source per tick. Never admit a projection as a direct witness."""
    from Memory import ParseFrontier as C
    from OrderContract import rule_id
    from Extension import MEREOLOGICAL
    root = C.at(tree)
    at = root.clamp_min(0)
    rules = tree[C.RULE]
    op = C.gather(rules, at)
    child, sibling = C.gather(tree[C.CHILDREN], at).unbind(1)
    explicit = (root >= 0) & (op == rule_id('project'))
    describe = (node >= 0) & (op == rule_id('symbolize')) & (child >= 0) & (
        C.gather(rules, child.clamp_min(0)) == rule_id('project'))
    projecting = (explicit & ((node == root) | imagining)) | describe
    binary = (root >= 0) & (sibling >= 0) & extend
    eligible = torch.zeros_like(binary)
    for name in (*sorted(MEREOLOGICAL), 'intersection', 'union', 'conjunction', 'disjunction'):
        code = rule_id(name)
        if code >= 0:
            eligible = eligible | (op == code)
    first = binary & eligible & ~query.pending
    active = first | projecting | query.pending
    if free(active) and not active.any():
        return Read(query.left, active, projecting, first, query.pending, query)
    rows, levels = inventory.typed(tree)
    target = torch.where(describe, C.gather(tree[C.CHILDREN], child.clamp_min(0))[:, 0], child)
    seat, truth = _named(tree, target, rows, query.left)
    rhs, poles = _named(tree, sibling, rows, query.left)
    idx = torch.arange(len(inventory.codes), device=op.device)
    left = ((idx == seat[:, None]) & inventory.occupied)[..., None] * truth[:, None]
    right = ((idx == rhs[:, None]) & inventory.occupied)[..., None] * poles[:, None]
    order = C.gather(levels, target.clamp_min(0))
    second_order = C.gather(levels, sibling.clamp_min(0))
    projecting = projecting & ~query.pending & (target >= 0) & C.gather(tree[C.READY], target.clamp_min(0))
    if not free(projecting) or projecting.any():
        operand = C.gather(tree[C.IDEA], target.clamp_min(0))
        projected = project(operand, inventory.codes, inventory.orders, inventory.occupied, order,
                            seat=seat, truth=truth, streaming=True)
        projected = torch.where(describe[:, None, None], inventory.describe(projected), projected)
        left = torch.where(projecting[:, None, None], projected.to(left), left)
    # Default to individual constituents one order below the common type.
    # A request for a specific kind or part may override this at the call site.
    level = (torch.minimum(order, second_order) - 1).clamp_min(0)
    level = torch.where((op == rule_id('part')) | (op == rule_id('whole')), order, level)
    upward = (op == rule_id('underlap')) | (op == rule_id('externalIdentity'))
    level = torch.where(upward, torch.maximum(order, second_order) + 1, level)
    level = torch.where(op == rule_id('complement'), 0, level)
    level = torch.where(op == rule_id('referentialIdentity'), order, level)
    if witness_order is not None:
        level = witness_order
    first = first & (order >= 0) & (second_order >= 0) & (seat >= 0) & (rhs >= 0)
    source = torch.where(query.pending[:, None, None], query.right, left)
    frozen = Query(query.left, right, torch.maximum(left, right), op, level, first)
    held = Query(*(torch.where(query.pending[:, None, None] if a.ndim == 3 else query.pending, a, b)
                   for a, b in zip(query, frozen)))
    return Read(source, first | projecting | query.pending, projecting, first, query.pending, held)


def field_request(read, left, right, intersection, union):
    """Freeze the two original apex fields before either descent starts."""
    live = (intersection | union) & ~read.second
    q = read.query
    held = q._replace(right=torch.where(live[:, None, None], right, q.right),
                      operation=torch.where(live, torch.where(union, FIELD_UNION, FIELD_INTERSECTION),
                                            q.operation),
                      pending=q.pending | live)
    return Read(torch.where(live[:, None, None], left, read.source), read.active | live,
                read.projected & ~live, read.first | live, read.second, held)


def answer(inventory, read, down, up, *, boundary=None):
    """Accept the single physical descent, publishing only completed questions."""
    from OrderContract import rule_id
    q = read.query
    if free(read.active) and not (read.first | read.second).any():
        return q, torch.zeros_like(q.left)
    op = q.operation
    upward = (op == rule_id('externalIdentity')) | (op == rule_id('underlap')) | (op == rule_id('whole'))
    profile = torch.where(upward[:, None, None], up, down)
    self_only = (op == rule_id('part')) | (op == rule_id('whole'))
    named = (read.first & self_only) | (op == rule_id('referentialIdentity'))
    profile = torch.where(named[:, None, None], read.source, profile)
    all_orders = (op == FIELD_INTERSECTION) | (op == FIELD_UNION)
    aligned = ((inventory.orders == q.order[:, None]) | all_orders[:, None]) & inventory.occupied
    profile = torch.where(aligned[..., None], profile, 0.)
    if boundary is None:
        boundary = inventory.boundary(q.left, profile)
    carry, result, complete = ExtensionCarry(q.left, read.second).advance(
        profile, read.first | read.second, 'intersection')
    result = torch.where((op == FIELD_UNION)[:, None, None], combine(q.left, profile, 'union'), result)
    for name in ('union', 'disjunction', 'connected', 'complement', 'internalIdentity',
                 'externalIdentity', 'referentialIdentity'):
        key = rule_id(name)
        if key >= 0:
            other = combine(q.left, profile, name, boundary=boundary, bearers=q.bearers)
            result = torch.where((op == key)[:, None, None], other, result)
    # Restrict a candidate part or whole on its own seats. An unrelated
    # row opposed by the reference does not become a new candidate.
    unrelated = self_only[:, None] & ~q.left.ne(0).any(-1)
    result = result.masked_fill(unrelated[..., None], 0.)
    next_query = q._replace(left=carry.left, pending=carry.pending)
    return next_query, torch.where(complete[:, None, None], result, 0.)


def upper_profile(owner, read):
    """Give an upper-profile question its own operand, never the blended field."""
    from IntensionProcess import process
    from OrderContract import rule_id
    op = read.query.operation
    rising = (read.first | read.second) & ((op == rule_id('whole')) |
              (op == rule_id('underlap')) | (op == rule_id('externalIdentity')))
    if free(rising) and not rising.any():
        return read.source
    seed = torch.where(rising[:, None, None], read.source, 0.)
    up = process(owner, seed.transpose(0, 1), present_only=True, include_parts=False)
    return up.squeeze(2).transpose(0, 1)


@torch.no_grad()
def reascend(owner, rows, surface):
    """A read-only sensory Sigma followed by the ordinary upward concept orders."""
    from IntensionProcess import process
    n = owner.order_zero.nOutput
    seats = torch.arange(n, device=rows.device)
    zero = owner._read_percept_lanes(surface.transpose(0, 1).unsqueeze(2), rows, seats,
                                     publish=False, keep=False, present_only=True)
    field = F.pad(zero, (0, 0, 0, 0, 0, 0, 0, owner.nVectors - n))
    return process(owner, field, present_only=True, include_parts=False).squeeze(2).transpose(0, 1)


class Examination(NamedTuple):
    """Only this simulated channel can cross from a description to an imagined read."""
    image: Surface
    asserted: torch.Tensor
    direct: torch.Tensor
    root: torch.Tensor

    @classmethod
    def open(cls, current, expected):
        return cls(Surface(torch.zeros_like(expected.transpose(0, 1)),
                           torch.zeros_like(current[:, 0, 0], dtype=torch.bool)),
                   torch.zeros_like(current), torch.zeros_like(current),
                   torch.full_like(current[:, 0, 0], -1, dtype=torch.long))

    def reset(self, mask):
        def clear(value):
            return torch.where(mask[:, None, None], 0., value)
        return Examination(Surface(clear(self.image.field), self.image.simulated & ~mask),
                           clear(self.asserted), clear(self.direct), self.root.masked_fill(mask, -1))

    def record(self, inventory, tree, read, imagining, direct, expected):
        """Keep the real extension for this expression, never for a replacement."""
        from Memory import ParseFrontier as C
        from OrderContract import rule_id
        root = C.at(tree)
        at = root.clamp_min(0)
        wrapper = C.gather(tree[C.RULE], at) == rule_id('project')
        operand = torch.where(wrapper, C.gather(tree[C.CHILDREN], at)[:, 0], root)
        same = (self.root == operand) & (operand >= 0)
        result = torch.where(read.second[:, None, None], direct,
                             torch.where(same[:, None, None], self.direct, 0.))
        live = imagining & read.projected & ~result[..., 0].gt(0).any(1)
        sensory = expected.detach().transpose(0, 1)
        if free(live) and not live.any():
            return Examination(Surface(torch.zeros_like(sensory), live),
                               torch.zeros_like(self.asserted), result, operand)
        # Asserted leaves retain both truth poles. Keep them as constraints
        # on the *simulated* reading, never as additional sensory witnesses.
        descendants = C.gather(tree[C.REACH], operand.clamp_min(0)).bool()
        leaves = descendants & (tree[C.CHILDREN][..., 0] < 0) & (tree[C.ROWS] >= 0)
        rows = inventory.denotation.expand(len(root), -1).gather(
            1, tree[C.ROWS].clamp(0, len(inventory.orders)-1))
        negated = descendants & (tree[C.RULE] == rule_id('not'))
        flips = (negated[..., None] & tree[C.REACH].bool()).sum(1).remainder(2).bool()
        truth = torch.where(flips[..., None], tree[C.TRUTH].flip(-1), tree[C.TRUTH])
        explicit = self.asserted.new_zeros(self.asserted.shape).scatter_reduce(
            1, rows[..., None].expand(-1, -1, 2),
            torch.where((leaves & live[:, None])[..., None], truth.to(self.asserted), 0.), 'amax')
        surface = imagine(read.source * live[:, None, None], result, lambda _: sensory, torch.zeros_like(sensory))
        return Examination(surface, explicit, result, operand)

    def read(self, owner, rows):
        def ascend(field):
            simulated = reascend(owner, rows, field)
            return torch.where(self.asserted.ne(0).any(-1, keepdim=True), self.asserted, simulated)
        return examine(self.image, ascend, self.direct)
