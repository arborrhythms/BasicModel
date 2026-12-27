"""Concept sets carried by the native compose and generate operators.

The input face reads an occurrence's existing activations. Neither a set
operation nor a determiner searches a codebook for a similar vector.
"""

from dataclasses import dataclass
import torch
from FieldLogic import TRUTH_ACTION, reduce


def _resident():
    from BreakPacket import current
    return torch.compiler.is_compiling() or current() is not None


def _coordinates(names):
    """Sorted identity axis and a scatter destination for every source.

    A brick keeps one seat per possible name. Group equal keys, right align
    live groups and fill the unused prefix with -1. A cold field exposes
    just the occupied axis. Negative inputs always name padding in a brick.
    """
    if not _resident():
        return names.unique(sorted=True, return_inverse=True)
    if not names.numel():
        return names, names
    ordered, source = names.sort(stable=True)
    first = ordered >= 0
    first[1:] &= ordered[1:] != ordered[:-1]
    count = first.long().cumsum(0)
    slots = (count + len(names) - count[-1] - 1).clamp_min(0)
    axis = names.new_full(names.shape, -1).scatter_reduce(0, slots, ordered, 'amax')
    return axis, torch.empty_like(source).scatter(0, source, slots)


def _joined_coordinates(names, values):
    ids, inverse = _coordinates(names)
    index = inverse.reshape(-1, *([1] * (values.ndim - 1))).expand_as(values)
    joined = values.new_zeros(len(ids), *values.shape[1:]).scatter_reduce(
        0, index, values, 'amax', include_self=False)
    return ids, joined.masked_fill((ids < 0).reshape(-1, *([1] * (values.ndim - 1))), 0.)


@dataclass(frozen=True)
class ConceptSet:
    ids: torch.Tensor
    values: torch.Tensor
    missing: bool = False

    def __post_init__(self):
        if self.ids.ndim != 1 or self.values.shape != (len(self.ids), 2):
            raise ValueError('an extension requires concept references and two lanes')

    def aligned(self, ids):
        if not len(self.ids):
            return self.values.new_zeros(len(ids), 2)
        order = self.ids.argsort()
        source = self.ids[order]
        positions = torch.searchsorted(source, ids.contiguous()).clamp_max(len(source)-1)
        return self.values[order[positions]] * source[positions].eq(ids)[:, None]

    def withheld(self):
        return ConceptSet(self.ids, torch.zeros_like(self.values))


@dataclass(frozen=True)
class Context:
    owner: object = None
    name: str | None = None
    content: int | None = None
    identity: tuple | None = None
    trust: float | tuple = 0.
    open: bool = False
    rows: bool = False
    stream: int = 0


NARROW = frozenset(('intersection', 'modifier', 'marker',
                    'conjunction', 'pi', 'min'))
JOIN = frozenset(('union', 'disjunction', 'sigma', 'max'))
DETERMINERS = frozenset(('definite', 'definite_unary', 'lower', 'lower_unary', 'universal', 'some'))
CONTENT = frozenset(('pending', 'preposition', 'preposition_unary', 'surface', 'surface_unary', 'sign',
    'symbolize', 'interpret', 'project', 'bind', 'lift', 'swap', 'generic', 'equal',
    'implies', 'define', 'focus', 'add', 'subtract', 'multiply', 'divide',
    'sum', 'product', 'synthesize', 'assertPart', 'change', 'verb', 'modifier'))


def scope_evidence(source, operation):
    return ConceptSet(source.ids, reduce(source.values, operation=operation), source.missing)


def combine(operands, operation):
    present = tuple(item for item in operands if not item.missing)
    if not present:
        first = operands[0]
        return ConceptSet(first.ids,torch.zeros_like(first.values),True)
    operands = present
    ids, _ = _coordinates(torch.cat([item.ids for item in operands]))
    values = torch.stack([item.aligned(ids) for item in operands], 1)
    return ConceptSet(ids, reduce(values, operation=operation, dim=1))


DERIVED_RELATIONS = (
    'overlap', 'underlap', 'complement', 'connected',
    'internalIdentity', 'externalIdentity', 'referentialIdentity',
)
MEREOLOGICAL = frozenset(('part', 'whole', *DERIVED_RELATIONS))


def project_reference(owner, reference, rows, *, downward):
    """Read one input's constituent or containing witnesses on the shared inventory."""
    from FieldProjection import seated_names
    from CodeProjection import upper, lower
    addresses = reference.ids.new_tensor(rows)
    seats, _ = seated_names(owner._concept_allocator, owner.similarity_codebook.W.shape[0], addresses)
    names = seats[addresses]
    # Raised copies participate in projection. Each identity seeds its native seat once.
    native = owner._concept_allocator.layer(0).concept_rows(names)
    seed = reference.aligned(names) * (native == addresses)[:, None]
    if downward:
        projected = lower(owner, rows, seed[:, None, None])
    else:
        projected = upper(owner, rows, seed[:, None, None], geometric=True)
    ids, inverse = names.unique(sorted=True, return_inverse=True)
    evidence = seed.new_zeros(len(ids), 2).scatter_reduce(
        0, inverse[:, None].expand_as(seed), projected[:, 0, 0], 'amax', include_self=False)
    return ConceptSet(ids, evidence)


def boundary_edges(owner, ids):
    """Build the directed contact list once, outside any captured descent."""
    empty = ids.new_empty((0, 2))
    basic = getattr(owner, 'basic_percepts', None)
    registry = getattr(owner, 'where_registry', None)
    if basic is None or registry is None or not len(basic.place_rows):
        return empty
    # A place percept whose two wires locate one cell grounds its concept.
    # Text positions and other one-dimensional domains have point boundaries.
    from FieldProjection import seated_names
    places = basic.place_rows
    allocator = owner._concept_allocator
    # PlaceRows stores every nominated cell in one dense table. Only the
    # percept-to-seat mapping is host metadata.
    size = owner.similarity_codebook.W.shape[0]
    entries = [(seat, allocator.brought.get(percept, size)) for percept, seat in places.seats.items()]
    if not entries:
        return empty
    place_seats, concept_seats = ids.new_tensor(entries).T
    names_at, _ = seated_names(allocator, size, concept_seats)
    safe_seats = torch.where((concept_seats >= 0) & (concept_seats < size), concept_seats, size)
    names = names_at.index_select(0, safe_seats)
    plus, minus = places.bits.index_select(0, place_seats).view(torch.float32).chunk(2, -1)
    grounded = (names >= 0) & torch.isclose(plus + minus, torch.ones_like(plus)).all(-1)
    addresses = registry.decode(plus)
    # Advance one cell along each axis, rejecting wraparound and crossings
    # between registry domains. Equal addresses can name several concepts.
    place = registry.place(addresses)
    axes = torch.eye(place.shape[-1], device=place.device, dtype=place.dtype)
    neighbors = registry.address(place[:, None] + axes)
    within = torch.zeros_like(neighbors, dtype=torch.bool)
    for domain, (lo, hi) in registry.slices.items():
        if sum(n > 1 for n in registry.boxes[domain][1]) >= 2:
            within |= ((addresses >= lo) & (addresses < hi))[:, None] & (neighbors >= lo) & (neighbors < hi)
    addresses, order = addresses[grounded].sort()
    names_at = names[grounded][order]
    starts = names[:, None].expand_as(neighbors)[within & grounded[:, None]]
    neighbors = neighbors[within & grounded[:, None]]
    first_at = torch.searchsorted(addresses, neighbors)
    counts = torch.searchsorted(addresses, neighbors, right=True) - first_at
    groups = torch.arange(len(starts), device=names.device).repeat_interleave(counts)
    if not len(groups):
        return empty
    offsets = torch.arange(len(groups), device=names.device) - (counts.cumsum(0) - counts)[groups]
    forward = torch.stack((starts[groups], names_at[first_at[groups] + offsets]), -1)
    return torch.cat((forward, forward.flip(-1)))


def boundary_witnesses(owner, left, right):
    """Shared faces of grounded unit cells in a registered spatial domain."""
    empty = ConceptSet(left.ids[:0], left.values[:0])
    ends = boundary_edges(owner, left.ids)
    first, second = left.aligned(ends[:, 0]), right.aligned(ends[:, 1])
    witnessed = first.ne(0).any(-1) & second.ne(0).any(-1)
    ends = ends[witnessed]
    if not len(ends):
        return empty
    contacts = reduce(torch.stack((first[witnessed], second[witnessed]), 1),
                      operation='intersection', dim=1)
    ids, positions = ends.flatten().unique(sorted=True, return_inverse=True)
    values = contacts.repeat_interleave(2, dim=0)
    lanes = [values.new_zeros(len(ids)).scatter_reduce(
        0, positions, values[:, lane], fold, include_self=False)
        for lane, fold in enumerate(('amax', 'amin'))]
    return ConceptSet(ids, torch.stack(lanes, -1))


def _profile_identity(owner, lhs, rhs, candidate, reference, *, upward=False, resolved=False):
    """Compare projected part (``upward=False``) or containing whole profiles."""
    native = owner._concept_allocator.layer(0).concept_rows(lhs.ids)
    threshold = owner._order_caps()[0]
    higher = native >= threshold
    def constituents(projected, operand):
        # Referential comparisons include the resolved target itself.
        # Suppressing the original seat on one side would distinguish an
        # alias from its own higher-order referent.
        if resolved:
            return projected.values
        self_seat = operand.aligned(projected.ids).ne(0).any(-1)
        if not upward:
            self_seat = higher & self_seat
        return projected.values.masked_fill(self_seat[:, None], 0.)
    left = constituents(lhs, candidate)
    right = constituents(rhs, reference)
    # A differing represented witness is a counterexample; unread profiles withhold.
    from CodeMereology import identity
    poles = identity(left, right)
    ids, _ = _coordinates(torch.cat((candidate.ids, reference.ids)))
    strength = torch.maximum(candidate.aligned(ids), reference.aligned(ids)).amax(-1, keepdim=True)
    return ConceptSet(ids, strength * poles)


def _referent_profile(owner, start_set, rows):
    """Gather resolved referents and union aliases once per evidence lane."""
    terminals = owner._concept_allocator.identity.resolve(start_set.ids)
    ids, inverse = terminals.unique(sorted=True, return_inverse=True)
    evidence = start_set.values.masked_fill((terminals < 0)[:, None], 0.)
    values = evidence.new_zeros(len(ids), 2).scatter_reduce(
        0, inverse[:, None].expand_as(evidence), evidence, 'amax', include_self=False)
    return project_reference(owner, ConceptSet(ids, values), rows, downward=True)


def restrict(owner, candidate, reference, operation):
    if owner is None or candidate.missing or reference.missing:
        return ConceptSet(candidate.ids, torch.zeros_like(candidate.values), True)
    if operation in ('part', 'whole') and not len(reference.ids):
        # Projecting an empty reference yields zero evidence on every seat.
        # The candidate can still carry evidence against itself.
        values = torch.stack((candidate.values, reference.aligned(candidate.ids)), 1)
        return ConceptSet(candidate.ids, reduce(values, operation='intersection', dim=1))
    from CodeMereology import CodeDomain
    if isinstance(owner, CodeDomain):
        if operation not in ('part', 'whole', 'overlap', 'underlap'):
            raise ValueError('this operation requires a graph owner')
        from FieldProjection import structural_projection
        def project(source):
            values = structural_projection(owner, source.ids, source.values,
                downward=operation in ('part', 'overlap'))
            return ConceptSet(owner.ids, values)
        rhs = project(reference)
        if operation in ('part', 'whole'):
            values = torch.stack((candidate.values, rhs.aligned(candidate.ids)), 1)
            return ConceptSet(candidate.ids, reduce(values, operation='intersection', dim=1))
        return combine((project(candidate), rhs), 'intersection')
    from FieldProjection import inventory
    rows = inventory(owner)
    if not rows:
        return candidate.withheld()
    if operation == 'referentialIdentity':
        ref_lhs = _referent_profile(owner, candidate, rows)
        ref_rhs = _referent_profile(owner, reference, rows)
        return _profile_identity(owner, ref_lhs, ref_rhs, candidate, reference, resolved=True)
    downward = operation not in ('whole', 'underlap', 'externalIdentity')
    rhs = project_reference(owner, reference, rows, downward=downward)
    if operation in ('part', 'whole'):
        values = torch.stack((candidate.values, rhs.aligned(candidate.ids)), 1)
        return ConceptSet(candidate.ids, reduce(values, operation='intersection', dim=1))
    lhs = project_reference(owner, candidate, rows, downward=downward)
    if operation == 'internalIdentity':
        return _profile_identity(owner, lhs, rhs, candidate, reference, upward=False)
    if operation == 'externalIdentity':
        return _profile_identity(owner, lhs, rhs, candidate, reference, upward=True)
    if operation == 'complement':
        # A relative difference is read on the basic constituents. Keeping
        # the enclosing whole itself would reintroduce every removed part.
        native = owner._concept_allocator.layer(0).concept_rows(lhs.ids)
        basic = (native >= 0) & (native < owner._order_caps()[0])
        x, y = lhs.values[basic], rhs.values[basic]
        from CodeMereology import complement
        return ConceptSet(lhs.ids[basic], complement(x, y))
    common = combine((lhs, rhs), 'intersection')
    if operation == 'connected':
        boundary = boundary_witnesses(owner, lhs, rhs)
        if len(boundary.ids):
            positions = torch.searchsorted(common.ids, boundary.ids)
            overlap = common.values[positions]
            joined = reduce(torch.stack((overlap, boundary.values), 1), operation='union', dim=1)
            joined = torch.where(overlap.ne(0).any(-1, keepdim=True), joined, boundary.values)
            return ConceptSet(common.ids, common.values.index_copy(0, positions, joined))
    return common


def apply(field, operand, *, operation, owner=None):
    """Present one operand of a lattice operation without pumping cognition.

    None is an unopened operation. Its first application holds the operand
    by reference, including missingness. Its second produces the result.
    """
    if field is None:
        return operand
    if operation in MEREOLOGICAL:
        return restrict(owner, field, operand, operation)
    return combine((field, operand), operation)


def _stored_values(owner, ids, values):
    """Read declared members once across the whole batch and reading axis."""
    from Meaning import require_sentence_tensor
    active = values.detach().reshape(len(ids), -1).any(1) if len(ids) else ids.bool()
    active = active & (ids >= 0)
    read_edges = getattr(owner._concept_allocator, 'symbolic_part_edges', None)
    if read_edges is None:
        # An external field may supply its own membership reader and name
        # domain. Ask it once per active name, including a zero-based one.
        from ConceptHierarchy import members
        links = [(name, member) for name in sorted(set(ids[active].tolist()))
                 for member in members(owner, name)]
        parents, children = ids.new_tensor(links).reshape(-1, 2).T.contiguous()
    else:
        require_sentence_tensor(~(active & (ids == 0)).any(), 'invalid tagged relation reference')
        parents, children = read_edges()
        if _resident():
            # Every active atomic name emits itself. A defined name emits
            # one candidate per structural edge, with inactive edges masked.
            # This uses O(names + edges) rows even for repeated names.
            live_ids = torch.where(active, ids, -1)
            if not len(parents) or not len(ids):
                return _joined_coordinates(live_ids, values)
            parents, children = parents.to(ids.device), children.to(ids.device)
            sources, votes = _joined_coordinates(live_ids, values)
            at = torch.searchsorted(sources, parents.contiguous()).clamp_max(len(sources) - 1)
            enabled = (sources[at] == parents) & (parents >= 0)
            related = torch.searchsorted(parents, sources).clamp_max(len(parents) - 1)
            atoms = torch.where(parents[related] == sources, -1, sources)
            emitted = torch.where(enabled, children, -1)
            return _joined_coordinates(torch.cat((atoms, emitted)), torch.cat((votes, votes[at])))
    if len(parents):
        if parents.device != ids.device:
            parents = parents.to(ids.device)
            children = children.to(ids.device)
        start = torch.searchsorted(parents, ids.contiguous())
        count = torch.searchsorted(parents, ids.contiguous(), right=True) - start
        repeats = count.clamp_min(1) * active
        sources = torch.arange(len(ids), device=ids.device).repeat_interleave(repeats)
        offset = torch.arange(len(sources), device=ids.device) - (repeats.cumsum(0) - repeats)[sources]
        # Every active atomic identity emits itself, including when the only
        # recorded relation has an empty positive lane.
        child = torch.nn.functional.pad(children, (0, 1))[start[sources] + offset]
        targets = torch.where(count[sources] > 0, child, ids[sources])
    else:
        sources = active.nonzero().flatten()
        targets = ids[sources]
    targets, inverse = targets.unique(sorted=True, return_inverse=True)
    result = values.new_zeros((len(targets), *values.shape[1:]))
    if len(sources):
        gathered = values[sources]
        index = inverse.reshape(-1, *([1] * (values.ndim-1))).expand_as(gathered)
        result = result.scatter_reduce(0, index, gathered, reduce='amax', include_self=False)
    return targets, result


def stored(owner, source):
    """An extension is the declared members, or the concept itself if atomic."""
    return ConceptSet(*_stored_values(owner, source.ids, source.values))


def stored_field(owner, field):
    """Keep each emitted terminal's locations while reading its members."""
    from Understanding import ConceptualField
    ids, evidence = _stored_values(owner, field.concept_ids, field.evidence)
    return ConceptualField(ids, evidence, field.where, field.when, None)


def _interpreted_values(owner, ids, values, stream):
    """Denote each source once and join equal references on each evidence lane."""
    targets = owner.interpret.denoted_ids(ids, batch=stream)
    if _resident():
        return _joined_coordinates(torch.where(ids >= 0, targets, -1), values)
    keys, inverse = targets.unique(sorted=True, return_inverse=True)
    if not len(keys):
        return keys, values.new_zeros(0, *values.shape[1:])
    shape = (len(keys), *values.shape[1:])
    index = inverse.reshape(-1, *([1] * (values.ndim - 1))).expand_as(values)
    # No emitted row is empty. A sentinel outside the evidence range avoids
    # counting the initial value as a vote in the gradient of a tied zero.
    lower = -torch.inf if values.is_floating_point() else 0
    joined = values.new_full(shape, lower).scatter_reduce(0, index, values, 'amax', include_self=False)
    return keys, joined


def interpreted(owner, source, *, stream=0):
    """Read the same declared word-to-object links as the native interpretation."""
    valid = source.ids >= 0
    if _resident():
        ids, values = _interpreted_values(owner, source.ids, source.values, stream)
    else:
        ids, values = _interpreted_values(owner, source.ids[valid], source.values[valid], stream)
    return ConceptSet(ids, values, source.missing)


def content_index(operator, operands, context):
    if context.content is not None:
        return min(context.content, len(operands)-1)
    semantic = getattr(operator, 'semantic_operand', None)
    head = getattr(operator, 'head_role', 0)
    return min(semantic if semantic is not None else max(0, head-1), len(operands)-1)


def compose(operator, operands, context=None):
    context = Context() if context is None else context
    name = context.name or operator.rule_name
    if not operands:
        raise ValueError('compose_extend requires its declared operands')
    if name in MEREOLOGICAL:
        left, right = operands
        field = apply(None, left, operation=name, owner=context.owner)
        return apply(field, right, operation=name, owner=context.owner)
    if name in ('union', 'intersection') and len(operands) == 2:
        field = apply(None, operands[0], operation=name)
        return apply(field, operands[1], operation=name)
    if name in NARROW | JOIN:
        return combine(operands, 'intersection' if name in NARROW else 'union')
    source = operands[content_index(operator, operands, context)]
    if name == 'interpret':
        owner = context.owner if context.owner is not None else operator.owner
        return stored(owner,interpreted(owner,source,stream=context.stream))
    if name in TRUTH_ACTION:
        return scope_evidence(source, name)
    if name == 'null':
        return source.withheld()
    if name in DETERMINERS:
        if context.rows:
            if name == 'universal':
                return source
            count = (source.values[:,0] > 0).sum()
            number = (torch.where(count >= 3, (count // 2).clamp_min(2), 0)
                      if name == 'some' else count.clamp_max(1))
            # Rows arrive in chronological order; equal relevance chooses
            # the newer row, as the content recall does.
            order = source.values[:,0].flip(0).argsort(descending=True,stable=True)
            ranked = torch.arange(len(order), device=order.device) < number
            keep = torch.empty_like(ranked).scatter(0, len(order) - 1 - order, ranked)
            return ConceptSet(source.ids,source.values*keep[:,None])
        if context.owner is None:
            raise ValueError('a determiner extension requires its concept owner')
        source = stored(context.owner, source)
        values = source.values
        present = values.amax(-1) > 0
        if name in ('definite', 'definite_unary'):
            identity = context.identity
            mask = (source.ids == identity[1]) if identity is not None and identity[0] == 'sym' else ~present
            trust = context.trust if isinstance(context.trust,tuple) else (context.trust,0.)
            values = values.new_tensor(trust).expand_as(values) * (mask & present)[:,None]
        elif name in ('lower', 'lower_unary'):
            values = torch.stack((present.to(values) / present.sum().clamp_min(1),
                                  torch.zeros_like(values[:, 1])), -1)
        elif name == 'some':
            # No proper plural subset exists for a kind with fewer than three
            # members. Such a kind therefore supplies no answer to this form.
            count = present.sum()
            number = torch.where(count >= 3, (count // 2).clamp_min(2), 0)
            ranked = values.amax(-1).argsort(descending=True, stable=True)
            keep = torch.empty_like(present).scatter(0, ranked, torch.arange(len(ranked), device=ranked.device) < number)
            values = values * keep[:, None]
        return ConceptSet(source.ids, values)
    if name in CONTENT:
        return source
    raise ValueError(f'{name} has no extension contract')


def generate(operator, parent, operands, context=None):
    """Return each operand's part of the parent's already composed extension."""
    context = Context() if context is None else context
    name = context.name or operator.rule_name
    if name in DERIVED_RELATIONS:
        # The compose-only rule retains the two actual STM children.
        return tuple(operands)
    if name in MEREOLOGICAL:
        converse = 'whole' if name == 'part' else 'part'
        return parent, restrict(context.owner, operands[1], parent, converse)
    if name == 'not':
        return (ConceptSet(parent.ids, parent.values.flip(-1)),)
    if name in ('non', 'null'):
        return tuple(operand.withheld() for operand in operands)
    if name in CONTENT:
        content = content_index(operator, operands, context)
        return tuple(parent if i == content
                     else operand.withheld() for i, operand in enumerate(operands))
    if name in NARROW | JOIN | DETERMINERS:
        return tuple(ConceptSet(parent.ids, torch.minimum(parent.values, operand.aligned(parent.ids)))
                     for operand in operands)
    raise ValueError(f'{name} has no inverse extension contract')


@dataclass(frozen=True)
class Node:
    field: ConceptSet
    children: tuple = ()
    operator: object = None
    context: Context = Context()
    reference: tuple | None = None
    attention: torch.Tensor | None = None

    @property
    def negated(self):
        if len(self.children) == 1 and self.context.name in TRUTH_ACTION:
            return self.children[0].negated ^ (self.context.name in ('not', 'is_not'))
        return False

    @property
    def state(self):
        from FieldLogic import node_state
        if len(self.children) == 1 and self.context.name in TRUTH_ACTION:
            source = self.children[0].state
            attention = source[..., 2:]
            if self.context.name in ('not', 'is_not'):
                attention = attention.flip(-1)
            return node_state(source[..., :2], attention if self.attention is None else self.attention)
        return node_state(self.field.values, self.attention)

    def __post_init__(self):
        # Explicit readouts retain their source node and read its OA/FA once.
        # The field-only compose interface has no attention provenance of its own.
        name = self.context.name
        if name in ('is', 'is_not', 'measure_rel', 'measure_lp', 'collapse'):
            if len(self.children) != 1:
                raise ValueError('a state readout requires one defined source node')
            from FieldLogic import scoped_truth
            source = self.children[0]
            action = source.field.ids.new_full(source.field.ids.shape, TRUTH_ACTION[name])
            values = scoped_truth(source.field.values, action, source.state, beta=1-2*source.negated)
            object.__setattr__(self, 'field', ConceptSet(source.field.ids, values, source.field.missing))

    def logic_lanes(self, *, mode='not-both', beta=1.):
        from FieldLogic import logic_lanes
        return logic_lanes(self.state, mode=mode, beta=(1-2*self.negated)*beta)

    def speaker_alignment(self, attention=None):
        from FieldLogic import speaker_alignment
        return speaker_alignment(self.state, attention)

    def operand(self, path):
        """Read an operand only under the same declared operators."""
        current, value = self, self.field
        for name, position in path:
            if current.context.name != name or position >= len(current.children):
                return None
            values = current.operator.generate_extend(value,
                *(child.field for child in current.children), context=current.context)
            current, value = current.children[position], values[position]
        return value

    def open_paths(self, prefix=()):
        if self.context.open:
            return (prefix,)
        return tuple(path for i, child in enumerate(self.children)
                     for path in child.open_paths((*prefix, (self.context.name, i))))


def as_field(sets, *, where, when):
    from Understanding import ConceptualField
    ids = torch.cat([value.ids for value in sets])
    if ids.numel() > 1:
        ids, _ = _coordinates(ids)
    evidence = torch.stack([value.aligned(ids) for value in sets], 1)[:, :, None]
    # A set has one extent. The realization's separate extents still locate
    # words in the generated surface; these bounds describe the whole idea.
    def extent(bounds):
        valid = bounds[..., 1] > bounds[..., 0]
        maximum = (torch.finfo(bounds.dtype) if bounds.is_floating_point() else torch.iinfo(bounds.dtype)).max
        lo = bounds[..., 0].masked_fill(~valid, maximum).amin(1)
        hi = bounds[..., 1].amax(1)
        return torch.stack((torch.where(valid.any(1),lo,0),hi),-1)[:,None]
    return ConceptualField(ids, evidence, extent(where), extent(when), None)


def joined(forest, empty):
    return combine(tuple(node.field for node in forest), 'union') if forest else empty


def held_context(owner, rule, reference=None, *, open=False, stream=0):
    """Determiners use the identity already selected by compose, if MTM holds it."""
    name = getattr(rule, 'surface_name', None) or rule.method_name
    identity, trust = None, 0.
    if name in ('definite', 'definite_unary') and reference is not None:
        mtm = owner.mtm
        entries = [entry for entry in mtm.entries.values() if not entry.pending
                   and (reference in entry.occurrences or reference in
                        (('sym',entry.symbol),('sym',entry.native))) ]
        if entries:
            entry = max(entries, key=lambda value: value.when)
            symbol = entry.symbol if entry.symbol is not None else entry.native
            identity = ('sym',symbol) if symbol is not None else reference
            trust = tuple(max((reading[2+lane] for reading in entry.readings),default=0.) for lane in range(2))
    semantic = getattr(rule, 'semantic_operand', None)
    content = semantic if semantic is not None else max(0, getattr(rule, 'head_role', 0)-1)
    return Context(owner, name, content, identity, trust, open, stream=stream)


def reading(model, program, field, row, positions, *, install=True, evaluation=None):
    """Extend the pinned STM tree once in its actual compose order."""
    owner, language = model._concept_owner(), model.attention.control
    ids = field.concept_ids if field.concept_ids.ndim == 1 else field.concept_ids[:,row]
    valid = ids >= 0
    if _resident():
        values = field.evidence[:, row].masked_fill(~valid[:, None, None], 0.)
    else:
        ids = ids[valid]
        values = field.evidence[valid,row]
    # Leaves read the observed field in fixation order. Keep its addresses
    # on the device across the entire grammatical traversal.
    # Native leaf numbers index the parse's own fixation order. The
    # lexical mask can omit a position that supplied a concept to STM.
    addresses = getattr(program, 'parse_words', None)
    positions = torch.as_tensor(positions if addresses is None else addresses,
                                dtype=torch.long, device=values.device)
    leaf_values = values[:, positions[:len(program.concept_ids)]]
    if program.interpret_forced and len(program.concept_ids):
        ids, leaf_values = _interpreted_values(owner, ids, leaf_values, row)
    stack = []
    from ParseForest import native, visits
    parse = native(program)
    nodes = {}
    dispatch = language._tree_layer(2)
    for at, (kind, local, word) in visits(program):
        if kind < 0:
            break
        if kind == 0:
            reference = (int(program.concept_ids[word]) if evaluation is None else evaluation.leaf(word))
            source = ConceptSet(ids, leaf_values[:, word])
            if program.interpret_forced:
                source = stored(owner, source)
            node=Node(source,reference=('sym',reference) if reference > 0 else None)
            stack.append(node)
            nodes[at] = node
            if evaluation is not None:
                evaluation.completed(at, node)
            continue
        if kind == 3:
            # A transposition rewires the STM pair; it is not an application
            # node in that pair's kept tree (SentenceStrata.Tree.forest).
            stack[-2:] = reversed(stack[-2:])
            if evaluation is not None:
                evaluation.transpose()
                evaluation.completed(at)
            continue
        rules = language._compose_binary_rules if kind == 1 else language._compose_unary_rules
        rule = rules[local]
        arity = 2 if kind == 1 and rule.method_name != 'bind' else 1
        offset = max(0,word) if kind == 2 and parse is None else 0
        if parse is None:
            if offset:
                stack.append(stack.pop(-1-offset))
            children = tuple(stack[-arity:]); del stack[-arity:]
        else:
            children = tuple(nodes[child] for child in parse.operands[at])
        wrapped = (dispatch.ops if kind == 1 else dispatch.unary_ops)[local]
        operator = getattr(wrapped,'gl',wrapped)
        reference = None
        if evaluation is not None:
            selected = evaluation.operation(at, kind, local, word, rule, operator)
            if selected not in (-1, 0):
                reference = owner._closed_clause_store().semantic_reference(selected)
        context = held_context(owner,rule,reference,stream=row)
        value = operator.compose_extend(*(child.field for child in children),context=context)
        node=Node(value,children,operator,context,reference)
        nodes[at] = node
        stack.append(node)
        if evaluation is not None:
            evaluation.completed(at, node)
        if offset:
            stack.insert(len(stack)-1-offset,stack.pop())
    roots = tuple(stack) if parse is None else tuple(nodes[root] for root in parse.roots)
    if evaluation is not None:
        # A partial forest can be wider than the three-slot clause buffer.
        # Check before Evaluation.finish writes any of its slots.
        if len(roots) not in (1, 3):
            from ClauseJournal import IncompleteClause
            raise IncompleteClause('a completed field must have one or three slots')
        evaluation.finish(roots=roots)
    return roots


def with_extensions(clause, roots=None):
    """Carry each kept constituent's operated field to its ordinary close."""
    from dataclasses import replace
    if clause is None:
        return None
    extension=getattr(clause.composition,'extension',()) if roots is None else roots
    return replace(clause,meaning=clause.meaning.annotated(extension=extension),
        children=tuple(with_extensions(child) for child in clause.children),
        companions=tuple(with_extensions(child) for child in clause.companions))


def understand(model, record, programs, *, trust=1.):
    from Comprehension import Evaluation, close_controls
    from ClauseJournal import IncompleteClause
    forest, meanings = [], []
    controls = close_controls(programs)
    for row, program in enumerate(programs):
        if program is None:
            forest.append(()); meanings.append(None)
            continue
        evaluation = Evaluation(model, program, row, trust=trust, control=controls[row])
        try:
            positions = (model._sentence_leaf_positions(record, row)
                         if getattr(program, 'parse_words', None) is None else None)
            roots = reading(model, program, record.open_field, row, positions, evaluation=evaluation)
        except IncompleteClause:
            # A novice pump can stop with independent pushes. Preserve
            # the partial program for credit, without publishing a relation.
            roots = ()
        forest.append(roots)
        meanings.append(evaluation.result)
    forest = tuple(forest)
    empty = ConceptSet(record.open_field.concept_ids.new_empty(0), record.open_field.evidence.new_empty(0,2))
    sets = [joined(roots,empty) for roots in forest]
    space = getattr(model, 'inputSpace', None)
    scenes = space._scenes if getattr(space, '_imaged', False) else None
    if scenes is not None:
        # What a row perceives of its image is understood as it was read
        # where no words closed a tree over it (Alec, 2026-12-27).
        from ImagePercepts import perceived
        sets = [perceived(model, record.open_field, row)
                if not forest[row] and row < len(scenes) and scenes[row] is not None else value
                for row, value in enumerate(sets)]
    field = as_field(tuple(sets),
                     where=record.open_field.where,when=record.open_field.when)
    return forest,field,tuple(meanings)


def generated(model, actions, counts, depths, leaf_field, references, *, lexical_field=None):
    """Read the tree of this generate walk, never a compose tree or new walk."""
    owner, language = model._concept_owner(), model.attention.control
    rules = (*language._generate_binary_rules,*language._generate_unary_rules)
    ops = (*language._generate_binary_ops,*language._generate_unary_ops)
    binary, stop = len(language._generate_binary_ops), len(ops)
    extended = stored_field(owner, leaf_field)
    forests, sets = [], []
    for b, row in enumerate(actions.tolist()):
        roots = [dict() for _ in range(int(depths[b]))]
        stack, nodes = list(roots), []
        emitted = 0
        ids = leaf_field.concept_ids
        empty = ConceptSet(ids.new_empty(0),leaf_field.evidence.new_empty(0,2))
        for choice in row:
            if choice < 0:
                break
            current = stack.pop()
            nodes.append(current)
            if choice == stop:
                position = int(counts[b])-1-emitted; emitted += 1
                if not 0 <= position < leaf_field.evidence.shape[2]:
                    current['node'] = Node(empty)
                    continue
                reference = references[b][position] if references else None
                from OutputOccurrences import object_identity
                identity = object_identity(owner,reference) if reference is not None else None
                if reference is None:
                    source = ConceptSet(extended.concept_ids, extended.evidence[:, b, position])
                else:
                    matched = ids == identity if identity is not None else ids < 0
                    # The naming walk carries the object's point through
                    # interpret. Its terminal supplies the identified word
                    # to that operator with the evidence of the emission.
                    field = (lexical_field if lexical_field is not None and current.get('named')
                             else leaf_field)
                    source = stored(owner, ConceptSet(ids[matched], field.evidence[matched,b,position]))
                current['node'] = Node(source,reference=reference)
            else:
                arity = 2 if choice < binary else 1
                children = [dict(named=choice == getattr(language, 'name_action', None)) for _ in range(arity)]
                current.update(choice=choice,children=children)
                stack.extend(children)
        for node in reversed(nodes):
            if 'node' in node:
                continue
            children = tuple(child.get('node',Node(empty)) for child in node['children'])
            choice = node['choice']; operator = getattr(ops[choice],'gl',ops[choice])
            context = held_context(owner,rules[choice],stream=b)
            value = operator.compose_extend(*(child.field for child in children),context=context)
            node['node'] = Node(value,children,operator,context)
        forest = tuple(root.get('node',Node(empty)) for root in roots)
        forests.append(forest); sets.append(joined(forest,empty))
    return tuple(forests), as_field(sets,where=leaf_field.where,when=leaf_field.when)
