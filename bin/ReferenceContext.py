"""Bounded reference choices carried by the predictor's existing context.

This module has no memory reader or identity table. A caller may supply only
live constituents and frames already admitted to the predictor's situation.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class SituationAddress:
    """STM retains an occurrence address; its current region lives in LTM."""
    occurrence: tuple
    symbols: tuple = ()
    activations: tuple = ()

    def detached(self):
        return self

    def read(self, store):
        index = None if store is None else store.location(self.occurrence)
        return None if index is None else replace(SituationFrame.from_store(store, index),
            symbol_ids=self.symbols, activations=self.activations)


@dataclass(frozen=True)
class SituationFrame:
    depth: int
    roles: torch.Tensor
    occupied: object
    row_id: int
    point: object
    order: int = 1
    time: object = None
    symbol_ids: tuple = ()
    activations: tuple = ()
    occurrence: tuple | None = None

    def __iter__(self):
        # The working envelope has one occupied entry vector.
        return iter((self.depth, self.roles, self.occupied))

    def detached(self):
        return replace(self, roles=self.roles.detach().clone(),
                       point=None if self.point is None else self.point.detach().clone(),
                       time=None if self.time is None else self.time.detach().clone())

    @classmethod
    def from_store(cls, store, index):
        """Read the situation without inspecting activity or evidence."""
        if not isinstance(index, int) or not hasattr(store, 'order_of_row'):
            return cls.from_row(store.row(index))
        return cls.from_row(dict(meaning=store.meaning_of(index), row_id=store.row_name(index),
                                 point=store.slots[index], order=store.order_of_row(index),
                                 time=store.entry_time(index).clone(), occurrence=store.occurrence_of(index)))

    @classmethod
    def from_row(cls, row):
        meaning = row['meaning']
        if meaning is None or row.get('row_id', -1) == -1:
            return None
        # Pending question bindings can change the working meaning's kind.
        # Its retained idea still supplies the context point.
        point = row.get('point', row.get('head_point'))
        roles = torch.zeros_like(meaning.roles)
        occupied = torch.zeros_like(meaning.role_mask)
        if point is not None:
            roles[0] = point; occupied[0] = True
        return cls(int(point is not None), roles.detach(),
                   occupied, row['row_id'], None if point is None else point.detach().clone(),
                   order=int(row.get('order', -1)), time=row.get('time'), occurrence=row.get('occurrence'))


class OrderReference(NamedTuple):
    """A staged native reference and its existing alternative-timeline flag."""
    identity: object
    timeline: object = False


def denoted_order(rule, operand_orders, operand_ids, alloc):
    """Read the order of what the composition denotes, preserving unknown.

    Tensor orders are derived from the staged inventory rows.
    Scalar leaves can read the allocator directly. An unknown (-1) is not
    coerced to an event: joins and lowering retain that lack of a witness.
    """
    orders = tuple(operand_orders)
    identities = tuple(operand_ids or ())
    if rule is None:
        identity = identities[0]
        identity = identity.identity if isinstance(identity, OrderReference) else identity
        return alloc.order_of(identity)
    if alloc is not None and identities:
        operands = list(orders)
        for index, pointer in enumerate(identities[:len(orders)]):
            identity = pointer.identity if isinstance(pointer, OrderReference) else pointer
            if isinstance(identity, int) and identity > 0:
                seated = alloc.seated_order(identity)
                if seated is not None:
                    operands[index] = seated
        orders = tuple(operands)
    name = getattr(rule, 'method_name', None) or getattr(rule, 'rule_name', None)
    relation = getattr(rule, 'relation_kind', None)
    head = int(getattr(rule, 'head_role', 0) or 0)
    contract = getattr(rule, 'order_contract', None)
    if contract is not None and len(orders) == contract.arity:
        blocks = alloc._order_caps() if hasattr(alloc, '_order_caps') else None
        return contract.result(orders, None if blocks is None else len(blocks))
    delta = int(getattr(rule, 'order_delta', 0) or 0)
    if delta:
        order = orders[0]
        if torch.is_tensor(order):
            return torch.where(order >= max(0, -delta), order + delta, -1)
        return order + delta if order >= max(0, -delta) else -1

    def determiner_order(order):
        if torch.is_tensor(order):
            return torch.where(order >= 2, (order-1).clamp_min(0), order)
        return max(0, order-1) if order >= 2 else order

    if name == 'bind':
        # The off-stack identity is the second operand. The dummy retains
        # the mention's own captured order, with no invented individual.
        if len(orders) > 1:
            return orders[1]
        if len(identities) > 1 and alloc is not None:
            identity = identities[1]
            identity = identity.identity if isinstance(identity, OrderReference) else identity
            if isinstance(identity, int) and identity not in (-1, 0):
                return alloc.order_of(identity)
        return orders[0]
    if name == 'sign':
        return torch.zeros_like(orders[0]) if torch.is_tensor(orders[0]) else 0
    if relation == 'equal' or name in ('equal', 'isEqual'):
        return orders[0]
    if relation in ('part', 'whole', 'kind') or name in ('part', 'whole', 'kind', 'assertPart', 'isPart'):
        return orders[0 if relation == 'whole' or name == 'whole' else -1]
    if getattr(rule, 'determiner_mode', None) is not None or name in ('lower', 'lower_unary', 'definite_unary'):
        return determiner_order(orders[head-1 if head and head <= len(orders) else -1])
    if len(orders) == 1:
        return orders[0]
    if getattr(rule, 'clause_form', None) == 'S' or name == 'change':
        # Applying the predicate consumes arity. Only an explicit
        # grammar operation changes the subject's abstraction order.
        return orders[0]
    if getattr(rule, 'clause_form', None) == 'VP' or name == 'verb':
        return orders[0]
    if head and name not in ('sum', 'intersection', 'union', 'conjunction', 'disjunction', 'product'):
        return orders[head-1]
    if torch.is_tensor(orders[0]):
        values = torch.stack(orders, -1)
        return torch.where((values >= 0).all(-1), values.amax(-1), -1)
    return max(orders) if min(orders) >= 0 else -1


def menu_orders(rules, operands, identities=()):
    """Evaluate each distinct order expression once for this operand slab."""
    from OrderContract import Contract
    cache = {}
    result = []
    for rule in rules:
        contract = getattr(rule, 'order_contract', None)
        if type(contract) is Contract and contract.arity == len(operands):
            key = (contract.variables, contract.source, contract.delta)
            if key not in cache:
                cache[key] = contract.result(operands)
            result.append(cache[key])
        else:
            result.append(denoted_order(rule, operands, identities, None))
    return result


def composition_orders(orders, denotations, binary_rules, unary_rules, *, references=None,
                       bank=None, chunks=None):
    """Stage the orders of the compose menu from its typed operands.

    This is the same denoted-order read used for the kept result. References
    supply native orders for interpretation and for a bind's referent.
    """
    B, N = orders.shape
    binary_ops = range(len(binary_rules)) if references is None else references['binary_ops']
    unary_ops = range(len(unary_rules)) if references is None else references['unary_ops']
    ids = torch.stack([ref.identity for ref in denotations], -1)
    timelines = torch.stack([ref.timeline for ref in denotations], -1)
    binary_ids = (OrderReference(ids[:, :-1], timelines[:, :-1]),
                  OrderReference(ids[:, 1:], timelines[:, 1:]))
    binary = []
    pair_orders = menu_orders(binary_rules, (orders[:, :-1], orders[:, 1:]), binary_ids)
    if references is not None:
        newest = ((orders >= 0).sum(-1)-1).clamp_min(0)
        mention = orders.gather(1, newest[:, None])
    bound = {} if references is None else {
        variant: seat for seat, variant in enumerate(
            variant for variant, index in enumerate(binary_ops)
            if getattr(binary_rules[index], 'method_name', None) == 'bind')}
    if bound:
        # A referent's order is its menu column's (the discourse, else a
        # named node of the tree: STMChunks.bind_menu).
        at = torch.tensor(tuple(bound), device=orders.device)
        chunk = references['binary_choices'][..., 1].index_select(2, at)
        referents = torch.where(chunk >= 0, references['binary_requested_orders'][..., 1].index_select(2, at),
                                mention[..., None]).unbind(-1)
    for variant, index in enumerate(binary_ops):
        binary.append(referents[bound[variant]] if variant in bound else pair_orders[index])
    unary = []
    single_orders = menu_orders(unary_rules, (orders,))
    interpreted = () if references is None else tuple(
        variant for variant, index in enumerate(unary_ops) if unary_rules[index].method_name == 'interpret')
    if interpreted:
        # One read of the bank serves every variant that interprets.
        identity = references['unary_refs'][..., 0].index_select(2, torch.tensor(interpreted, device=orders.device))
        native = torch.full_like(identity, -1)
        if bank.denoted_orders is not None and bank.ids.shape[1]:
            native = torch.where(bank.ids[:, None, None] == identity[..., None],
                                 bank.denoted_orders[:, None, None], -1).amax(-1)
        if bank.types is not None:
            native = torch.maximum(native, torch.where(
                bank.types.identities[:, None, None] == identity[..., None, None],
                bank.types.orders[:, None, None], -1).flatten(3).amax(-1))
        own = torch.stack([single_orders[unary_ops[variant]] for variant in interpreted], -1)
        native = dict(zip(interpreted, torch.where(native >= 0, native, own).unbind(-1), strict=True))
    for variant, index in enumerate(unary_ops):
        unary.append(native[variant] if variant in interpreted else single_orders[index])
    return torch.cat((
        torch.stack(binary, -1).flatten(1) if binary else orders.new_empty(B, 0),
        torch.stack(unary, -1).flatten(1) if unary else orders.new_empty(B, 0),
        orders.new_full((B, 1), -1)), -1)


def operation_modes(rule):
    """Temporary reference behaviour belongs to operations, never role names."""
    modes = dict(getattr(rule, 'reference_modes', ()))
    determiner = getattr(rule, 'determiner_mode', None)
    if determiner is not None:
        modes['argin' + str(rule.head_role)] = determiner
    return modes


def reference_requests(language, actions, *, leaf_orders=None, operation_refs=None):
    """Resolve a selected role at its head; the enclosing scope owns its kind.

    A kept numerical journal optionally adds the selected native reference
    to each request. No identity is inferred from a word or its coordinates.
    """
    from ReadingIndex import ReadingIndex
    from ParseForest import native
    index = native(actions)
    if index is None:
        index = actions if isinstance(actions, ReadingIndex) else getattr(actions, 'action_index', None)
    if index is None:
        values = actions if torch.is_tensor(actions) else actions.actions
        index = ReadingIndex(values, None, language, padded=True)
    catalogs = {1: language._compose_binary_rules, 2: language._compose_unary_rules}
    rules = [(at, catalogs[kind][local]) for at, (kind, local, _) in enumerate(index.steps)
             if kind in catalogs]
    if not any(getattr(rule, 'reference_roles', ()) for _, rule in rules):
        return {}

    # The retained operands already encode transpositions, deep unary steps and
    # off-stack binds. Read each head at its existing action address.
    stamps = None if leaf_orders is None else leaf_orders.tolist()
    references = None if operation_refs is None else operation_refs.tolist()
    heads = {at: ((word,), -1 if stamps is None else stamps[word]) for word, at in index.word_actions.items()}
    requests = {}
    for at, rule in rules:
        operands = [heads[child] for child in index.operands[at]]
        for role in getattr(rule, 'reference_roles', ()):
            arg = int(role[5:]) - 1
            leaves, stamp = operands[arg]
            request = binding_spec(rule, role, stamp)
            if references is not None:
                request = (*request, references[at][arg])
            for leaf in leaves:
                requests[leaf] = request
        head = getattr(rule, 'head_role', 0)
        leaves = operands[head - 1][0] if head else tuple(leaf for words, _ in operands for leaf in words)
        heads[at] = leaves, denoted_order(rule, tuple(stamp for _, stamp in operands), (), None)
    return requests


class ReferenceTypes(NamedTuple):
    """Existing dictionary interpretations of the current sentence's words."""
    sources: torch.Tensor
    rows: torch.Tensor
    identities: torch.Tensor
    values: torch.Tensor
    ends: torch.Tensor | None = None

    @property
    def orders(self):
        # Legacy compact dictionaries supply an axis of order labels.
        if self.ends is None:
            return self.rows.expand_as(self.identities)
        return inventory_orders(self.rows, self.ends)


def inventory_orders(rows, ends):
    """Read the containing half-open order block. Empty blocks own no rows."""
    indices = torch.searchsorted(ends, rows.contiguous(), right=True)
    return torch.where((rows >= 0) & (indices < ends.numel()), indices, -1)


def inventory_ends(owner, like):
    return like.new_tensor(owner._order_caps(), dtype=torch.long).cumsum(0)


class ReferenceBank(NamedTuple):
    ids: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor
    relations: torch.Tensor
    query: torch.Tensor
    predicted: torch.Tensor
    types: object = None
    cases: object = None
    column_ids: object = None
    interpreter: object = None
    associations: object = None
    orders: object = None
    close_references: bool = False
    lexical_capacity: int = 0
    literal_ids: object = None
    exclusions: object = None
    interpret_forced: bool | None = None
    concept_rows: torch.Tensor | None = None
    ends: torch.Tensor | None = None

    @property
    def denoted_orders(self):
        if self.concept_rows is None:
            return self.orders
        native = inventory_orders(self.concept_rows, self.ends)
        return torch.where(self.concept_rows >= 0, native, self.orders)

    @property
    def forces_interpretation(self):
        if self.interpret_forced is not None:
            return self.interpret_forced
        return self.close_references and getattr(self.interpreter, 'mandatory', True)

    def detached(self):
        """Freeze the rebuilt situation, retaining its API."""
        def freeze(value):
            if torch.is_tensor(value):
                return value.detach().clone()
            if isinstance(value, tuple) and hasattr(value, '_fields'):
                return type(value)(*(freeze(item) for item in value))
            if isinstance(value, tuple):
                return tuple(freeze(item) for item in value)
            # The interpreter is an operation owner, not a captured value.
            return value
        return freeze(self)


def binding_spec(rule, role, stamp, *, implicit=False):
    """The grammatical operand's reference contract, independent of its word."""
    requested = role in getattr(rule, 'reference_roles', ())
    mode = operation_modes(rule).get(role)
    if implicit and not requested:
        clause = getattr(rule, 'clause_form', None)
        relation = getattr(rule, 'relation_kind', None)
        if ((clause == 'S' and role == 'argin1') or
                (clause == 'VP' and role == 'argin2') or
                (relation in ('part', 'whole', 'equal') and role in ('argin1', 'argin2'))):
            requested = True
    # This contract selects the operand's denotation, not its enclosing
    # predication. Only a determiner selects a member of a higher kind.
    return (denoted_order(rule, (stamp,), (), None) if requested else None), mode


def resolve_highest(value, identity, types, *, witness=False):
    """Interpret the highest defined object of each word in the staged slab."""
    if types is None:
        return (value, identity, torch.zeros_like(identity, dtype=torch.bool)) if witness else (value, identity)
    source = identity[:, :, None] == types.sources[:, None, :]
    associated = (identity[:, :, None, None] == types.identities[:, None]).any(-1)
    matching = (source | associated)[..., None] & (identity > 0)[:, :, None, None]
    matching = matching & (types.identities[:, None] > 0)
    highest = torch.where(matching, types.orders[:, None], -1).amax((-2, -1))
    return resolve_order(value, identity, highest, types, witness=witness)


def resolve_order(value, identity, order, types, *, witness=False):
    """Select an existing grammar-requested type before its numerical use.

    A newly requested singleton keeps its source point during the trial;
    the winning closing admits its identity. This read never allocates.
    """
    if types is None:
        return (value, identity, torch.zeros_like(identity, dtype=torch.bool)) if witness else (value, identity)
    batch, positions, width = value.shape
    words, orders = types.identities.shape[1:]
    source = identity[:, :, None] == types.sources[:, None, :]
    associated = (identity[:, :, None, None] == types.identities[:, None]).any(-1)
    matching = ((source | associated) & (identity > 0)[:, :, None])[:, :, :, None]
    # Unknown requests remain -1 and cannot select a typed concept at 0.
    requested = torch.as_tensor(order, device=value.device).expand(batch, positions)
    matching = matching & (requested >= 0)[:, :, None, None]
    matching = matching & (types.orders[:, None] == requested[:, :, None, None])
    matching = matching & (types.identities[:, None] > 0)
    matching = matching.reshape(batch, positions, words * orders)
    found = matching.any(-1)
    selected = matching.to(torch.long).argmax(-1)
    ids = types.identities.reshape(batch, 1, -1).expand(batch, positions, -1)
    ids = ids.gather(2, selected[:, :, None]).squeeze(2)
    points = types.values.reshape(batch, 1, words * orders, width)
    points = points.expand(batch, positions, -1, width).gather(
        2, selected[:, :, None, None].expand(batch, positions, 1, width)).squeeze(2)
    # The existing identity already has its live activation and modifiers.
    changed = found & (ids != identity)
    result = (torch.where(changed[:, :, None], points, value),
              torch.where(found, ids, identity))
    return (*result, changed) if witness else result


def resolve_operand(value, identity, position, *, mode, bank, live, active, order=None, forced_reference=None,
                    local=None):
    """Numerical adapter for explicit, already bounded reading fixtures.

    Production resolves order-one references through ReferenceClose. This
    adapter retains the numerical fixture contract, with residual evidence
    instead of a cosine rule; it has no mode-dependent prediction mask or
    positional candidate filter.
    """
    live_values, live_ids, live_orders, live_relations, live_positions = live[:5]
    live_local = live[5] if len(live) > 5 else torch.zeros_like(live_ids, dtype=torch.bool)
    local = torch.zeros_like(identity, dtype=torch.bool) if local is None else local
    B, P, D = value.shape
    requested = (torch.full_like(identity, -1) if order is None else
                 torch.as_tensor(order, device=identity.device).expand_as(identity))
    C = bank.ids.shape[1]
    K = live_ids.shape[1]
    if mode == 'mint':
        # Admission belongs to the kept closing. A trial names no durable row.
        return value, torch.full_like(identity, -1), torch.zeros_like(active), torch.ones_like(active)
    own_valid = ((identity != -1) & (identity != 0)) & ~local & (mode not in ('pronoun', 'bind'))
    if bank.denoted_orders is not None:
        own_known = ((identity[:, :, None] == bank.ids[:, None])
                     & (bank.denoted_orders[:, None] >= 0))
        own_valid &= (~own_known.any(-1) |
                      (own_known & (bank.denoted_orders[:, None] == requested[:, :, None])).any(-1))
    held = bank.valid
    earlier = live_ids[:, None, :] != identity[:, :, None]
    earlier &= ((live_ids[:, None, :] != -1) & (live_ids[:, None, :] != 0))
    earlier &= live_orders[:, None, :] == requested[:, :, None]
    earlier &= ~live_local[:, None, :]
    ids = torch.cat((identity[:, :, None], bank.ids[:, None].expand(B, P, C),
                     live_ids[:, None].expand(B, P, K)), -1)
    values = torch.cat((value[:, :, None], bank.values[:, None].expand(B, P, C, D),
                        live_values[:, None].expand(B, P, K, D)), -2)
    held = held[:, None].expand(B, P, C)
    if bank.denoted_orders is not None:
        held = held & ((bank.denoted_orders[:, None] < 0) | (bank.denoted_orders[:, None] == requested[:, :, None]))
    valid = torch.cat((own_valid[:, :, None], held, earlier), -1)
    relations = torch.cat((torch.zeros_like(own_valid[:, :, None]),
                          bank.relations[:, None].expand(B, P, C),
                          live_relations[:, None].expand(B, P, K)), -1)
    # The first occurrence of an address owns its candidate mass.
    size = ids.shape[-1]
    preceding = torch.arange(size, device=ids.device)[
        None, :] < torch.arange(size, device=ids.device)[:, None]
    duplicate = ((ids[..., :, None] == ids[..., None, :]) & preceding & valid[..., None, :]).any(-1)
    valid = valid & ~duplicate
    available = valid.any(-1)
    # An unavailable proposal receives a harmless local value but is masked
    # out of the operation chooser. Keep the softmax finite for all rows.
    safe_valid = valid | (~available[:, :, None] & (torch.arange(size, device=ids.device) == 0))
    query = torch.where(bank.predicted[:, None, None], bank.query[:, None, :], value)
    residual = (values - query[:, :, None, :]).square().sum(-1)
    logits = (-residual / query.square().sum(-1, keepdim=True).clamp_min(1e-8)).masked_fill(~safe_valid, -torch.inf)
    probabilities = logits.softmax(-1)
    selected = probabilities.argmax(-1)
    if forced_reference is not None:
        forced = torch.as_tensor(forced_reference, device=ids.device)
        permitted = valid & (ids == forced[..., None])
        if not torch.compiler.is_compiling() and not bool(permitted.any(-1).all()):
            raise ValueError('forced identity is outside the bounded candidate set')
        torch._assert_async(permitted.any(-1).all(),
                            'forced identity is outside the bounded candidate set')
        selected = permitted.to(torch.long).argmax(-1)
    point = values.gather(2, selected[:, :, None, None].expand(B, P, 1, D)).squeeze(2)
    probability = probabilities.gather(2, selected[:, :, None]).squeeze(2)
    resolved = point * (1 + (probability-probability.detach()))[:, :, None]
    refs = ids.gather(2, selected[:, :, None]).squeeze(2)
    relative = relations.gather(2, selected[:, :, None]).squeeze(2)
    used = active & available
    return (torch.where(used[:, :, None], resolved, value),
            torch.where(used, refs, identity), relative & used, available | ~active)


class BindContent(NamedTuple):
    value: torch.Tensor
    order: torch.Tensor
    single: torch.Tensor
    object_id: torch.Tensor
    found: torch.Tensor
    held: torch.Tensor


def bind_content(mention, order, *, word_source, inputs, interpreter, chunks, physical):
    """Value a shifted word's staged object without changing its operand.

    A composed node is a phrase, even if it has only one leaf. Its word-tree
    value stays the menu's content. This read writes neither STM nor MTM.
    """
    from Memory import STMChunks
    from PrependedSymbols import word_view
    single = torch.zeros_like(order, dtype=torch.bool) if word_source is None else word_source < 0
    object_id = torch.full_like(order, -1)
    found = held = torch.zeros_like(single)
    point, native_order = torch.zeros_like(mention), torch.full_like(order, -1)
    ids, rows, orders = (word_view(inputs, name) for name in
                         ('object_ids', 'object_rows', 'object_orders'))
    atoms = getattr(inputs, '_ar_word_object_atoms', None)
    if word_source is not None and interpreter is not None and all(
            torch.is_tensor(value) for value in (ids, rows, orders, atoms)) and ids.shape[1]:
        word = -word_source-1
        at = word.clamp(0, ids.shape[1]-1)
        object_id = ids.gather(1, at)
        found = single & (word < ids.shape[1]) & (rows.gather(1, at) >= 0) & (object_id >= 0)
        native_order = orders.gather(1, at)
        code = atoms.gather(1, at[..., None].expand(*at.shape, atoms.shape[-1]))
        physical = physical.clamp_min(0)
        presence = STMChunks.gather(chunks[STMChunks.ACTIVATIONS], physical)
        evidence = STMChunks.gather(chunks[STMChunks.TRUTH], physical)
        point = interpreter.activate(code, presence, evidence=evidence)
        timeline = STMChunks.gather(chunks[STMChunks.TIMELINE], physical)
        source, held = STMChunks.identity_sources(chunks, object_id, timeline)
        held = held & found
        point = torch.where(held[..., None], STMChunks.gather(chunks[STMChunks.BUFFER], source), point)
    return BindContent(torch.where(single[..., None], torch.where(found[..., None], point, 0.), mention),
        torch.where(single, native_order, order), single, object_id, found, held)


def prepare_operands(window, identities, flags, positions, *, orders, rules, unary_rules,
                     bank, live, active, chunk_state=None, source=None, meaning_blocks=False,
                     signable=None, interpretable=None, symbolizable=None, word_sources=None, word_inputs=None,
                     word_interpreter=None):
    """Enumerate reference variants of each operation for one global softmax.

    A variant retains the grammar operation's index and learned scoring row.
    No local score, argmax, allocation or dictionary choice occurs here.
    """
    B, N, D = window.shape
    interpreter = getattr(bank, 'interpreter', None)
    forced = getattr(bank, 'forces_interpretation',
                     getattr(bank, 'close_references', False) and getattr(interpreter, 'mandatory', True))

    def offer(point, identity, relative, valid, found=None, resolved=None, order=None):
        # The witness accompanies the variant at its producer. It describes
        # a value read, not whether the resulting address differs afterwards.
        found_t = torch.zeros_like(valid) if found is None else found
        if resolved is None:
            resolved_t = torch.zeros_like(valid)
        elif torch.is_tensor(resolved) and resolved.device == valid.device:
            resolved_t = resolved.expand_as(valid)
        elif isinstance(resolved, bool):
            resolved_t = torch.full_like(valid, resolved)
        else:
            resolved_t = torch.as_tensor(resolved, device=valid.device).expand_as(valid)
        if order is None:
            order_t = torch.full_like(identity, -1)
        elif torch.is_tensor(order) and order.device == identity.device:
            order_t = order.expand_as(identity)
        elif isinstance(order, int):
            order_t = torch.full_like(identity, order)
        else:
            order_t = torch.as_tensor(order, device=identity.device).expand_as(identity)
        return (point, identity, relative, valid, found_t, resolved_t, order_t)

    def symbolic_options(value, ids, scope, pos, stamp, rule, role, valid):
        order, mode = binding_spec(rule, role, stamp, implicit=interpreter is not None)
        if int(getattr(rule, 'order_delta', 0) or 0) == -1:
            # Unary lower reads the word's existing object one block down.
            # Order one is an ordinary concept order here, not a request
            # for an occurrence to be bound at the closing.
            value, ids, used = resolve_order(value, ids, order, getattr(bank, 'types', None), witness=True)
            return [offer(value, ids, scope.bitwise_and(1) != 0, valid, resolved=used, order=order)]
        if chunk_state is not None and order is not None:
            # Determination supplies an object, never a reference alternative.
            # Explicit bind is the sole compose operation that chooses one.
            # Other orders still read their existing typed concept before
            # composition. A literal implicit operand keeps its own point.
            typed_value, typed_ids, used = resolve_order(value, ids, order, getattr(bank, 'types', None), witness=True)
            typed = order != 1
            if mode is None and bank.literal_ids is not None:
                typed = typed & ~torch.isin(ids, bank.literal_ids)
            value = torch.where(typed[..., None], typed_value, value)
            ids = torch.where(typed, typed_ids, ids)
            return [offer(value, ids, scope.bitwise_and(1) != 0, valid, resolved=used & typed, order=order)]
        if order is None:
            if interpreter is not None and bank.associations is not None and bank.associations.numel():
                from ClauseScope import ClauseScope
                # At a non-reference argument, disambiguate only the word's
                # already-admitted definitions in this bounded situation.
                # Do not manufacture the full bind/mint menu at every role.
                associated = ((ids[..., None, None] == bank.associations[:, 0]) &
                    (bank.ids[:, None, :, None] == bank.associations[:, 1])).any(-1)
                eligible = (scope.bitwise_and(ClauseScope.LOCAL | ClauseScope.DETERMINED) == 0)
                available = associated & bank.valid[:, None] & (eligible & valid)[..., None]
                count = min(bank.ids.shape[1], bank.lexical_capacity or bank.ids.shape[1])
                priority = available * torch.arange(bank.ids.shape[1], 0, -1, device=ids.device)
                selected = priority.topk(count, dim=-1).indices
                at = selected.flatten(1)
                columns = (bank.values.gather(1, at[..., None].expand(*at.shape, D)).unflatten(1, selected.shape[1:]),
                           bank.ids.gather(1, at).unflatten(1, selected.shape[1:]),
                           bank.relations.gather(1, at).unflatten(1, selected.shape[1:]),
                           available.gather(-1, selected))
                choices = [offer(*column, resolved=True) for column in zip(*(c.unbind(2) for c in columns))]
                choices.append(offer(value, ids, scope.bitwise_and(1) != 0, valid & ~available.any(-1)))
                return choices
            return [offer(value, ids, scope.bitwise_and(1) != 0, torch.ones_like(valid))]
        source_ids = ids
        typed_value, typed_ids, typed_used = resolve_order(value, ids, order, getattr(bank, 'types', None), witness=True)
        at_close = bank.close_references
        if at_close:
            value = torch.where((order == 1)[..., None], value, typed_value)
            ids = torch.where(order == 1, ids, typed_ids)
            typed_used = typed_used & (order != 1)
        else:
            value, ids = typed_value, typed_ids
        if mode in ('kind', 'generic'):
            return [offer(value, ids, scope.bitwise_and(1) != 0, torch.ones_like(valid), resolved=typed_used, order=order)]
        closing = None
        if at_close:
            # Compose selects the operation, not an individual. Its operands
            # retain their content until the completed predicate is visible.
            deferred = order == 1
            if mode is None and bank.associations is not None and bank.associations.numel():
                # An ambiguous WORD has no object at the requested order.
                # Its already-retained definitions are ordinary candidates,
                # even when their conceptual order differs from this use.
                # Deferring this case would carry the WORD itself through
                # the implicit reference, with no later binding request.
                defined = (source_ids[..., None] == bank.associations[:, 0]).any(-1)
                deferred = deferred & ~defined
            refs = (torch.full_like(ids, -1 if mode == 'mint' else 0)
                    if mode in ('mint', 'bind', 'pronoun') else ids)
            closing = (value, refs, scope.bitwise_and(1) != 0, valid & deferred)
            # Orders other than one retain their existing operation contracts.
            # Neither the field nor higher relations are individual columns.
            valid = valid & ~deferred
        # The operation offers references at the operand's actual order.
        # Only dictionary admission is specific to order-one individuals.
        binding = order >= 0
        if mode is None and bank.literal_ids is not None:
            # An admitted objectless marker is a literal symbol. An
            # implicit participant read cannot silently replace it with
            # an object. Explicit mint/bind operations keep their contracts.
            binding = binding & ~torch.isin(source_ids, bank.literal_ids)
        original_valid = valid
        def alternatives(options):
            # The first variant carries non-binding typed operands. Keep
            # the existing candidate menu and its learned scoring rows.
            point, ref, relative, available, found, used, requested = options[0]
            options[0] = (torch.where(binding[..., None], point, value),
                torch.where(binding, ref, ids),
                torch.where(binding, relative, scope.bitwise_and(1) != 0),
                available | (~binding & original_valid),
                found & binding, torch.where(binding, used, typed_used), requested)
            if closing is not None:
                # Reuse the first variant for deferred rows. Appending a
                # masked variant would change the unrelated field/higher-
                # order menu and its sampled departures.
                point, ref, relative, available, found, used, requested = options[0]
                options[0] = (torch.where(deferred[..., None], closing[0], point),
                    torch.where(deferred, closing[1], ref),
                    torch.where(deferred, closing[2], relative),
                    available | closing[3], found & ~deferred,
                    torch.where(deferred, typed_used, used), requested)
            return options
        valid = valid & binding
        if mode == 'mint' and interpreter is None:
            return alternatives([offer(value, torch.full_like(ids, -1), torch.zeros_like(valid), valid, resolved=typed_used, order=order)])
        inventory = getattr(bank, 'column_ids', None)
        if interpreter is None and inventory is not None and inventory.numel() == 0:
            # A binder with no referent leaves an open slot. The sentence
            # can still close; its closing will ask on this same reference.
            return alternatives([offer(value, torch.full_like(ids, -1), torch.zeros_like(valid), valid, resolved=typed_used, order=order)])
        from ClauseScope import ClauseScope
        P, C = value.shape[1], bank.ids.shape[1]
        live_values, live_ids, live_orders, live_relations, live_positions = live[:5]
        live_local = live[5] if len(live) > 5 else torch.zeros_like(live_ids, dtype=torch.bool)
        # A referent is an individual use, not a conceptual-order stamp.
        # LTM0 and live constituents retain their actual, unrestricted order.
        member = order == 1
        earlier = (live_positions[:, None] < pos[:, :, None]) & (
            member[:, :, None] | (live_orders[:, None] == order[:, :, None]))
        earlier = earlier & ~live_local[:, None]
        if inventory is not None:
            earlier = earlier & torch.isin(live_ids, inventory)[:, None]
        earlier = earlier & (live_ids[:, None] != -1) & (live_ids[:, None] != 0)
        own_inventory = bank.ids.flatten() if inventory is None else inventory
        own = torch.isin(ids, own_inventory) & (scope.bitwise_and(ClauseScope.LOCAL) == 0)
        # A lowering cannot reuse the higher-order source as its own
        # target. A changed association was selected at the requested order.
        own = own & (member | (stamp == order) | (ids != source_ids))
        # Only a native column can be its own candidate. A word's dictionary
        # type is never silently promoted to an individual.
        candidate_ids = torch.cat((ids[:, :, None], bank.ids.flip(1)[:, None].expand(B, P, C),
                                   live_ids[:, None].expand(B, P, -1)), -1)
        candidate_values = torch.cat((value[:, :, None], bank.values.flip(1)[:, None].expand(B, P, C, D),
                                      live_values[:, None].expand(B, P, -1, D)), -2)
        candidate_relations = torch.cat(((scope.bitwise_and(1) != 0)[:, :, None],
                                         bank.relations.flip(1)[:, None].expand(B, P, C),
                                         live_relations[:, None].expand(B, P, -1)), -1)
        held = bank.valid.flip(1)[:, None].expand(B, P, C)
        if bank.denoted_orders is not None:
            held_orders = bank.denoted_orders.flip(1)[:, None]
            held = held & (member[:, :, None] | (held_orders < 0) | (held_orders == order[:, :, None]))
        available = torch.cat((own[:, :, None], held, earlier), -1)
        size = candidate_ids.shape[-1]
        preceding = torch.arange(size, device=ids.device)[None] < torch.arange(size, device=ids.device)[:, None]
        duplicate = ((candidate_ids[..., :, None] == candidate_ids[..., None, :])
                     & preceding & available[..., None, :]).any(-1)
        available = available & ~duplicate & valid[..., None]
        # Enumerate no more than the existing situation/STM capacity, even
        # when a column appears in both. This is recency enumeration, not a
        # content score or a referent selection.
        count = min(size, max(C, live_ids.shape[1]))
        if inventory is not None:
            count = min(count, inventory.numel())
        priority = torch.arange(size, 0, -1, device=ids.device) * available
        retained = priority.topk(count, dim=-1).indices
        candidate_ids = candidate_ids.gather(-1, retained)
        candidate_values = candidate_values.gather(-2, retained[..., None].expand(B, P, count, D))
        candidate_relations = candidate_relations.gather(-1, retained)
        available = available.gather(-1, retained)
        if interpreter is not None:
            # Retain by each row's recency before interpret enumerates its
            # fixed masked variants. Another row cannot alter this layout.
            options = interpreter(value, binding=dict(identity=ids, scope=scope,
                candidate_ids=candidate_ids, candidate_values=candidate_values,
                candidate_relations=candidate_relations, available=available,
                associations=bank.associations, mode=mode, active=valid, witness=True))
            options = [offer(*item[:5], resolved=item[5] | typed_used, order=order) for item in options]
        else:
            options = [offer(candidate_values[:, :, c], candidate_ids[:, :, c],
                        candidate_relations[:, :, c], available[:, :, c], resolved=True, order=order) for c in range(count)]
            if mode not in ('pronoun', 'bind'):
                options.append(offer(value, torch.full_like(ids, -1), torch.zeros_like(valid), valid, resolved=typed_used, order=order))
            else:
                options.append(offer(value, torch.full_like(ids, -1), torch.zeros_like(valid),
                                valid & ~available.any(-1), resolved=typed_used, order=order))
        return alternatives(options)

    def propose(value, ids, scope, pos, stamp, rule, role, valid):
        options = symbolic_options(value, ids, scope, pos, stamp, rule, role, valid)
        if not forced and interpretable is not None:
            from ClauseScope import ClauseScope
            raw = scope.bitwise_and(ClauseScope.UNINTERPRETED_LEAF) != 0
            options = [(*option[:3], option[3] & ~raw, *option[4:]) for option in options]
            first = options[0]
            options[0] = (torch.where(raw[..., None], value, first[0]),
                torch.where(raw, ids, first[1]), first[2] & ~raw,
                first[3] | (valid & raw), first[4] & ~raw, first[5] & ~raw, first[6])
        return options

    def choice_tag(refs, rule, role, stamp, source):
        if chunk_state is not None:
            return torch.full_like(refs, -1)
        order, mode = binding_spec(rule, role, stamp, implicit=interpreter is not None)
        if order is None:
            if interpreter is not None and bank.associations is not None and bank.associations.numel():
                defined = (source[..., None] == bank.associations[:, 0]).any(-1)
                return torch.where(defined, refs, -1)
            return torch.full_like(refs, -1)
        if mode in ('kind', 'generic'):
            return torch.full_like(refs, -1)
        # -2 is a comparison-only tag for mint, never a native reference.
        binding = order >= 0
        if mode is None and bank.literal_ids is not None:
            binding = binding & ~torch.isin(source, bank.literal_ids)
        if bank.close_references and mode not in ('mint', 'bind', 'pronoun'):
            binding = binding & (order != 1)
        return torch.where(binding, torch.where(refs == -1, -2, refs), -1)

    lefts, rights, brefs, brels, bvalid, case_weights, binary_ops = [], [], [], [], [], [], []
    bchoices, uchoices, bfound, ufound = [], [], [], []
    bresolved, uresolved, borders, uorders = [], [], [], []
    binary_dummy = []

    def found(option):
        return option[4] if len(option) > 4 else torch.zeros_like(option[3])
    case_bank = getattr(bank, 'cases', None)
    case_count = 1 if case_bank is None else len(case_bank.ids)
    for operation, rule in enumerate(rules):
        if getattr(rule, 'method_name', None) == 'bind':
            if chunk_state is None:
                raise ValueError('binary bind requires the shared chunk field')
            from Memory import STMChunks
            newest = (active.long().sum(-1)-1).clamp_min(0)[:,None]
            mention = window.gather(1,newest[...,None].expand(B,1,D))
            mention_order = orders.gather(1,newest)
            own = identities.gather(1,newest)
            own_relative = flags.gather(1,newest).bitwise_and(1) != 0
            codebook = getattr(getattr(interpreter, 'owner', None), 'similarity_codebook', None)
            physical = (None if source is None else
                        STMChunks.stack_indices(chunk_state).gather(1, source).gather(1, newest))
            content = bind_content(mention, mention_order,
                word_source=None if word_sources is None else word_sources.gather(1, newest),
                inputs=word_inputs, interpreter=word_interpreter or interpreter,
                chunks=chunk_state, physical=physical)
            from PrependedSymbols import reachable
            held = reachable(word_inputs, bank, mention)
            points, ids, chunks, available = STMChunks.bind_menu(chunk_state,content.value,
                discourse=held, orders=content.order,
                exclusions=getattr(bank,'exclusions',None), codebook=codebook)
            # Each column's order, read at its place: the discourse's places
            # first, then the named node's own place in the tree.
            discourse_places = held[2].shape[1]
            place = chunks[:, 0, 1:]
            ranks = STMChunks.orders(chunk_state).gather(1, (place - discourse_places).clamp_min(0))
            if discourse_places:
                ranks = torch.where(place < discourse_places,
                                    held[2].gather(1, place.clamp(0, discourse_places - 1)), ranks)
            K = points.shape[2]
            if K > 0:
                binary_ops.extend([operation] * K)
                binary_dummy.append(True)
                binary_dummy.extend([False] * (K - 1))
                non_dummy = torch.arange(K, device=own.device) > 0
                non_dummy_b = non_dummy[None, None].expand(B, 1, K)
                lefts.append(mention[:, :, None, :].expand(B, 1, K, D))
                rights.append(points)
                brefs.append(torch.stack((own[:, :, None].expand(B, 1, K), ids), -1))
                bresolved.append(torch.stack((torch.zeros_like(ids, dtype=torch.bool), non_dummy_b), -1))
                # A known mention order constrains its reference. Otherwise
                # the chosen referent supplies the order; an unknown dummy
                # cannot close. The kept close retains this trial's choice.
                target_orders = mention_order if K == 1 else torch.cat((mention_order, ranks), -1)
                target_orders_3d = target_orders[:, None, :]
                borders.append(torch.stack((mention_order[:, :, None].expand(B, 1, K), target_orders_3d), -1))
                bchoices.append(torch.stack((torch.full_like(chunks, -1), chunks), -1))
                bfound.append(torch.stack((torch.zeros_like(available), available & non_dummy[None, None]), -1))
                # The description keeps its actual clause kind, including
                # when the dummy returns it unchanged. Field identities on
                # the right carry working points, not relative addresses.
                brels.append(torch.stack((own_relative[:, :, None].expand(B, 1, K),
                                          torch.zeros_like(available)), -1))
                bvalid.append(available & active.any(-1)[:, None, None]
                    & (target_orders_3d >= 0) & ((content.order[:, :, None] < 0) | ~non_dummy[None, None]
                                                 | (target_orders_3d == content.order[:, :, None])))
                case_weights.append(window.new_zeros(B, N - 1, K, case_count, 2))
            continue
        left_options = propose(window[:, :-1], identities[:, :-1], flags[:, :-1], positions[:, :-1],
                       orders[:, :-1], rule, 'argin1', active[:, :-1] & active[:, 1:])
        right_options = propose(window[:, 1:], identities[:, 1:], flags[:, 1:], positions[:, 1:],
                        orders[:, 1:], rule, 'argin2', active[:, :-1] & active[:, 1:])
        for left in left_options:
            for right in right_options:
                binary_ops.append(operation)
                binary_dummy.append(False)
                lefts.append(left[0][:, :, None])
                rights.append(right[0][:, :, None])
                brefs.append(torch.stack((left[1], right[1]), -1)[:, :, None])
                bresolved.append(torch.stack((left[5], right[5]), -1)[:, :, None])
                borders.append(torch.stack((left[6], right[6]), -1)[:, :, None])
                bchoices.append(torch.stack((choice_tag(left[1], rule, 'argin1', orders[:, :-1], identities[:, :-1]),
                                             choice_tag(right[1], rule, 'argin2', orders[:, 1:], identities[:, 1:])), -1)[:, :, None])
                bfound.append(torch.stack((found(left), found(right)), -1)[:, :, None])
                brels.append(torch.stack((left[2], right[2]), -1)[:, :, None])
                valid = left[3] & right[3]
                weights = window.new_zeros(B, N-1, case_count, 2)
                case_head = getattr(rule, 'case_head_role', 0)
                if case_head and not meaning_blocks:
                    if case_bank is None:
                        valid = torch.zeros_like(valid)
                    else:
                        from CaseSelection import select_cases
                        modifier, head = (left[1], right[1]) if case_head == 2 else (right[1], left[1])
                        selection = select_cases(case_bank, modifier, head)
                        weights = selection.weights
                        valid = valid & selection.available
                case_weights.append(weights[:, :, None])
                bvalid.append(valid[:, :, None])
    values, urefs, urels, uvalid, unary_ops = [], [], [], [], []
    own_values, record_values, identity_choices = [], [], []
    for operation, rule in enumerate(unary_rules):
        name = getattr(rule, 'method_name', None)
        if name == 'sign':
            valid = active & signable if signable is not None else torch.zeros_like(active)
            options = [offer(window, identities, torch.zeros_like(valid), valid)]
        elif name == 'symbolize':
            # The symbol is the concept's pass-through: the node holds the
            # word under it and its reference.
            valid = active & symbolizable if not forced and symbolizable is not None else torch.zeros_like(active)
            options = [offer(window, identities, torch.zeros_like(valid), valid)]
        elif name == 'interpret':
            # Reading initially forces interpretation at admission. Lifting
            # mandatory on the layer exposes this same first decision.
            options = [offer(window, identities, torch.zeros_like(active), torch.zeros_like(active))]
            if not forced and interpretable is not None:
                options = []
                lexical_found = torch.zeros_like(active)
                if bank.types is not None:
                    # Reuse the staged lexical points. Interpretation can
                    # read a known object without an earlier MTM mention.
                    point, identity, admitted = resolve_highest(window, identities, bank.types, witness=True)
                    options.append(offer(point, identity, torch.zeros_like(active),
                                    active & interpretable & admitted, resolved=admitted,
                                    order=torch.where(identity[...,None,None] == bank.types.identities[:,None],
                                        bank.types.orders[:, None], -1).amax((-2,-1))))
                    lexical_found |= admitted
                elif bank.associations is not None and bank.associations.numel() and bank.ids.shape[1]:
                    available = ((identities[...,None,None] == bank.associations[:,0]) &
                                 (bank.ids[:,None,:,None] == bank.associations[:,1])).any(-1) & bank.valid[:,None]
                    count = min(bank.ids.shape[1], max(1, bank.lexical_capacity))
                    priority = available * torch.arange(bank.ids.shape[1], 0, -1, device=window.device)
                    for selected in priority.topk(count, dim=-1).indices.unbind(-1):
                        point = bank.values.gather(1, selected[...,None].expand(-1,-1,D))
                        admitted = available.gather(-1, selected[...,None]).squeeze(-1)
                        options.append(offer(point, bank.ids.gather(1, selected), torch.zeros_like(active),
                                        active & interpretable & admitted, resolved=True))
                        lexical_found |= admitted
                # An objectless interpretation keeps the open lexical handle.
                options.append(offer(window, identities, torch.zeros_like(active), active & interpretable & ~lexical_found))
        else:
            options = propose(window, identities, flags, positions, orders, rule, 'argin1', active)
        for operand in options:
            delta = int(getattr(rule, 'order_delta', 0) or 0)
            if delta:
                operand = (*operand[:3], operand[3] & (orders >= max(0, -delta)), *operand[4:])
            unary_ops.append(operation)
            values.append(operand[0])
            own_values.append(operand[0])
            record_values.append(torch.zeros_like(operand[0]))
            identity_choices.append(torch.zeros_like(identities))
            urefs.append(torch.stack((operand[1], torch.full_like(operand[1], -1)), -1))
            uresolved.append(torch.stack((operand[5], torch.zeros_like(operand[5])), -1))
            uorders.append(torch.stack((operand[6], torch.full_like(operand[6], -1)), -1))
            uchoices.append(torch.stack((choice_tag(operand[1], rule, 'argin1', orders, identities),
                                         torch.full_like(operand[1], -1)), -1))
            ufound.append(torch.stack((found(operand), torch.zeros_like(operand[3])), -1))
            urels.append(torch.stack((operand[2], torch.zeros_like(operand[2])), -1))
            uvalid.append(operand[3])

    def stack(items, width, tail=(), *, dtype=None):
        return torch.stack(items, 2) if items else torch.zeros((B, width, 0, *tail), device=window.device, dtype=dtype or window.dtype)
    def cat_dim2(items, width, tail=(), *, dtype=None):
        return torch.cat(items, 2) if items else torch.zeros((B, width, 0, *tail), device=window.device, dtype=dtype or window.dtype)
    return dict(binary_ops=tuple(binary_ops), unary_ops=tuple(unary_ops),
                binary_bind_dummy=tuple(binary_dummy),
                unary_own=stack(own_values, N, (D,)), unary_record=stack(record_values, N, (D,)),
                unary_identity=stack(identity_choices, N, dtype=torch.long),
                binding_choices=interpreter is not None,
                case_bank=case_bank, case_weights=cat_dim2(case_weights, N-1, (case_count, 2)),
                left=cat_dim2(lefts, N-1, (D,)), right=cat_dim2(rights, N-1, (D,)), unary=stack(values, N, (D,)),
                binary_refs=cat_dim2(brefs, N-1, (2,), dtype=torch.long), unary_refs=stack(urefs, N, (2,), dtype=torch.long),
                binary_choices=cat_dim2(bchoices, N-1, (2,), dtype=torch.long), unary_choices=stack(uchoices, N, (2,), dtype=torch.long),
                binary_found=cat_dim2(bfound, N-1, (2,), dtype=torch.bool), unary_found=stack(ufound, N, (2,), dtype=torch.bool),
                binary_resolved=cat_dim2(bresolved, N-1, (2,), dtype=torch.bool), unary_resolved=stack(uresolved, N, (2,), dtype=torch.bool),
                binary_requested_orders=cat_dim2(borders, N-1, (2,), dtype=torch.long), unary_requested_orders=stack(uorders, N, (2,), dtype=torch.long),
                binary_relations=cat_dim2(brels, N-1, (2,), dtype=torch.bool), unary_relations=stack(urels, N, (2,), dtype=torch.bool),
                binary_valid=cat_dim2(bvalid, N-1, dtype=torch.bool), unary_valid=stack(uvalid, N, dtype=torch.bool))
