"""One readiness frontier for the two faces of a sentence's WFF.

The cache's last axis is evidence for extension, POS/NEG for intension.
They have separate storage and never substitute for one another.
"""
from typing import NamedTuple
import torch
import WffGraph
from Memory import STMChunks as C
from Intensions import Intension, collapse_edge


class State(NamedTuple):
    intension: torch.Tensor
    extension: torch.Tensor
    ready: torch.Tensor

    @property
    def idea(self):
        """Compatibility view for consumers of the canonical STM idea."""
        return self.intension

    def reset(self, lanes):
        keep = ~lanes[:, None, None, None]
        return State(self.intension * keep, self.extension * keep,
                     self.ready & ~lanes[:, None])


def start(tree, current=None):
    return State(torch.zeros_like(tree[C.INTENSION]),
                 (torch.zeros_like(tree[C.INTENSION]) if current is None else
                  torch.zeros_like(current[:, None])),
                 torch.zeros_like(tree[C.ROWS], dtype=torch.bool))


def prepare(language):
    """Static rule metadata only; never copy a device menu to the host."""
    from OrderContract import rule_id
    layer = language.language_layer.operation_layer
    found = {}
    for arity, rules, adapters in ((2, language._compose_binary_rules, layer.ops),
                                   (1, language._compose_unary_rules, layer.unary_ops)):
        for rule, adapter in zip(rules, adapters, strict=True):
            name = getattr(rule, 'surface_name', None) or rule.method_name
            if name == 'swap':
                continue  # rewires syntax rather than creating an application
            operator = getattr(adapter, 'gl', adapter)
            found[rule_id(name)] = (rule_id(name), arity, name, operator)
    return tuple(found.values())


def extension_face(name, operator, left, right, source_state, code, binary, weight=None):
    """Native field operations; contextual graph applications use their code face."""
    from Extension import NARROW, JOIN, CONTENT
    from FieldLogic import TRUTH_ACTION, scoped_truth, reduce
    if name in NARROW | JOIN:
        return reduce(torch.stack((left, right), -2),
                      operation='intersection' if name in NARROW else 'union')
    if name in TRUTH_ACTION:
        action = torch.full(left.shape[:-1], TRUTH_ACTION[name], dtype=torch.long, device=left.device)
        attention = source_state[..., 2:].unsqueeze(-2).expand_as(left)
        return scoped_truth(left, action, torch.cat((left, attention), -1))
    if name == 'null':
        return torch.zeros_like(left)
    if name in CONTENT:
        semantic = getattr(operator, 'semantic_operand', None)
        head = max(0, int(getattr(operator, 'head_role', 0) or 0) - 1)
        return right if (semantic if semantic is not None else head) == 1 else left
    from WffFrontier import compose
    return compose(left, right, code, binary, torch.zeros_like(binary), weight)


def advance(before, tree, state, table, codes, active, *, weight=None, refresh=False, graph=None, edges=None, application_slots=None):
    """Compute both faces together. A fresh EOS run needs no edit analysis.

    Only application nodes need scratch fields. Leaves are grounded directly
    on the full graph when used. No graph coordinate is ever removed.
    """
    from WffFrontier import take
    from TemporaryPools import BindSymbolLinks
    from HostReads import free
    page = None
    if not torch.compiler.is_compiling():
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        mode = _get_current_dispatch_mode()
        if getattr(mode, "records_page", False):
            page = mode
    held = C.held(tree)
    links, rules = tree[C.CHILDREN], tree[C.RULE]
    n, width = links.size(1), tree[C.BUFFER].size(-1)
    fresh = application_slots is not None and graph is not None
    if not fresh:
        changed = ((links != before[C.CHILDREN]).any(-1) | (rules != before[C.RULE])
                   | (tree[C.ROWS] != before[C.ROWS])
                   | (tree[C.INTENSION] != before[C.INTENSION]).any((-1, -2))
                   | (tree[C.STATE] != before[C.STATE]).any(-1))
        reach = BindSymbolLinks.closure(links).bool()
    leaf = held & (links[..., 0] < 0)
    rows = tree[C.ROWS]
    owner = inventory = grounded = None
    if graph is None:
        d = min(width, codes.size(-1))
        grounded = torch.nn.functional.pad(codes[rows.clamp(0, len(codes)-1), :d], (0, width-d))
        grounded = grounded * ((rows >= 0) & (rows < len(codes)))[..., None]
        leaves = grounded[..., None] * tree[C.TRUTH][..., None, :]
        changed |= leaf & (state.extension != leaves).any((-1, -2))
    else:
        owner, inventory = graph
        if edges is None:
            from CodeProjection import blocks
            edges = blocks(owner._concept_allocator.layer(0), range(state.extension.size(2)), rows.device)
        if not fresh:
            changed |= (tree[C.TRUTH] != before[C.TRUTH]).any(-1)
        storage = min(n, application_slots) if fresh else n
        extension = torch.zeros_like(state.extension).expand(-1, storage, -1, -1)
    if fresh:
        target = C.at(tree)
        keep = torch.zeros_like(held)
    else:
        # Local learning can change an operator between descents. A training
        # caller conservatively renews applications without reading weight versions.
        # A new scan starts with an empty cache. Inside one recorded scan
        # only syntax, state and grounding edits can invalidate a subtree.
        if refresh and not getattr(page, 'fixed_operators', False):
            changed |= held & ~leaf
        dirty = (reach & changed[:, None]).any(-1)
        keep = state.ready & held & ~dirty
        if graph is None:
            extension = torch.where(keep[..., None, None], state.extension, leaves)
        else:
            # A changed operand requires its siblings' fields again. Rebuild
            # those paired applications together. Reuse a settled root only
            # while its address and every constituent remain unchanged.
            target = C.at(tree)
            reuse = (target >= 0) & (target == C.at(before)) & take(keep, target.clamp_min(0))
            reuse = reuse & ~(held & ~keep & ~leaf).any(1)
            keep = keep & reuse[:, None]
    intension = torch.where(keep[..., None, None], state.intension, tree[C.INTENSION])
    ready = keep | leaf
    known_rule = torch.zeros_like(held)
    for identity, arity, name, operator in table:
        known_rule |= rules == identity
    valid = held & active[:, None] & known_rule
    addresses = None
    if fresh and storage < n:
        internal = valid & ~leaf
        ranks = internal.long().cumsum(1)
        torch._assert_async((ranks[:, -1] <= storage).all(), "WFF application storage exhausted")
        addresses = torch.where(internal, ranks - 1, 0)

    def address(slot):
        return slot if addresses is None else take(addresses, slot)

    left, right = (port.clone() for port in links.clamp(0, n-1).unbind(-1))
    pair = links[..., 1] >= 0

    def pending(ready):
        return valid & ~ready & (links[..., 0] >= 0) & ready.gather(1, left) & (~pair | ready.gather(1, right))

    def step(count, ready, intension, extension, wave):
        # Freeze each dependency level until all its siblings have run.
        frontier = torch.where(wave.any(1, keepdim=True), wave, pending(ready))
        slot = frontier.long().argmax(1)
        live = frontier.any(1)
        a, b = take(left, slot), take(right, slot)
        ip, iq = take(intension, a), take(intension, b)
        ep, eq = take(extension, address(a)), take(extension, address(b))
        result_i, result_e = take(intension, slot), take(extension, address(slot))
        rule = take(rules, slot)
        if graph is not None:
            ep = graph_operand(tree, inventory, a, ep)
            eq = graph_operand(tree, inventory, b, eq)
            field = WffGraph.apply(owner, inventory, table, torch.where(live, rule, -1),
                                   ep, eq, take(tree[C.STATE], a), edges)
            result_e = torch.where(live[:, None, None], field.to(result_e), result_e)
        for identity, arity, name, operator in table:
            selected = live & (rule == identity)
            if free(selected) and not selected.any():
                continue
            operands = tuple(Intension.from_packed(torch.where(selected[:, None, None], value, .5))
                             for value in (ip, iq)[:arity])
            if name == 'bind':
                # Binding has already reserved its identity; evaluation is read-only.
                made_i = Intension.from_packed(take(tree[C.INTENSION], slot))
            else:
                made_i = operator.compose_intension(*operands)
            result_i = torch.where(selected[:, None, None], made_i.packed().to(result_i), result_i)
            if graph is None:
                made_e = extension_face(name, operator, ep, eq, take(tree[C.STATE], a),
                                        take(grounded, slot), take(pair, slot), weight)
                result_e = torch.where(selected[:, None, None], made_e.to(result_e), result_e)
        index = slot[:, None, None, None].expand(-1, 1, width, 2)
        intension = intension.scatter(1, index, result_i[:, None])
        batch = torch.arange(len(slot), device=slot.device)
        extension = extension.index_put((batch, address(slot)), result_e)
        wave = frontier.scatter(1, slot[:, None], torch.zeros_like(slot[:, None], dtype=torch.bool))
        ready = ready.scatter(1, slot[:, None], (take(ready, slot) | live)[:, None])
        return count + 1, ready, intension, extension, wave

    def condition(count, ready, intension, extension, wave):
        return (count < n) & pending(ready).any()

    wave = torch.zeros_like(ready)
    count = rules.new_zeros(())
    if page is not None:
        # Each productive lane consumes exactly one application per step.
        # A stalled lane cannot restart: dependencies are lane-local. The
        # maximum unfinished count therefore bounds even an unbalanced tree.
        limit = (valid & ~ready & (links[..., 0] >= 0)).long().sum(1).amax()
        _, ready, intension, extension, wave = page.bounded(
            lambda state: (state[0], *step(*state)[1:]), (limit, ready, intension, extension, wave), n,
            runtime_limit=True)
    elif free(ready):
        while condition(count, ready, intension, extension, wave):
            count, ready, intension, extension, wave = step(count, ready, intension, extension, wave)
    else:
        # A singleton application axis may preserve a sliced source stride
        # through contiguous(). Match the dense index_put result exactly.
        extension = extension.contiguous().view(-1).view(extension.shape)
        count, ready, intension, extension, wave = torch.while_loop(condition, step,
            (count, ready.contiguous(), intension.contiguous(), extension, wave))
    if graph is not None:
        slot = target.clamp_min(0)
        field = graph_operand(tree, inventory, slot, take(extension, address(slot)))
        extension = field[:, None] if fresh else torch.where(reuse[:, None, None, None], state.extension, field[:, None])
    publish = ready & held & active[:, None]
    result = list(tree)
    result[C.INTENSION] = torch.where(publish[..., None, None], intension, tree[C.INTENSION])
    result[C.BUFFER] = torch.where(publish[..., None], collapse_edge(Intension.from_packed(intension)), tree[C.BUFFER])
    return tuple(result), State(
        torch.where(active[:, None, None, None], intension, state.intension),
        torch.where(active[:, None, None, None], extension, state.extension),
        torch.where(active[:, None], ready, state.ready))


def graph_operand(tree, inventory, slot, cached):
    from WffFrontier import take
    from WffGraph import seed
    leaf = take(tree[C.CHILDREN], slot)[:, 0] < 0
    field = seed(take(tree[C.ROWS], slot), take(tree[C.TRUTH], slot).to(cached), inventory.occupied)
    return torch.where(leaf[:, None, None], field, cached)


def root(state, tree, inventory=None):
    """Both faces share this address and validity gate."""
    from WffFrontier import take
    slot = C.at(tree)
    live = (slot >= 0) & take(state.ready, slot.clamp_min(0))
    field = state.extension[:, 0] if inventory is not None else take(state.extension, slot.clamp_min(0))
    return (take(state.intension, slot.clamp_min(0)) * live[:, None, None],
            field * live[:, None, None], live)


def realize(owner, current, basis, extension, live):
    """Realize the direct face on the graph; never read the intension here."""
    from WffCompiler import projection
    from IntensionProcess import extend
    seed = projection(None, current, basis, extension, live)
    field = extend(owner, seed.transpose(0, 1)).squeeze(2).transpose(0, 1)
    return field * live[:, None, None]


class OrderedNode(NamedTuple):
    """An addressed application, or an independently grounded leaf.

    Leaf intensions and graph extensions must both be supplied by the caller.
    Neither is inferred from the other. Children are ordered node addresses.
    """
    children: tuple = ()
    operator: object = None
    intension: object = None
    extension: object = None
    context: object = None
    attention: object = None


class PairedValue(NamedTuple):
    intension: Intension
    graph: object

    @property
    def extension(self):
        return self.graph.field


class OrderedRun(NamedTuple):
    roots: tuple
    values: dict
    visits: tuple
    applications: tuple


def execute_ordered(nodes, roots):
    """Uncompiled, ordered reference for simultaneous STM and graph execution.

    Visit left/operator/right; apply an operator only after its operands exist.
    Both faces use that same application event. Graph operations use their
    declared compose_extend contract on named ConceptSets, never code-space
    approximations or projection of the computed intension. Shared addresses
    execute once; equal-valued but distinct occurrences remain distinct.

    This host traversal is deliberately separate from the tensor page recorder.
    It is a semantic reference, not a native-backend performance shortcut.
    """
    from Extension import ConceptSet, Context, Node

    nodes, roots = tuple(nodes), tuple(roots)
    # Validate the complete reachable structure before invoking any operator.
    # Iterative traversal supports deep trees without Python recursion limits.
    checked, visiting = set(), set()
    pending = [(at, False) for at in reversed(roots)]
    while pending:
        at, leaving = pending.pop()
        if not isinstance(at, int) or isinstance(at, bool) or not 0 <= at < len(nodes):
            raise ValueError('WFF operand has no defined node address')
        if leaving:
            visiting.remove(at)
            checked.add(at)
            continue
        if at in visiting:
            raise ValueError('cyclic WFF has no ordered evaluation')
        if at in checked:
            continue
        node = nodes[at]
        if node.operator is None:
            if node.children or not isinstance(node.intension, Intension) or not isinstance(node.extension, ConceptSet):
                raise ValueError('a WFF leaf needs independent intension and graph extension')
            checked.add(at)
            continue
        if len(node.children) not in (1, 2):
            raise ValueError('a WFF application requires one or two ordered operands')
        if node.intension is not None or node.extension is not None:
            raise ValueError('an application must compute its two faces from its children')
        visiting.add(at)
        pending.append((at, True))
        pending.extend((child, False) for child in reversed(node.children))

    values, visits, applications = {}, [], []
    pending = [(at, 0) for at in reversed(roots)]
    while pending:
        at, phase = pending.pop()
        if at in values:
            continue
        node = nodes[at]
        if node.operator is None:
            visits.append(at)
            attention = None if node.attention is None else node.attention.expand_as(node.extension.values)
            values[at] = PairedValue(node.intension, Node(node.extension, attention=attention))
        elif phase == 0:
            pending.extend(((at, 1), (node.children[0], 0)))
        elif phase == 1:
            visits.append(at)
            pending.append((at, 2))
            if len(node.children) == 2:
                pending.append((node.children[1], 0))
        else:
            operands = tuple(values[child] for child in node.children)
            context = Context(name=node.operator.rule_name) if node.context is None else node.context
            intension = node.operator.compose_intension(*(child.intension for child in operands))
            extension = node.operator.compose_extend(*(child.extension for child in operands), context=context)
            if not isinstance(intension, Intension) or not isinstance(extension, ConceptSet):
                raise TypeError('a WFF application must return an Intension and a ConceptSet')
            attention = None if node.attention is None else node.attention.expand_as(extension.values)
            graph = Node(extension, tuple(child.graph for child in operands), node.operator, context, attention=attention)
            # Publish one value only after both computations have succeeded.
            values[at] = PairedValue(intension, graph)
            applications.append(at)
    return OrderedRun(tuple(values[at] for at in roots), values, tuple(visits), tuple(applications))


def execute_stm_ordered(tree, table, leaf_extensions, *, owner=None, stream=0):
    """Evaluate an explicit host STM snapshot against independently grounded leaves.

    Use at the host inspection boundary. No implicit device transfer, leaf
    projection, identity reservation, or fallback for an unknown rule occurs.
    This adapter lets the reference execute the actual stored word-tree rather
    than requiring a separately reconstructed expression.
    """
    from Extension import Context
    from torch.utils._python_dispatch import _get_current_dispatch_mode
    if torch.compiler.is_compiling() or getattr(_get_current_dispatch_mode(), 'records_page', False):
        raise RuntimeError('ordered STM reference requires the host inspection boundary')
    if tree[C.CHILDREN].device.type != 'cpu':
        raise ValueError('supply an explicit CPU STM snapshot to the ordered reference')
    if not 0 <= stream < tree[C.CHILDREN].size(0):
        raise ValueError('undefined STM stream')
    rules = {}
    for identity, arity, name, operator in table:
        if identity < 0 or identity in rules:
            raise ValueError('ordered execution needs unique, defined operator addresses')
        rules[identity] = arity, name, operator
    roots = tuple(at for at in C.vine(tree)[stream].tolist() if at >= 0)
    links = tree[C.CHILDREN][stream].tolist()
    ids = tree[C.RULE][stream].tolist()
    nodes = [OrderedNode() for _ in links]
    todo, seen = list(roots), set()
    while todo:
        at = todo.pop()
        if not 0 <= at < len(nodes):
            raise ValueError('WFF operand has no defined node address')
        if at in seen:
            continue
        seen.add(at)
        children = tuple(child for child in links[at] if child >= 0)
        if not children:
            if at not in leaf_extensions:
                raise ValueError(f'node {at} has no independently grounded graph extension')
            nodes[at] = OrderedNode(intension=Intension.from_packed(tree[C.INTENSION][stream:stream+1, at]),
                                    extension=leaf_extensions[at], attention=tree[C.STATE][stream, at, 2:])
        else:
            if links[at][0] < 0 or ids[at] not in rules:
                raise ValueError(f'node {at} has no defined ordered application')
            arity, name, operator = rules[ids[at]]
            if len(children) != arity:
                raise ValueError(f'node {at} does not match its declared arity')
            nodes[at] = OrderedNode(children, operator, context=Context(owner, name=name, stream=stream))
            todo.extend(children)
    return execute_ordered(nodes, roots)
