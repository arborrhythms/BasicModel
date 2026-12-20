"""Supplied grammar lessons train the live grammar, never interpret input.

Trees are teacher-only targets over the completed forward's retained word
leaves. This module has no parameters, inference path, decoder or word table.
It cannot install a program on an Understanding. The parser always runs first
and its own trace remains authoritative, including when its choices are wrong.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


MODIFICATION_OPERATORS = ('intersection', 'product')


def target_operations(target):
    """A bracket may admit several operators; STOP is not a fold target."""
    return () if target == -1 else ((target,) if isinstance(target, int) else target)


def _annotation_tree(language, tree, count):
    # A declared form can share an implementation and still have different
    # semantics (mint, bind, kind). Do not collapse those lesson targets.
    rules = {arity: {(getattr(r, 'surface_name', None) or r.method_name): i for i, r in enumerate(
        language._compose_binary_rules if arity == 2 else language._compose_unary_rules)}
        for arity in (1, 2)}
    parents, order = {}, []

    def validate(node):
        if isinstance(node, int) and not isinstance(node, bool):
            order.append(node)
            return ("leaf", node)
        if not isinstance(node, (tuple, list)) or len(node) not in (2, 3):
            raise ValueError("grammar lesson nodes need a declared unary/binary form")
        arity = len(node) - 1
        modification = arity == 2 and node[0] == 'modification'
        if modification and not any(name in rules[2] for name in MODIFICATION_OPERATORS):
            raise ValueError('modification bracket has no declared modification operator')
        open_bind = arity == 1 and node[0] == 'bind.open' and 'bind' in rules[2]
        if not modification and not open_bind and node[0] not in rules[arity]:
            raise ValueError(f"grammar lesson uses undeclared {arity}-ary form {node[0]!r}")
        children = tuple(validate(child) for child in node[1:])
        result = (node[0], *children)
        if children in parents:
            raise ValueError("grammar lesson repeats a subtree")
        parents[children] = result
        return result

    root = validate(tree)
    if order != list(range(count)):
        raise ValueError("grammar lesson must retain every forward word exactly once, in order")
    return root, parents, rules


def compose_examples(language, program, tree, *, variables=()):
    """Legacy operator-only annotations, over real captured forward leaves."""
    leaves = program.leaves.detach()
    if variables:
        if (len(set(variables)) != len(variables)
                or any(type(i) is not int or not 0 <= i < len(leaves) for i in variables)):
            raise ValueError("grammar variables must name distinct captured operand leaves")
        # Explicit variable augmentation stays on the teacher side.
        leaves = leaves.clone()
        for i in variables:
            from Layers import cube_chart, cube_unchart
            substitute = cube_unchart(F.normalize(torch.randn_like(leaves[i]), dim=-1)
                                     * cube_chart(leaves[i]).norm())
            leaves[i] = torch.where(torch.rand((), device=leaves.device) < .5,
                                    substitute, leaves[i])
    root, parents, rules = _annotation_tree(language, tree, len(leaves))
    stack, binary, unary = [], [], []
    from ReferenceContext import denoted_order
    leaf_orders = getattr(program, 'leaf_orders', None)
    reference_orders = getattr(program, 'reference_orders', None)
    if reference_orders is not None:
        leaf_orders = (reference_orders if leaf_orders is None else
                       torch.where(reference_orders >= 0, reference_orders, leaf_orders))

    def reduce(closing=False):
        if len(stack) < 2:
            return
        left, right = stack[-2:]
        parent = parents.get((left[0], right[0]))
        if parent is not None and parent[0] == 'modification':
            raise ValueError('modification brackets require student-state lessons (waits=True)')
        window = torch.stack((left[1], right[1]))
        target = -1 if parent is None else rules[2][parent[0]]
        if closing and target < 0:
            raise ValueError("grammar lesson tree cannot be scheduled by the bounded parser")
        orders = torch.stack((left[2], right[2]))
        binary.append((window.detach(), target, bool(closing), len(stack), orders))
        if target >= 0:
            op = language._tree_layer(2).ops[target]
            with torch.no_grad():
                value = op(window[0], window[1])
            order = denoted_order(language._compose_binary_rules[target], tuple(orders), (), None)
            stack[-2:] = [(parent, value, order)]

    for index, leaf in enumerate(leaves):
        order = (torch.tensor(-1, device=leaf.device) if leaf_orders is None else leaf_orders[index])
        stack.append((("leaf", index), leaf, order))
        reduce()
        node, value, order = stack[-1]
        parent = parents.get((node,))
        if parent is not None and parent[0] == 'bind.open':
            raise ValueError('open field bindings require student-state lessons (waits=True)')
        target = -1 if parent is None else rules[1][parent[0]]
        unary.append((value.detach(), target, order[None]))
        if target >= 0:
            with torch.no_grad():
                value = language._tree_layer(1).unary_ops[target](value)
            order = denoted_order(language._compose_unary_rules[target], (order,), (), None)
            stack[-1] = (parent, value, order)
    while len(stack) > 1:
        reduce(closing=True)
    if stack[0][0] != root:
        raise ValueError("grammar lesson needs an unavailable post-closing unary step")
    return binary, unary


def detached_state(value):
    """Own a lesson observation, including bounded native reference/context data."""
    from collections.abc import Mapping
    from dataclasses import fields, is_dataclass, replace
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, Mapping):
        return {key: detached_state(item) for key, item in value.items()}
    if is_dataclass(value):
        return replace(value, **{field.name: detached_state(getattr(value, field.name))
                                 for field in fields(value)})
    if isinstance(value, tuple):
        items = [detached_state(item) for item in value]
        return type(value)(*items) if hasattr(value, '_fields') else tuple(items)
    if isinstance(value, list):
        return [detached_state(item) for item in value]
    return value


class ComposeLessonStates:
    """Observe actual choices, never install targets in the native traversal.

    A round visited again replaces its rows' observations. The current
    attempted mask filters the observations that construct the lesson.

    A round only retains tensors. The host reads them once, when the first
    lesson is built from a sentence that has already ended.
    """
    def __init__(self):
        self.rounds = {}
        self.pending = []

    def record(self, slot, window, kwargs, route, applied=None, arrivals=None):
        """Retain one round: ``route`` is the choice made there and
        ``applied`` (``[B]``), where given, the rows whose tree it changed.
        ``arrivals`` (``[B, N]``), where given, the word each push so far
        read, newest first: the pump may read a word again."""
        if slot is None:
            raise ValueError('constituent lesson needs an addressed compose round')
        valid = route['valid']
        kind = route['kind'] if applied is None else torch.where(applied, route['kind'], 0)
        bind = route.get('bind', torch.zeros_like(valid))
        slots = torch.as_tensor(slot, device=valid.device).expand(len(valid))
        action = route.get('action', torch.full_like(slots, -1))
        facts = torch.stack([value.long().to(valid.device) for value in (
            valid, slots, kwargs['load_depth'], kind, route['position'], route['op'], bind, action)])
        self.pending.append((facts.detach().clone(), detached_state(dict(window=window, kwargs=kwargs, arrivals=arrivals)),
                             action_costs(route).detach().clone()))

    def settle(self):
        """Read the retained rounds on the host, in the order they ran."""
        pending, self.pending = self.pending, []
        if not pending:
            return
        table = torch.stack([facts for facts, _, _ in pending]).tolist()
        pushed = [payload.pop('arrivals') for _, payload, _ in pending]
        held = [rows for rows in pushed if rows is not None]
        read = iter(torch.stack(held).tolist() if held else ())
        pushed = [None if rows is None else next(read) for rows in pushed]
        for (_, payload, costs), facts, arrivals in zip(pending, table, pushed):
            references = payload['kwargs'].get('reference_data') or {}
            dummies = references.get('binary_bind_dummy', ())
            for row, (valid, slot, depth, kind, position, operation, bind, action) in enumerate(zip(*facts)):
                if not valid:
                    continue
                self.rounds[row, slot] = dict(payload, row=row, slot=slot, depth=depth, kind=kind,
                    position=position, operation=operation, stack_arity=1 if bind else 2,
                    arrivals=None if arrivals is None else arrivals[row],
                    open_bind=bool(bind and dummies and dummies[action % len(dummies)]),
                    observed_costs=costs[row])

    def sentence(self, row, positions, *, attempted):
        """The student's rounds of one sentence in the order they were run,
        each with the source spans of its operands. A column is a round of
        the sentence's loop, so the columns are in order; ``positions`` are
        the words in the order they arrived, and a word is on the stack
        before the first round recorded at a depth that needs it."""
        self.settle()
        positions = positions.tolist()
        source = {position: index for index, position in enumerate(sorted(positions))}
        stack, states, operations = [], [], {}
        waiting = [(source[position],) for position in positions]
        def visit(slot):
            if slot >= attempted.shape[1] or not bool(attempted[row, slot]):
                return
            state = self.rounds.get((row, slot))
            if state is None:
                raise ValueError(f'constituent lesson missed student round {row}:{slot}')
            if state['arrivals'] is None:
                while waiting and state['depth'] > len(stack):
                    stack.append(waiting.pop(0))
            else:
                # The newest pushes are the ones made since the last round.
                new = state['arrivals'][:max(state['depth'] - len(stack), 0)]
                stack.extend((source[at],) if at in source else () for at in reversed(new))
            if state['depth'] != len(stack):
                raise ValueError('constituent lesson provenance differs from the student stack')
            states.append(dict(state, spans=tuple(stack[-2:]),
                               operations={span: tuple(ops) for span, ops in operations.items()}))
            if state.get('open_bind', False):
                operations.setdefault(stack[-1], []).append(('open', state['operation']))
            elif state['kind'] == 2:
                span = stack[-2:][state['position']]
                operations.setdefault(span, []).append((1, state['operation']))
            if state['kind'] == 1 and state['stack_arity'] == 2:
                right, left = stack.pop(), stack.pop()
                stack.append(left + right)
            elif state['kind'] == 3:
                stack[-2:] = reversed(stack[-2:])
            elif state['kind'] == 2:
                # Unary operations preserve the source leaves, even if lossy.
                pass
        for column in range(attempted.shape[1]):
            visit(column)
        return states


def constituent_examples(language, program, tree):
    """Bracket targets on the student's visited states, including wrong folds.

    Membership in a gold bracket is determined by the actual operands' source
    leaves. An incorrect fold cannot be undone by a replacement teacher trace.
    """
    root, _, rules = _annotation_tree(language, tree, len(program.leaves))
    parents, unary = {}, {}
    def spans(node):
        if node[0] == 'leaf':
            return (node[1],)
        children = tuple(spans(child) for child in node[1:])
        if len(children) == 1:
            target = (('open', rules[2]['bind']) if node[0] == 'bind.open'
                      else (1, rules[1][node[0]]))
            unary.setdefault(children[0], []).append(target)
            return children[0]
        parents[children] = (tuple(rules[2][name] for name in MODIFICATION_OPERATORS if name in rules[2])
                             if node[0] == 'modification' else rules[2][node[0]])
        return sum(children, ())
    spans(root)
    states = getattr(program, 'student_states', None)
    if states is None:
        raise ValueError('constituent lessons require captured student states')
    result = []
    for state in states:
        target = parents.get(state['spans'], -1)
        for position in reversed(range(len(state['spans']))):
            span = state['spans'][position]
            goals = unary.get(span, ())
            applied = state.get('operations', {}).get(span, ())
            cursor = 0
            for operation in applied:
                if cursor < len(goals) and operation == goals[cursor]:
                    cursor += 1
            if cursor == len(goals):
                continue
            kind, operation = goals[cursor]
            if kind == 'open':
                if position != len(state['spans']) - 1:
                    continue  # The native field operand binds the newest chunk.
                target = dict(operation=operation, reference='open')
            else:
                target = dict(operation=operation, arity=1, position=position)
            break
        result.append(dict(state, target=target))
    return result


#: What an action costs that leaves the supplied bracket. One that the
#: bracket admits costs nothing.
LEAVES_BRACKET = 1.


def action_costs(route):
    """The compose layer's cost of each action of its menu ``[B, A]``, by
    the convention of Attention's critic, whose logit is its cost times
    ``-SIGMA_PI_LOGIT_SCALE``: the least cost is taken, and an action the
    menu does not offer costs infinity."""
    from AttentionNetwork import AttentionNetwork
    return -route['logits'].float() / AttentionNetwork.SIGMA_PI_LOGIT_SCALE


def student_costs(layer, state):
    """The costs at a round the student visited. The original call's masks,
    pressure, references and context are retained."""
    kwargs = dict(state['kwargs'], policy_grad=True, sample=False)
    _, _, route = layer(state['window'], **kwargs)
    return action_costs(route)[state['row']]


def bracket_witnesses(costs, admitted):
    """The two actions a bracket is a witness for, and what each costs: the
    cheapest it admits costs nothing, the cheapest it does not costs
    :data:`LEAVES_BRACKET`. The lesson's step ends there, so there is no
    later cost to add. Which of the admitted ones is taken (an operator, a
    reference) stays the student's own choice. Returns ``(actions,
    targets)``; an action the menu does not offer is no witness."""
    inside = torch.zeros_like(costs, dtype=torch.bool)
    inside[admitted] = True
    found = [(costs.detach().masked_fill(~mask, torch.inf).argmin(), target)
             for mask, target in ((inside, 0.), (~inside, LEAVES_BRACKET))
             if bool((mask & torch.isfinite(costs)).any())]
    return (torch.stack([action for action, _ in found]) if found else costs.new_zeros(0, dtype=torch.long),
            costs.new_tensor([target for _, target in found]))


def charge_bracket(errors, name, costs, admitted):
    """Charge the Bellman residual of the bracket's witnesses, half the mean
    square of what each costs less what it should. A bracket the menu no
    longer admits is reported, and the cheapest action is still charged.
    Returns ``(actions, targets - costs)``."""
    actions, targets = bracket_witnesses(costs, admitted)
    if not len(actions):
        return actions, targets
    if not bool((targets == 0).any()):
        errors.add('compose.unreachable', costs.new_ones(()), category='grammar', trained=False)
    change = targets - costs[actions]
    # Where every action costs nothing the residual is the baseline.
    errors.error(name, .5 * change.square().mean(), .25 * LEAVES_BRACKET ** 2, category='grammar')
    return actions, change.detach()


def student_target_actions(layer, state):
    """Map a rule target to the native menu's reference-expanded actions.

    The captured window has one binary position (the two newest operands).
    The annotation supplies admissible operators, not their references.
    STOP is the final action regardless of the menu's expansion.
    """
    if state['target'] == -1:
        return [-1]
    references = state['kwargs'].get('reference_data')
    menu = (tuple(range(layer.r_reduce)) if references is None else
            references.get('binary_ops', tuple(range(layer.r_reduce))))
    target = state['target']
    if isinstance(target, dict):
        # The lesson names the existing off-stack open alternative. No
        # reference is installed in the student's reading or native menu.
        if target.get('arity') == 1:
            unary = (tuple(range(layer.r_apply)) if references is None else references['unary_ops'])
            offset = (state['window'].shape[1]-1) * len(menu) + target['position'] * len(unary)
            return [offset + index for index, operation in enumerate(unary) if operation == target['operation']]
        dummies = () if references is None else references.get('binary_bind_dummy', ())
        return [index for index, operation in enumerate(menu)
                if operation == target['operation'] and index < len(dummies) and dummies[index]]
    targets = target_operations(target)
    return [index for index, operation in enumerate(menu) if operation in targets]


def action_rows(layer, state, actions):
    """The rows of the chooser's own table that ``actions`` of a captured
    menu stand for, whatever reference each of them carries."""
    references = state['kwargs'].get('reference_data')
    binary = tuple(range(layer.r_reduce)) if references is None else references.get(
        'binary_ops', tuple(range(layer.r_reduce)))
    unary = tuple(range(layer.r_apply)) if references is None else references.get(
        'unary_ops', tuple(range(layer.r_apply)))
    width = state['window'].shape[1]
    first = layer.chooser.n_copy
    table = ([first + op for op in binary] * (width - 1)
             + [first + layer.r_reduce + op for op in unary] * width)
    return actions.new_tensor(table + [0])[actions]


def compose_loss(language, programs, lessons, *, errors=None, streams=None):
    """Teach the compose layer what the supplied forms cost.

    Each supplied form is a witness of two costs at a state the student
    visited (:func:`bracket_witnesses`), and the lesson is the Bellman
    residual of the layer's own costs on them.

    Operator-only lessons retain their contract. A complete constituent
    lesson explicitly sets ``waits``: its brackets also teach STOP while
    awaiting the next word. All targets follow the student's own forward.
    """
    if len(programs) != len(lessons):
        raise ValueError("one optional grammar lesson is required per forward row")
    layer = language._tree_layer(2)
    # A supplied syntax tree has no question context. Each teacher state is
    # scored alone, independently of the last reading's context or batch size.
    context_width = getattr(layer.chooser, 'WHAT_CONTEXT_DIM', 0)
    from Layers import Error
    errors = Error() if errors is None else errors
    for b, (program, lesson) in enumerate(zip(programs, lessons)):
        if lesson is None:
            continue
        if program is None:
            raise ValueError("grammar supervision requires an actual captured forward program")
        if lesson.get('waits', False):
            for example in constituent_examples(language, program, lesson['tree']):
                costs = student_costs(layer, example)
                name = 'compose.wait' if example['target'] == -1 else 'compose.choice'
                # A bad prior fold can make the annotated wait illegal at the
                # closing deadline. Report it; never substitute an
                # unannotated fold or alter a native mask.
                actions, change = charge_bracket(errors, name, costs, student_target_actions(layer, example))
                from AttentionNetwork import AttentionNetwork
                from LocalLearning import local, choice_target
                session = local(layer.chooser)
                if session is not None and len(actions):
                    window = example['window'][example['row']].mean(0, keepdim=True)
                    choice_target(layer.chooser, window.expand(len(actions), -1),
                                  action_rows(layer, example, actions),
                                  -change * AttentionNetwork.SIGMA_PI_LOGIT_SCALE, session.q)
            continue
        binary, unary = compose_examples(language, program, lesson["tree"],
                                         variables=lesson.get("variables", ()))
        prime = getattr(layer, '_expectation_prime', None)
        stream = b if streams is None else streams[b]
        prime = None if prime is None else prime.stream(stream)
        from ReferenceContext import composition_orders, OrderReference
        def orders_for(orders):
            ids = tuple(OrderReference(orders.new_full((1,), -1), orders.new_zeros(1, dtype=torch.bool))
                        for _ in orders)
            return composition_orders(orders[None], ids, language._compose_binary_rules,
                                      language._compose_unary_rules)
        for window, target, _closing, _depth, orders in binary:
            if target >= 0:
                _, _, route = layer(window.detach()[None], slots=1,
                    what_ctx=window.new_zeros(1, context_width), expectation_prime=prime,
                    candidate_orders=orders_for(orders))
                charge_bracket(errors, 'compose.choice', action_costs(route)[0], [target])
        for value, target, orders in unary:
            if target >= 0:
                _, _, route = layer(value.detach()[None, None], slots=1,
                    what_ctx=value.new_zeros(1, context_width), expectation_prime=prime,
                    candidate_orders=orders_for(orders))
                charge_bracket(errors, 'compose.choice', action_costs(route)[0], [target])
    return errors.total()


def generate_loss(language, programs, lessons, registry, word_code, *, errors=None, word_code_by_stream=None):
    """Learn declared generate choices from separately supplied answer trees.

    Called only after the student's own output is fixed. The input's selected
    actions are never output labels. Each optional ``generation`` annotation
    supplies a desired semantic form, source operand positions, answer text,
    and one tree for each canonical role. Leaves resolve through the ordinary
    vocabulary; target spelling is unavailable to the inference walk.
    """
    from Layers import Error
    errors = Error() if errors is None else errors
    rules = {arity: {name: (i, op) for i, (name, op) in enumerate(zip(
        getattr(language, f"_generate_{'binary' if arity == 2 else 'unary'}_names"),
        getattr(language, f"_generate_{'binary' if arity == 2 else 'unary'}_ops")))}
        for arity in (1, 2)}
    n_binary = len(language._generate_binary_ops)
    stop = n_binary + len(language._generate_unary_ops)
    values, targets, numerical = [], [], []
    illegal = []
    symbolize, interpret = (getattr(language, name, None) for name in ('symbolize_action', 'name_action'))
    for b,(program, lesson) in enumerate(zip(programs, lessons)):
        supplied = None if lesson is None else lesson.get("generation")
        if supplied is None:
            continue
        if program is None:
            raise ValueError("generation lesson requires owned input operands")
        concept = supplied['form'] == 'concept'
        if not concept:
            indices = supplied["operands"]
            if len(indices) != 2 or any(type(i) is not int or not 0 <= i < len(program.leaves) for i in indices):
                raise ValueError("generation lesson requires two valid source operands")
            refs = tuple(("sym", int(program.concept_ids[i])) for i in indices)
            meaning = registry.form(supplied["form"], *refs)
            # Explicitly labelled source operands, never the student's parse.
            roles = (program.leaves[indices[0]].detach(), meaning.roles[1].detach(),
                     program.leaves[indices[1]].detach())
        words = supplied["text"].split()
        codes = [word_code(word) if word_code_by_stream is None else word_code_by_stream(word,b)
                 for word in words]
        if any(code is None for code in codes):
            # An answer-only word is not admitted by reading its label. It
            # becomes teachable after ordinary input has introduced it.
            continue
        if concept:
            if len(codes) != 1:
                raise ValueError('a concept generation lesson names one existing word')
            roles = (codes[0].detach(),)
        leaves = [code.detach().to(roles[0]) for code in codes]
        order = []

        def tree(node):
            if type(node) is int and 0 <= node < len(leaves):
                order.append(node)
                return (leaves[node], stop, None, ())
            if not isinstance(node, (tuple, list)) or len(node) not in (2, 3):
                raise ValueError("generation tree needs declared unary/binary nodes")
            arity = len(node) - 1
            if node[0] not in rules[arity]:
                raise ValueError(f"generation lesson uses undeclared form {node[0]!r}")
            local, op = rules[arity][node[0]]
            op = getattr(op, "gl", op)
            children = tuple(tree(child) for child in node[1:])
            with torch.no_grad():
                parent = op.compose(*(child[0] for child in children))
            action = local if arity == 2 else n_binary + local
            return (parent, action, op, children)

        roots = tuple(tree(node) for node in supplied["roots"])
        if len(roots) != len(roles) or order != list(range(len(words))):
            raise ValueError("generation roots must cover every output word once, in order")

        def teach(node, parent):
            _natural_parent, action, op, children = node
            parent = parent.detach()
            values.append(parent)
            targets.append(action)
            # ``symbolize`` is legal on a reference that has a symbol and
            # ``interpret`` on a symbol: at any other step neither is a
            # choice of the walk.
            illegal.append([step is not None and step != action for step in (symbolize, interpret)])
            if op is None:
                return
            predicted = op.generate(parent)
            predicted = predicted if len(children) == 2 else (predicted,)
            for actual, child in zip(predicted, children):
                errors.squared('generate.operands', actual.detach(), child[0],
                               category='grammar', objective='output', trained=False)
                teach(child, child[0])

        for root, role in zip(roots, roles):
            teach(root, role)
    if not values:
        return None
    values = torch.stack(values)
    target = torch.tensor(targets, device=values.device, dtype=torch.long)
    _, logits = language.choose_generate(language.generate_policy_logits(values), return_logits=True)
    barred = torch.zeros_like(logits, dtype=torch.bool)
    for column, step in enumerate((symbolize, interpret)):
        if step is not None:
            barred[:, step] = torch.tensor([row[column] for row in illegal], device=values.device)
    logits = logits.masked_fill(barred, torch.finfo(logits.dtype).min)
    from LocalLearning import local, choice_target
    layer = language._tree_layer(2)
    session = local(layer.chooser)
    if session is not None:
        residual = torch.zeros_like(logits).scatter(1, target[:, None], 1.) - logits.softmax(-1)
        choice_target(layer.chooser, values, layer._generate_rows, residual, session.q, generation=True)
    errors.categorical('generate.choice', logits, target,
                       category='grammar', objective='output')
    return errors.total()
