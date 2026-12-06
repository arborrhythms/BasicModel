"""The conceptual and symbolic thought faces return content and two poles."""
import torch


def pair(value=None, positive=0., negative=0., *, witnesses=(), **metadata):
    return dict(value=value, support_true=positive, support_false=negative,
                witnesses=tuple(witnesses), **metadata)


def output(context, arguments):
    """Issue a production request for one held meaning."""
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    operand = arguments['argin1']
    if torch.is_tensor(operand):
        ref = dict(context.operand_references).get('argin1')
        operand = replace(ConceptualMeaning.from_description(operand), role_refs=(ref, None, None))
    return pair(emission=operand)


def bind(context, arguments):
    from ThoughtReferences import bindings
    meaning = arguments['argin1']
    role = bindings(meaning).get('_bind_role')
    if role not in (0, 1, 2):
        raise ValueError('bind requires a selected reference site')
    return context.ltm.bind_reference(meaning, role, max_records=context.max_records, work=context.work)


def reverse_bind(result, leaves):
    indices = tuple(result.evidence.get('reverse_leaves', ()))
    if any(type(index) is not int or not 0 <= index < len(leaves) for index in indices):
        raise ValueError('bind reverse requires its request leaves in the open reading')
    return leaves[list(indices)]


def part(context, arguments):
    from Queries import _vector
    from Layers import Ops
    left, right = (_vector(context, arguments[role]) for role in ('argin1', 'argin2'))
    residual = Ops.part(left, right).detach()
    support = float(Ops.part(left, right, scalar=True))
    return pair(residual, support, result_kind='concept', evidence_kind='meronymy')


def is_part(context, arguments):
    if len(arguments) == 1:
        role, reference = next(iter(arguments.items()))
        found = dict(context.taxonomy.neighbors(reference,
            direction='up' if role == 'argin1' else 'down', max_nodes=context.max_nodes,
            max_records=context.max_records, max_expansions=context.max_expansions,
            work=context.work))
        values = found.get('value', ())
        # These are direct, held alternatives. The selected symbolic face
        # binds the first strongest filling, carrying its native edge witness.
        best = max(values, key=lambda item: item.get('trust', 0.)) if values else None
        return dict(found, support_true=0. if best is None else best['trust'],
                    support_false=0., reference=None if best is None else best['reference'],
                    binding_value=None if best is None else best['value'],
                    witnesses=() if best is None else (best['source'].owner,),
                    evidence_kind='taxonomy', result_kind='set')
    left, right = arguments['argin1'], arguments['argin2']
    result = context.ltm.relation_evidence('part', left, right,
        max_records=context.max_records, work=context.work)
    if result['support_true'] or result['support_false']:
        return result
    evidence = dict(context.taxonomy.evidence(left, right,
        max_nodes=context.max_nodes, max_records=context.max_records,
        max_steps=context.max_steps, max_expansions=context.max_expansions,
        work=context.work))
    evidence['witnesses'] = tuple(edge.owner for edge in evidence.get('path', ()))
    evidence['value'] = dict(context.operand_values).get('argin1')
    return evidence


def equal(context, arguments):
    from Queries import _vector
    left, right = (_vector(context, arguments[role]) for role in ('argin1', 'argin2'))
    score = context.conceptual_space.equal(left, right)
    return pair(left.detach().clone(), score, operands=(left, right), result_kind='concept')


def define(context, arguments):
    """Read identity evidence; the kept close writes the two Part directions."""
    from Queries import _vector
    left, right = (_vector(context, arguments[role]) for role in ('argin1', 'argin2'))
    return pair(None, context.conceptual_space.equal(left, right), operands=(left, right))


def is_equal(context, arguments):
    return context.ltm.relation_evidence('equal', arguments['argin1'], arguments['argin2'],
        max_records=context.max_records, work=context.work)


def implies(context, arguments):
    # Implication is containment of conceptual regions, with the same two poles.
    return part(context, arguments)


def infer(context, arguments):
    from ThoughtInference import derive
    result = derive(context, arguments)
    result['effect_form'] = ('search' if len(arguments) == 1 else
        'selection' if getattr(context, 'intuition_rule', None) is not None else 'derivation')
    return result


def intuit(context, arguments):
    context.conceptual_space.intuition(row=context.row, work=context.work)
    return pair(None, knowing_written=True, learned_field=True, evidence_kind='intuition')


def is_true(context, arguments):
    references = tuple(ref for _role, ref in context.operand_references
                       if ref and ref[0] == 'ltm')
    if references:
        return context.ltm.end_evidence(references[0], max_records=context.max_records,
                                        work=context.work)
    return context.ltm.truth_evidence(arguments['argin1'],
        max_records=context.max_records, work=context.work)


def exist(context, arguments):
    from Queries import _vector
    value = _vector(context, arguments['argin1'])
    extent = context.conceptual_space.extent(value)
    return dict(extent, result_kind='concept', evidence_kind='conceptual-presence', witnesses=())


def query(context, arguments):
    from dataclasses import replace
    from ThoughtReferences import bindings
    requested = arguments['argin1']
    subject = bindings(requested).get('_subgoal_subject')
    if subject is not None:
        requested = replace(requested, role_refs=(subject, *requested.role_refs[1:]))
    references = tuple(ref for _, ref in context.operand_references if ref and ref[0] == 'ltm')
    result = context.ltm.query(requested,
        max_records=context.max_records, work=context.work, references=references)
    # An empty read still owns the question it actually read. The controller
    # can leave that content unanswered without turning this executable
    # request (operator plus operand) into a purported semantic conclusion.
    return dict(result, requested_meaning=requested)


def ask(context, arguments):
    from dataclasses import replace
    from ThoughtReferences import has_open_slots, bindings
    requested = arguments['argin1']
    if has_open_slots(requested) and callable(context.continuation):
        found = returned_subgoal(context.continuation(requested))
    else:
        references = tuple(ref for _, ref in context.operand_references if ref and ref[0] == 'ltm')
        found = context.ltm.query(requested, max_records=context.max_records,
                                     work=context.work, references=references)
    return dict(found, requested_meaning=requested)


def returned_subgoal(result):
    """The return half of ask, shared with a suspended episode continuation."""
    if hasattr(result, 'evidence'):
        return dict(result.evidence, value=result, result_kind='subgoal')
    return pair(incomplete=('open_reference',)) if result is None else dict(result)


def negate(context, arguments):
    from Queries import _vector
    from Meaning import ConceptualMeaning
    from ThoughtReferences import bindings, evidence_pair, evidence_pair_raw, with_slots, open_slots
    value = arguments['argin1']
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        return pair(None, value[1], value[0], evidence_kind='inference')
    if isinstance(value, ConceptualMeaning):
        positive, negative = evidence_pair_raw(value)
        from dataclasses import replace
        roles = (value.roles if context is None else torch.stack([
            context.conceptual_space.negate(role) for role in value.roles]))
        data = bindings(value)
        data['_operand_negated'] = not data.get('_operand_negated', False)
        from Extension import Node, Context
        from Language import NotLayer
        operator = NotLayer()
        extension = tuple(Node(operator.compose_extend(node.field), (node,), operator,
                               Context(name='not')) for node in value.extension)
        result = with_slots(replace(value, roles=roles, bindings=data, extension=extension),
                            open_slots(value), pair=(negative, positive))
        return pair(result, negative, positive, meaning=result,
                    witnesses=bindings(value).get('_thought_witnesses', ()), operand_pair=(positive, negative))
    tensor = _vector(context, value)
    extent = context.conceptual_space.extent(tensor)
    return pair(context.conceptual_space.negate(tensor), extent['support_false'], extent['support_true'],
                result_kind='concept', evidence_kind='inference')


def measure(context, arguments):
    from dataclasses import replace
    from FieldLogic import measured_difference
    from Meaning import ConceptualMeaning
    from ThoughtReferences import evidence_pair, open_slots, with_slots
    from Queries import _vector

    value = arguments['argin1']
    if isinstance(value, ConceptualMeaning):
        evidence = evidence_pair(value)
    elif isinstance(value, tuple) and len(value) == 2:
        evidence = value
    else:
        value = _vector(context, value)
        extent = context.conceptual_space.extent(value)
        evidence = extent['support_true'], extent['support_false']
    signed = measured_difference(*evidence)
    positive, negative = max(0., signed), max(0., -signed)
    if isinstance(value, ConceptualMeaning):
        from Language import MeasureLayer
        from Extension import Node, Context
        operator = MeasureLayer()
        extension = tuple(Node(operator.compose_extend(node.field), (node,), operator,
                               Context(name='measure')) for node in value.extension)
        result = with_slots(replace(value, extension=extension), open_slots(value), pair=(positive, negative))
        return pair(result, positive, negative, meaning=result, evidence_kind='inference')
    return pair(None if isinstance(value, tuple) else value, positive, negative, evidence_kind='inference')


def withhold(context, arguments):
    from dataclasses import replace
    from Meaning import ConceptualMeaning
    from ThoughtReferences import with_slots, open_slots
    from Extension import Node, Context
    from Language import NonLayer
    value = arguments['argin1']
    if isinstance(value, ConceptualMeaning):
        operator = NonLayer()
        extension = tuple(Node(operator.compose_extend(node.field), (node,), operator,
                               Context(name='non')) for node in value.extension)
        value = with_slots(replace(value, roles=torch.zeros_like(value.roles), extension=extension),
                           open_slots(value), pair=(0., 0.))
        return pair(value, meaning=value, evidence_kind='inference')
    if torch.is_tensor(value):
        return pair(torch.zeros_like(value), result_kind='concept', evidence_kind='inference')
    return pair(None, evidence_kind='inference')


def gain(context, arguments):
    from Queries import _vector
    value = _vector(context, arguments['argin1']).detach()
    magnitude = value.norm().clamp(0, 1)
    return pair(value, float(magnitude), gain=float(magnitude),
                evidence_kind='gain', result_kind='concept')
