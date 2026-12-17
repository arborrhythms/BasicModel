"""The conceptual and symbolic thought faces return content and two poles."""
import torch


def pair(value=None, positive=0., negative=0., *, witnesses=(), **metadata):
    return dict(value=value, support_true=positive, support_false=negative,
                witnesses=tuple(witnesses), **metadata)


def act(context, arguments):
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


def part(context, arguments, *, reverse=False):
    from Queries import _vector
    from Layers import Ops
    from ValueOps import visualize_part
    left, right = (_vector(context, arguments[role]) for role in ('argin1', 'argin2'))
    residual = Ops.part(left, right).detach()
    support = float(Ops.part(left, right, scalar=True))
    res = pair(residual, support, result_kind='concept', evidence_kind='meronymy')
    res['visualization'] = visualize_part(left.detach(), right.detach())
    refs = {} if context is None else dict(context.operand_references)
    a, b = refs.get('argin1'), refs.get('argin2')
    if reverse:
        a, b = b, a
    if a and b and a[0] in ('sym', 'ltm') and b[0] in ('sym', 'ltm'):
        read = getattr(context.ltm, 'relation_evidence', None)
        if read is not None:
            found = read('part', a, b, max_records=context.max_records, work=context.work)
            incomplete = found.get('incomplete', ())
            if found['support_true'] or found['support_false'] or (incomplete and 'unavailable_ltm' not in incomplete):
                return dict(found, support_true=min(support, found['support_true']),
                            value=res['value'], result_kind='concept', evidence_kind='meronymy',
                            visualization=res['visualization'])
        taxonomy = getattr(context.taxonomy, 'evidence', None)
        if taxonomy is not None and a[0] == b[0] == 'sym':
            found = taxonomy(a, b, max_nodes=context.max_nodes, max_records=context.max_records,
                max_steps=context.max_steps, max_expansions=context.max_expansions, work=context.work)
            if found.get('incomplete'):
                # A bounded search without witnesses leaves the direct
                # geometric reading available, marked as incomplete.
                res['incomplete'] = found['incomplete']
            if found['support_true'] or found['support_false']:
                paths = (*found.get('path', ()), *found.get('against_path', ()))
                # A taxonomy path bounds graded containment. Even a
                # certain edge need not cover the entire operand. An
                # explicit counter-witness retains its independent lane.
                return dict(found, support_true=min(support, found['support_true']),
                            witnesses=tuple(edge.owner for edge in paths),
                            value=res['value'], result_kind='concept', evidence_kind='taxonomy',
                            visualization=res['visualization'])
    coverage = None if context is None else getattr(context.conceptual_space, 'containment', None)
    lanes = None if coverage is None else coverage(left, right)
    if lanes is not None:
        res['support_true'], res['support_false'] = lanes
    return res


def has_a(context, arguments):
    # Surface order is whole, member. The evidence face reads member, whole.
    return part(context, {'argin1': arguments['argin2'], 'argin2': arguments['argin1']}, reverse=True)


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
    """Read an ordered conditional without executing its consequent."""
    return context.ltm.relation_evidence('implies', arguments['argin1'], arguments['argin2'],
        max_records=context.max_records, work=context.work)


def infer(context, arguments):
    from ThoughtInference import derive
    result = derive(context, arguments)
    result['effect_form'] = ('search' if len(arguments) == 1 else
        'selection' if getattr(context, 'intuition_rule', None) is not None else 'derivation')
    return result


def intuit(context, arguments):
    ref = dict(context.operand_references).get('argin1')
    operand = ref[1] if ref and ref[0] == 'sym' else arguments['argin1']
    result, written = context.conceptual_space.intuition(operand, row=context.row, work=context.work)
    if result is None:
        return pair(None, knowing_written=False, learned_field=False, evidence_kind='intuition')
    positive, negative = result.detach().reshape(-1, 2).amax(0).tolist()
    return pair(None, positive, negative, knowing_written=written, learned_field=True, evidence_kind='intuition')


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
    reference = dict(context.operand_references).get('argin1')
    if reference and reference[0] == 'ltm' and hasattr(context.ltm, 'end_evidence'):
        found = context.ltm.end_evidence(reference, max_records=context.max_records, work=context.work)
        return dict(found, value=value.detach(), result_kind='concept', evidence_kind='existence')
    if hasattr(context.ltm, 'existence_evidence'):
        from Meaning import ConceptualMeaning
        if reference and reference[0] == 'sym':
            from Extension import ConceptSet, Node
            ids = value.new_tensor([reference[1]], dtype=torch.long)
            node = Node(ConceptSet(ids, value.new_tensor([[1., 0.]])))
            description = ConceptualMeaning.from_description(
                value, extension=(node,), role_refs=(reference, None, None), sentence_kind='idea')
        else:
            description = ConceptualMeaning.from_description(value, sentence_kind='idea')
        found = context.ltm.existence_evidence(description, max_records=context.max_records, work=context.work)
        # As in part: without a memory to read, the conceptual presence
        # answers instead of an empty existence reading.
        if 'unavailable_ltm' not in found.get('incomplete', ()):
            return dict(found, value=value.detach(), result_kind='concept', evidence_kind='existence')
    extent = context.conceptual_space.extent(value)
    return dict(extent, result_kind='concept', evidence_kind='conceptual-presence', witnesses=())


def recall(context, arguments):
    from dataclasses import replace
    from ThoughtReferences import bindings
    requested = arguments['argin1']
    subject = bindings(requested).get('_subgoal_subject')
    if subject is not None:
        requested = replace(requested, role_refs=(subject, *requested.role_refs[1:]))
    references = tuple(ref for _, ref in context.operand_references if ref and ref[0] == 'ltm')
    result = context.ltm.recall(requested,
        max_records=context.max_records, work=context.work, references=references)
    # An empty read still owns the question it actually read. The controller
    # can leave that content unanswered without turning this executable
    # request (operator plus operand) into a purported semantic conclusion.
    return dict(result, requested_meaning=requested)


def ask(context, arguments):
    from ThoughtReferences import has_open_slots
    from ValueOps import visualize_ask
    requested = arguments['argin1']
    if has_open_slots(requested) and callable(context.continuation):
        found = returned_subgoal(context.continuation(requested))
    else:
        references = tuple(ref for _, ref in context.operand_references if ref and ref[0] == 'ltm')
        found = context.ltm.recall(requested, max_records=context.max_records,
                                     work=context.work, references=references, cache=False)
    out = dict(found, requested_meaning=requested)
    # The supplied description already owns its role vectors. Ask has no
    # capability to dereference a concept in the underlying store.
    q_vec = dict(context.operand_values).get('argin1')
    if q_vec is not None:
        val = out.get('value')
        field = val if torch.is_tensor(val) and val.shape == q_vec.shape else q_vec
        out['visualization'] = visualize_ask(field.detach(), q_vec.detach())
    return out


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
    if torch.is_tensor(signed):
        positive, negative = signed.relu(), (-signed).relu()
    else:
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


def measure_select(wordlines, *, collapse=False):
    """Measure wordlines independently by default (``collapse=False``).

    When ``collapse=True`` (opt-in Exit Experiment flag ``measureCollapseWordlines``),
    select the single winning wordline with largest decisive ``|p - n|`` margin
    and suppress competing wordlines.
    """
    from FieldLogic import measured_difference
    measured = []
    for item in wordlines:
        if isinstance(item, dict):
            p = float(item.get('support_true', item.get('positive', 0.0)))
            n = float(item.get('support_false', item.get('negative', 0.0)))
            state_ord = float(item.get('state', 0.0))
            payload = item.get('value')
        elif isinstance(item, tuple) and len(item) >= 2:
            if len(item) == 3 and isinstance(item[1], (tuple, list)):
                state_ord = float(item[0])
                p, n = float(item[1][0]), float(item[1][1])
                payload = item[2]
            else:
                state_ord = 0.0
                p, n = float(item[0]), float(item[1])
                payload = item[2] if len(item) > 2 else None
        else:
            raise ValueError('measure_select expects (pos, neg) or wordline dicts')
        signed = float(measured_difference(p, n))
        measured.append(dict(
            state=state_ord,
            support_true=max(0.0, signed),
            support_false=max(0.0, -signed),
            margin=abs(signed),
            value=payload,
        ))
    if not measured or not collapse:
        return tuple(measured)
    best_idx = max(range(len(measured)), key=lambda i: measured[i]['margin'])
    winner = dict(measured[best_idx], collapsed=True, surviving_index=best_idx)
    return (winner,)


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


def boundary(context, arguments):
    """The Whole Part §2.3.2 / Eq. 3.16: contiguous whole containing both parts and no other."""
    from Queries import _vector
    left, right = (_vector(context, arguments[role]) for role in ('argin1', 'argin2'))
    refs = dict(getattr(context, 'operand_references', ()))
    args = [arguments[role] if isinstance(arguments[role], tuple) else refs.get(role)
            for role in ('argin1', 'argin2')]
    finder = getattr(context.conceptual_space, 'boundary_whole', None)
    if callable(finder):
        named = all(isinstance(ref, tuple) and len(ref) == 2 and ref[0] == 'sym' for ref in args)
        whole, pos, neg, witnesses = (finder(left, right, references=args) if named
                                       else finder(left, right))
        return pair(whole, pos, neg, witnesses=witnesses,
                    operands=(left, right), result_kind='concept', evidence_kind='meronymy')
    from Layers import Ops
    pos = float(Ops.part(left, right, scalar=True))
    neg = float(Ops.boundary(left, right, scalar=True))
    return pair(torch.maximum(left, right).detach().clone(), pos, neg,
                operands=(left, right), result_kind='concept', evidence_kind='meronymy')


def _identity_face(context, arguments, operation):
    from Extension import ConceptSet, restrict
    from Queries import _vector
    owner = getattr(context.conceptual_space, 'raw_space', lambda: None)()
    left = _vector(context, arguments['argin1'])
    right = _vector(context, arguments['argin2'])
    if owner is None:
        score = float(context.conceptual_space.equal(left, right))
        return pair(left.detach().clone(), score, 1.0 - score,
                    operands=(left, right), result_kind='concept', evidence_kind='conceptual-identity')
    # Map operands onto their nearest active concept ids when ConceptSets are unavailable.
    refs = dict(getattr(context, 'operand_references', ()))
    def _as_set(role, raw_arg, vec):
        ref = raw_arg if (isinstance(raw_arg, tuple) and len(raw_arg) == 2 and isinstance(raw_arg[1], int)) else refs.get(role)
        if isinstance(ref, tuple) and len(ref) == 2 and isinstance(ref[1], int):
            cid = int(ref[1])
            return ConceptSet(vec.new_tensor([cid], dtype=torch.long), vec.new_tensor([[1.0, 0.0]]))
        score = owner.similarity_codebook(vec[None])[0]
        top = int(score.argmax().item()) if score.numel() else -1
        cid = owner.concept_id_at_row(top) if top >= 0 and hasattr(owner, 'concept_id_at_row') else None
        if cid is None:
            return ConceptSet(vec.new_zeros((0,), dtype=torch.long), vec.new_zeros((0, 2)))
        return ConceptSet(vec.new_tensor([int(cid)], dtype=torch.long), vec.new_tensor([[1.0, 0.0]]))
    cand = _as_set('argin1', arguments['argin1'], left)
    ref = _as_set('argin2', arguments['argin2'], right)
    res = restrict(owner, cand, ref, operation)
    if len(res.values):
        pos = float(res.values[:, 0].amax().clamp(0.0, 1.0).item())
        neg = float(res.values[:, 1].amax().clamp(0.0, 1.0).item())
    else:
        pos, neg = 0.0, 0.0
    return pair(left.detach().clone(), pos, neg,
                operands=(left, right), result_kind='concept', evidence_kind='conceptual-identity')


def internal_identity(context, arguments):
    return _identity_face(context, arguments, 'internalIdentity')


def external_identity(context, arguments):
    return _identity_face(context, arguments, 'externalIdentity')


def referential_identity(context, arguments):
    return _identity_face(context, arguments, 'referentialIdentity')
