"""Bind grammar operands from the ordinary episode's checked serial results."""
from dataclasses import replace
from collections import deque
import torch

from ThoughtReferences import bindings, evidence_pair, fill, has_open_slots, open_slots, with_slots


def slots(records):
    """A result slot is its content, two poles, witnesses and producing action."""
    return tuple(record.result for record in records
                 if record.kind in ('thought', 'return') and record.result is not None)


def materialize(result):
    """Materialize returned content without inventing an answer to a read."""
    from Queries import _freeze_boundary_value
    from Meaning import ConceptualMeaning
    evidence = dict(result.evidence)
    if result.semantic_id in ('remember', 'intuit', 'act') or evidence.get('pushed'):
        return result  # These effects have no returned semantic operand.
    meaning = evidence.get('meaning')
    if meaning is None:
        frames = evidence.get('frames', ())
        if frames:
            meaning = frames[0]['meaning']
        elif torch.is_tensor(evidence.get('value')) and evidence['value'].ndim == 1:
            meaning = ConceptualMeaning.from_description(evidence['value'], sentence_kind='idea',
                                                        order=evidence.get('order'))
        elif result.semantic_id in ('remember', 'infer', 'intuit'):
            # An empty or cut-off read has no returned content. Its request
            # can name a temporary question occurrence; treating that as an
            # answer would bind the question's own address into the goal.
            return result
        else:
            meaning = (result.request.constituents[0] if len(result.request.constituents) == 1
                       else result.request)
    if evidence.get('reference') is not None and evidence.get('binding_value') is not None:
        # A selected symbolic read supplies a checked filling. Resolve it
        # before storing its meaning, whose open slots correctly carry zero trust.
        meaning = fill(meaning, evidence, witnesses=evidence.get('witnesses', ()),
                       operation=result.semantic_id)
    # The native existence reader produces one complete idea. Only
    # untyped results need classification by their occupied operands.
    if meaning.sentence_kind is None and sum(meaning.role_mask_flags()) == 2:
        meaning = replace(meaning, sentence_kind='relation')
    data = bindings(meaning)
    data['_producing_operation'] = result.semantic_id
    data['_thought_witnesses'] = tuple(evidence.get('witnesses', ()))
    meaning = with_slots(replace(meaning, bindings=data), open_slots(meaning),
        pair=(evidence.get('support_true', 0.), evidence.get('support_false', 0.)))
    evidence['meaning'] = meaning
    return replace(result, evidence=_freeze_boundary_value(evidence))


def relation(registry, meaning):
    try:
        name = registry.signature_for(meaning, verify_reference=False).operation.semantic_id
    except (TypeError, ValueError):
        return bindings(meaning).get('_query_relation')
    return {'part': 'part', 'isPart': 'part', 'isEqual': 'equal'}.get(name)


def query_pattern(goal, kind, left, right, values=None, excluded=()):
    refs = (left, goal.role_refs[1], right)
    roles = goal.roles.clone()
    if values is not None:
        roles[0] = values.to(roles)
    mask = goal.role_mask.clone()
    mask[0], mask[2] = left is not None, right is not None
    data = bindings(goal)
    data['_query_relation'] = kind
    data['_query_exclude'] = tuple(excluded)
    return with_slots(replace(goal, roles=roles, role_mask=mask,
                            role_refs=refs, bindings=data),
                    (('referent', 2),) if right is None else (), pair=(0., 0.), source_evidence=(0., 0.))


def candidates(registry, root, active, current, records, descriptions=(), *, stm, operands=(),
               focused=False, chooser=None):
    """The thought operations that can be taken next: those of
    :func:`_candidates` whose operator runs (``OperatorControl.runs``, the
    flags set by ``rulesAvailable`` and raised by ``make_available``)."""
    requests = _candidates(registry, root, active, current, records, descriptions,
                           stm=stm, operands=operands, focused=focused)
    owner = getattr(registry, '_rule_owner', None)
    if owner is None:
        return requests
    # A closed field always has its stop column. Its resident chooser
    # already masks unavailable operations against this exact rule table.
    # An open field still needs the advancing operations for can_conclude.
    if (focused and getattr(chooser, '_rule_owner', None) is owner
            and not has_open_slots(current)):
        return requests
    names = list(dict.fromkeys(request.semantic_id for request in requests))
    if not names:
        return ()
    if hasattr(owner, 'rule_available') and hasattr(owner, 'rule_names'):
        avail = owner.rule_available
        cache = getattr(owner, '_rule_available_host_cache', None)
        if cache is None or cache[0] != id(avail) or cache[1] != avail._version:
            cache = (id(avail), avail._version, tuple(bool(x) for x in avail.tolist()))
            owner._rule_available_host_cache = cache
        name_to_idx = getattr(owner, '_rule_name_index', None)
        if name_to_idx is None:
            name_to_idx = {n: i for i, n in enumerate(owner.rule_names)}
            owner._rule_name_index = name_to_idx
        flags = cache[2]
        running = {name for name in names if flags[name_to_idx[name]]}
    else:
        running = {name for name in names if bool(owner.runs(name))}
    return tuple(request for request in requests if request.semantic_id in running)


def _candidates(registry, root, active, current, records, descriptions=(), *, stm, operands=(), focused=False):
    from Queries import GrammarRequest
    results = slots(records)
    meanings = tuple(result.evidence.get('meaning') for result in results)
    meanings = tuple(value for value in meanings if value is not None)
    premises, matched = (), None
    focused = (focused and current.role_refs[1] is None and not has_open_slots(current)
               and all(m.role_refs[k] is None for m in (root, active, current, *meanings)
                       for k in (0, 2)))
    if stm is not None and hasattr(stm, 'state'):
        from ThoughtChunks import held, focused_points
        row = getattr(registry, '_thought_row', 0)
        points = focused_points(stm, row) if focused else None
        if points is None:
            premises = held(stm, row)
        else:
            premises, matched = points
        resident = dict(premises)
        meanings = tuple(resident[when] if when in resident else value
            for value in meanings
            if (when := bindings(value).get('_chunk_when')) is None
                or (when in resident and resident[when].role_refs == value.role_refs))
    # Existing grammatical alternatives also bind to each result slot.
    # Every operator the registry offers is a candidate, an open root or not:
    # what holds one back is only what it reads.
    emissions = ((*operands, *meanings, current)
                 if 'act' in registry.executable_operation_ids else ())
    requests = list(registry.controller_candidates(root, active, current,
        descriptions=descriptions, result_meanings=meanings, emissions=emissions,
        focused=focused, premises=premises, matched=matched))
    if 'infer' in registry.executable_operation_ids:
        for index, (where, premise) in enumerate(premises):
            from Intuition import held_terms
            terms = held_terms(premise)
            if not terms:
                request = registry.form('infer', premise, open_roles=('argin2',))
                requests.append(GrammarRequest(registry.operation_spec('infer'),
                    request, ('argin2',), None if matched is None else matched[index]))
                continue
            for term, pair in zip(terms, bindings(premise)['_intuition_firings'], strict=True):
                request = registry.form('infer', premise, premise)
                refs = (request.role_refs[0], request.role_refs[1], term.rule)
                data = dict(bindings(request), _intuition_rule=term.rule)
                roles = request.roles.clone()
                roles[2] = term.meaning.roles[term.meaning.role_mask].amax(0)
                request = with_slots(replace(request, roles=roles, role_refs=refs, bindings=data), (), pair=pair)
                requests.append(GrammarRequest(registry.operation_spec('infer'), request, ()))
        for where, rule in premises:
            if not bindings(rule).get('_rule_row') or not bool(rule.role_mask[2]):
                continue
            for premise_where, premise in premises:
                if premise_where == where:
                    continue
                for operation, operands in (('infer', (premise, rule)),
                                            ('inferBackward', (rule, premise))):
                    request = registry.form(operation, *operands)
                    requests.append(GrammarRequest(registry.operation_spec('infer'), request, ()))
    if 'bind' in registry.executable_operation_ids:
        attempted = {result.evidence.get('binding_role') for result in results
                     if result.semantic_id == 'bind'}
        # Execution refreshes a chunk operand from STM. A working view
        # can still name a site that has since been filled or evicted.
        # Offer only sites shared by the request and its live operand.
        when = bindings(current).get('_chunk_when')
        live = current if when is None else dict(premises).get(when)
        sites = () if live is None else open_slots(live)
        for kind, role in open_slots(current):
            if kind != 'referent' or role in attempted or (kind, role) not in sites:
                continue
            operand = replace(current, bindings=dict(bindings(current), _bind_role=role))
            requests.append(GrammarRequest(registry.operation_spec('bind'),
                registry.form('bind', operand), (role,)))
    if 'remember' not in registry.executable_operation_ids:
        return tuple(requests)
    kind = relation(registry, root)
    patterns = [current]
    from ThoughtChunks import recalled
    frames = () if stm is None or not hasattr(stm, 'state') else recalled(stm, getattr(registry, '_thought_row', 0), premises=premises)
    excluded = tuple(frame['occurrence'] for frame in frames)
    if kind is None:
        data = bindings(current)
        data['_query_exclude'] = tuple(dict.fromkeys((*data.get('_query_exclude', ()), *excluded)))
        patterns = [replace(current, bindings=data)]
        if data.get('_equality'):
            free = [role for tag, role in open_slots(current) if tag == 'referent']
            bound = [role for tag, role in data.get('_bound_roles', ()) if tag == 'referent']
            roles = free or bound
            if len(roles) == 1 and roles[0] in (0, 2):
                role = 2-roles[0] if free else roles[0]
                pattern = query_pattern(current, 'equal', current.role_refs[role], None,
                                        current.roles[role], excluded)
                patterns.append(replace(pattern, bindings=dict(bindings(pattern), _query_components=True)))
    if kind is not None:
        left, right = root.role_refs[0], root.role_refs[2]
        patterns = [query_pattern(root, kind, left, right),
                    query_pattern(root, kind, left, None, excluded=excluded)]
        if has_open_slots(root):
            patterns.append(query_pattern(root, kind, None, right, excluded=excluded))
        if bindings(current).get('_subgoal_subject') is not None:
            patterns.insert(0, current)
        if kind == 'implies':
            patterns.insert(0, query_pattern(root, 'truth', left, None))
        for frame in frames:
            meaning = frame['meaning']
            if meaning.role_refs[2] is not None:
                patterns.extend((
                    query_pattern(root, kind, meaning.role_refs[2], right, meaning.roles[2]),
                    query_pattern(root, kind, meaning.role_refs[2], None, meaning.roles[2], excluded)))
    seen = set()
    for pattern in patterns:
        key = (pattern.role_refs, pattern.bindings)
        if key in seen:
            continue
        seen.add(key)
        request = registry.form('remember', pattern)
        requests.append(GrammarRequest(registry.operation_spec('remember'), request, ()))
    return registry.field_candidates(requests)


def completion_result(meaning, result, *, applied=True):
    """A finish carries a proof only when it concludes that proof's value.

    A returned subgoal can leave its caller unchanged. Its checked proof stays
    on the return record; it cannot certify the caller's different proposition.
    Evidence pairs are deliberately not compared here: a changed pair on the
    same proposition must still fail strict replay.
    """
    if result is None or not any(name in result.evidence for name in
            ('derivation', 'intuition_derivation', 'pervasion_derivation', 'operand_pair')):
        return result
    # Integration may deliberately retain the incoming goal after an empty
    # search. Equal anonymous coordinates do not make that attempt its proof.
    # The checked result remains on the operation's own history record.
    if not applied:
        return None
    supplied = result.evidence.get('meaning')
    if supplied is None:
        raise ValueError('a checked thought proof requires its concluded meaning')

    def same(left, right):
        return (left.role_refs == right.role_refs and left.polarity == right.polarity
                and bindings(left).get('_thought_witnesses', ()) ==
                    bindings(right).get('_thought_witnesses', ())
                and open_slots(left) == open_slots(right)
                and torch.equal(left.role_mask, right.role_mask)
                and torch.equal(left.roles, right.roles)
                and len(left.constituents) == len(right.constituents)
                and all(same(a, b) for a, b in zip(left.constituents, right.constituents)))

    return result if same(meaning, supplied) else None


def integrate(registry, goal, result, records, *, stm, work=None):
    """Compose witnesses already read into serial slots; never search LTM here."""
    if result is None or result.semantic_id == 'act':
        return goal
    if result.semantic_id == 'remember' or result.evidence.get('knowing_written') or result.evidence.get('pushed'):
        # System 1 changes the field or loads STM. A later selected operation
        # reads that state; this effect is not itself a concluded operand.
        try:
            same = registry.signature_for(goal, verify_reference=False).operation.semantic_id == result.semantic_id
        except (TypeError, ValueError):
            same = False
        requested = result.evidence.get('requested_meaning')
        return requested if same and requested is not None else goal
    if (result.semantic_id in ('infer', 'intuit')
            and not (result.support_true or result.support_false)
            and not result.evidence.get('derivation')):
        # An empty learned field or rule search supplies no conclusion.
        return goal
    if result.semantic_id in ('infer', 'intuit'):
        return result.evidence.get('meaning', goal)
    if (result.semantic_id == 'remember' and bindings(goal).get('_subgoal_subject') is not None
            and result.evidence.get('meaning') is not None):
        return result.evidence['meaning']
    if result.semantic_id == 'bind' and result.evidence.get('meaning') is not None:
        return result.evidence['meaning']
    witnesses = result.evidence.get('witnesses', ())
    try:
        signature = registry.signature_for(goal, verify_reference=False)
        same = signature.operation.semantic_id == result.semantic_id
    except (TypeError, ValueError):
        same = False
    if same and result.semantic_id == 'remember' and result.evidence.get('meaning') is None:
        requested = result.evidence.get('requested_meaning')
        if requested is None:
            return goal  # A cutoff before the face ran did not read its operand.
        return with_slots(requested, open_slots(requested), pair=(0., 0.), source_evidence=(0., 0.))
    if same and result.semantic_id in ('remember', 'isTrue') and result.evidence.get('meaning') is not None:
        return result.evidence['meaning']
    if (same and result.semantic_id in ('exist', 'gain', 'not', 'remember')
            and result.evidence.get('meaning') is not None
            and (result.support_true > 0 or result.support_false > 0)):
        value = result.evidence['meaning']
        return with_slots(value, open_slots(value),
                          pair=(result.support_true, result.support_false))
    if same and result.request.role_refs == goal.role_refs:
        return fill(goal, result, witnesses=witnesses, operation=result.semantic_id)
    kind = relation(registry, goal)
    if kind is None:
        if result.semantic_id == 'remember':
            from ThoughtBinding import integrate as bind_region
            aligned = bind_region(goal, result,
                tuple(item for item in slots(records) if item is not result))
            if aligned is not None:
                return aligned
            if not has_open_slots(goal):
                # A retrieved object's evidence belongs to that object. It
                # cannot revise an unrelated closed field merely because a
                # query was selected while considering the field. Checked
                # operation/equality proofs are handled above; fill below
                # has an actual open site to receive a returned reference.
                return fill(goal, {}, operation=result.semantic_id)
            return fill(goal, result, witnesses=witnesses, operation=result.semantic_id)
        return goal
    results = (*slots(records), result)
    from ThoughtChunks import recalled
    frames = () if stm is None or not hasattr(stm, 'state') else recalled(stm, getattr(registry, '_thought_row', 0))
    left, target = goal.role_refs[0], goal.role_refs[2]
    edges = {}
    for frame in frames:
        readings = frame.get('readings', ())
        if kind == 'equal' and 'equality' not in readings:
            continue
        if kind == 'implies' and 'conditional' not in readings:
            continue
        if len(frame.get('refs', ())) != 2:
            continue
        meaning = frame['meaning']
        a, b = meaning.role_refs[0], meaning.role_refs[2]
        if a is not None and b is not None:
            edges.setdefault(a, []).append((b, frame))
            if kind == 'equal':
                edges.setdefault(b, []).append((a, frame))
    proof, support = (), 1.
    if kind == 'implies':
        premises = [frame for frame in frames if int(frame['meaning'].role_mask.sum()) == 1
                    and (frame['meaning'].role_refs[0] == left or frame['occurrence'] == left)]
        if not premises:
            return goal
        premise = max(premises, key=lambda frame:frame['evidence'][0])
        proof, support = (premise['occurrence'],), premise['evidence'][0]
    pending = deque([(left, proof, support)])
    visited = set()
    while pending:
        point, path, strength = pending.popleft()
        if point in visited:
            continue
        visited.add(point)
        for next_point, frame in edges.get(point, ()):
            proof = (*path, frame['occurrence'], *frame.get('temporal_witnesses', ()))
            positive = min(strength, frame['evidence'][0])
            if next_point == target and positive > 0:
                return fill(goal, dict(support_true=positive, support_false=0.),
                            witnesses=proof, operation=kind if kind in ('part', 'equal') else 'infer')
            if positive > 0:
                pending.append((next_point, proof, positive))
    return goal


def write(model, meaning, *, row, _active=None, _bound=None):
    """The thought writer admits only conclusions and unresolved questions."""
    store = getattr(getattr(model, 'symbolSpace', None), 'ltm_store', None)
    if store is None:
        return None
    registry = getattr(model, 'grammatical_thoughts', None)
    def operation(value):
        name = relation(registry, value) if registry is not None else None
        if name is None and registry is not None:
            try:
                name = registry.signature_for(value, verify_reference=False).operation.semantic_id
            except (ValueError, TypeError):
                pass
        return name
    # A kept assertion or unresolved question uses the ordinary semantic
    # pair writer. Its operands keep their existing identities.
    # A query/bind conclusion records its witnessed proof occurrence. The
    # relation it read is not a newly selected composing operation, and its
    # working binding must not mint another Part or grammatical occupation.
    data = bindings(meaning)
    read_result = data.get('_producing_operation') in ('remember', 'bind', 'infer')
    if read_result and data.get('_chain_view') and not data.get('_bound_roles'):
        # An unchanged recalled chain keeps its own entry and percept time.
        # A filled working variable still takes the inference path below.
        for reference in data.get('_thought_witnesses', ()):
            location = store.location(reference)
            if not isinstance(location, tuple):
                continue
            retained = store.meaning_of(location)
            if (retained.role_refs == meaning.role_refs
                    and torch.equal(retained.role_mask, meaning.role_mask)
                    and torch.equal(retained.roles, meaning.roles)):
                return location
    # The last attempted read can be empty, leaving a canonical relation
    # unchanged. Only a checked filling selects the binding writer; an
    # unbound relation still belongs to the ordinary semantic-chain writer.
    read_binding = read_result and any(
        kind == 'referent' for kind, _role in data.get('_bound_roles', ()))
    if (int(meaning.role_mask.sum()) > 1 and (has_open_slots(meaning) or not read_binding)
            and operation(meaning) in ('part', 'equal', 'define', 'equals', 'comprises', 'is-a', 'has-a', 'implies')):
        from ClauseRow import Clause, Composition, predicate_identity
        active, clauses = set(), {}
        def clause(value):
            if id(value) in active:
                raise ValueError('thought constituent cycle or depth limit')
            if id(value) in clauses:
                return clauses[id(value)]
            if len(active) > 64:
                raise ValueError('thought constituent cycle or depth limit')
            active.add(id(value))
            store._validate_local_references(value)
            children = [clause(child) for child in value.constituents]
            name = operation(value)
            if name in ('part', 'equal', 'define', 'equals', 'comprises', 'is-a', 'has-a', 'implies'):
                refs = []
                for role in (0, 2):
                    reference = value.role_refs[role]
                    if reference is not None and reference[0] == 'name':
                        # A reading name is a working MTM address. Persist
                        # its promoted symbol or an actual retained mention,
                        # never the transient name in a native Part edge.
                        owner = store._concept_owner()
                        pool = owner.mtm
                        token = pool.token_of(reference)
                        if token is None:
                            raise ValueError('a concluded Part argument names an unavailable MTM identity')
                        entry = pool.entries[token]
                        if entry.symbol is not None:
                            reference = ('sym', entry.symbol)
                        else:
                            reference = next((address for address in reversed(entry.occurrences)
                                if isinstance(store.location(address), int)), None)
                            if reference is None:
                                raise ValueError('a concluded Part argument names an identity without a retained occurrence')
                    if reference is not None and reference[0] == 'sym':
                        refs.append(int(reference[1]))
                    elif reference is not None and reference[0] == 'constituent':
                        refs.append(('clause', reference[1]))
                    elif reference is not None and reference[0] == 'ltm':
                        # A resolved identity can be an occurrence, including
                        # a value supplied by a preceding kept close. The
                        # ordinary writer already resolves its address.
                        location = store.location(reference)
                        if type(location) is not int:
                            raise ValueError('a concluded Part argument names an unavailable occurrence')
                        from Occurrence import operand_name
                        refs.append(operand_name(store.row_name(location)))
                    elif reference is None and ('referent', role) in open_slots(value):
                        from Meaning import ConceptualMeaning
                        data = {'_open_references': (('referent', 0),)}
                        forwards = tuple((0, name) for slot, name in bindings(value).get('_forward_references', ()) if slot == role)
                        if forwards:
                            data['_forward_references'] = forwards
                        pending = replace(ConceptualMeaning.from_description(value.roles[role]), bindings=data)
                        refs.append(('clause', len(children)))
                        children.append(Clause(pending, point=value.roles[role]))
                    else:
                        raise ValueError('a concluded Part argument requires a symbol, occurrence or its derivation')
                result = Clause(value, relation=name,
                    refs=(refs[0], predicate_identity(name), refs[1]), children=tuple(children),
                    evidence=evidence_pair(value))
            else:
                point = value.roles[0]
                minted = bindings(value).get('_producing_operation') == 'mint'
                result = Clause(value, point=point, children=tuple(children), minted=minted,
                    order=value.order if value.order is not None else int(minted), evidence=evidence_pair(value),
                    composition=Composition(point, order=value.order if value.order is not None else int(minted)))
            active.remove(id(value))
            clauses[id(value)] = result
            return result
        from EpisodicMemory import for_meaning
        result = store.write_clause(clause(meaning), evidence=evidence_pair(meaning), stream=row,
                                    episode=for_meaning(store,meaning))
        # A kept thought can create the same defining relation as an input
        # close. Finish its witnesses while that relation is retained;
        # deferring them to the next sentence crosses epoch withdrawal.
        from FamiliarTier import finish_definitions
        finish_definitions(store._concept_owner())
        return result
    # A failed bind may return the working request itself. Keep it in
    # STM when it has neither an admissible chain (handled above) nor
    # a filled role. An attempted search is not a new proposition.
    if (data.get('_producing_operation') == 'bind' and '_bind_role' in data
            and not read_binding and has_open_slots(meaning)):
        return None
    if _active is None:
        visited, checking = set(), set()
        def check(value):
            if id(value) in checking or len(checking) > 64:
                raise ValueError('thought constituent cycle or depth limit')
            if id(value) in visited:
                return
            store._validate_local_references(value)
            checking.add(id(value))
            for child in value.constituents:
                check(child)
            checking.remove(id(value))
            visited.add(id(value))
        check(meaning)
        if len(store) + len(visited) > store.capacity:
            raise OverflowError('thought row capacity exhausted; forgetting is required')
    identity, point = None, None
    owner_ref = store.__dict__.get('_concept_owner')
    owner = None if owner_ref is None else owner_ref()
    if int(meaning.role_mask.sum()) > 1:
        # A checked binding's result is the value of its filled variable.
        # The other working roles are the request, not durable structure.
        data = bindings(meaning)
        filled = [role for tag, role in data.get('_bound_roles', ()) if tag == 'referent']
        if has_open_slots(meaning) or not filled:
            raise ValueError('a multi-role thought requires a semantic chain or a checked binding')
        role = filled[-1]
        point = meaning.roles[role]
        identity = meaning.role_refs[2-role] if (data.get('_equality') or data.get('_producing_operation') == 'infer') and role in (0, 2) else meaning.role_refs[role]
        data['_bound_roles'] = (('referent', 0),)
        # The bound answer and the identity whose value changed are distinct
        # semantic bindings. Neither is a grammatical component of the idea.
        data['_bound_references'] = ((0, meaning.role_refs[role]),)
        data['_open_references'] = ()
        data.pop('_forward_references', None)
        data.pop('_chain_view', None)
        if identity is not None:
            data['_identity'] = identity
        from Meaning import ConceptualMeaning
        meaning = replace(ConceptualMeaning.from_description(point), bindings=data,
            scope=meaning.scope, polarity=meaning.polarity, constituents=meaning.constituents, order=meaning.order)
    active = set() if _active is None else _active
    bound = {} if _bound is None else _bound
    if id(meaning) in active or len(active) > 64:
        raise ValueError('thought constituent cycle or depth limit')
    active.add(id(meaning))
    if meaning.constituents:
        needed = set()
        def referenced(item):
            if isinstance(item, tuple):
                if item and item[0] == 'constituent':
                    needed.add(item[1])
                else:
                    for value in item:
                        referenced(value)
        for value in meaning.metadata().values():
            referenced(value)
        references = {}
        for position in sorted(needed):
            child = meaning.constituents[position]
            if id(child) not in bound:
                value = child if has_open_slots(child) or evidence_pair(child) != (0., 0.) else with_slots(child, open_slots(child), pair=(0., 0.), source_evidence=(0., 0.))
                index = write(model, value, row=row, _active=active, _bound=bound)
                bound[id(child)] = store.occurrence_of(index)
            references[position] = bound[id(child)]
        def remap(item):
            if isinstance(item, tuple):
                if item and item[0] == 'constituent':
                    return references[item[1]]
                return tuple(remap(value) for value in item)
            return item
        from Meaning import ConceptualMeaning
        original = meaning
        meaning = ConceptualMeaning(meaning.roles, meaning.role_mask,
            **{key: remap(value) for key, value in meaning.metadata().items()})
        active.remove(id(original))
    else:
        active.remove(id(meaning))
    from EpisodicMemory import for_meaning
    alloc = None if owner is None else getattr(owner, '_concept_allocator', None)
    # A free composition has no allocator entry. Its order belongs to the
    # grammatical result, not to the head word or an episodic member.
    idea_order = meaning.order
    if idea_order is None and alloc is not None:
        for reference in meaning.role_refs:
            if isinstance(reference, tuple) and reference[:1] == ('sym',):
                reference = reference[1]
            if isinstance(reference, int) and reference > 0:
                level = alloc.order_of(reference)
                if level >= 0:
                    idea_order = level
                    break
    if idea_order is None:
        idea_order = 0  # an uncomposed, unnamed observation
    # The stored referent is sufficient to join this occurrence on recall.
    return store.append_meaning(meaning, evidence=evidence_pair(meaning),
                                entry=for_meaning(store, meaning), order=idea_order)


def same_operands(left, right):
    """An unchanged result may retain the original operand tensors."""
    if left is right or (left.roles is right.roles and left.role_mask is right.role_mask):
        return True
    if left.roles.shape != right.roles.shape:
        return False
    return bool((left.role_mask == right.role_mask).all() & (left.roles == right.roles).all())


def commit(model, result, *, row, admitted=None, unkept=False):
    """Publish only the kept walk, after both complete trials were compared.
    ``unkept``: the walk left its input as it was and no row holds that
    input, so only what the walk derived on the way is written."""
    components = getattr(model._concept_owner(), 'components', None)
    derived = {}
    def resolved_witnesses(meaning):
        data = bindings(meaning)
        data['_thought_witnesses'] = tuple(derived.get(ref, ref)
            for ref in data.get('_thought_witnesses', ()))
        return replace(meaning, bindings=data)
    for record in result.records:
        if record.kind == 'return' and record.meaning is not None and not open_slots(record.meaning):
            # A direct child lookup supplies evidence to its caller; it is
            # not a newly derived proposition. Derived returns are published
            # first so the parent's proof can cite their native occurrences.
            if bindings(record.meaning).get('_direct_binding'):
                continue
            index = write(model, resolved_witnesses(record.meaning), row=row)
            witness = None if record.result is None else record.result.evidence.get('derivation_witness')
            if index is not None and witness is not None:
                derived[witness] = model.symbolSpace.ltm_store.occurrence_of(index)
    if unkept:
        return None
    result = replace(result, meaning=resolved_witnesses(result.meaning))
    store = getattr(getattr(model, 'symbolSpace', None), 'ltm_store', None)
    occurrence = bindings(result.meaning).get('_query_occurrence')
    prior = None if store is None or occurrence is None else store.location(occurrence)
    # An unresolved working read never rewrites its source. There is no
    # reason to materialize the prior meaning or compare its tensor content.
    if prior is not None and (prior == admitted or has_open_slots(result.meaning)):
        return prior
    if prior is not None:
        retained = store.meaning_of(prior)
        current = result.meaning
        if (retained is not None and retained.role_refs == current.role_refs
                and retained.polarity == current.polarity and retained.scope == current.scope
                and retained.sentence_kind == current.sentence_kind
                and evidence_pair(retained) == evidence_pair(current)
                and open_slots(retained) == open_slots(current)
                and same_operands(retained, current)):
            # Any selected operation can leave the source unchanged. Reuse
            # that entry by its content, including a chain whose predicate
            # is not executable; preserve its original entry time.
            return prior
    if prior is not None and components is not None and model.training:
        for kind, role in bindings(result.meaning).get('_bound_roles', ()):
            reference = result.meaning.role_refs[role]
            if kind == 'referent' and reference is not None:
                components.reference_close.resolved(prior, role, reference, model.errors)
    index = None
    # A zero-work closing already persisted this exact open row. Reuse its
    # occurrence rather than manufacturing a duplicate exhausted question.
    slot = int(getattr(model, '_open_sentence_slot', 0) or 0)
    fields = getattr(model, '_sentence_fields', {}).get(slot, ())
    if store is not None and result.work.spent == 0 and open_slots(result.meaning) and row < len(fields):
        field = fields[row]
        prior = None if field is None else store.location(field.row_id)
        if (prior is not None and open_slots(store.meaning_of(prior))
                and torch.equal(store.slots[prior], result.meaning.roles[0])):
            index = prior
    if index is None:
        index = write(model, result.meaning, row=row)
    if index is None or index == -1:
        return index
    # The kept question has an idea row; its pending slots live in MTM.
    return index


def resolve_fields(model, fields, *, sentence=None, ready=None, images=None, readings=(), work_budget=None, clauses=()):
    """Resolve outstanding serial requests once. A completed field already owns its answer.

    Explicit query callers consume the results. Only the kept sentence path
    publishes bindings, episode credit and the resulting field snapshots.
    """
    from Output import no_thought_rules
    from ThoughtAnswer import accepted
    if sentence is None:
        from Models import _boundary_registry
        registry = _boundary_registry(model)
        if registry is None:
            return ()
    if ready is None:
        ready = range(len(fields))
    budget = getattr(model, 'attention_budget', 32) if work_budget is None else work_budget
    results = []
    for row in ready:
        field = fields[row]
        if field is None or getattr(field, 'thought_completed', False):
            continue
        if no_thought_rules(model):
            if sentence is not None:
                fields[row] = replace(field, thought_completed=True)
            continue
        question = field.query if field.query is not None else field.meaning
        if sentence is None:
            results.append((row, model.run_selected_thought(question, row=row, work_budget=budget, registry=registry)))
            continue
        previous = getattr(model, '_thought_image', None)
        model._thought_image = None if images is None else images.get(row)
        try:
            options = {}
            # SentencePath forms an absolute field from its single fused
            # point. Nested questions and case requests can own other roles.
            if clauses and clauses[row] is not None:
                clause = clauses[row]
                if clause.relation is None and not clause.children and not question.constituents:
                    options['point'] = True
            if readings and 'act' in model.grammatical_thoughts.executable_operation_ids:
                program = readings[row]
                if program is not None:
                    tree = program.tree
                    from ReadingMemory import reading_operands
                    options['operands'] = tuple(tree.ideas.raw_meaning_of(slot)
                        for slot, _, address in reading_operands(model._concept_owner(), tree)
                        if address is not None)
            result = model.run_selected_thought(question, row=row, work_budget=budget, **options)
        finally:
            if previous is None:
                del model._thought_image
            else:
                model._thought_image = previous
        results.append((row, result))
        fields[row] = replace(field, thought_completed=True)
        if result.records and accepted(result.meaning):
            # The answer is the binding; retain the original source field's
            # address separately from the newly concluded inference.
            if sum(result.meaning.role_mask_flags()) in (1, 3):
                fields[row] = replace(fields[row], meaning=result.meaning, query=None,
                                      evidence=evidence_pair(result.meaning))
        model._end_finished_selected_thought_episodes()
    if sentence is not None:
        model._sentence_fields[sentence] = tuple(fields)
        model._last_closing_thoughts = tuple(results)
    return tuple(results)
