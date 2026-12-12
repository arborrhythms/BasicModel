"""The sentence's path: its reading, thought and output, and their costs."""
from MemoryActivity import trial_activity
from dataclasses import dataclass, replace
import torch
from Layers import Error
from Understanding import Understanding, SentenceEndState
from Meaning import ConceptualMeaning


class Thinking:
    """The traces of a path's thought, by row."""

    def __init__(self):
        self.traces, self.absences = {}, {}

    def thought_trace(self, row):
        trace = dict(actions=[], eligible=[], choices=[])
        self.traces[row] = trace
        return trace


def record_thought_bind(trace, plan):
    """A bind is one more decision of the episode."""
    decision = plan['decision']
    selected = decision['selected']
    trace['actions'].append(selected)
    trace['eligible'].append(len(decision['candidates']) > 1)
    trace['choices'].append(dict(probability=decision['probabilities'][selected],
        alternatives=1, category='expectation', bind=dict(
            candidates=decision['candidates'], selected=selected,
            greedy=decision['greedy'],
            features=decision['features'].detach().cpu().tolist(),
            logits=decision['logits'].detach().cpu().tolist(),
            probabilities=decision['probabilities'].detach().cpu().tolist())))


@dataclass
class Path:
    state: tuple
    reconstruction: tuple
    observation: dict
    registry: Error
    parts: torch.Tensor
    thinking: Thinking
    effects: object
    before_output: object
    construction: object = None
    output_trace: object = None
    attention_words: object = None


def fields(model, observation, sid, *, trust):
    """Resolve the scored reference plan without creating an occurrence."""
    from ThoughtClosing import closing_question
    from TimelineRead import request, phase_request
    from ThoughtReferences import bindings
    registry = model.grammatical_thoughts
    store = model.symbolSpace.ltm_store
    resolver = model._concept_owner().components.reference_close
    def semantic_clause(clause, original=None):
        """Give temporary operands the same semantic names as the row writer."""
        from ClauseRow import ClausePredicate, predicate_identity, predicate_point
        original = clause if original is None else original
        children = tuple(semantic_clause(child,
            original.children[i] if i < len(original.children) else child)
            for i, child in enumerate(clause.children))
        roles = original.meaning.roles
        refs = []
        for reference in clause.refs:
            if isinstance(reference, ClausePredicate):
                refs.append(('sym', reference.identity))
            elif isinstance(reference, tuple):
                refs.append(('constituent', reference[1]))
            else:
                refs.append(None if reference == -1 else store.semantic_reference(reference))
        if clause.relation in ('part', 'equal', 'implies'):
            roles = roles.clone()
            roles[1] = predicate_point(clause.relation, roles[1])
            refs[1] = ('sym', predicate_identity(clause.relation))
        # Completed journal children can include unreferenced side clauses.
        # Only semantic operands belong to this thought's working structure.
        used = sorted({ref[1] for ref in refs if ref is not None and ref[0] == 'constituent'})
        positions = {old: new for new, old in enumerate(used)}
        refs = tuple(('constituent', positions[ref[1]]) if ref is not None and ref[0] == 'constituent'
                     else ref for ref in refs)
        value = replace(clause.meaning, roles=roles, role_mask=original.meaning.role_mask,
                        role_refs=refs, constituents=tuple(children[i].meaning for i in used))
        return replace(clause, meaning=value, point=original.point, children=children)
    result = []
    for row, clause in enumerate(observation['clauses']):
        if clause is None:
            result.append(None)
            continue
        plans = observation.get('reference_plans')
        original = clause
        if plans:
            clause = resolver.prepare(clause, plans[row], preview=True)
        clause = semantic_clause(clause, original)
        meaning = (clause.meaning if clause.relation is not None else
            ConceptualMeaning.from_description(clause.point,
                    polarity=clause.meaning.polarity, sentence_kind='idea',
                    extension=clause.meaning.extension))
        program = observation['entries'][row]
        query = closing_question(meaning, clause, meaning, program, store=store)
        # No current occurrence exists to exclude. Retained event origins
        # remain available through the same timeline request builder.
        event = request(clause, {}, store)
        if query is not None and event is not None:
            query = replace(query, bindings=dict(bindings(query), _query_event=event))
            if clause.identity.get('case_value') is not None:
                query = phase_request(query, clause.identity['case_value'])
        when = model.when_encoding.encode(model._sentence_ticks[int(sid)]).to(meaning.roles)
        from Output import witness
        meaning = witness(model, meaning, program, row=row)
        result.append(SentenceEndState(meaning, where=clause.where, when=when, query=query,
            order=clause.order, evidence=clause.evidence,
            trust=trust))
    return result


def residual(registry, trace, active, owner):
    if trace is None:
        return
    for lane, name in enumerate(('form', 'for', 'against')):
        registry.error(owner + '.walk_residual.' + name, trace[3][:, lane], 1.,
            mask=active, category=owner, objective='reconstruction',
            side='R' if owner == 'reconstruction' else 'A')


def _has_answer_supervision(model):
    fn = getattr(model, '_has_answer_supervision', None)
    return bool(fn()) if callable(fn) else bool(model.inputSpace.data.has_supervised_outputs)


def output(model, state, observation, sid, active, registry):
    """The single reader takes a thought answer, or the numeric sentence state."""
    if not _has_answer_supervision(model):
        return None, None, None
    if not model.answer_synthesis:
        observation['answer_field'] = observation['record'].understanding_field
        cost = model._sentence_numeric_error(state, sid, active, observation, registry=registry)
        return cost, None, None
    fields = tuple(observation['thought_fields'])
    understanding = Understanding(conceptual_state=observation['record'].idea_root,
        sentence_states=fields, sentence_records=(observation['record'],))
    from What import What, WhatAnswer
    supplied = model._sentence_answer_questions
    questions = supplied or tuple(What.inference(row) for row in range(len(active)))
    derivation = model._resolve_answer(understanding, questions,
                                      selected_thoughts=observation['thoughts'])
    construction = model.reverseOutput(understanding, derivation,
                                      _walk_options=dict(return_candidates=True),
                                      field=observation.get('done_field'))
    cost = answer_cost(model, construction, observation['thoughts'], questions, active, registry, supplied=bool(supplied))
    residual(registry, model._last_output_walk_trace, active, 'output')
    model._sentence_answer_cost = cost
    model._sentence_answer_predictions = construction.actual.detach()
    model._sentence_answer_raw_cost = cost.detach()
    return cost, construction, model._last_output_walk_trace


def stroke_content(model, field, values):
    """Grade the actual canvas before hard rendering, never the intended action.

    Only a unit represented in the local inventory can teach a choice among
    its native spellings. Other targets still earn their ordinary byte cost.
    """
    from Understanding import MotorCortex
    from FieldReverse import codebook
    if not isinstance(field, MotorCortex) or field.motor_activity is None:
        return None
    basic = model._concept_owner().basic_percepts
    rows, table = codebook(basic)
    activity = field.motor_activity
    if not rows or not activity.numel():
        return None
    # Admission can expand the basic registry after a stroke was recorded.
    activity = torch.nn.functional.pad(activity, (0, 0, 0, 0, 0, len(basic.index) - len(activity)))
    # Match each requested unit to all percept rows which spell it. The
    # teacher's words are resolved only after the model finished speaking.
    traces = []
    for b, value in enumerate(values):
        costs = []
        if isinstance(value, str) and value:
            raw = value.encode()
            for i, (lo, hi) in enumerate(model.wholeSpace.unit_spans_of_bytes(raw)):
                if i >= activity.shape[2] or hi <= lo or hi - lo > table.shape[1]:
                    continue
                name = table.new_full((table.shape[1],), -1)
                name[:hi-lo] = table.new_tensor(list(raw[lo:hi]))
                same = (table == name).all(-1)
                valid = same.any() & (~same).any()
                signal = activity[rows, b, i].float()
                valid = valid & (signal > 0).any()
                wanted = signal.masked_fill(~same, -torch.inf).amax()
                rival = signal.masked_fill(same, -torch.inf).amax()
                gap = torch.where(valid, rival - wanted, 0.)
                costs.append(torch.nn.functional.softplus(gap) * valid)
        traces.append(torch.stack(costs).mean() if costs else activity.new_zeros(()))
    return torch.stack(traces)


def visible_cue_weight(model, cost):
    """Reliability of a supplied action label when sensory training hides its prompt.

    The supplied pair itself contributes one observation. Each intact
    lexical unit contributes another, so even a fully masked prompt keeps
    some action credit and a fully visible prompt keeps its entire credit.
    """
    target = getattr(model, '_omission_targets', None)
    if target is None or 'draw' not in target or 'counted' not in target:
        return torch.ones_like(cost)
    valid = target['counted']
    draw = target['draw']
    units = valid.any(-1)
    withheld = draw.words | (draw.forms & valid).any(-1)
    visible = units & ~withheld
    return ((1 + visible.sum(1)) / (1 + units.sum(1))).to(cost)


def answer_cost(model, construction, thoughts, questions, active, registry, *, supplied=True):
    """Score one complete output, including silence and a requested binding."""
    from What import WhatAnswer
    answers = (tuple(model.inputSpace.data.what(question) for question in questions) if supplied
               else tuple(WhatAnswer.silence(question) for question in questions))
    model._set_answer_silence_mask(answers)
    values = [answer.what if answer.available else None for answer in answers]
    active = active & active.new_tensor([answer.available for answer in answers])
    cost = model._output_target_cost(construction, values)
    loop = getattr(model, '_sentence_operators', None)
    choices = getattr(loop, 'motor_choices', None)
    if choices is not None and model.training and supplied:
        from SentenceCredit import motor_presence
        # A text target has the units of the learner's own cut. Numeric
        # answers also need a stroke, even at intensity zero. No target
        # is consulted during the reading or the motor projection.
        lengths = torch.tensor([
            len(model.wholeSpace.unit_spans_of_bytes(v.encode())) if isinstance(v, str) and v
            else 0 if isinstance(v, str) else 1 if torch.is_tensor(v) else -1
            for v in values], device=active.device)
        content = stroke_content(model, construction.answer_field, values)
        if content is not None:
            registry.error('output.stroke_content', content, 1., mask=active,
                           category='output', objective='output')
        presence = motor_presence(choices, lengths.masked_fill(~active, -1))
        presence = presence * visible_cue_weight(model, presence)
        registry.add('output.motor_presence', answer_part(model.languageSpace, presence),
                     category='output', objective='chooser', side='A')
    from BindingAnswers import cost as binding_cost
    from ThoughtAnswer import accepted
    thoughts = dict(thoughts)
    binding = []
    for row, answer in enumerate(answers):
        result = thoughts.get(row)
        binding.append(cost.new_zeros(()) if not answer.available or answer.kind != 'referent'
            else cost.new_ones(()) if result is None or not accepted(result.meaning)
            else binding_cost(model, result.meaning, answer.what, stream=row))
    cost = cost + torch.stack(binding)
    registry.error('answer', cost, 1., mask=active, category='prediction', objective='output')
    return cost


def operator_count(language, observation, output_trace, like):
    """The operators this path took, never a STOP, as :func:`not_trying`
    reads them (whether the path took any but ``done``). Where its compose loop
    ran: each round the loop took, whatever the round took and whether or
    not it applied, and the ``done`` that ended it
    (:meth:`SentenceAttends.Attends.operators`). Where no loop ran: each word
    that arrived and each compose application. To either, its generated
    operators."""
    loop = observation.get('operators')
    if loop is not None:
        count = (loop.rounds + loop.dones).to(like)
    else:
        count = observation.get('application_count')
        if count is None:
            count = like.new_zeros(len(like))
            for row, program in enumerate(observation.get('entries', ())):
                if program is not None:
                    kinds = program.actions[:, 0]
                    count[row] = ((kinds >= 1) & (kinds <= 3)).sum()
        else:
            count = count.to(like)
        arrivals = observation.get('arrival_count')
        if arrivals is not None:
            count = count + arrivals.to(count)
    if output_trace is not None:
        stop = len(language._generate_binary_ops) + len(language._generate_unary_ops)
        actions = output_trace[0]
        count = count + ((actions >= 0) & (actions < stop)).sum(-1).to(count)
    return count


def answer_part(language, cost):
    """The answer's error as a path's cost holds it beside its operators':
    times MAX_N (``LanguageSpace.not_trying_cost``, above the most a path's
    operators can be charged), so that a path whose answer is right costs
    less than one whose answer is wrong however long the first answer and
    however many illegal operators it took (Alec, 2026-12-05: "The the
    reward for a correct guess has to be greater than the maximal number or
    words permitted."). The error's own term, and its gradient, are not
    scaled."""
    return None if cost is None else cost * language.not_trying_cost


def answer_length(observation, construction):
    """``(length [B], capacity)``: the units a path's answer holds of its
    output buffer's, or ``None`` where it made no answer. Where the generate
    walk made the answer, the words it said of the words the answer holds
    room for (``AnswerConstruction.length``). Elsewhere, where the compose
    loop ran, the readings its ``act`` painted, of every column it can paint
    (``SentenceAttends.LoopOperators.answer``): zero in a row that never acted."""
    if construction is not None and construction.length is not None:
        return construction.length
    loop = observation.get('operators')
    return None if loop is None else loop.answer


def answer_length_charge(observation, construction, like):
    """C(O) on a path's answer, ``[B]`` (:func:`Language.answer_length_cost`):
    nothing where it made none."""
    from Language import answer_length_cost
    answer = answer_length(observation, construction)
    if answer is None:
        return like.new_zeros(len(like))
    length, capacity = answer
    return answer_length_cost(length.to(like), capacity)


def not_trying(language, observation, count, like):
    """The cost of taking no operator, graded in the loop's choice. Its
    value is MAX_N (``LanguageSpace.not_trying_cost``) where the path took
    none but ``done`` (``count`` less the loop's ``done`` zero) and zero
    where it took one; its gradient is that
    of MAX_N × the probability the compose loop's first round put on
    ``done`` (:meth:`SentenceAttends.Attends.operators`), which is the
    expected value of the first, so the gradient lowers the choice of
    taking nothing."""
    loop = observation.get('operators')
    chance = like.new_zeros(len(like)) if loop is None else loop.first_done.to(like)
    none = (count if loop is None else count - loop.dones.to(count)).eq(0).to(like)
    # The difference is taken first: it is exactly zero, so the value is
    # MAX_N or nothing with no rounding from the chance.
    return language.not_trying_cost * (none + (chance - chance.detach()))


def load_cost(model, observation, like):
    """The working-memory load left, charged at every recorded step.

    Each composed program is replayed on its stack depth: a word pushes
    one, a binary rewrite (but a bind) takes one. At each step the depth
    held, as a fraction of the allowance, is charged; the sum is linear in
    what is left and in the steps it is left for, under ``reductionCost``.
    """
    from ReadingIndex import steps
    language = model.languageSpace
    allowance = int(model.conceptualSpace.stm.capacity) - 1
    if 'memory_load' in observation:
        return observation['memory_load'].to(like) * (language.reduction_cost / max(1, allowance))
    rules = language._compose_binary_rules
    cost = like.new_zeros(len(like))
    for row, program in enumerate(observation.get('entries', ())):
        if program is None:
            continue
        depth = total = 0
        for kind, local, _ in steps(program):
            if kind < 0:
                break
            if kind == 0:
                depth += 1
            elif kind == 1 and getattr(rules[local], 'method_name', None) != 'bind':
                depth -= 1
            total += depth
        cost[row] = total
    return cost * (language.reduction_cost / max(1, int(allowance)))


@trial_activity()
def finish(model, state, sid, active, *, trust):
    """Cost the sentence's path: its reading, its thought and its output,
    ending before a write."""
    from SentenceField import publish
    from ThoughtSnapshot import ThoughtSnapshot
    from SentenceCredit import components
    from ThoughtClosing import close
    supervised = _has_answer_supervision(model)
    conceptual = (model._concept_owner() if hasattr(model, '_concept_owner')
                  else getattr(model, 'conceptualSpace', None))
    field_attrs = ('_percept_field', '_cs_field_where', '_cs_field_when',
                   '_cs_field_wires', '_cs_field_concept_ids')
    saved_field = (None if supervised or conceptual is None
                   else {name: getattr(conceptual, name) for name in field_attrs if hasattr(conceptual, name)})
    before = ThoughtSnapshot(model) if supervised else None
    original_errors = getattr(model, '_sentence_close_errors', None)
    original_fields = dict(model._sentence_fields)
    old_thinking = getattr(model, '_path_thinking', None)
    try:
        _, rebuilt, observation = model._sentence_path_cost(state, sid, active, incoming_trust=trust)
        registry = model._sentence_cost_registry
        expectation = model._sentence_expectation_comparison
        # The path's field at done, for the single output (output), and
        # its compose loop's operators, for its cost.
        observation['done_field'] = model.__dict__.get('_sentence_done_field')
        observation['operators'] = model.__dict__.get('_sentence_operators')
        observation['incoming_trust'] = float(trust)
        # Reconstruction has its own operated field. Questions and the
        # answer reader start from what this sentence understood.
        publish(model, observation['record'].understanding_field)
        model._sentence_close_errors = registry
        thinking = Thinking()
        if supervised:
            preview = fields(model, observation, sid, trust=observation['incoming_trust'])
            model._sentence_fields[sid] = tuple(preview)
            inputs = {row: field.query if field.query is not None else field.meaning
                      for row, field in enumerate(preview) if field is not None}
            ready = tuple(row for row, field in enumerate(preview) if field is not None and bool(active[row]))
            model._path_thinking = thinking
            images = model._sentence_closing_images(observation, active)
            # The reading prime belongs to composition. Thought now starts
            # before the old outer finally that clears these transient views.
            reducer = model._stm_reducer()
            if reducer is not None:
                reducer._expectation_prime = None
                reducer._symbol_expectation_read = None
            with model._committed_thought_scope(sid, ready):
                thoughts = close(model, preview, sentence=sid, ready=ready, images=images,
                                readings=observation['entries'])
            observation.update(thoughts=thoughts, thought_fields=tuple(preview),
                               thought_absences=thinking.absences, thought_inputs=inputs)
        before_output = ThoughtSnapshot(model) if supervised else None
        if supervised:
            cost, construction, output_trace = output(model, state, observation, sid, active, registry)
            observation['answer_predictions'] = (None if cost is None else
                model._sentence_answer_predictions)
        else:
            cost, construction, output_trace = None, None, None
        like = observation['record'].root.new_zeros(len(active))
        count = operator_count(model.languageSpace, observation, output_trace, like)
        registry.add('operator.answer_length', answer_length_charge(observation, construction, like),
            category='reg', objective='reconstruction', side='R')
        loop = observation.get('operators')
        if (loop is not None and getattr(loop, 'failed', None) is not None
                and getattr(model.languageSpace, 'learned_legality', False)):
            registry.add('operator.illegal',
                loop.failed.to(like) * model.languageSpace.illegal_operator_cost,
                category='reg', objective='reconstruction', side='R')
        registry.add('compose.not_trying',
            not_trying(model.languageSpace, observation, count, like) * active.to(like),
            category='reconstruction', objective='reconstruction', side='R', kind='relative')
        registry.add('compose.load',
            load_cost(model, observation, observation['record'].root),
            category='reg', objective='reconstruction', side='R')
        effects = ThoughtSnapshot(model) if supervised else None
        parts = components(registry, expectation, observation['record'].root.sum(-1)*0,
                           answer=answer_part(model.languageSpace, cost))
        attention = getattr(model, '_attention_words', None)
        return Path(state, rebuilt, observation, registry, parts, thinking, effects, before_output,
                    construction, output_trace, attention)
    finally:
        if before is not None:
            before.restore()
        elif conceptual is not None:
            for name in field_attrs:
                if name in saved_field:
                    object.__setattr__(conceptual, name, saved_field[name])
                elif name in vars(conceptual):
                    delattr(conceptual, name)
        model._sentence_fields = original_fields
        model._sentence_close_errors = original_errors
        model._path_thinking = old_thinking


def objectives(path, active):
    """Train the sentence inverse on the path's reading in each stream."""
    from ObjectiveOwnership import registry_costs
    from SentenceTraining import combine
    compiling = torch.compiler.is_compiling()
    rows = active.to(path.parts)
    count = None if compiling else int(active.count_nonzero())
    registry = Error(row_mask=path.registry.row_mask)
    registry._terms = dict(path.registry._terms)
    final = Error(row_mask=path.registry.row_mask)
    final._disabled = set(path.registry._disabled)
    registry._disabled = set(path.registry._disabled)
    for name, term in tuple(registry._terms.items()):
        if term['category'] == 'reconstruction' and term['side'] == 'R':
            del registry._terms[name]
            if compiling or count:
                final._terms[name] = dict(term, multiplier=term.get('multiplier', 1.) * active)
        elif name.startswith('output.walk_residual.'):
            if count is not None and not count:
                del registry._terms[name]
            else:
                registry._terms[name] = dict(term, multiplier=term.get('multiplier', 1.) * rows)
    result = {}
    combine(result, registry_costs(final))
    # Answer costs carry the rows of the sentence's streams.
    combine(result, registry_costs(registry, reader_rows=rows, reader_count=count))
    return result


def think(model, path, sid, active):
    """Without an answer target the path thinks in its sentence's streams."""
    from ThoughtClosing import close
    if torch.compiler.is_compiling() and all(entry is None for entry in path.observation['entries']):
        return
    here = active.tolist()
    if not any(here):
        return
    preview = fields(model, path.observation, sid, trust=path.observation['incoming_trust'])
    inputs = {row: field.query if field.query is not None else field.meaning
              for row, field in enumerate(preview) if field is not None}
    ready = tuple(row for row, field in enumerate(preview) if field is not None and here[row])
    model._sentence_fields[sid] = tuple(preview)
    model._path_thinking = path.thinking
    try:
        with model._committed_thought_scope(sid, ready):
            results = close(model, preview, sentence=sid, ready=ready,
                images=model._sentence_closing_images(path.observation, active), readings=path.observation['entries'])
        path.observation.update(thoughts=results, thought_fields=tuple(preview),
                                thought_absences=path.thinking.absences, thought_inputs=inputs)
    finally:
        model._path_thinking = None


def keep_output(model, path, present=None):
    """Retain the path's realized output for the public handoff. A stream
    absent from the sentence (``present`` ``[B]``; every stream is present
    where none is given) keeps the output it already holds."""
    from SentenceBoundary import detached
    from Output import AnswerConstruction
    from SentenceCompose import select_padded
    previous = getattr(model, '_kept_path_output', None)
    own = path.construction
    if torch.compiler.is_compiling():
        if own is None and previous is None:
            model._kept_path_output = None
            return
        used = (own,) if previous is None else (own, previous)
        owners = torch.zeros(len(own.actual), dtype=torch.long, device=own.actual.device)
        if previous is not None and present is not None:
            owners = (~present.to(owners.device)).long()
        def stack(name):
            return select_padded([getattr(output, name) for output in used], owners)
        result = AnswerConstruction(actual=stack('actual'), derivation=None,
            concepts=stack('concepts'), percepts=stack('percepts'), surface=stack('surface'),
            byte_amounts=stack('byte_amounts') if own.byte_amounts is not None else None,
            trace=own.trace, texts=own.texts)
        model._kept_path_output = detached(result)
        return
    if previous is None or present is None:
        rows = () if own is None else (own,) * len(own.actual)
    else:
        rows = tuple(own if here else previous for here in present.tolist())
    if not rows or all(row is None for row in rows):
        model._kept_path_output = None
        return
    if any(row is None for row in rows):
        raise RuntimeError('one output modality must serve every stream of a sentence')
    used = tuple(output for output in (own, previous) if any(row is output for row in rows))
    owners = torch.zeros(len(rows), dtype=torch.long, device=rows[0].actual.device)
    if len(used) == 2:
        owners = (~present.to(owners.device)).long()
    def stack(name):
        # A part an answer does not hold (an answer of values alone has no
        # bytes, concepts or percepts) is absent from the kept answer.
        values = [getattr(output, name) for output in used]
        return None if any(value is None for value in values) else select_padded(values, owners)
    derivation = rows[0].derivation
    if derivation is not None:
        derivations = [value.derivation for value in rows]
        thoughts = tuple((row, result) for row, item in enumerate(derivations)
                         if (result := dict(item.selected_thoughts).get(row)) is not None)
        fields = {name: tuple(getattr(item, name)[row] for row, item in enumerate(derivations))
                  for name in ('sentence_states', 'answer_meanings', 'row_sources')}
        # This report carries the kept rows' semantic provenance. Its surface
        # has already been realized; no other path's prepared root is retained.
        for name in ('conceptual_answer', 'conditioning_context', 'answer_symbol'):
            values = [getattr(item, name) for item in derivations]
            if all(torch.is_tensor(value) for value in values):
                fields[name] = select_padded([getattr(output.derivation, name) for output in used], owners)
        derivation = replace(derivation, **fields, selected_thoughts=thoughts)
    # The field each stream's answer was made from, where every kept output
    # carries one (an answer of values is read from it, Output.intensity).
    answer_fields = [output.answer_field for output in used]
    from SentenceField import select_fields
    result = AnswerConstruction(actual=stack('actual'), derivation=derivation,
        concepts=stack('concepts'), percepts=stack('percepts'), surface=stack('surface'),
        byte_amounts=stack('byte_amounts'),
        trace=rows[0].trace, texts=tuple(value.texts[row] for row, value in enumerate(rows)),
        answer_field=(select_fields(answer_fields, owners) if all(f is not None for f in answer_fields)
                      else None))
    model._kept_path_output = detached(result)
    old_actions = getattr(model, '_kept_path_output_actions', None)
    # An answer made as one output (Output.single_output) took no walk and
    # has no walk's actions.
    none = torch.full((len(owners), 0), -1, dtype=torch.long, device=owners.device)
    actions = [(none if path.output_trace is None else path.output_trace[0]) if output is own else
               none if old_actions is None else old_actions for output in used]
    model._kept_path_output_actions = select_padded(actions, owners, fill=-1).detach()


@trial_activity(commit=True)
def output_only(model, understanding, questions, *, score=None):
    """A batch without a sentence read walks its output once."""
    from ThoughtSnapshot import ThoughtSnapshot
    closed = any(field is not None and field.thought_completed
                 for field in understanding.sentence_states)
    if closed:
        # An unsupervised sentence already ran its kept thought. Its report
        # reads that conclusion, including silence, without reopening the
        # controller or falling back to the input meaning as an answer.
        derivation = model._resolve_answer(understanding, questions,
            selected_thoughts=model._last_closing_thoughts)
    else:
        derivation = model.resolveAnswer(understanding, questions)
    before = ThoughtSnapshot(model)
    try:
        first = model.reverseOutput(understanding, derivation,
                                    _walk_options=dict(return_candidates=True))
        if score is not None:
            model.errors.add('answer', score(first), category='prediction', objective='output')
        from types import SimpleNamespace
        keep_output(model, SimpleNamespace(construction=first, output_trace=model._last_output_walk_trace))
        return model._kept_path_output
    finally:
        before.restore(effects_only=True)
