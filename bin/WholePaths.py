"""Complete sentence derivations, with one keep and one credit per departure."""
from MemoryActivity import trial_activity
from dataclasses import dataclass, replace
import torch
from Layers import Error
from Understanding import Understanding, SentenceEndState
from Meaning import ConceptualMeaning


def walk_options(trace, departure, *, reuse=None):
    return ({} if trace is None or not bool((departure >= 0).any() | (False if reuse is None else reuse.any())) else
            dict(exploit_actions=trace[0], departure=departure, exploit_prefix=trace[5], reuse_rows=reuse))


class Thinking:
    def __init__(self, base=None, departure=None):
        self.base, self.departure = base, departure
        self.traces, self.absences = {}, {}

    def thought_trace(self, row):
        old = None if self.base is None else self.base.traces.get(row)
        at = -1 if self.departure is None else int(self.departure[row])
        if old is None or at < 0:
            trace, fork = dict(actions=[], eligible=[], choices=[], collect_fork=True), None
        else:
            fork = old['forks'][at]
            trace = dict(actions=old['actions'][:at], eligible=old['eligible'][:at],
                choices=old['choices'][:at], departure=at, excluded=fork['excluded'])
        self.traces[row] = trace
        return trace, fork

    def eligible(self, active):
        width = max((len(trace['eligible']) for trace in self.traces.values()), default=0)
        rows = [self.traces.get(row, {}).get('eligible', ()) for row in range(len(active))]
        return active.new_tensor([list(row) + [False] * (width - len(row)) for row in rows]).reshape(len(active), width)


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
    draw: object = None
    compose_forced_slots: object = None
    attention_words: object = None
    trial: object = None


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
        meaning = witness(model, meaning, program)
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


def output(model, state, observation, sid, active, registry, *, trace=None, departure=None, reuse=None):
    """The single reader takes a thought answer, or the numeric sentence state."""
    if not model.inputSpace.data.has_supervised_outputs:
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
    options = walk_options(trace, departure, reuse=reuse)
    construction = model.reverseOutput(understanding, derivation,
                                      _walk_options=dict(options, return_candidates=True),
                                      field=observation.get('done_field'))
    cost = answer_cost(model, construction, observation['thoughts'], questions, active, registry, supplied=bool(supplied))
    residual(registry, model._last_output_walk_trace, active, 'output')
    model._sentence_answer_cost = cost
    model._sentence_answer_predictions = construction.actual.detach()
    model._sentence_answer_raw_cost = cost.detach()
    return cost, construction, model._last_output_walk_trace


def answer_cost(model, construction, thoughts, questions, active, registry, *, supplied=True):
    """Score one complete output, including silence and a requested binding."""
    from What import WhatAnswer
    answers = (tuple(model.inputSpace.data.what(question) for question in questions) if supplied
               else tuple(WhatAnswer.silence(question) for question in questions))
    model._set_answer_silence_mask(answers)
    values = [answer.what if answer.available else None for answer in answers]
    active = active & active.new_tensor([answer.available for answer in answers])
    cost = model._output_target_cost(construction, values)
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
    """The operators this path took, never ``done`` or a STOP: its reading
    operators (each look of the compose loop, one that found nothing among
    them, :meth:`SentenceLooks.Looks.operators`; where no look reads, each
    word that arrived), its compose applications and its generated ones."""
    programs = observation.get('entries', ())
    count = observation.get('application_count')
    if count is None:
        count = like.new_zeros(len(like))
        for row, program in enumerate(programs):
            if program is not None:
                kinds = program.actions[:, 0]
                count[row] = ((kinds >= 1) & (kinds <= 3)).sum()
    else:
        count = count.to(like)
    loop = observation.get('operators')
    reading = loop.looks if loop is not None else observation.get('arrival_count')
    if reading is not None:
        count = count + reading.to(count)
    if output_trace is not None:
        stop = len(language._generate_binary_ops) + len(language._generate_unary_ops)
        actions = output_trace[0]
        count = count + ((actions >= 0) & (actions < stop)).sum(-1).to(count)
    return count


def application_cost(language, observation, output_trace, like):
    """The production cost: C(O), ``operatorCost``, for each operator taken
    (:func:`operator_count`)."""
    return operator_count(language, observation, output_trace, like) * language.operator_cost


def not_trying(language, observation, count, like):
    """The cost of taking no operator, graded in the loop's choice. Its
    value is MAX_N (``LanguageSpace.not_trying_cost``) where the path took
    none (``count`` zero) and zero where it took one; its gradient is that
    of MAX_N × the probability the compose loop's first round put on
    ``done`` (:meth:`SentenceLooks.Looks.operators`), which is the
    expected value of the first, so the gradient lowers the choice of
    taking nothing."""
    loop = observation.get('operators')
    chance = like.new_zeros(len(like)) if loop is None else loop.first_done.to(like)
    none = count.eq(0).to(like)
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
def finish(model, state, sid, active, *, trust, base=None, draw=None, entry_state=None):
    """Run only the suffix after this path's departure, ending before a write."""
    from WalkTrials import PathTrial
    if base is not None and not torch.compiler.is_compiling() and not bool((draw['walk'] >= 0).any()):
        from WalkTrials import _copy_containers
        registry = Error(row_mask=base.registry.row_mask)
        registry._terms = _copy_containers(base.registry._terms)
        registry._disabled = set(base.registry._disabled)
        trial = PathTrial.capture(model)
        trial.cost_registry = registry
        return replace(base, registry=registry, draw=draw, trial=trial)
    from SentenceField import publish
    from WalkTrials import ThoughtTrialState
    from SentenceCredit import WALKS, components
    from ThoughtClosing import close
    compiling = torch.compiler.is_compiling()
    reading = compiling or base is None or bool(((draw['walk'] >= 0) & (draw['walk'] < 3)).any())
    rethink_rows = active if base is None else active & (draw['walk'] >= 0) & (draw['walk'] <= WALKS.index('thought'))
    rethink = compiling or bool(rethink_rows.any())
    supervised = bool(model.inputSpace.data.has_supervised_outputs)
    conceptual = (model._concept_owner() if hasattr(model, '_concept_owner')
                  else getattr(model, 'conceptualSpace', None))
    field_attrs = ('_percept_field', '_cs_field_where', '_cs_field_when',
                   '_cs_field_wires', '_cs_field_concept_ids')
    saved_field = (None if supervised or conceptual is None
                   else {name: getattr(conceptual, name) for name in field_attrs if hasattr(conceptual, name)})
    before = (entry_state if entry_state is not None else ThoughtTrialState(model)) if supervised else None
    original_errors = getattr(model, '_sentence_close_errors', None)
    original_fields = dict(model._sentence_fields)
    old_thinking = getattr(model, '_path_thinking', None)
    try:
        if reading:
            _, rebuilt, observation = model._sentence_path_cost(state, sid, active, incoming_trust=trust)
            registry = model._sentence_cost_registry
            expectation = model._sentence_expectation_comparison
        else:
            rebuilt, observation = base.reconstruction, dict(base.observation)
            registry = Error(row_mask=active)
            registry._terms = {name: dict(term) for name, term in base.registry._terms.items()
                if term.get('objective') != 'output' and not name.startswith('output.')}
            expectation = base.parts[:, 1]
        if reading:
            from ReferenceClose import decision_tensors
            observation['bind_decisions'] = decision_tensors(
                observation.get('reference_plans', ()), observation['record'].root)
            # This path's field at done, for the single output (output),
            # and its compose loop's operators, for its cost.
            observation['done_field'] = model.__dict__.get('_sentence_done_field')
            observation['operators'] = model.__dict__.get('_sentence_operators')
        observation['incoming_trust'] = float(trust)
        # Reconstruction has its own operated field. Questions and the
        # answer reader start from what this sentence understood.
        if reading:
            publish(model, observation['record'].understanding_field)
        model._sentence_close_errors = registry
        thinking = Thinking(None if base is None else base.thinking,
                            None if draw is None else draw['thought_round'])
        if base is not None:
            thinking.traces.update(base.thinking.traces)
            thinking.absences.update({row: list(values) for row, values in base.thinking.absences.items()})
        if supervised and rethink:
            if base is not None:
                ThoughtTrialState.keep([base.before_output, before], rethink_rows.long())
                publish(model, observation['record'].understanding_field)
            preview = fields(model, observation, sid, trust=observation['incoming_trust'])
            if base is not None:
                preview = [value if bool(rethink_rows[row]) else base.observation['thought_fields'][row]
                           for row, value in enumerate(preview)]
            model._sentence_fields[sid] = tuple(preview)
            inputs = {row: field.query if field.query is not None else field.meaning
                      for row, field in enumerate(preview) if field is not None}
            ready = tuple(row for row, field in enumerate(preview) if field is not None and bool(rethink_rows[row]))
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
            if base is not None:
                thoughts = tuple(sorted((*thoughts, *(item for item in base.observation['thoughts']
                    if not bool(rethink_rows[item[0]]))), key=lambda item: item[0]))
            observation.update(thoughts=thoughts, thought_fields=tuple(preview),
                               thought_absences=thinking.absences, thought_inputs=inputs)
        elif supervised:
            thinking = base.thinking
            base.before_output.restore()
        before_output = ThoughtTrialState(model) if supervised else None
        if supervised:
            cost, construction, output_trace = output(model, state, observation, sid, active, registry,
                trace=None if base is None else base.output_trace,
                departure=None if draw is None else draw['output_round'],
                reuse=None if draw is None else draw['walk'] < 0)
            observation['answer_predictions'] = (None if cost is None else
                model._sentence_answer_predictions)
        else:
            cost, construction, output_trace = None, None, None
        # A reused prefix may already hold this term. Replace its complete
        # count after the changed suffix, rather than charging the prefix twice.
        registry._terms.pop('operator.application', None)
        registry._terms.pop('compose.not_trying', None)
        like = observation['record'].root.new_zeros(len(active))
        count = operator_count(model.languageSpace, observation, output_trace, like)
        registry.add('operator.application', count * model.languageSpace.operator_cost,
            category='reg', objective='reconstruction', side='R')
        registry.add('compose.not_trying',
            not_trying(model.languageSpace, observation, count, like) * active.to(like),
            category='reconstruction', objective='reconstruction', side='R', kind='relative')
        registry._terms.pop('compose.load', None)
        registry.add('compose.load',
            load_cost(model, observation, observation['record'].root),
            category='reg', objective='reconstruction', side='R')
        effects = ThoughtTrialState(model) if supervised else None
        parts = components(registry, expectation, observation['record'].root.sum(-1)*0, answer=cost)
        forced = (getattr(model, '_compose_forced_slots', None) if reading else base.compose_forced_slots)
        attention = (getattr(model, '_attention_words', None) if reading else base.attention_words)
        trial = PathTrial.capture(model)
        trial.cost_registry = registry
        trial.compose_forced_slots = forced
        trial.attention_words = attention
        return Path(state, rebuilt, observation, registry, parts, thinking, effects, before_output,
                    construction, output_trace, draw, forced, attention, trial=trial)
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


def credit(model, exploit, path, active, *, schedule=None):
    """A departure's sole reward is its complete path's change in R + A."""
    from WalkTrials import generate_credit
    from ObjectiveOwnership import policy_objective
    from SentenceCredit import score_function
    draw = path.draw
    costs = torch.stack((exploit.parts[:, 0] + exploit.parts[:, 2],
                         path.parts[:, 0] + path.parts[:, 2]), -1)
    reading = path.attention_words
    first, other = exploit.output_trace, path.output_trace
    if schedule is None:
        schedule = dict(attention=reading is not None and bool((draw['attention_round'] >= 0).any()),
                        output=first is not None and other is not None and bool((draw['output_round'] >= 0).any()),
                        thoughts=draw['thought_round'].tolist())
    if reading is not None and schedule['attention']:
        at = torch.arange(reading.actions.shape[1], device=costs.device)[None]
        chosen = active[:, None] & (at == draw['attention_round'][:, None]) & (reading.proposal > 0)
        rounds = (draw['walk_count'] * draw['walk_rounds'])[:, None]
        correction = rounds / torch.where(chosen, reading.proposal, 1.)
        policy, _ = score_function(reading.probabilities, correction, chosen, costs)
        path.registry.add('attention.outcome', policy,
            category='output', objective='attention', side='A')
    if first is not None and other is not None and schedule['output']:
        audit = dict(departure=draw['output_round'], greedy=first[0], explore=other[0],
            eligible=first[1], costs=costs, proposal_rounds=draw['walk_count'] * draw['walk_rounds'])
        value = generate_credit(model.languageSpace, audit, other[-1], other[-2])
        path.registry.add('output.walk_credit', value, category='output',
            objective=policy_objective(model, 'generate', 'chooser'), side='A')
    # The close supplies host-owned thought records once. Price the selected
    # departures together; no per-stream scorer or scalar device read.
    choices = [None if at < 0 else path.thinking.traces[row]['choices'][at]
               for row, at in enumerate(schedule['thoughts'])]
    first_choice = next((choice for choice in choices if choice is not None), None)
    if first_choice is not None:
        probabilities = torch.stack([costs.new_zeros(()) if choice is None else
            choice['probability'].reshape(()) for choice in choices])[:, None]
        alternatives = costs.new_tensor([0 if choice is None else choice['alternatives']
                                          for choice in choices])
        correction = (draw['walk_count'] * draw['walk_rounds']).to(costs) * alternatives
        value, _ = score_function(probabilities, correction[:, None],
            (active & (draw['thought_round'] >= 0))[:, None], costs)
        # Error.add has always retained the first contribution's owner for
        # this term. Keep that routing contract while batching its values.
        category = first_choice.get('category', 'reconstruction')
        path.registry.add('output.thought_score_function', value,
            category='output', objective=policy_objective(model, 'compose', 'chooser') if category == 'reconstruction' else category, side='A')


def objectives(paths, parts, active, draws, *, selected=None, active_winners=None):
    """Train the sentence inverse on its admitted reading in each stream."""
    from SentenceCredit import costs_and_winner, reader_weights
    from ObjectiveOwnership import registry_costs
    from SentenceTraining import combine
    compiling = torch.compiler.is_compiling()
    if selected is None:
        _, selected = costs_and_winner(parts, active)
    if active_winners is None and not compiling:
        active_winners = torch.where(active, selected, -1).tolist()
    weights = reader_weights(parts, active, draws, winner=selected)
    reader_counts = None if compiling else weights.count_nonzero(dim=0).tolist()
    result = {}
    scale = 2. / len(paths)
    for index, path in enumerate(paths):
        registry = Error(row_mask=path.registry.row_mask)
        registry._terms = dict(path.registry._terms)
        final = Error(row_mask=path.registry.row_mask)
        final._disabled = set(path.registry._disabled)
        registry._disabled = set(path.registry._disabled)
        kept = active & (selected == index)
        for name, term in tuple(registry._terms.items()):
            if term['category'] == 'reconstruction' and term['side'] == 'R':
                del registry._terms[name]
                if compiling or index in active_winners:
                    final._terms[name] = dict(term, multiplier=term.get('multiplier', 1.) * kept)
            elif name.startswith('output.walk_residual.'):
                if reader_counts is not None and not reader_counts[index]:
                    del registry._terms[name]
                else:
                    registry._terms[name] = dict(term,
                        multiplier=term.get('multiplier', 1.) * weights[:, index])
        combine(result, registry_costs(final))
        costs = registry_costs(registry, reader_rows=weights[:, index],
                               reader_count=None if reader_counts is None else reader_counts[index])
        # Every other ordinary path cost has the same exposure, including lessons,
        # attention and regularizers. Answer costs already carry reader rows;
        # answer-side departure credits occur once at their selected walk.
        combine(result, {name: value * (1. if name in ('output', 'chooser', 'penalty.output')
                                       or name.endswith('.A') else scale)
                         for name, value in costs.items()})
    return result, weights


def think_kept(model, paths, selected, sid, active, *, active_winners=None):
    """Without an answer target, only the reconstruction-kept path thinks."""
    from ThoughtClosing import close
    if torch.compiler.is_compiling() and all(
            entry is None for path in paths for entry in path.observation['entries']):
        return
    if active_winners is None:
        active_winners = torch.where(active, selected, -1).tolist()
    for index, path in enumerate(paths):
        if index not in active_winners:
            continue
        preview = fields(model, path.observation, sid, trust=path.observation['incoming_trust'])
        inputs = {row: field.query if field.query is not None else field.meaning
                  for row, field in enumerate(preview) if field is not None}
        ready = tuple(row for row, field in enumerate(preview) if field is not None and active_winners[row] == index)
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


def keep_output(model, paths, selected, sid, *, active_winners=None):
    """Retain the already realized per-stream output for the public handoff."""
    from SentenceBoundary import detached
    from Output import AnswerConstruction
    from SentenceCompose import select_padded
    previous = getattr(model, '_kept_path_output', None)
    if torch.compiler.is_compiling():
        if all(path.construction is None for path in paths) and previous is None:
            model._kept_path_output = None
            return
        outputs = [path.construction for path in paths] + [previous]
        used = range(len(outputs) if previous is not None else len(paths))
        owners = selected
        if previous is not None and sid is not None:
            mask = model.inputSpace._sentence_present_mask.to(device=owners.device, dtype=torch.bool)
            owners = torch.where(mask, owners, len(paths))
        def stack(name):
            return select_padded([getattr(outputs[i], name) for i in used], owners)
        base_out = next(out for out in outputs if out is not None)
        result = AnswerConstruction(actual=stack('actual'), derivation=None,
            concepts=stack('concepts'), percepts=stack('percepts'), surface=stack('surface'),
            byte_amounts=stack('byte_amounts') if base_out.byte_amounts is not None else None,
            trace=base_out.trace, texts=base_out.texts)
        model._kept_path_output = detached(result)
        return
    if active_winners is None:
        indices = selected.tolist() if torch.is_tensor(selected) else list(selected)
        if previous is not None and sid is not None:
            present = model.inputSpace._sentence_present_mask.tolist()
            indices = [index if here else -1 for index, here in zip(indices, present)]
    else:
        indices = active_winners
    choices = [len(paths) if previous is not None and index < 0 else max(0, index) for index in indices]
    outputs = [path.construction for path in paths] + [previous]
    used = sorted(set(choices))
    rows = [outputs[i] for i in choices]
    if not rows or all(row is None for row in rows):
        model._kept_path_output = None
        return
    if any(row is None for row in rows):
        raise RuntimeError('one output modality must serve every stream of a sentence')
    if torch.is_tensor(selected):
        owners = selected
        if previous is not None and sid is not None:
            mask = model.inputSpace._sentence_present_mask.to(device=owners.device, dtype=torch.bool)
            owners = torch.where(mask, owners, len(paths))
    else:
        owners = rows[0].actual.new_tensor(choices, dtype=torch.long)
    ranks = {index: rank for rank, index in enumerate(used)}
    owners = owners.new_tensor([ranks.get(index, 0) for index in range(len(outputs))])[owners]
    def stack(name):
        # A part an answer does not hold (an answer of values alone has no
        # bytes, concepts or percepts) is absent from the kept answer.
        values = [getattr(outputs[i], name) for i in used]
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
                fields[name] = select_padded([getattr(outputs[i].derivation, name) for i in used], owners)
        derivation = replace(derivation, **fields, selected_thoughts=thoughts)
    # The field each stream's answer was made from, where every kept output
    # carries one (an answer of values is read from it, Output.intensity).
    answer_fields = [outputs[i].answer_field for i in used]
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
    actions = [(none if old_actions is None else old_actions) if i == len(paths) else
               none if paths[i].output_trace is None else paths[i].output_trace[0] for i in used]
    model._kept_path_output_actions = select_padded(actions, owners, fill=-1).detach()



def _tile_batch(value, repeats, batch):
    """Repeat dim-0 batch tensors along axis 0 for batched explore walks."""
    if repeats <= 1 or value is None:
        return value
    if torch.is_tensor(value):
        if value.ndim >= 1 and value.shape[0] == batch:
            return value.repeat(repeats, *([1] * (value.ndim - 1)))
        return value
    return value


def _tile_field(field, repeats, batch):
    """Repeat a ``ConceptualField`` from ``batch`` streams to ``repeats * batch``."""
    if repeats <= 1 or field is None:
        return field
    ids = field.concept_ids
    if torch.is_tensor(ids) and ids.ndim == 2 and ids.shape[1] == batch:
        ids = ids.repeat(1, repeats)
    evidence = field.evidence
    if torch.is_tensor(evidence) and evidence.ndim >= 2 and evidence.shape[1] == batch:
        evidence = evidence.repeat(1, repeats, *([1] * (evidence.ndim - 2)))
    return replace(
        field,
        concept_ids=ids,
        evidence=evidence,
        where=_tile_batch(field.where, repeats, batch),
        when=_tile_batch(field.when, repeats, batch),
        wires=_tile_batch(field.wires, repeats, batch),
    )


def _tile_primed_bank(bank, repeats, batch):
    """Repeat a ``PrimedSymbols`` bank along its leading batch axis."""
    if repeats <= 1 or bank is None:
        return bank
    updates = {
        name: _tile_batch(getattr(bank, name), repeats, batch)
        for name in ('rows', 'codes', 'weights', 'own', 'bytes', 'byte_valid',
                     'forms', 'surface_present', 'primitive_support', 'verb_groups')
    }
    if bank.case_bank is not None and hasattr(bank.case_bank, '__dataclass_fields__'):
        updates['case_bank'] = replace(
            bank.case_bank,
            **{name: _tile_batch(getattr(bank.case_bank, name), repeats, batch)
               for name in bank.case_bank.__dataclass_fields__
               if torch.is_tensor(getattr(bank.case_bank, name))},
        )
    return replace(bank, **updates)


def _replace_any(obj, **changes):
    """Return a copy of a dataclass or namespace-like object with updated fields."""
    from dataclasses import is_dataclass
    if is_dataclass(obj):
        return replace(obj, **changes)
    from copy import copy as _copy
    cloned = _copy(obj)
    for k, v in changes.items():
        setattr(cloned, k, v)
    return cloned


def _tile_output_inputs(model, understanding, derivation, trace0, draws, repeats, batch):
    """Tile ``understanding``, ``derivation``, and ``trace0`` across ``repeats`` paths."""
    if repeats <= 1:
        return understanding, derivation, trace0, {}
    records = tuple(
        _replace_any(
            rec,
            **{name: _tile_batch(getattr(rec, name), repeats, batch)
               for name in rec.__dataclass_fields__
               if name != 'primed' and torch.is_tensor(getattr(rec, name))},
            primed=_tile_primed_bank(getattr(rec, 'primed', None), repeats, batch),
        )
        for rec in understanding.sentence_records
    )
    tiled_understanding = _replace_any(
        understanding,
        conceptual_state=_tile_batch(understanding.conceptual_state, repeats, batch),
        sentence_states=tuple(understanding.sentence_states) * repeats,
        sentence_records=records,
        perceptual_context=_tile_batch(understanding.perceptual_context, repeats, batch),
    )
    gen = derivation.generation
    tiled_gen = None
    if gen is not None:
        idea, resolved, sources, references = gen.materialized if gen.materialized else (None, None, (), ())
        mat = ((_tile_batch(idea, repeats, batch), _tile_batch(resolved, repeats, batch),
                tuple(sources) * repeats, tuple(references) * repeats)
               if gen.materialized else ())
        attn = ({k: _tile_batch(v, repeats, batch) for k, v in gen.attention.items()}
                if isinstance(gen.attention, dict) else gen.attention)
        from Output import PreparedGeneration
        tiled_gen = PreparedGeneration(
            mat, _tile_batch(gen.root, repeats, batch),
            _tile_primed_bank(gen.bank, repeats, batch), attn, gen.with_grad,
        )
    tiled_derivation = replace(
        derivation,
        answer_symbol=_tile_batch(derivation.answer_symbol, repeats, batch),
        row_sources=tuple(derivation.row_sources) * repeats,
        step=tuple(derivation.step) * repeats,
        sentence_states=tuple(derivation.sentence_states) * repeats,
        conditioning_context=_tile_batch(derivation.conditioning_context, repeats, batch),
        conceptual_answer=_tile_batch(derivation.conceptual_answer, repeats, batch),
        questions=tuple(derivation.questions) * repeats,
        selected_thoughts=tuple(
            (k * batch + row, result) for k in range(repeats) for row, result in derivation.selected_thoughts
        ),
        answer_meanings=tuple(derivation.answer_meanings) * repeats,
    )
    if tiled_gen is not None:
        object.__setattr__(tiled_derivation, 'generation', tiled_gen)
    tiled_trace = tuple(_tile_batch(v, repeats, batch) if torch.is_tensor(v) else v for v in trace0)
    saved_fields = {}
    if records:
        sid = int(records[-1].sentence)
        done_fields = getattr(model, '_sentence_done_fields', None)
        if isinstance(done_fields, dict) and sid in done_fields:
            saved_fields['done'] = (done_fields, sid, done_fields[sid])
            cur = done_fields[sid]
            done_fields[sid] = (tuple(_tile_field(f, repeats, batch) for f in cur)
                                if isinstance(cur, tuple) else _tile_field(cur, repeats, batch))
        open_fields = getattr(model, '_sentence_open_fields', None)
        if isinstance(open_fields, dict) and sid in open_fields:
            saved_fields['open'] = (open_fields, sid, open_fields[sid])
            open_fields[sid] = _tile_field(open_fields[sid], repeats, batch)
    return tiled_understanding, tiled_derivation, tiled_trace, saved_fields


def _slice_output_result(construction, trace, k, batch, base_derivation):
    """Extract path ``k`` (rows ``[k * batch : (k + 1) * batch]``) from a batched walk."""
    lo, hi = k * batch, (k + 1) * batch
    def _sl(value):
        return value[lo:hi] if torch.is_tensor(value) and value.shape[0] >= hi else value
    c_deriv = construction.derivation
    sl_deriv = replace(
        base_derivation,
        step=c_deriv.step[lo:hi] if len(c_deriv.step) >= hi else base_derivation.step,
    )
    if c_deriv.generation is not None:
        object.__setattr__(sl_deriv, 'generation', base_derivation.generation)
    sliced_construction = replace(
        construction,
        actual=_sl(construction.actual),
        derivation=sl_deriv,
        concepts=_sl(construction.concepts),
        percepts=_sl(construction.percepts),
        surface=_sl(construction.surface),
        byte_amounts=_sl(construction.byte_amounts),
        texts=construction.texts[lo:hi] if len(construction.texts) >= hi else construction.texts,
        answer_field=(_slice_field(construction.answer_field, lo, hi)
                      if construction.answer_field is not None else None),
    )
    sliced_trace = None if trace is None else tuple(_sl(v) for v in trace)
    return sliced_construction, sliced_trace


def _slice_field(field, lo, hi):
    ids = field.concept_ids
    if torch.is_tensor(ids) and ids.ndim == 2 and ids.shape[1] >= hi:
        ids = ids[:, lo:hi]
    evidence = field.evidence
    if torch.is_tensor(evidence) and evidence.ndim >= 2 and evidence.shape[1] >= hi:
        evidence = evidence[:, lo:hi]
    def _row(value):
        return value[lo:hi] if torch.is_tensor(value) and value.shape[0] >= hi else value
    return replace(field, concept_ids=ids, evidence=evidence,
                   where=_row(field.where), when=_row(field.when), wires=_row(field.wires))


@trial_activity(commit=True)
def output_only(model, understanding, questions, *, score=None):
    """A batch without a sentence read uses the same path judge, over output."""
    from SentenceCredit import costs_and_winner, departure, reader_weights
    from WalkTrials import ThoughtTrialState, generate_credit
    from ObjectiveOwnership import policy_objective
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
    before = ThoughtTrialState(model)
    constructions, traces, costs, draws = [], [], [], []
    try:
        first = model.reverseOutput(understanding, derivation,
                                    _walk_options=dict(return_candidates=True))
        constructions.append(first)
        traces.append(model._last_output_walk_trace)
        effects = [ThoughtTrialState(model)]
        B = len(first.actual)
        active = torch.ones(B, dtype=torch.bool, device=first.actual.device)
        empty = active[:, None][:, :0]
        costs.append(first.actual.new_zeros(B) if score is None else score(first))
        explores = model.explore_paths if model.training and torch.is_grad_enabled() and score is not None else 0
        for _ in range(explores):
            draws.append(departure(None, empty, active=active, output=traces[0][1], used=draws))
        active_indices = [i for i, draw in enumerate(draws)
                          if torch.compiler.is_compiling() or bool((draw['walk'] >= 0).any())]
        batched_constructions, batched_traces, batched_effects = {}, {}, {}
        if active_indices:
            before.restore()
            K = len(active_indices)
            if K == 1:
                idx = active_indices[0]
                draw = draws[idx]
                other = model.reverseOutput(understanding, derivation,
                    _walk_options=dict(walk_options(traces[0], draw['output_round'],
                        reuse=draw['walk'] < 0), return_candidates=True))
                batched_constructions[idx] = other
                batched_traces[idx] = model._last_output_walk_trace
                batched_effects[idx] = ThoughtTrialState(model)
            else:
                tiled_u, tiled_d, tiled_trace0, saved_fields = _tile_output_inputs(
                    model, understanding, derivation, traces[0], [draws[i] for i in active_indices], K, B)
                dep = torch.cat([draws[i]['output_round'] for i in active_indices], 0)
                reuse = torch.cat([draws[i]['walk'] < 0 for i in active_indices], 0)
                try:
                    batched = model.reverseOutput(tiled_u, tiled_d,
                        _walk_options=dict(walk_options(tiled_trace0, dep, reuse=reuse),
                                           return_candidates=True))
                    full_trace = model._last_output_walk_trace
                finally:
                    for store_map, sid, orig in saved_fields.values():
                        store_map[sid] = orig
                clock_after = model.when_time.detach().clone()
                for k, idx in enumerate(active_indices):
                    out_k, trace_k = _slice_output_result(batched, full_trace, k, B, derivation)
                    batched_constructions[idx] = out_k
                    batched_traces[idx] = trace_k
                    # Derive per-path [B] effects from the clean entry snapshot without
                    # exposing KB-sized batched tensors to ThoughtTrialState.keep.
                    from copy import copy as _shallow_copy
                    eff = _shallow_copy(before)
                    eff.clock = clock_after
                    eff.saved = [
                        (owner,
                         {name: (out_k if name == '_last_answer_construction'
                                 else trace_k if name == '_last_output_walk_trace'
                                 else val)
                          for name, val in values.items()},
                         names)
                        for owner, values, names in before.saved
                    ]
                    batched_effects[idx] = eff
        for idx in range(explores):
            if idx not in batched_constructions:
                constructions.append(first)
                traces.append(traces[0])
                costs.append(costs[0])
                effects.append(effects[0])
            else:
                out_k = batched_constructions[idx]
                constructions.append(out_k)
                traces.append(batched_traces[idx])
                costs.append(score(out_k))
                effects.append(batched_effects[idx])
        values = torch.stack(costs, 1)
        parts = torch.stack((torch.zeros_like(values), torch.zeros_like(values), values), -1)
        _, winner = costs_and_winner(parts, active)
        weights = reader_weights(parts, active, draws, winner=winner)
        for index in range(len(costs)):
            if bool(weights[:, index].any()):
                model.errors.add('answer', costs[index] * weights[:, index], category='prediction', objective='output')
            if index:
                draw = draws[index-1]
                audit = dict(departure=draw['output_round'], greedy=traces[0][0], explore=traces[index][0],
                    eligible=traces[0][1], costs=values[:, [0, index]],
                    proposal_rounds=draw['walk_count'] * draw['walk_rounds'])
                model.errors.add('output.walk_credit', generate_credit(model.languageSpace, audit,
                    traces[index][-1], traces[index][-2]), category='output', objective=policy_objective(model, 'generate', 'chooser'), side='A')
        from types import SimpleNamespace
        paths = [SimpleNamespace(construction=c, output_trace=t) for c, t in zip(constructions, traces)]
        ThoughtTrialState.keep(effects, winner)
        keep_output(model, paths, winner, None)
        return model._kept_path_output
    finally:
        before.restore(effects_only=True)
