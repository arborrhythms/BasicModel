"""Execute explicitly forced readings for mechanism tests, before a row exists.

These helpers supply the live numerical journal that the real word brick
publishes. They never read a completed row or recover a stored derivation.
"""
from dataclasses import replace
import torch


def resolve_reading_references(language, entry, *, frames=(), prediction=None,
                               forced=None):
    """Force a mechanism reading through the live tensor reference chooser.

    This fixture runs before ``record_reading`` executes its operators. The
    production word brick resolves each candidate's operands directly.
    """
    from ReferenceContext import ReferenceBank, reference_requests, resolve_operand
    ids = (entry.reference_ids if entry.reference_ids is not None else entry.concept_ids).clone()
    orders = (entry.reference_orders.clone() if entry.reference_orders is not None
              else torch.full_like(ids, -1))
    values = list(entry.leaves.unbind())
    relations = torch.zeros_like(ids, dtype=torch.bool)
    anchors = tuple(frame for frame in frames if frame.order == 1)
    points = [torch.zeros_like(values[0]) if frame.point is None else frame.point
              for frame in anchors]
    from Occurrence import operand_name
    bank = ReferenceBank(
        ids.new_tensor([[operand_name(frame.row_id)
                         if frame.occurrence is not None and frame.occurrence[0] == 'ltm'
                         else frame.row_id for frame in anchors]]),
        torch.stack(points)[None] if points else entry.leaves.new_zeros(1, 0, entry.leaves.shape[-1]),
        torch.ones(1, len(anchors), dtype=torch.bool),
        torch.tensor([[frame.point is None for frame in anchors]], dtype=torch.bool),
        (entry.leaves[0] if prediction is None else prediction.roles[0])[None],
        torch.tensor([prediction is not None]))
    requests = reference_requests(language, entry.actions, leaf_orders=entry.leaf_orders)
    for leaf, (order, mode) in sorted(requests.items()):
        if order != 1:
            continue
        live_orders = orders.clone()
        for index, (requested, _kind) in requests.items():
            live_orders[index] = requested
        value, identity, relative, available = resolve_operand(
            values[leaf][None, None], ids[leaf].reshape(1, 1), ids.new_tensor([[leaf]]),
            mode=mode, bank=bank, order=order,
            live=(torch.stack(values)[None], ids[None], live_orders[None],
                  relations[None], torch.arange(len(values))[None]),
            active=torch.ones(1, 1, dtype=torch.bool),
            forced_reference=None if forced is None else forced.get(leaf))
        if not bool(available.all()):
            raise ValueError('pronoun has no particular in the bounded situation')
        values[leaf], ids[leaf], relations[leaf] = value[0, 0], identity[0, 0], relative[0, 0]
        orders[leaf] = 1
    return replace(entry, reference_ids=ids, reference_orders=orders,
                   reference_values=torch.stack(values), reference_relations=relations)


def application(cue, operand):
    """A sentence: its subject, the head, narrowed by its predicate."""
    return ('modifier', operand, ('pending', cue))


def record_reading(language, entry):
    import Language
    stack, frames, references = [], [], []
    values = entry.reference_values if entry.reference_values is not None else entry.leaves
    ids = entry.reference_ids if entry.reference_ids is not None else entry.concept_ids
    width = values.shape[-1]
    operations = {}
    for kind, local, word in entry.actions.tolist():
        if kind == 0:
            stack.append((values[word], int(ids[word])))
            frames.append(values.new_zeros(3, width))
            references.append((-1, -1))
            continue
        if kind == 3:
            left,right=stack[-2:]
            stack[-2:]=[right,left]
            frames.append(torch.stack((left[0],right[0],right[0])))
            references.append((left[1],right[1]))
            continue
        position=max(0,word) if kind==2 else 0
        if position:
            stack.append(stack.pop(len(stack)-1-position))
        arity = 2 if kind == 1 else 1
        rules = language._compose_binary_rules if kind == 1 else language._compose_unary_rules
        rule = rules[local]
        field_bind = rule.method_name == 'bind'
        if field_bind:
            arity = 1
        operands = stack[-arity:]
        del stack[-arity:]
        name = rule.method_name
        if (kind, local) not in operations:
            cls = Language.GRAMMAR_LAYER_CLASSES[name]
            if issubclass(cls,Language.MarkerUnaryLayer):
                base=Language.GRAMMAR_LAYER_CLASSES[cls.marker_base](width,width)
                operations[kind,local]=cls(base)
            else:
                operations[kind, local] = (cls(width, width) if name in
                    ('change', 'verb', 'modifier', 'lower', 'surface', 'preposition', 'sum', 'implies') else cls())
        arguments = [value.reshape(1,1,-1) for value,_ in operands]
        if field_bind:
            arguments.append(torch.zeros_like(arguments[0]))
        from Intensions import collapse_edge
        result = collapse_edge(operations[kind, local].compose(*arguments)).reshape(-1)
        head = getattr(rule, 'head_role', 0)
        if not head and name in ('lower', 'bind', 'surface', 'preposition'):
            head = 2
        identity = operands[head - 1][1] if head else -1
        stack.append((result, identity))
        if position:
            stack.insert(len(stack)-1-position,stack.pop())
        frames.append(torch.stack((operands[0][0], operands[1][0] if arity == 2 else result * 0, result)))
        references.append((operands[0][1], operands[1][1] if arity == 2 else -1))
    end = values.new_zeros(3, width)
    for slot, (value, _) in enumerate(stack):
        end[slot] = value
    return replace(entry, operation_values=torch.stack(frames),
                   operation_refs=torch.tensor(references), end_state=end)


def finish_reading(language, entry, **kwargs):
    from ClauseJournal import finish_clause
    entry = record_reading(language, entry)
    return finish_clause(language, entry, **kwargs)


def sentence_state(language, entry, registry):
    from Understanding import SentenceEndState
    from Meaning import ConceptualMeaning
    query = language.program_meaning(entry, registry)
    return SentenceEndState(ConceptualMeaning.from_description(entry.end_state[0]),
        query=query)


from contextlib import contextmanager


@contextmanager
def field_text_config():
    """Keep MM_xor's former text field pipeline at its original dimensions.

    Item 1.8 §3.1 makes the declared operations choose the pipeline. The
    symbolic cover MM_text now has vector connectives; field-body fixtures
    therefore declare their field operations explicitly.
    """
    import tempfile
    from pathlib import Path
    import xml.etree.ElementTree as ET
    with tempfile.TemporaryDirectory() as directory:
        root = Path(__file__).resolve().parents[1]
        grammar = ET.parse(root / 'data/xor.grammar')
        symbolic = grammar.getroot().find('Symbolic')
        symbolic.clear()
        compose = ET.SubElement(symbolic, 'compose')
        for name in ('intersection', 'union', 'not'):
            ET.SubElement(compose, 'rule', operands='field').text = f'F = {name}(F)'
        grammar_path = Path(directory) / 'field.grammar'
        grammar.write(grammar_path)
        config = ET.parse(root / 'data/MM_text.xml')
        config.getroot().find('SymbolSpace/language/grammar').text = str(grammar_path)
        config_path = Path(directory) / 'field.xml'
        config.write(config_path)
        yield str(config_path)


@contextmanager
def capture_operation_traces(model):
    """Let a test observe the winner's trace before the boundary discards it."""
    from types import SimpleNamespace
    captured = []
    original = model._sentence_observation
    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get('admit'):
            trace = model._reconstruction_stack()
            captured.append(SimpleNamespace(**{
                name: getattr(trace, name).detach().clone() for name in (
                    '_choice_rule_ids', '_choice_arities', '_choice_mask',
                    '_choice_positions', '_choice_attempted')}))
        return result
    model._sentence_observation = observe
    try:
        yield captured
    finally:
        model._sentence_observation = original


def force_absolute_reading(model):
    """Force an absolute grammar for untrained provisioning mechanism fixtures.

    Both binary absolute operators remain eligible for the explore deviation;
    a unary negation permits a deviation from a one-slot stop. Each unit a
    look takes is pushed (:func:`pushing_rounds`). This is an
    explicit supplied reading, never a claim about learned parsing: the
    forced scores are chosen among the legal operators, so learned legality
    (item 1.2) is off for this model, as the other patches here are.
    """
    model.attention.control.learned_legality = False
    layer = model.attention.control._tree_layer(2)
    binary = layer.chooser.score_binary
    unary = layer.chooser.score_unary
    binary_names = [rule.method_name for rule in model.attention.control._compose_binary_rules]
    unary_names = [rule.method_name for rule in model.attention.control._compose_unary_rules]
    allowed = ('conjunction', 'disjunction', 'sum')
    def binary_scores(*args, **kwargs):
        stop, scores = binary(*args, **kwargs)
        mask = torch.tensor([name in allowed for name in binary_names], device=scores.device, dtype=torch.bool)
        if kwargs.get('op_indices') is not None:
            mask = mask.index_select(0, kwargs['op_indices'])
        return stop, scores.masked_fill(~mask, -torch.inf) + 1e6
    def unary_scores(*args, **kwargs):
        stop, scores = unary(*args, **kwargs)
        indices = kwargs.get('op_indices')
        if kwargs.get('op_offset') == layer.r_reduce + layer.r_apply:
            return stop, scores  # supplied grammar does not force attention
        if not unary_names:
            return stop, scores  # No grammar unary; global thought indices still exist.
        mask = torch.tensor([name in ('not', 'non') for name in unary_names], device=scores.device, dtype=torch.bool)
        if indices is not None:
            mask = mask.index_select(0, indices.clamp(0, len(unary_names) - 1))
        forced = scores.masked_fill(~mask, -torch.inf) - 1e6
        if indices is not None:
            # Thought/attention indices are global, whereas compose's unary
            # indices are local. Keep this distinction tensor-valued in HOPs.
            forced = torch.where(indices >= layer.r_reduce + layer.r_apply, scores, forced)
        return stop, forced
    layer.chooser.score_binary = binary_scores
    layer.chooser.score_unary = unary_scores
    # A supplied reading puts its words on the tree: each unit a look takes
    # is pushed (an untaught chooser may push none).
    reducer = model._stm_reducer()
    reducer.choose_look = pushing_rounds(reducer)


@contextmanager
def capture_readings(model):
    """A caller-owned probe of the open sentence; nothing is attached to rows."""
    captured = {}
    original = model._sentence_observation
    def observe(state, sid, active, **kwargs):
        result = original(state, sid, active, **kwargs)
        captured[sid] = tuple(None if entry is None else replace(entry, tree=None,
            actions=entry.actions.detach().clone(), leaves=entry.leaves.detach().clone())
            for entry in result['entries'])  # Caller-owned audit, before pinned storage expires.
        return result
    model._sentence_observation = observe
    try:
        yield captured
    finally:
        model._sentence_observation = original


def commit_reading(language, registry, entry, store, *, discourse=None, sid=0,
                   trust=.9, document=None, owner=None, active=True):
    """Drive the single production closing with a forced numerical reading."""
    from types import SimpleNamespace
    from Models import BasicModel
    entry = record_reading(language, entry)
    width = entry.leaves.shape[-1]
    if owner is None:
        owner = SimpleNamespace()
    if getattr(owner, 'attention', None) is None:
        owner.attention = SimpleNamespace()
    owner.attention.control, owner.grammatical_thoughts = language, registry
    # A stand-in (not a BasicModel with retired languageSpace property) also holds it directly if needed.
    if not isinstance(getattr(type(owner), 'languageSpace', None), property):
        owner.languageSpace = language
    if not hasattr(language, 'parts_of_speech'):
        from PartsOfSpeech import PartsOfSpeech, operation_name
        arguments = {f'{operation_name(rule)}_{face}{i+1}'
            for arity, rules in ((2,language._compose_binary_rules),(1,language._compose_unary_rules))
            for rule in rules for face, count in (('argin',arity),('argout',1)) for i in range(count)}
        language.parts_of_speech = PartsOfSpeech(sorted(arguments))
    if not hasattr(language, 'program_meaning'):
        from Language import OperatorControl
        from types import MethodType
        language.program_meaning = MethodType(OperatorControl.program_meaning, language)
    from SentenceStrata import SentenceStrata
    from Environment import Clock, Environment
    from Memory import ModelState, ShortTermMemory
    from Proprioception import CarriedState
    previous = getattr(getattr(owner, 'conceptualSpace', None), 'stm', None)
    short_term = ShortTermMemory(batch=1, capacity=8, concept_dim=width)
    short_term.model_state = getattr(previous, 'model_state', None) or ModelState(Clock())
    short_term.proprioception = getattr(previous, 'proprioception', None) or CarriedState()
    short_term.strata = SentenceStrata(1, len(entry.leaves), 8, width)
    owner.conceptualSpace = SimpleNamespace(_ltm_consolidation=store is not None,
        _incoming_trust_multiplier=lambda: trust, stm=short_term, subspace=SimpleNamespace())
    owner._concept_owner = lambda: registry.space
    owner.conceptualSpaces = (registry.space,)
    owner.symbolSpace = SimpleNamespace(ltm_store=store, expectation=discourse)
    from clock_fixtures import install
    if not hasattr(owner, '_sentence_ticks'):
        install(owner, tick=int(getattr(owner, 'when_time', 0)))
    if not hasattr(owner, 'environment'):
        owner.environment = Environment()
    clock = owner.environment.clock = Clock()
    clock.when_time, clock.when_code = owner.when_time, owner.when_code
    short_term.model_state = ModelState(clock)
    owner._sentence_ticks[sid] = owner._advance_when_time() if active else owner.present()
    owner.__dict__.setdefault('_sentence_episodes', {})
    if discourse is not None:
        discourse._ltm_store = store
    # These are closing/storage fixtures, with no learned thought policy.
    # Unknown references still take the real zero-budget question path.
    from Layers import WhatInteractionMemory
    owner.symbolSpace.what_memory = WhatInteractionMemory(batch=1,capacity=32,detach_mode='episode')
    owner.attention_budget = 0
    # Whether the idea store links each kept idea to the one before it in
    # its stream: what the model's own property reads from the configuration.
    if not hasattr(owner, 'idea_transitions'):
        owner.idea_transitions = BasicModel.idea_transitions.fget(owner)
    from Language import OperationSelectionLayer
    if not hasattr(owner, 'shared_grammar'):
        owner.shared_grammar = OperationSelectionLayer(d_model=width)
        select = owner.shared_grammar.select_logits
        def skip(logits, **options):
            options['replay_action'] = torch.tensor([logits.shape[-1]-1], device=logits.device)
            return select(logits, **options)
        owner.shared_grammar.select_logits = skip
    owner.attention = SimpleNamespace(control=language, router=SimpleNamespace(operation_layer=owner.shared_grammar))
    owner.expectation_gain = getattr(owner, 'expectation_gain', 0.)
    owner.training = False
    owner.spaces = []
    # These declared clauses have one input place per explicit fixture leaf.
    starts = torch.arange(len(entry.leaves), device=entry.leaves.device)
    extents = torch.stack((starts, starts+1), -1)
    lanes = (entry.leaf_evidence if entry.leaf_evidence is not None else
             entry.leaves.new_zeros(len(entry.leaves), 2))
    entry = replace(entry, word_extents=extents, leaf_evidence=lanes,
        leaf_orders=torch.tensor([registry.space._concept_source_order(int(cid))
                                 for cid in entry.concept_ids], device=entry.concept_ids.device))
    from Models import _boundary_registry
    _boundary_registry(owner)
    short_term.strata.capture(entry, language, 0, after=int(store.names_issued))
    readings = (entry if active else None,)
    def capture(*, closing_depths=None, **kwargs):
        page = readings, {sid: readings}
        return page if closing_depths is None else (*page, closing_depths.tolist())
    owner._capture_reading_programs = capture
    owner._expectation_documents_for_slot = lambda *args: [document]
    owner._prime_sentence_symbols = lambda *args: None
    owner._publish_sentence_scratch = lambda *args: None
    owner._sentence_fields = getattr(owner, '_sentence_fields', {})
    owner._query_sentence_depth = 0
    owner._query_ready_rows = None
    from types import MethodType
    for name in ('_assert_queries_outside_sentence','_assert_query_boundary',
                 '_query_boundary_scope','_committed_thought_scope',
                 'run_selected_thought','_run_selected_thought_once',
                 '_choose_selected_thought_action','_selected_thought_chooser',
                 '_what_memory','_end_finished_selected_thought_episodes',
                 '_recall_sentence_history','_check_recall_batch'):
        setattr(owner,name,MethodType(getattr(BasicModel,name),owner))
    owner._sentence_understandings = {}

    owner._clause_end_state = MethodType(BasicModel._clause_end_state,owner)
    owner._discard_sentence_record = BasicModel._discard_sentence_record
    owner._sentence_observation = lambda *args, **kwargs: BasicModel._sentence_observation(owner, *args, **kwargs)
    from Memory import STMChunks
    stm = STMChunks.empty(1,8,width,device=entry.leaves.device,dtype=entry.leaves.dtype)
    for index in reversed(range(3)):
        if bool(entry.end_state[index].ne(0).any()):
            stm,_ = STMChunks.deposit(stm,entry.end_state[index:index+1],torch.tensor([True]),order=0)
    lang = [torch.zeros(1, 1) for _ in range(23)]
    lang[6] = torch.zeros(1, sid + 1, width)
    lang[10] = entry.end_state.reshape(1, 1, 3 * width).expand(1, sid + 1, -1).clone()
    lang[11] = torch.ones(1, sid + 1, dtype=torch.long)
    lang[17] = torch.zeros(1, 3, 2, dtype=torch.long)
    lang.append(torch.full((1, 3), -1, dtype=torch.long))
    lang.append(torch.zeros_like(lang[1], dtype=torch.bool))
    lang.append(torch.zeros(1,3,len(language.parts_of_speech.arguments)))
    # Item 1.5's parse costs: the order a rule was applied in, each word's
    # arrival and each application's memory load. This fixture supplies its
    # leaves explicitly and applies nothing, in one sentence.
    lang.extend((torch.zeros(1, 1),
                 torch.full_like(lang[15], -1, dtype=torch.long),
                 torch.full((1, 1, 3), -1, dtype=torch.long),
                 torch.zeros_like(lang[15], dtype=torch.long)))
    owner._compose_round_owners = lambda actions: (
        torch.zeros_like(actions, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long),
        torch.zeros(1, 1, dtype=torch.long))
    state = stm, tuple(lang), None
    active = torch.tensor([active], dtype=torch.bool)
    view = owner._sentence_observation(state, sid, active)
    view['incoming_trust'] = trust
    # This fixture supplies conceptual leaves explicitly. Extend their actual
    # placed evidence through the same kept program used by a normal trial.
    from Understanding import ConceptualField
    from Extension import reading, as_field, joined, ConceptSet, with_extensions
    ids = entry.concept_ids.unique(sorted=True)
    evidence = entry.leaves.new_zeros(len(ids),1,len(entry.leaves),2)
    for position, identity in enumerate(entry.concept_ids):
        evidence[ids == identity,0,position] = (entry.leaf_evidence[position]
                if entry.leaf_evidence is not None else evidence.new_tensor([max(0.,float(entry.activations[position])),max(0.,-float(entry.activations[position]))]))
    bounds = extents[None]
    field = ConceptualField(ids,evidence,bounds,bounds,None)
    from Comprehension import Evaluation
    evaluation = Evaluation(owner, entry, 0, trust=trust) if bool(active.any()) else None
    roots = (reading(owner, entry, field, 0, torch.arange(len(entry.leaves)), evaluation=evaluation)
             if evaluation is not None else ())
    view['comprehensions'] = (None if evaluation is None else evaluation.result,)
    empty = ConceptSet(ids[:0],evidence.new_empty(0,2))
    extended = as_field((joined(roots,empty),),where=bounds,when=bounds)
    from SentenceUnderstanding import SentenceUnderstanding
    view['record'] = SentenceUnderstanding(entry.end_state[:1], entry.end_state[None],
        torch.tensor([1]), entry.end_state[:1], torch.tensor([1]), entry.leaves[None],
        entry.word_rows[None], torch.ones_like(entry.word_rows[None],dtype=torch.bool),
        None, torch.tensor([sid]), understanding_field=extended)
    owner._last_sentence_understanding = view['record']
    view['clauses'] = [None if evaluation is None else evaluation.result.clause]
    view['meanings'] = [None if value is None else value.meaning for value in view['clauses']]
    if discourse is not None:
        discourse._prepare_expectation_documents([document], active, 1)
    # The leaves are supplied, so this stand-in runs no frontier of its own.
    if not hasattr(owner, 'parallel_wff'):
        owner.parallel_wff = False
    BasicModel._commit_sentence(owner, state, sid, active, view)
    return owner, view, None


def use_eager_reading(monkeypatch):
    """Execute the same loop bodies without graph capture for behavior tests."""
    import util
    def eager_while(condition, body, values):
        while bool(condition(*values)):
            values = body(*values)
        return values
    monkeypatch.setattr(util, "TheCompileBackend", "none")
    monkeypatch.setattr(torch, "while_loop", eager_while)


def wrap_ltm_method(store, name, wrap, patch=None):
    """Replace a method of one model's long-term memory, for LTM itself and for
    the resident rows a brick writes (:mod:`MemoryCache`). ``wrap(write, store)``
    returns the replacement; ``write`` is the method bound to the store in use."""
    from functools import partial
    kind, owner = type(store), store.__dict__['_concept_owner']
    original = getattr(kind, name)
    def method(self, *args, **kwargs):
        bound = partial(original, self)
        own = self.__dict__.get('_concept_owner')
        if own is not None and own() is owner() is not None:
            bound = wrap(bound, self)
        return bound(*args, **kwargs)
    (setattr if patch is None else patch.setattr)(kind, name, method)


def supply_object(owner, word):
    """Supply a native object and state that the word names it (the two
    read each other); merely reading a form cannot do so."""
    obj = owner.new_concept()
    parts, wholes = tuple(owner.concept_parts(word)), tuple(owner.concept_wholes(word))
    for part in parts:
        owner.add_part(obj, part)
    for whole in wholes:
        owner.add_whole(obj, whole)
    owner._populate_concept_weights(obj, witness=(parts, wholes), word_reading=True)
    owner._csw_concept_row(0, obj)
    from definition_fixtures import agreeing_views
    agreeing_views(owner, word, obj)
    assert owner.interpret.define(word, obj) and obj in owner.definitions.objects(word)
    return obj


def keep_existing_references(monkeypatch):
    """A supplied binding policy for tests of a fixed word-field inventory.

    The field probes admit four words into six/eight seats. They measure
    reading those words, not how many new individuals an untrained parse
    can mint at its close. Existing references and open roles stay legal.
    """
    import ReferenceContext
    prepare = ReferenceContext.prepare_operands
    def supplied(*args, **kwargs):
        menu = prepare(*args, **kwargs)
        for arity in ('binary', 'unary'):
            menu[arity+'_valid'] = menu[arity+'_valid'] & ~menu[arity+'_choices'].eq(-2).any(-1)
        return menu
    monkeypatch.setattr(ReferenceContext, 'prepare_operands', supplied)


class SourceOrder:
    """Each sentence's live words by their place in the text: a reading
    supplied as the sequence of requests for each next word."""
    def positions(self, forms, spans):
        return [sorted((i for i, (lo, hi) in enumerate(extents) if hi > lo), key=lambda i: extents[i][0])
                for extents in spans.tolist()]


class UnitOrder(SourceOrder):
    """Each sentence's units by their place in the text, a delimiter as any
    other: the loop pushes a delimiter as it pushes a word."""
    names_delimiters = True


class WordsThenSpaces(UnitOrder):
    """Read every unit, keeping spaces in source order after the words."""
    def positions(self, forms, spans):
        units = super().positions(forms, spans)
        return [sorted(row, key=lambda i: not names[i].strip())
                for names, row in zip(forms, units, strict=True)]


def push_action(chooser, options):
    """The action number of ``enqueue`` at a round: the last of the choice,
    after look, done, each fragment and the rules the round is offered."""
    rules = options.get('rules')
    return 2 + len(chooser.fragment_kinds) + (0 if rules is None else rules.shape[-1])


def pushing(chooser, options, can_look):
    """The rows a supplied round pushes: those ``enqueue`` is offered, where it
    runs."""
    offered = options.get('push_open')
    if offered is None or not chooser._push_menu_column.numel():
        return torch.zeros_like(can_look)
    runs = chooser.operator_runs('enqueue')
    return offered if runs is None else offered & runs


def pushing_rounds(chooser):
    """The chooser's round with the ``enqueue`` of each unit a look takes
    supplied at the round after the look; every other round's choice is the
    chooser's."""
    choose_look = chooser.choose_look

    def round_choice(key, can_look, **options):
        push = pushing(chooser, options, can_look)
        given = options.get('replay_action')
        given = torch.full_like(can_look, -1, dtype=torch.long) if given is None else given
        options['replay_action'] = torch.where(push & (given < 0), push_action(chooser, options), given)
        return choose_look(key, can_look, **options)
    return round_choice


def push_where_offered(model, monkeypatch):
    """Supply the ``enqueue`` of each unit a look takes, at the round after
    the look, for tests of what the model does with its words on the tree:
    an untaught chooser may look at a word again and again and never push
    it, and the model's loop forces no push. Every other round's choice is
    the chooser's."""
    if getattr(getattr(model, 'attention', None), 'control', None) is not None:
        monkeypatch.setattr(model.attention.control, 'learned_legality', False)
    chooser = model._stm_reducer()
    monkeypatch.setattr(chooser, 'choose_look', pushing_rounds(chooser))


def read_in_source_order(model, monkeypatch):
    """Supply each sentence's reading in source order for tests of a later
    grammar or credit decision: at each look the request for the next unread
    word, and at the round after it the ``enqueue`` that puts the word on the
    tree (:func:`push_where_offered`, in the test only: the model's loop
    forces no push). Every other round's choice is the chooser's."""
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    push_where_offered(model, monkeypatch)


def take_named_rules(model, monkeypatch, names):
    """Supply the loop's operator at every round: the ``enqueue`` of each unit
    at the round after its look; then, of the unary rules ``names``, the
    first in that order the round is offered, round after round while one
    is; then the next look; with no word left, ``done``."""
    monkeypatch.setattr(model.attention.control, 'learned_legality', False)
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look
    unary = [rule.method_name for rule in model.attention.control._compose_unary_rules]
    columns = [chooser.r_reduce + unary.index(name) for name in names]
    held = {}

    def round_choice(key, can_look, **options):
        rules = options.get('rules')
        if options.get('replay_action') is None:
            looks = 2 + len(chooser.fragment_kinds)
            push = pushing(chooser, options, can_look)
            action = torch.where(can_look, 0, 1)
            if rules is not None:
                # The pump offers a rule without asking whether it applies:
                # take each name once above the unit that has just arrived.
                due = held.get('due')
                if due is None or len(due) != len(can_look):
                    due = torch.full_like(action, len(columns))
                naming = due < len(columns)
                named = torch.tensor(columns, device=action.device)[due.clamp_max(len(columns) - 1)]
                action = torch.where(naming, looks + named, action)
                push = push & ~naming
                held['due'] = torch.where(push, 0, torch.where(naming, due + 1, due))
            elif rules is not None:
                for column in reversed(columns):
                    action = torch.where(rules[:, column], looks + column, action)
            options['replay_action'] = torch.where(push, push_action(chooser, options), action)
        return choose_look(key, can_look, **options)

    monkeypatch.setattr(chooser, 'choose_look', round_choice)


def take_binary_rules(model, monkeypatch, operation=None):
    """Supply the loop's operator at every round, for tests of a completed
    binary tree: the ``enqueue`` of each unit at the round after its look;
    then a binary rule wherever the round is offered one (``operation``
    where named, else the first offered that makes a node of two: not
    ``swap``, not ``bind``); then the next look; with no word left and no
    such rule offered, ``done``. No unary rule is taken."""
    monkeypatch.setattr(model.attention.control, 'learned_legality', False)
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look
    binary = [rule.method_name for rule in model.attention.control._compose_binary_rules]
    columns = [column for column, name in enumerate(binary)
               if (name == operation if operation is not None else name not in ('swap', 'bind'))]

    def round_choice(key, can_look, **options):
        rules = options.get('rules')
        given = options.get('replay_action')
        if given is None or bool((given < 0).any()):
            looks = 2 + len(chooser.fragment_kinds)
            push = pushing(chooser, options, can_look)
            action = torch.where(can_look, 0, 1)
            if rules is not None:
                for column in reversed(columns):
                    action = torch.where(rules[:, column], looks + column, action)
            supplied = torch.where(push, push_action(chooser, options), action)
            options['replay_action'] = supplied if given is None else torch.where(given < 0, supplied, given)
        return choose_look(key, can_look, **options)

    monkeypatch.setattr(chooser, 'choose_look', round_choice)


def take_offered_rules(model, monkeypatch):
    """Supply the loop's operator at every round, for tests of what follows
    the choice: after each look the ``enqueue`` of the unit it took, then one
    compose rule, the first the round is offered, where it is offered one;
    then the next look; with no word left one rule more where one is
    offered, then ``done``. Returns the rounds' offers as they are made,
    ``[B, C]`` each."""
    monkeypatch.setattr(model.attention.control, 'learned_legality', False)
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look
    held, offers = {}, []

    def round_choice(key, can_look, **options):
        rules = options.get('rules')
        if rules is not None and options.get('replay_action') is None:
            looks = 2 + len(chooser.fragment_kinds)
            took, could = held.get('took'), held.get('could')
            if took is None or took.shape != can_look.shape:
                took, could = torch.zeros_like(can_look), torch.ones_like(can_look)
            push = pushing(chooser, options, can_look)
            # The close begins where no word is left: one rule more there.
            took = took & ~(could & ~can_look)
            offered = rules.any(-1) & ~took & ~push
            options['replay_action'] = torch.where(push, push_action(chooser, options), torch.where(
                offered, looks + rules.long().argmax(-1), torch.where(can_look, 0, 1)))
            held['took'] = torch.where(push, took, torch.where(offered, True, took & ~can_look))
            held['could'] = can_look.clone()
            offers.append(rules.clone())
        return choose_look(key, can_look, **options)

    monkeypatch.setattr(chooser, 'choose_look', round_choice)
    return offers


def remember_at_close(model, monkeypatch):
    """Store each sentence by ``store()``: where a row's supplied round
    takes ``done`` while ``store`` is open (STM holds a root it has not
    recorded), the row takes ``store`` first. Install it before the
    fixture that supplies the rest of the rounds, which then runs first.
    ``store`` must be in ``rulesAvailable``. Returns the count of
    stores taken, one entry a round with any."""
    from Language import OperatorControl
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look
    column = OperatorControl.TREE_OPERATORS.index('store')
    taken = []

    def round_choice(key, can_look, **options):
        given, open_ = options.get('replay_action'), options.get('tree_open')
        if given is not None and open_ is not None:
            remember = (given == 1) & open_[:, column].to(given.device)
            if bool(remember.any()):
                taken.append(int(remember.sum()))
                push_width = int(chooser._push_menu_column.numel())
                options['replay_action'] = torch.where(
                    remember, push_action(chooser, options) + push_width + column, given)
        return choose_look(key, can_look, **options)

    monkeypatch.setattr(chooser, 'choose_look', round_choice)
    return taken


def say_the_present_unit(model):
    """Supply the pump's learned choice to say the unit that is present, for
    tests of what follows a stroke. The choice starts at indifference, where
    an issued ``act`` says nothing; ``test_item17_word_said_back.py`` has its
    lesson."""
    from Articulation import SELECTION_SCALE
    with torch.no_grad():
        model.outputSpace.motor_network.temporal_selection[:, 0] = 8 * SELECTION_SCALE


def say_nothing(model):
    """Supply the pump's learned choice to stay silent, for tests of what a
    round does apart from speech. The choice starts with variance above
    indifference (Alec, 2026-12-22), where the motor's own lane says a unit
    as it is read; at indifference it says nothing."""
    with torch.no_grad():
        motor = model.outputSpace.motor_network
        motor.temporal_selection.zero_()
        motor.selection[:, 0].zero_()


def take_no_rule(model, monkeypatch):
    """Supply the loop's operator at every round, for tests of the looks
    and their words alone: ``look`` while a word is left, the ``enqueue`` of
    each unit a look takes at the round after it, then ``done``; no compose
    rule is taken."""
    monkeypatch.setattr(model.attention.control, 'learned_legality', False)
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look

    def round_choice(key, can_look, **options):
        push = pushing(chooser, options, can_look)
        supplied = torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))
        # Rounds a caller already named keep their action; the free ones
        # (``-1``) are supplied.
        given = options.get('replay_action')
        options['replay_action'] = supplied if given is None else torch.where(given < 0, supplied, given)
        return choose_look(key, can_look, **options)

    monkeypatch.setattr(chooser, 'choose_look', round_choice)
