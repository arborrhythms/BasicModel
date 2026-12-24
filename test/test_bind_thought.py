"""Generated binding-site certificates, with native rows and thought faces.

The generator supplies the structure and antecedent. These are mechanism
gates, not claims about learned parsing or reference resolution.
"""
from order_fixtures import force_order
from chunk_fixtures import context as chunk_context
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ClauseRow import Clause, Composition
from Meaning import ConceptualMeaning
from ReferenceContext import SituationFrame, reference_requests
from ThoughtReferences import bindings, evidence_pair, open_slots, with_slots
from constituent_corpus import KINDS, corpus
from test_clause_acceptance import SentenceFixture
from test_item6_2_thinking import world, run
from reading_fixtures import application, record_reading
from nomination_fixtures import recurrent_word


def native(monkeypatch):
    f = SentenceFixture(monkeypatch, native_cube=True)
    model, _, _, _ = world()
    object.__setattr__(model, 'conceptualSpace', f.cs)
    from clock_fixtures import install
    install(model)
    object.__setattr__(f.cs, '_model', model)
    object.__setattr__(model, 'grammatical_thoughts', f.registry)
    frames = []
    model.attention.control.verb_action = lambda: None
    model.attention.control.modifier_action = lambda: None
    model.symbolSpace.ltm_store = f.store
    model.symbolSpace.grammatical_thoughts = f.registry
    model.symbolSpace.expectation = SimpleNamespace(situation_references=lambda row: tuple(frames))
    f.model = model
    f.frames = frames
    f.next_sentence = 0
    f.identities = {}
    f.atoms = torch.eye(f.cs.nDim)
    f.resolver = f.cs.components.reference_close
    return f


def keep(f, clause, *, training=False, dummy=False):
    plan = f.resolver.preview(clause, chunk_context(f.resolver, tuple(f.frames)), stream=0)
    if dummy:
        for item in plan['items']:
            item['selected'] = None
    kept = f.resolver.prepare(clause, plan)
    written = {}
    sentence = f.next_sentence
    f.next_sentence += 1
    row = f.store.write_clause(kept, written_rows=written)
    f.resolver.commit(plan, row, written, document='bind-corpus', position=sentence,
                      training=training)
    plan['written'] = written
    f.frames.append(replace(SituationFrame.from_row(f.store.row(row)),
        symbol_ids=written.get(('symbols', id(kept)), ()),
        activations=written.get(('activations', id(kept)), ())))
    for item in plan['items']:
        target = written[id(item['written_node'])]
        f.identities[target] = item['reference']
    return row, plan


def occurrence(f, content, predicate, *, mode='mint', role=0, training=False, identity=None):
    request = dict(mode=mode, role=role, leaves=(0, 1), cue=f.atoms[7],
                   predicate=predicate, content=content)
    term = Composition(content, order=1)
    meaning = ConceptualMeaning.from_description(content)
    if identity is not None:
        meaning = replace(meaning, bindings={'_identity': ('sym', identity)})
    constituent = Clause(meaning, point=content, order=1,
                         reference_request=request, composition=term, evidence=(1., 0.))
    # The supplied predicate is an admitted native symbol, as it is in a
    # recorded grammar program. A composed value alone does not mint it.
    key = tuple(predicate.tolist())
    predicates = f.__dict__.setdefault('predicates', {})
    if key not in predicates:
        symbol = f.cs.new_concept()
        force_order(f.cs, symbol, 0)
        row = f.cs._csw_concept_row(0, symbol)
        with torch.no_grad():
            f.cs.similarity_codebook.W[row].copy_(predicate)
        predicates[key] = symbol
    verb = Composition(predicate, reference=predicates[key], order=0)
    point = torch.maximum(content, predicate)
    tree = Composition(point, (term, verb),
                       operation='change' if role == 0 else 'verb', order=1)
    clause = Clause(ConceptualMeaning.from_description(point), point=point, order=1,
                    children=(constituent,), composition=tree, evidence=(1., 0.))
    row, plan = keep(f, clause, training=training)
    return plan['written'][id(plan['items'][0]['written_node'])], plan


def site(f, content, *, role=0, predicate=None, leaves=(0, 1), cue=None, occurrence=None):
    roles = torch.zeros(3, f.cs.nDim)
    roles[role] = content
    mask = roles.ne(0).any(-1)
    mask[role] = True
    metadata = dict(role=role, leaves=leaves,
        cue=None if cue is None else cue.tolist(),
        predicate=None if predicate is None else predicate.tolist())
    if occurrence is not None:
        metadata['occurrence'] = occurrence
    value = ConceptualMeaning(roles, mask, sentence_kind='idea',
        bindings={'_reference_sites': ((role, metadata),)})
    return with_slots(value, (('referent', role),), pair=(0., 0.))


def execute(f, meaning, role=0):
    from QueryWork import QueryWorkBudget
    operand = replace(meaning, bindings=dict(bindings(meaning), _bind_role=role))
    request = f.registry.form('bind', operand)
    with f.model._query_boundary_scope((0,)):
        context = f.model._thought_grammar_context(request, row=0,
            work=QueryWorkBudget(128), continuation=None)
        return f.registry.execute(request, context)


def receipt(gate, case, **values):
    directory = os.environ.get('ITEM35_BIND_RECEIPT')
    if directory:
        target = Path(directory) / gate
        target.mkdir(parents=True, exist_ok=True)
        (target / (case + '.json')).write_text(json.dumps(dict(case=case, **values), indent=2)+'\n')


PAIRS = [(kind, (kind+distance) % len(KINDS)) for kind in range(len(KINDS))
         for distance in range(1, len(KINDS))]
VERBS = sorted({row[3]['words'][2] for row in corpus()
                if row[3]['family'] == 'transitive'})


@pytest.mark.parametrize('kind,other', PAIRS)
def test_g1_runtime_bind_generator_referent_with_distractor(monkeypatch, kind, other):
    from ClauseJournal import finish_clause
    f = native(monkeypatch)
    target, _ = occurrence(f, f.atoms[kind], f.atoms[4])
    occurrence(f, f.atoms[other], f.atoms[5])
    expected = f.identities[target]
    # Runtime bind emits the close request (§27.1). Its unresolved choice
    # becomes the identical bind site in a thought episode.
    from chunk_fixtures import record
    for word, point, order in ((KINDS[kind], f.atoms[kind], 1), (VERBS[0], f.atoms[4], 0)):
        obj = f.noun(word, order=order)
        with torch.no_grad():
            f.cs.similarity_codebook.W[f.cs._concept_row_of(obj)].copy_(point)
    program, _, _ = record(f, application(VERBS[0], ('bind', KINDS[kind])),
                           dummy_binds=(0,), leaf_orders=(1, 0))
    clause = finish_clause(f.language, program, registry=f.registry)
    from ReferenceClose import constituents
    node = constituents(clause)[0]
    assert node.reference_request['mode'] == 'bind'
    result = execute(f, site(f, node.point, predicate=node.reference_request['predicate'],
                            leaves=node.reference_request['leaves']))
    actual = result.value.role_refs[0]
    assert actual == expected
    assert not open_slots(result.value)
    assert evidence_pair(result.value) == pytest.approx((result.support_true, result.support_false))
    assert result.support_true + result.support_false == pytest.approx(1.)
    torch.testing.assert_close(f.registry.reverse(result, program.leaves),
                               program.leaves[:1], rtol=0, atol=0)
    receipt('G1', f'{kind}-{other}', text=f'a {KINDS[kind]} ; a {KINDS[other]} ; the {KINDS[kind]}',
            expected=expected, chosen=actual[1], pair=[result.support_true, result.support_false])


@pytest.mark.parametrize('kind,other', PAIRS)
def test_g2_generated_leaf_without_object_uses_same_resolver(monkeypatch, kind, other):
    from ClauseJournal import finish_clause
    f = native(monkeypatch)
    # §50 item 101 / §52 item 111: the new word's description is a part
    # of this retained individual, distinct from the distractor.
    from test_reference_close import known_concept
    # An objectless word is order zero by its row (§27.2). The candidates
    # must have that same order, as the original test required.
    target_identity = known_concept(f.cs, f.atoms[kind]+f.atoms[7], order=0)
    distractor_identity = known_concept(f.cs, f.atoms[other], order=0)
    target, _ = occurrence(f, f.atoms[kind]+f.atoms[7], f.atoms[4], identity=target_identity)
    occurrence(f, f.atoms[other], f.atoms[5], identity=distractor_identity)
    expected = f.identities[target]
    marker = f'm{kind}{other}'
    word = recurrent_word(f.cs.interpret, [100+kind*4+other], (), form=marker)
    # A word with no object has none: interpret reads it as None.
    assert f.cs.interpret.forward(word) is None and f.cs.interpret.no_object(word)
    from Spaces import _concept_alloc_of
    assert word in _concept_alloc_of(f.cs).word_forms[marker]
    assert word in f.cs.word_concepts(marker)
    with torch.no_grad():
        f.cs.similarity_codebook.W[f.cs._concept_row_of(word)].sigmoid_()
    f.words[marker] = word, word
    program = f.program(application(VERBS[0], marker))
    program = replace(program, leaves=torch.stack((f.atoms[7], f.atoms[4])),
                      leaf_orders=torch.tensor([f.cs._concept_source_order(word), 0]),
                      close_references=True)
    program = record_reading(f.language, program)
    assert f.cs._concept_source_order(word) == 0
    requests = reference_requests(f.language, program.actions,
        leaf_orders=program.leaf_orders)
    assert 0 not in requests
    clause = finish_clause(f.language, program, registry=f.registry)
    from ReferenceClose import constituents
    nodes = constituents(clause)
    assert len(nodes) == 1 and nodes[0].reference_request['mode'] == 'bind' and nodes[0].order == 0
    torch.testing.assert_close(nodes[0].point, f.atoms[7], rtol=0, atol=0)
    # Commit while the antecedents are outside the current situation, then
    # cue them. The real closing must open the NP, not invent a missing
    # object role in its containing intransitive clause.
    frames = tuple(f.frames)
    f.frames.clear()
    # The live pool now accompanies the chunks. Select the dummy explicitly
    # for this certificate of a forward reference left open by the reading.
    row, plan = keep(f, clause, dummy=True)
    from ThoughtReferences import closing_question
    query = closing_question(f.store.meaning_of(row), plan['prepared_root'],
        program=program, store=f.store, written_rows=plan['written'])
    assert query is not None and open_slots(query) == (('referent', 0),)
    assert bindings(query)['_forward_references'] == ((0, word),)
    f.frames[:] = frames
    result = execute(f, query)
    assert result.value.role_refs[0] == expected
    emitted = f.registry.reverse(result, program.leaves)
    torch.testing.assert_close(emitted, program.leaves[:1], rtol=0, atol=0)
    receipt('G2', f'{kind}-{other}', text=f'a {KINDS[kind]} ; a {KINDS[other]} ; {marker} {VERBS[0]}',
            expected=expected, chosen=result.value.role_refs[0][1],
            pair=[result.support_true, result.support_false], emitted=len(emitted))


@pytest.mark.parametrize('kind,accessible', [(k, a) for k in range(len(KINDS)) for a in (True, False)])
def test_g3_four_role_witnesses_open_elision_then_bind_or_remain_open(monkeypatch, kind, accessible):
    from ClauseJournal import finish_clause
    f = native(monkeypatch)
    for witness in range(4):
        target, _ = occurrence(f, f.atoms[kind], f.atoms[4], role=2,
                              mode='mint' if witness == 0 else 'bind', training=True)
    assert 2 in f.resolver.expected_roles(f.atoms[4])
    expected = f.identities[target] if accessible else None
    program = f.program(application(VERBS[0], KINDS[(kind+1) % len(KINDS)]))
    program = replace(program, leaves=torch.stack((f.atoms[(kind+1) % 4], f.atoms[4])),
                      leaf_orders=torch.zeros(2, dtype=torch.long))
    program = record_reading(f.language, program)
    clause = finish_clause(f.language, program, registry=f.registry)
    assert ('referent', 2) in open_slots(clause.meaning)
    # The role's retained witnesses now supply the elided description natively.
    if not accessible:
        f.frames.clear()
    result = execute(f, clause.meaning, 2)
    actual = result.value.role_refs[2]
    if accessible:
        assert actual == expected
        assert ('referent', 2) not in open_slots(result.value)
    else:
        assert actual is None and ('referent', 2) in open_slots(result.value)
        assert (result.support_true, result.support_false) == (0., 0.)
        assert result.incomplete == ('no_accessible_individual',)
    assert len(f.registry.reverse(result, program.leaves)) == 0
    receipt('G3', f'{kind}-{int(accessible)}', text=f'{KINDS[(kind+1)%4]} {VERBS[0]}',
            expected=expected, chosen=None if actual is None else actual[1],
            open_roles=open_slots(result.value), pair=[result.support_true, result.support_false])


def test_episode_has_one_bind_per_site_and_kept_write_preserves_np_content(monkeypatch):
    from ThoughtStream import candidates
    f = native(monkeypatch)
    missing, _ = occurrence(f, f.atoms[0], f.atoms[4], mode='bind')
    before = f.store.slots[missing].clone()
    target, _ = occurrence(f, f.atoms[0], f.atoms[4])
    meaning = f.store.meaning_of(missing)
    meaning = replace(meaning, bindings=dict(bindings(meaning), _query_occurrence=f.store.occurrence_of(missing)))
    offered = candidates(f.registry, meaning, meaning, meaning, (), stm=f.model.conceptualSpace.stm)
    assert [a.open_roles for a in offered if a.semantic_id == 'bind'] == [(0,)]
    selected = []
    def choose(root, active, actions, **kwargs):
        action = next((a for a in actions if a is not None and a.semantic_id == 'bind'), None)
        if action is not None:
            selected.append(action)
        return action
    monkeypatch.setattr(f.model, '_choose_selected_thought_action', choose)
    result = run(f.model, meaning, work_budget=128)
    assert len(selected) == 1
    assert result.meaning.role_refs[0] == f.identities[target]
    assert not open_slots(result.meaning)
    assert open_slots(f.store.meaning_of(missing)) == (('referent', 0),)
    torch.testing.assert_close(f.store.slots[missing], before, rtol=0, atol=0)
    assert not [a for a in candidates(f.registry, meaning, result.meaning, result.meaning,
                                    result.records, stm=f.model.conceptualSpace.stm) if a.semantic_id == 'bind']


def test_participant_evidence_lasts_with_the_identity_pool(monkeypatch):
    f = native(monkeypatch)
    for _ in range(4):
        occurrence(f, f.atoms[0], f.atoms[4], role=2)
    assert f.resolver.expected_roles(f.atoms[4]) == (2,)
    saved = f.resolver._participants()
    state = f.cs.mtm.state()
    f.cs.mtm.restore(state)
    assert f.resolver._participants() == saved
    for token in tuple(f.cs.mtm.entries):
        f.cs.mtm.forget(token)
    assert f.resolver.expected_roles(f.atoms[4]) == ()


@pytest.mark.parametrize('has_antecedent', (False, True))
def test_bind_keeps_self_and_containing_identities_without_rewriting_occurrences(monkeypatch, has_antecedent):
    f = native(monkeypatch)
    missing, _ = occurrence(f, f.atoms[0], f.atoms[4], mode='bind')
    target = f.store.occurrence_of(missing)
    before = f.store.slots[missing].clone()
    # Self-reference is legal. Every candidate has a finite content point;
    # reading an identity must not recursively expand its own reference.
    # The open NP and its containing idea have ordinary occurrence names.
    expected = {target, f.frames[-1].occurrence}
    assert f.store.location(f.frames[-1].occurrence) is not None
    child = target
    for position in range(2):
        meaning = replace(ConceptualMeaning.from_description(f.atoms[0]),
                          role_refs=(child,None,None))
        row = f.store.append_meaning(meaning)
        child = f.store.occurrence_of(row)
        expected.add(child)
        # The situation read exposes this occurrence by its native activation.
        # Its concrete durable order comes from the referent it contains.
        f.frames.append(replace(SituationFrame.from_row(f.store.row(row)),
                                activations=((child, None, 0),)))
    if has_antecedent:
        row = f.store.append_meaning(ConceptualMeaning.from_description(f.atoms[0]*.5))
        independent = f.store.occurrence_of(row)
        expected.add(independent)
        f.frames.append(replace(SituationFrame.from_row(f.store.row(row)),
                                activations=((independent, None, 0),)))
    query = f.store.meaning_of(missing)
    query = replace(query,bindings=dict(bindings(query),_query_occurrence=target))
    result = execute(f,query)
    assert set(result.evidence['binding_candidates']) == expected
    assert result.value.role_refs[0] in expected
    # The selected, potentially cyclic identity is a working interpretation.
    # It never changes the retained occurrence, even after thought completes.
    assert f.store.meaning_of(missing).role_refs[0] is None
    assert open_slots(f.store.meaning_of(missing)) == (('referent', 0),)
    view = f.store.read_structure(target, max_nodes=4, max_depth=4, max_records=len(f.store))
    assert len(view['rows']) <= 3
    torch.testing.assert_close(f.store.slots[missing],before,rtol=0,atol=0)


def test_distinct_open_roles_are_distinct_bind_sites_even_after_no_access(monkeypatch):
    from ThoughtStream import candidates
    f = native(monkeypatch)
    meaning = site(f, f.atoms[0])
    meaning = with_slots(meaning, (('referent', 0), ('referent', 2)))
    actions = candidates(f.registry, meaning, meaning, meaning, (), stm=f.model.conceptualSpace.stm)
    assert [a.open_roles for a in actions if a.semantic_id == 'bind'] == [(0,), (2,)]
    result = execute(f, meaning, 0)
    assert open_slots(result.value) == open_slots(meaning)
    records = (SimpleNamespace(kind='thought', result=result),)
    actions = candidates(f.registry, meaning, meaning, result.value, records, stm=f.model.conceptualSpace.stm)
    assert [a.open_roles for a in actions if a.semantic_id == 'bind'] == [(2,)]


def test_selected_open_formation_keeps_one_site_and_its_objectless_cue(monkeypatch):
    from ClauseJournal import finish_clause
    from ReferenceClose import constituents
    f = native(monkeypatch)
    word = recurrent_word(f.cs.interpret, [101], (), form='m')
    from Spaces import _concept_alloc_of
    with torch.no_grad():
        f.cs.similarity_codebook.W[f.cs._concept_row_of(word)].sigmoid_()
    f.words['m'] = word, word
    program = f.program(application(VERBS[0], 'm'))
    program = replace(program, binding_choices=True,
        leaf_orders=torch.tensor([f.cs._concept_source_order(word), 0]))
    program = record_reading(f.language, program)
    refs = program.operation_refs.clone()
    refs[-1, 0] = 0
    program = replace(program, operation_refs=refs)
    clause = finish_clause(f.language, program, registry=f.registry)
    assert ('referent', 0) in open_slots(clause.meaning)
    assert not constituents(clause), 'an explicit open role is not a second NP request'
    metadata = dict(dict(bindings(clause.meaning)['_reference_sites'])[0])
    assert metadata['leaves'] == (0,)
    assert tuple(metadata['content']) == tuple(program.leaves[0].tolist())
    assert tuple(metadata['cue']) == tuple(program.leaves[0].tolist())


def test_pending_subject_keeps_its_composed_predicate_when_stored(monkeypatch):
    from ClauseJournal import finish_clause
    f = native(monkeypatch)
    word = recurrent_word(f.cs.interpret, [101], (), form='m')
    with torch.no_grad():
        f.cs.similarity_codebook.W[f.cs._concept_row_of(word)].sigmoid_()
    f.words['m'] = word, word
    program = f.program(application(application(VERBS[0], KINDS[0]), 'm'))
    program = replace(program, binding_choices=True,
        leaf_orders=torch.zeros(3, dtype=torch.long))
    program = record_reading(f.language, program)
    refs = program.operation_refs.clone()
    refs[-1, 0] = 0
    program = replace(program, operation_refs=refs)
    clause = finish_clause(f.language, program, registry=f.registry)
    assert clause.meaning.roles[1].any()
    row = f.store.write_clause(clause)
    stored = f.store.meaning_of(row)
    assert ('referent', 0) in open_slots(stored)
    assert ('relation', 1) not in open_slots(stored)
    # §17.17 retires the composed predicate's operator-chain reference.
    # Its value remains in the pending meaning in MTM (§17.22).
    torch.testing.assert_close(stored.roles[1], clause.meaning.roles[1], rtol=0, atol=0)
    pending = f.cs.mtm.pending[f.store.occurrence_of(row)][1]
    torch.testing.assert_close(pending.roles[1], clause.meaning.roles[1], rtol=0, atol=0)


def test_pending_name_stays_the_word_after_an_object_is_admitted(monkeypatch):
    from ClauseJournal import finish_clause
    f = native(monkeypatch)
    program = f.program(application(VERBS[0], KINDS[0]))
    word, obj = f.words[KINDS[0]]
    assert word != obj
    program = replace(program, binding_choices=True,
        leaf_orders=torch.zeros(2, dtype=torch.long))
    program = record_reading(f.language, program)
    refs = program.operation_refs.clone()
    refs[-1, 0] = 0
    clause = finish_clause(f.language, replace(program, operation_refs=refs),
                           registry=f.registry)
    assert bindings(clause.meaning)['_forward_references'] == ((0, word),)
    assert ('referent', 0) in open_slots(clause.meaning)


def test_bind_menu_rechecks_a_retained_site_without_reading_the_chunk(monkeypatch):
    import ThoughtChunks
    from ThoughtStream import candidates

    when = (1, 2)
    value = ConceptualMeaning.from_description(torch.ones(4))
    request = replace(value, bindings={'_chunk_when': when, '_open_references': (('referent', 0),)})
    filled = replace(request, role_refs=(('sym', 7), None, None))
    assert ('referent', 0) in open_slots(request) and not open_slots(filled)
    registry = SimpleNamespace(executable_operation_ids=('bind',),
        controller_candidates=lambda *args, **kwargs: (),
        operation_spec=lambda name: SimpleNamespace(semantic_id=name, operand_roles=('argin1',)),
        form=lambda name, operand: operand)
    stm = SimpleNamespace(state=())
    def menu(resident):
        monkeypatch.setattr(ThoughtChunks, 'held', lambda stm, row: resident)
        return candidates(registry, request, (), request, (), stm=stm)

    choice, = menu(((when, request),))
    assert choice.open_roles == (0,)
    assert menu(((when, filled),)) == ()
    assert menu(()) == ()
