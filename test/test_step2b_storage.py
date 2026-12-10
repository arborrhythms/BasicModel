"""Storage-only 2b contracts; no parsing or learning claim."""
from Memory import Ideas
import copy

import pytest
import torch

from Memory import LTM0
from Meaning import ConceptualMeaning


def test_definition_rejects_a_word_object_and_keeps_both_forms():
    from test_definition_rows import model as definition_model, admit
    model = definition_model()
    try:
        owner = model._concept_owner()
        identity = model.perceptualSpace.percept_store.identity
        word, obj = admit(model, '12')
        other, _ = admit(model, 'plus')
        assert owner.word_surface_for_row(owner._concept_row_of(word)) == b'12'
        with pytest.raises(ValueError, match='word as its object'):
            owner.interpret.define(other, word)
        assert owner.definitions.words(word) == ()
        assert owner.word_surface_for_row(owner._concept_row_of(word)) == b'12'
        assert owner.word_surface_for_row(owner._concept_row_of(other)) == b'plus'
        assert owner.word_surface_for_row(owner._concept_row_of(obj)) == b'12'
        for symbol in (word, obj):
            row = owner._concept_row_of(symbol)
            code = owner.similarity_codebook.lookup_rows(row)[:identity.width]
            assert torch.equal(code, identity.form(b'12').to(code))
        assert owner.definitions.words(obj) == (word,)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.parametrize('relative', (False, True))
@pytest.mark.parametrize('parsed', (False, True))
def test_live_zero_evidence_question_opens_after_its_row_is_written(relative, parsed):
    from dataclasses import replace
    from ThoughtClosing import closing_question
    from ThoughtReferences import evidence_pair, has_open_slots, open_slots
    from test_clause_storage import clause_store, idea_clause, part_clause
    store, _ = clause_store()
    clause = part_clause() if relative else idea_clause()
    clause = replace(clause, meaning=replace(clause.meaning))
    written = {}
    row = store.write_clause(clause, evidence=(0., 0.), written_rows=written)
    query = closing_question(store.meaning_of(row), clause,
        clause.meaning if parsed else None, store=store, written_rows=written)
    assert query is not None and not hasattr(query, 'mode')
    assert not has_open_slots(query) and open_slots(query) == ()
    assert evidence_pair(query) == (0., 0.)
    assert 'grammatical_mode' not in store.state_dict()


def test_zero_trust_is_kept_without_a_mode_or_kind_column():
    store = Ideas(4, capacity=4, relation_capacity=8192, address_domain='stm-v1', working=True)
    question = ConceptualMeaning.from_description(torch.ones(4))
    row = store.append_meaning(question)
    state = copy.deepcopy(store.state_dict())
    assert 'grammatical_mode' not in state and not hasattr(store, 'MODES')
    restored = Ideas(4, capacity=4, relation_capacity=8192, address_domain='stm-v1', working=True)
    restored.load_state_dict(state)
    for owner in (store, restored):
        assert owner.row(row)['evidence'] == (0., 0.)
        assert owner.row(row)['trust'] == 0.
        assert not hasattr(owner, 'KINDS')


@pytest.mark.parametrize('relation', (False, True))
def test_held_content_without_a_thought_signature_has_no_expectation_holes(relation):
    from dataclasses import replace
    from Queries import QueryWorkBudget
    from test_normal_thought_controller import _catalog_world
    from Layers import SymbolExpectation
    from MemoryIndex import configure_model_index
    model, registry, _, part, whole = _catalog_world()
    meaning = registry.form('part', part, whole)
    from test_cs_symbol_table import _D  # the world's concept width
    store = Ideas(_D, capacity=64, percept_width=0, relation_capacity=8192, address_domain='stm-v1', working=True)
    model.symbolSpace.ltm_store = store
    configure_model_index(model, store)
    discourse = SymbolExpectation(4, 8, _D, concept_dim=_D)
    discourse.set_symbol_bank(torch.eye(_D))
    discourse._ltm_store = store
    model.symbolSpace.expectation = discourse
    held = ConceptualMeaning.from_description(meaning.roles[0])
    prior = store.append_meaning(held)
    discourse.include_occurrence(0, store.occurrence_of(prior))
    # A stored pair exposes actual operands, without a grammatical VP slot.
    index = (store.append_relation(part[1], whole[1]) if relation else
             store.append_meaning(held))
    with model._query_boundary_scope((0,)):
        context = model._thought_grammar_context(meaning, row=0,
            work=QueryWorkBudget(64), continuation=None)
        request = registry.form('ask', store.occurrence_of(index), context=context)
        work = QueryWorkBudget(64)
        result = model._selected_thought_expectation(request, row=0, work=work)
    assert result[-4:-1].tolist() == [0., 0., 0.]
    assert work.spent == 1


def test_negative_trust_derived_pair_reverses_only_on_the_relation_edge():
    from dataclasses import replace
    from test_clause_storage import clause_store, part_clause
    store, _ = clause_store()
    clause = part_clause()
    clause = replace(clause, meaning=replace(clause.meaning, polarity=False))
    edge = store.write_clause(clause, trust=.7, evidence=(0., 1.))
    assert len(store) == 0
    assert store.row(edge)['evidence'] == pytest.approx((0., .7))
    assert store.parts.refs[edge[1]].tolist() == [1, 2]


def test_pending_forgetting_pressure_survives_restore_below_high_water():
    from Forgetting import forget
    from test_forgetting import linked_store, config
    store, child, parent = linked_store()
    store.activity[1] = 0.
    cfg = config()
    with pytest.warns(RuntimeWarning, match='low water'):
        report = forget(store, cfg, document_boundary=True,
                        retained_occurrences=tuple(store.occurrence_of(i) for i in (2, 3)))
    assert report['after'] == 3 and store.index_of_row(parent[2]) is None
    assert store.index_of_row(child[2]) is not None and bool(store.forget_pending)
    restored = Ideas(4, capacity=4, percept_width=0, relation_capacity=8192, address_domain='stm-v1', working=True)
    restored.load_state_dict(store.state_dict())
    assert bool(restored.forget_pending)
    report = forget(restored, cfg, document_boundary=True)
    assert report['target_reached'] and not bool(restored.forget_pending)
    assert restored.index_of_row(child[2]) is None


@pytest.mark.parametrize('failure', (False, True))
def test_truth_ingestion_restores_caller_recall_and_isolates_each_source(failure):
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace, MethodType
    from Models import BasicModel
    from Memory import MediumTermMemory
    caller = {4: [object()]}
    caller_pool = MediumTermMemory()
    # §50 item 100g / §52 item 111: ingestion installs an owner-bound pool.
    # The model owns the pool (6abb14078b); the identity owner is
    # weak-referenceable and supplies its construction width.
    class Owner:
        nVectors = 1
    owner = Owner()
    model = SimpleNamespace(_what_recall_sentence_history=caller, _what_recall_batch_size=5,
        mtm=caller_pool,
        _concept_owner=lambda: owner,
        eval=lambda: None, set_sigma=lambda value: None, _what_memory=lambda: None,
        conceptualSpaces=(), data=SimpleNamespace(train_input=['source']),
        _runtime_batch=lambda *args, **kwargs: nullcontext(),
        inputSpace=SimpleNamespace(prepInput=lambda values: torch.zeros(1, 4)))
    model._clear_recall_history = MethodType(BasicModel._clear_recall_history, model)
    store = SimpleNamespace()
    @contextmanager
    def assertions(**kwargs):
        store.rows = []
        yield store.rows
    store.clause_assertions = assertions
    def present(**kwargs):
        assert model._what_recall_sentence_history == {}
        assert model._what_recall_batch_size is None
        assert model.mtm is not caller_pool
        assert model.mtm._owner() is owner
        model._what_recall_sentence_history[0] = [object()]
        model._what_recall_batch_size = 1
        if failure:
            raise RuntimeError('failed presentation')
        store.rows.append(12)
    model.runBatch = present
    if failure:
        with pytest.raises(RuntimeError, match='failed presentation'):
            BasicModel._ltm_ingest_truth_texts(model, store, ['first', 'second'])
    else:
        assert BasicModel._ltm_ingest_truth_texts(model, store, ['first', 'second']) == [(12,), (12,)]
    assert model._what_recall_sentence_history is caller
    assert model._what_recall_batch_size == 5
    assert model.mtm is caller_pool
