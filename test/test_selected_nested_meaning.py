"""Pure selected composition retains nested occurrences for the existing LTM."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import ThoughtStream

from Layers import WhatInteractionMemory
from Memory import LTM0
from Models import BasicModel, _append_observed_meaning
from test_selected_relation_meaning import _program_owner
from reading_fixtures import commit_reading, sentence_state


def _nested(monkeypatch, *, outer="whole", question=False):
    cs, grammar, registry, language, leaves, program, part, whole = _program_owner(monkeypatch)
    unary = {rule.method_name: i for i, rule in enumerate(language._compose_unary_rules)}
    binary = {rule.method_name: i for i, rule in enumerate(language._compose_binary_rules)}
    entry = program()
    actions = entry.actions.tolist()
    if outer == "ask":
        actions += [[2, unary["ask"], -1], [2, unary["ask"], -1]]
    else:
        actions += [[0, -1, 2], [1, binary[outer], -1]]
        if question:
            actions += [[2, unary["ask"], -1]]
        entry = replace(entry,
            rows=torch.tensor([3, 5, 3]), word_rows=torch.tensor([7, 9, 7]),
            activations=torch.tensor([-.25, .75, -.25]),
            leaves=torch.cat((leaves, leaves[:1])),
            concept_ids=torch.tensor([part[1], whole[1], part[1]]),
            lexical_forms=(None, None, None))
    return cs, registry, language, replace(entry, actions=torch.tensor(actions)), leaves


def test_nested_compose_preserves_complete_child_roles_without_a_write(monkeypatch):
    _cs, registry, language, entry, leaves = _nested(monkeypatch)
    monkeypatch.setattr(registry, "execute", lambda *_a: pytest.fail("execution during compose"))
    meaning = language.program_meaning(entry, registry)
    assert meaning is not None
    assert len(meaning.constituents) == 1
    child = meaning.constituents[0]
    assert meaning.role_refs[2] == ("constituent", 0)  # whole reverses its roles
    torch.testing.assert_close(child.roles[0], leaves[0])
    torch.testing.assert_close(child.roles[2], leaves[1])
    child.roles.sum().backward()
    assert leaves.grad is not None and bool(leaves.grad.any())


@pytest.mark.parametrize("path", ["forward", "batch_eval", "packed"])
def test_nested_observation_writers_retain_children_without_certifying_them(monkeypatch, path):
    _cs, registry, language, entry, leaves = _nested(monkeypatch)
    # The common owner otherwise already contains the catalogue's assertion.
    _cs._concept_allocator.parts.remove(*entry.concept_ids[:2].tolist())
    store = _write_selected_observation(language, registry, entry, path)
    # Each order-one mention keeps its own untrusted occurrence. The two
    # native pairs still retain ignorance independently in the common owner.
    assert len(store) == 2
    from Memory import SYMBOL, RELATION, OCCURRENCE
    assert store.trust[:len(store)].eq(0).all()
    torch.testing.assert_close(store.referent[:2], torch.tensor([
        [SYMBOL, int(entry.concept_ids[0])], [SYMBOL, int(entry.concept_ids[2])]]))
    child_id = store.parts.find((OCCURRENCE, store.row_name(0)), (SYMBOL, int(entry.concept_ids[1])))
    parent_id = store.parts.find((OCCURRENCE, store.row_name(1)), (RELATION, child_id))
    assert set(store.parts.indices().tolist()) == store._test_initial_parts | {child_id, parent_id}
    child, parent = (store.part_row(index, reading='part') for index in (child_id, parent_id))
    from ThoughtReferences import open_slots
    assert not open_slots(child['meaning']) and not open_slots(parent['meaning'])
    assert child['evidence'] == parent['evidence'] == (0., 0.)
    assert parent['meaning'].role_refs[2] == child['occurrence']
    torch.testing.assert_close(child['meaning'].roles[0], entry.leaves[0])
    assert not child['meaning'].roles.requires_grad


def test_10_packed_pending_and_eager_ends_write_identical_rows(monkeypatch):
    _cs, registry, language, entry, _ = _nested(monkeypatch)
    stores = [_write_selected_observation(language, registry, entry, path)
              for path in ('forward', 'batch_eval', 'packed')]
    def addresses(store):
        def address(cid):
            row = store.index_of_row(cid)
            return ('concept', cid) if row is None else ('clause', row)
        return [tuple(None if ref is None else address(ref[1]) if ref[0] == 'sym'
                      else ('clause', store.location(ref))
                      for ref in store.raw_meaning_of(row).role_refs) for row in range(len(store))]
    for store in stores[1:]:
        assert addresses(store) == addresses(stores[0])
        assert not hasattr(store, 'role_mask')
        torch.testing.assert_close(store.time, stores[0].time, rtol=0, atol=0)
        for name in ('slots', 'trust', 'referent', 'activity'):
            torch.testing.assert_close(getattr(store, name), getattr(stores[0], name), rtol=0, atol=0)
        assert not hasattr(store.parts, 'when')
        for name in ('ref_kinds', 'refs', 'truth_plus', 'truth_minus', 'activity'):
            torch.testing.assert_close(getattr(store.parts, name), getattr(stores[0].parts, name), rtol=0, atol=0)
        for row in range(len(store)):
            torch.testing.assert_close(store.meaning_of(row).roles,
                                       stores[0].meaning_of(row).roles)


def test_completed_ask_program_offers_the_same_controller_without_inventing_holes(monkeypatch):
    cs, registry, language, entry, _leaves = _nested(monkeypatch, outer="ask")
    model = BasicModel()
    model.spaces = []
    store = LTM0(cs.nDim, capacity=16)  # the world's concept width (_D)
    memory = WhatInteractionMemory(batch=1, capacity=64, detach_mode="episode")
    object.__setattr__(model, "conceptualSpace", cs)
    object.__setattr__(model, "languageSpace", language)
    object.__setattr__(model, "grammatical_thoughts", registry)
    object.__setattr__(model, "symbolSpace", SimpleNamespace(
        grammatical_thoughts=registry, what_memory=memory, ltm_store=store))
    from Language import OperationSelectionLayer
    model.shared_grammar = OperationSelectionLayer(d_model=cs.outputShape[-1])
    model.symbolSpace.languageLayer = SimpleNamespace(operation_layer=model.shared_grammar)
    from clock_fixtures import install
    install(model)
    model.eval()
    from test_thought_model_fixture import force_requested_thought
    force_requested_thought(model)
    with model._query_boundary_scope((0,)):
        results = ThoughtStream.resolve_fields(model, (sentence_state(language, entry, registry),), work_budget=128)
    assert len(results) == 1
    result = results[0][1]
    assert result.result.result_kind == "concept"
    assert result.result.semantic_id == "part"
    assert not any(record.kind == "descend" for record in result.records)
    assert result.work.spent == memory.thought_state().work_spent
    memory.end_what_episode()


def test_constituent_capacity_failure_and_invalid_local_ref_do_not_partially_write(monkeypatch):
    _cs, registry, language, entry, _ = _nested(monkeypatch)
    from ClauseJournal import finish_clause
    from ClauseRow import attach_clause_index
    entry = replace(entry, concept_ids=torch.full_like(entry.concept_ids, -1),
                    word_ids=torch.full_like(entry.concept_ids, -1))
    from reading_fixtures import record_reading
    clause = finish_clause(language, record_reading(language, entry), registry=registry)
    store = LTM0(_cs.nDim, capacity=1)  # the world's concept width (_D)
    attach_clause_index(SimpleNamespace(), store, _cs)
    with pytest.raises(OverflowError, match='capacity|forgetting'):
        store.write_clause(clause)
    assert len(store) == 0
    with pytest.raises(ValueError, match='unavailable child clause'):
        malformed = replace(clause, refs=(clause.refs[0], clause.refs[1], ('clause', 7)),
                            composition=None)
        store.write_clause(malformed)
    assert len(store) == 0

def _write_selected_observation(language, registry, entry, path):
    from Memory import Ideas
    # These coordinates (the world's concept width, _D) are conceptual
    # inputs, with no time band. The common writer retains them in working
    # memory (§17.15).
    store = Ideas(registry.space.nDim, capacity=16, percept_width=0, address_domain='stm-v1', working=True)
    from ClauseRow import attach_clause_index
    host = SimpleNamespace(languageSpace=language, grammatical_thoughts=registry)
    attach_clause_index(host, store, registry.space)
    # Every public entry reaches this common closing; real entry-point parity
    # is exercised by test_sentence_boundary.
    store._test_initial_parts = set(store.parts.indices().tolist())
    commit_reading(language, registry, entry, store, owner=host)
    return store
