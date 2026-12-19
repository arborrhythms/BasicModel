"""Item 1: all public reasoning uses the ordinary grammatical controller."""

import pytest
import torch

from Models import SelectedThoughtResult
from test_normal_thought_controller import _catalog_world
from test_cs_sparse_weights import _D  # one percept band: .where and .when


def _part_support(registry, x, y):
    """The registered part relation's conceptual-containment support."""
    from Layers import Ops
    return float(Ops.part(registry._payload(x), registry._payload(y), scalar=True))


@pytest.mark.parametrize("entry", ["reason_about", "think_about"])
def test_public_reasoning_uses_one_completed_boundary_and_episode(entry, monkeypatch):
    model, registry, memory, part, whole = _catalog_world()
    model.reasoning_iterations = model.attention_budget = 64
    question = registry.form("part", part, whole)
    calls = []
    run = model.run_selected_thought

    def checked(meaning, **kwargs):
        model._assert_query_boundary(kwargs.get("row", 0))
        calls.append(meaning)
        return run(meaning, **kwargs)

    monkeypatch.setattr(model, "run_selected_thought", checked)
    result = getattr(model, entry)(question)

    assert isinstance(result, SelectedThoughtResult)
    assert calls == [question]
    assert result.evidence["support_true"] == pytest.approx(_part_support(registry, part, whole))
    assert result.work.spent == memory.thought_state().work_spent
    assert memory.thought_state().finished
    assert not memory.in_episode(0)
    assert model._query_ready_rows is None
    assert [record.kind for record in memory.thought_history()].count("begin") == 1


def test_public_answer_accepts_the_completed_meaning_without_surface_dispatch(monkeypatch):
    model, registry, memory, part, whole = _catalog_world()
    model.reasoning_iterations = 64
    question = registry.form("part", part, whole)
    monkeypatch.setattr(model, "_detect_query", lambda *_args: pytest.fail(
        "a surface dispatcher selected the thought"), raising=False)

    payload = model.answer_query(question)

    assert payload["support_true"] == pytest.approx(_part_support(registry, part, whole))
    assert isinstance(model._last_selected_thought, SelectedThoughtResult)
    assert memory.thought_state().finished and not memory.in_episode(0)
    assert "kernel" not in payload


def test_candidate_payloads_are_detached_from_the_hard_choice():
    model, registry, _memory, part, whole = _catalog_world()
    root = registry.form("part", part, whole)
    from dataclasses import replace
    values = root.roles.detach().clone().requires_grad_()
    candidate = replace(root, roles=values)
    context = model._selected_thought_context(
        root, root, candidate, level=0, pressure=0.0)
    chooser = model._selected_thought_chooser(root)
    with torch.no_grad():
        for parameter in chooser.parameters():
            parameter.fill_(0.01)
    logits = chooser.thought_logits(root, (candidate, None))
    logits.sum().backward()

    assert values.grad is None or not bool(values.grad.any())
    assert any(parameter.grad is not None and bool(parameter.grad.any())
               for parameter in chooser.parameters())


def test_retired_controllers_cannot_be_constructed_or_restored():
    import reasoning
    from Models import BasicModel
    assert not hasattr(reasoning, 'NeuralToolUser')
    assert not hasattr(BasicModel, '_what_step_chooser')
    assert not hasattr(BasicModel, '_thinking_policy_loss')
    assert not hasattr(BasicModel, 'reason_predict_next')
    assert not hasattr(reasoning, 'NextIdeaScorer')
    model, *_ = _catalog_world()
    state = {prefix + 'mlp.0.weight': torch.ones(2, 2) for prefix in (
        'what_step_chooser.', '_next_op_policy.', '_predict_next_scorer.')}
    model._materialize_answer_path_from_checkpoint(state)
    assert state == {}


def test_policy_records_work_but_departure_uses_reconstruction_and_answer(monkeypatch):
    from test_item6_2_thinking import credit_chain_world, run
    model, registry, store, goal, menu = credit_chain_world(monkeypatch)
    # Work is bounded and reported, but cannot change the R+A judge.
    monkeypatch.setattr(model, 'WHAT_STEP_COST', 1000.)
    result = run(model, goal, work_budget=64)
    assert result.work.spent > 0
    assert model.errors.total(objective='chooser') is None


@pytest.mark.parametrize('budget', [0, 1, 6, 12, 24])
@pytest.mark.parametrize('with_expectation', [False, True])
def test_cutoff_drains_the_episode_without_fresh_work(budget, with_expectation):
    from Layers import SymbolExpectation
    from Memory import LTM0
    model, registry, memory, part, whole = _catalog_world()
    model.symbolSpace.ltm_store = LTM0(_D, capacity=32)
    from ClauseRow import attach_clause_index
    from dataclasses import replace
    from ThoughtReferences import bindings
    store = model.symbolSpace.ltm_store
    attach_clause_index(model, store, model.conceptualSpace)
    source = store.append_relation(part[1], whole[1], truth_plus=1.)
    question = registry.form('part', part, whole)
    question = replace(question, bindings=dict(bindings(question),
        _query_occurrence=store.occurrence_of(source)))
    if with_expectation:
        from test_sentence_expectation import admit
        discourse = SymbolExpectation(4, 8, 8, concept_dim=_D)
        discourse.set_symbol_bank(torch.eye(8, discourse.concept_dim))
        model.symbolSpace.expectation = discourse
        admit(discourse, question.roles)
        admit(discourse, question.roles)
    question = registry.form('recall', question)
    # A controller read is over its existing durable occurrence. Cutoff does
    # not invent another entry containing the working request's role table.
    question = replace(question, bindings=dict(bindings(question),
        _query_occurrence=store.occurrence_of(source)))
    with model._query_boundary_scope((0,)):
        result = model.run_selected_thought(question, work_budget=budget)
    state = memory.thought_state()
    assert state.finished and state.level == 0
    assert state.work_spent == result.work.spent <= budget
    cutoff = next((record for record in result.records if record.kind == 'cutoff'), None)
    if cutoff is not None:
        tail = result.records[result.records.index(cutoff) + 1:]
        assert len(tail) == cutoff.level + 1
        assert all(record.cost == 0 and record.kind in ('return', 'finish') for record in tail)
    memory.end_what_episode()


def test_policy_masks_other_rows_and_drops_failed_episode_graphs(monkeypatch):
    model, registry, memory, part, whole = _catalog_world()
    model.train()
    model.errors.clear()
    before = list(memory.thought_history())
    monkeypatch.setattr(registry, 'execute', lambda *_a: (_ for _ in ()).throw(ValueError('reader error')))
    with pytest.raises(ValueError, match='reader error'), model._query_boundary_scope((0,)):
        model.run_selected_thought(registry.form('part', part, whole), work_budget=64)
    assert memory.thought_history() == before
    assert getattr(model, '_thought_walk', None) is None
    assert not getattr(model, '_pending_thought_credit', {})
