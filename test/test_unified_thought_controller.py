"""Item 1: all public reasoning uses the ordinary grammatical controller."""

import pytest
import torch

from Models import SelectedThoughtResult
from test_normal_thought_controller import _catalog_world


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


def test_child_context_can_refine_before_returning_its_causal_result(monkeypatch):
    from QueryWork import QueryWorkBudget
    model, registry, memory, part, whole = _catalog_world()
    from test_thought_answer_adapters import _open_goal
    _open_goal(model, registry, part, whole)
    from test_item6_2_thinking import contained_pair, pending_part
    contained_pair(registry, part, whole)
    child = pending_part(registry, part, whole)
    record = memory.begin_thought_episode(child, work_budget=2, opened_by_chooser=True)
    reference = memory.thought_reference(record)
    memory.finish_thought(child)
    memory.end_what_episode()
    # This controller fixture declares its checked System-2 filling. Recall
    # now loads STM only; its no-return contract is tested separately.
    import ThoughtStream
    from Queries import ThoughtOperationCandidate
    from ThoughtReferences import has_open_slots
    candidates = ThoughtStream.candidates
    def menu(registry, root, active, current, records, descriptions=(), *, stm):
        result = candidates(registry, root, active, current, records, descriptions, stm=stm)
        if root.role_refs == child.role_refs and has_open_slots(current):
            result = (*result, ThoughtOperationCandidate(registry.operation_spec('part'), registry.form('part', part, whole), ()))
        return result
    monkeypatch.setattr(ThoughtStream, 'candidates', menu)
    child_choices = []

    def choose(_root, _active, actions, *, level, evidence=None, **_kwargs):
        if level == 0:
            if evidence is not None:
                return None
            return next(action for action in actions
                        if action is not None and action.semantic_id == "ask")
        child_choices.append(evidence)
        if len(child_choices) > 2:
            return None
        target = "part" if len(child_choices) == 1 else "define"
        if len(child_choices) == 1:
            assert not any(action is not None and action.semantic_id == 'define' for action in actions)
        return next(action for action in actions
                    if action is not None and action.semantic_id == target)

    monkeypatch.setattr(model, "_choose_selected_thought_action", choose)
    with model._query_boundary_scope((0,)):
        outer = registry.form("ask", reference, context=model._thought_grammar_context(
            child, row=0, work=QueryWorkBudget(8), continuation=None))
        selected = model.run_selected_thought(outer, work_budget=128)
    assert len(child_choices) == 3
    assert child_choices[1]["support_true"] == 1.0
    assert selected.result.value.semantic_id == "define"
    child_ops = [record.operation for record in selected.records
                 if record.level == 1 and record.kind == "thought"]
    assert child_ops == ["part", "define", "conclude"]
    returned = next(record for record in selected.records if record.kind == "return")
    conclusion = next(record for record in selected.records
                      if record.level == 0 and record.operation == "conclude")
    assert memory.thought_reference(returned) in conclusion.sources
    assert selected.work.spent == memory.thought_state().work_spent <= 128
    assert memory.thought_state().level == 0 and memory.thought_state().finished
    memory.end_what_episode()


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
    assert model._last_thought_comparison is None
    assert model.errors.total(objective='chooser') is None


def test_runbatch_credits_each_controller_row_from_its_own_answer(monkeypatch, eager_reading):
    from dataclasses import replace
    from test_output_walk import _model, _capture_program_probe
    from What import What
    import WholePaths
    import SentenceCredit
    import ThoughtClosing
    # The explicit questions below own this fixture. A random surface
    # reading must not introduce a third, unrelated controller episode.
    monkeypatch.setattr(ThoughtClosing, 'closing_question', lambda *_args, **_kwargs: None)
    model = _model()
    model._tensor_peer_while_eager = True
    model._chart_compose_per_word = lambda: None
    try:
        with torch.no_grad():
            _capture_program_probe(model, ['12 plus 1', '3 plus 4'])
        model._staged_in_sub = None
        registry = model.grammatical_thoughts
        owner = model._concept_owner()
        ref = ('sym', owner.new_concept())
        from order_fixtures import force_order
        force_order(owner, ref[1], 0)
        owner._csw_concept_row(0, ref[1])
        query = registry.form('define', ref, ref)
        fields = WholePaths.fields
        def supplied(*args, **kwargs):
            return [replace(field, query=query) if field is not None else None
                    for field in fields(*args, **kwargs)]
        monkeypatch.setattr(WholePaths, 'fields', supplied)
        departure = SentenceCredit.departure
        def thought_departure(narrowing, compose, **options):
            # This certificate supplies the thought stage's fork; other
            # stages have their own complete-path departure certificates.
            options.update(candidates=None, binds=None, reconstruction=None, output=None)
            return departure(None, torch.zeros_like(compose), **options)
        monkeypatch.setattr(SentenceCredit, 'departure', thought_departure)
        model.attention_budget = 32
        observed = []
        original = WholePaths.credit
        def credit(owner, first, path, active):
            assert owner is model
            costs = torch.stack((first.parts[:, 0] + first.parts[:, 2],
                                 path.parts[:, 0] + path.parts[:, 2]), -1)
            assert costs.shape == (2, 2) and torch.isfinite(costs).all()
            observed.extend(row for row, at in enumerate(path.draw['thought_round']) if at >= 0)
            return original(owner, first, path, active)
        monkeypatch.setattr(WholePaths, 'credit', credit)
        optimizer = model.getOptimizer(lr=.001)
        batch = (model.inputSpace.prepInput(['12 plus 1', '3 plus 4']), torch.zeros(2,1,1))
        model.runBatch(train=True, batchSize=2, optimizer=optimizer, batch_override=batch,
            questions=(What.supervised(0), What.supervised(1)))
        assert observed == [0, 1]
        assert not hasattr(model, 'selected_thought_choosers')
        chooser = model._selected_thought_chooser(query)
        owned = [id(p) for group in optimizer.param_groups for p in group['params']]
        assert all(owned.count(id(p)) == 1 for p in chooser.parameters() if p.requires_grad)
        assert all(not model._what_memory().in_episode(row) for row in range(2))
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.parametrize('budget', [0, 1, 6, 12, 24])
@pytest.mark.parametrize('with_expectation', [False, True])
def test_nested_cutoff_drains_the_actual_depth_without_fresh_work(budget, with_expectation):
    from Layers import SymbolExpectation
    from Memory import LTM0
    model, registry, memory, part, whole = _catalog_world()
    model.symbolSpace.ltm_store = LTM0(16, capacity=32)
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
        discourse = SymbolExpectation(4, 8, 8, concept_dim=8)
        discourse.set_symbol_bank(torch.eye(discourse.concept_dim))
        model.symbolSpace.expectation = discourse
        admit(discourse, question.roles)
        admit(discourse, question.roles)
    for _ in range(4):
        question = registry.form('ask', question)
        question = replace(question, bindings=dict(bindings(question),
            _query_occurrence=store.occurrence_of(source)))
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
