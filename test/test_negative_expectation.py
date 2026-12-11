from dataclasses import replace
"""Accessible-mind §6: expectation changes conception, never observation."""
import copy
import os
os.environ.setdefault("MODEL_COMPILE", "eager")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import pytest
import torch

from Layers import MeaningExpectation
from Memory import LTM0
from Meaning import ConceptualMeaning
from meaning_fixtures import record_observation as record_source
from test_sentence_expectation import layer, admit


def idea(meaning):
    return replace(ConceptualMeaning.from_description(meaning.roles[0]), polarity=meaning.polarity, bindings=meaning.bindings, scope=meaning.scope, role_refs=(meaning.role_refs[0], None, None))


def record_observation(store, payload, depth, *, meaning, expectation=None):
    return record_source(store, payload, depth, meaning=idea(meaning), expectation=expectation)
















def test_declared_not_is_a_thought_act_not_an_observation(tmp_path, monkeypatch):
    from test_normal_thought_controller import _catalog_world
    from ThoughtReferences import with_slots, evidence_pair
    model, registry, memory, part, whole = _catalog_world()
    assert 'not' in registry.executable_operation_ids
    source = with_slots(registry.form('part', part, whole), (), pair=(.3,.7))
    request = registry.form('not', source)
    store = LTM0(16, capacity=8)
    model.symbolSpace.ltm_store = store
    from ClauseRow import attach_clause_index
    attach_clause_index(model, store, model.conceptualSpace)
    observation = store.append_meaning(idea(source))
    observed = store.meaning_of(observation).roles.clone()
    from meaning_fixtures import replay_thought_plan
    replay_thought_plan(model, monkeypatch, ('not', None))
    with model._query_boundary_scope((0,)):
        result = model.run_selected_thought(request,work_budget=32)
    assert result.result.semantic_id == 'not'
    assert evidence_pair(result.meaning) == (.7,.3)
    assert len(store) == 1
    edge = store.parts.find(part[1], whole[1])
    # The common Part owner also retains the fixture's earlier affirmation.
    assert store.row(('sym', edge))['evidence'] == pytest.approx((1.,.3))
    torch.testing.assert_close(store.meaning_of(observation).roles, observed)


def _anticipating_model():
    from Layers import SymbolExpectation
    from test_normal_thought_controller import _catalog_world
    model, registry, memory, part, whole = _catalog_world()
    meaning = registry.form("part", part, whole)
    width = meaning.roles.shape[-1]
    store = LTM0(width, capacity=64)
    discourse = SymbolExpectation(4, 8, width, concept_dim=width)
    discourse.set_symbol_bank(torch.eye(discourse.concept_dim))
    discourse._ltm_store = store
    from ClauseRow import attach_clause_index
    attach_clause_index(model, store, model.conceptualSpace)
    model.symbolSpace.ltm_store = store
    model.symbolSpace.expectation = discourse
    index = record_observation(store, meaning.roles, 3, meaning=meaning)
    discourse.include_occurrence(0, store.occurrence_of(index))
    return model, discourse, meaning






def test_native_unlabelled_batch_trains_the_same_chooser(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_reverse_traversal import _select_completed_binary_path
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets="8", batch_size=1, input_width=16,
        training_overrides={"reconstructInLoop": True,
                            "reconstructionPlacement": "eager"},
        architecture_overrides={"ltmConsolidation": True})
    model._tensor_peer_while_eager = True
    model._chart_compose_per_word = lambda: None
    # Residual thought credit requires completed preceding observations.
    # Control compose only; the thought chooser under test remains trainable.
    _select_completed_binary_path(model)
    # Ordinary input reconstruction and unlabelled residual credit share the
    # real runBatch optimizer; there is no desired answer in this presentation.
    monkeypatch.setattr(model.inputSpace.data, "has_supervised_outputs", False)
    optimizer = model.getOptimizer(lr=.001)
    for step, text in enumerate(("a b", "a c", "b c")):
        inputs = model.inputSpace.prepInput([text])
        result, _ = model.runBatch(train=True, batchNum=step, batchSize=1,
            split="train", optimizer=optimizer,
            batch_override=(inputs, torch.empty(1, 0)))
        assert result is not None
    # Bound declaratives use compose and global expectation, with no separate policy.
    assert not hasattr(model, 'selected_thought_choosers')
    chooser = model.symbolSpace.languageLayer.operation_layer
    assert chooser.chooser.mlp[-1].weight.norm() > 0
    assert not model.__dict__.get("_selected_thought_policy_records")
    assert not hasattr(model, '_expectation_policy_loss')
















def test_open_question_and_nested_what_spare_the_same_role():
    from Queries import QueryWorkBudget
    model, discourse, meaning = _anticipating_model()
    registry = model.grammatical_thoughts
    source, whole = meaning.role_refs[0], meaning.role_refs[2]
    from test_item6_2_thinking import pending_part
    question = pending_part(registry, source, whole)
    model.expectation_gain = 1.
    memory = model._what_memory()
    record = memory.begin_thought_episode(question, work_budget=8)
    reference = memory.thought_reference(record)
    memory.finish_thought(question)
    memory.end_what_episode()
    with model._query_boundary_scope((0,)):
        context = model._thought_grammar_context(question, row=0,
            work=QueryWorkBudget(64), continuation=None)
        outer = registry.form("ask", reference, context=context)
        direct = model._selected_thought_expectation(question, row=0, work=QueryWorkBudget(64))
        nested = model._selected_thought_expectation(outer, row=0, work=QueryWorkBudget(64))
    torch.testing.assert_close(direct[-4:-1], nested[-4:-1])
    width = question.roles.shape[-1]
    assert direct[-4:-1].tolist() == [1., 0., 0.]
    torch.testing.assert_close(direct[:3*width], question.roles.flatten())
    assert direct[-1] == 0  # no sentence estimate




@pytest.mark.parametrize("budget", [1, 64])
def test_nested_object_mask_reads_a_later_thought_on_the_shared_budget(budget):
    from QueryWork import QueryWorkBudget
    model, discourse, meaning = _anticipating_model()
    registry = model.grammatical_thoughts
    from test_item6_2_thinking import pending_part
    question = pending_part(registry, meaning.role_refs[0], meaning.role_refs[2])
    memory = model._what_memory()
    memory.begin_thought_episode(question, work_budget=8)
    memory.commit_thought(question, operation="part")
    memory.finish_thought(question)
    memory.end_what_episode()
    with model._query_boundary_scope((0,)):
        context = model._thought_grammar_context(question, row=0,
            work=QueryWorkBudget(64), continuation=None)
        outer = registry.form("ask", memory.thought_reference(memory.thought_history()[1]), context=context)
        meter = QueryWorkBudget(budget)
        nested = model._selected_thought_expectation(outer, row=0, work=meter)
        if budget == 64:
            direct = model._selected_thought_expectation(question, row=0,
                work=QueryWorkBudget(64))
            torch.testing.assert_close(nested[-4:-1], direct[-4:-1])
            assert meter.spent == 2
        else:
            assert meter.remaining == 0
            assert nested[-4:-1].tolist() == [0., 0., 0.]




def test_previous_chooser_checkpoint_preserves_logits_with_zero_new_columns():
    from Models import BasicModel
    old = _retired_thought_chooser(32, hidden=16)
    prefix = 'selected_thought_choosers.8.'
    state = {prefix+name: value.clone() for name,value in old.state_dict().items()}
    expected = set(state)
    restored = BasicModel()
    assert restored._materialize_answer_path_from_checkpoint(state) == 0
    assert not state and restored._pending_thought_policy_reset == expected
    assert not hasattr(restored,'selected_thought_choosers')


def test_native_nonzero_composition_is_bit_identical_at_every_stance(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    import ModelAttention
    snapshots = []
    # Compare the same fresh initialization across the four conditions.
    for enabled, staged, gain in ((True, False, 1.), (True, True, 0.), (True, True, 1.), (False, False, 1.)):
        with torch.random.fork_rng(devices=[]):
            model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets="8", batch_size=1,
                training_overrides={"reconstructInLoop": False, "sentenceExpectation": enabled},
                architecture_overrides={"attentionBudget": 32})
            model.eval()
            model._tensor_peer_while_eager = True
            model._chart_compose_per_word = lambda: None
            from reading_fixtures import read_in_source_order
            read_in_source_order(model, monkeypatch)
            with torch.no_grad():
                # A nonzero readout makes the snapshot sensitive to content;
                # the zero-init cursor bootstrap alone could hide leaked inputs.
                model.answer_attention.consume_gate.fill_(.25)
                model.expectation_gain = gain
                # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
                from nomination_fixtures import nominated_sentences; nominated_sentences(model, ["a bicycle has a wheel"])
                raw = model.inputSpace.prepInput(["a bicycle has a wheel"])
                if staged:
                    discourse = model.symbolSpace.expectation
                    admit(discourse, torch.ones(3, discourse.concept_dim))
                    assert discourse.situation_references()
                cs = model.conceptualSpace
                # Seed ordinary intent through its owner so the priority surface
                # is live and nonuniform; use the real staged percepts for scope.
                cs.prime_desire(torch.tensor([0, 1]), valence=1.)
                before_priority = model._assemble_relevance_priority(cs, 0, None, None).clone()
                spans = []
                stage = ModelAttention.stage_input
                def collect_spans(current):
                    stage(current)
                    spans.append(current._attention_spans.clone())
                with monkeypatch.context() as capture:
                    capture.setattr(ModelAttention, 'stage_input', collect_spans)
                    model.understand(raw)
                before_scope = spans[0]
                # Inspect the numerical kernel directly; no completed row stores
                # the operation journal. This is a caller-owned comparison only.
                trace = model._reconstruction_stack()
                captured = (model._tensor_final_end_slots.detach().clone(), trace._choice_rule_ids.detach().clone(),
                            trace._choice_arities.detach().clone(), trace._choice_mask.detach().clone(),
                            model._tensor_pushed_ideas.detach().clone())
                priority = model._assemble_relevance_priority(cs, 0, None, None)
                scope = model._attention_spans
                assert priority.abs().sum() > 0 and priority.max() > priority.min()
                assert scope.reshape(-1).tolist() == [0, len('a bicycle has a wheel')]
            snapshots.append(captured +
                (model.conceptualSpace.similarity_codebook.W.clone(),
                 model.inputSpace._ar_embedded_N.detach().clone(),
                 before_priority, before_scope, priority.clone(), scope.clone()))
            assert captured[-1].abs().sum() > 0
            model.End()
    for snapshot in snapshots[1:]:
        torch.testing.assert_close(snapshot, snapshots[0], rtol=0, atol=0)


@pytest.mark.parametrize('gain', [0., .5, 1.])
def test_gain_preserves_evidence_identity_and_exempts_the_open_role(gain):
    from Expectation import gain_field
    observed = torch.tensor([[1., 0.], [.3, .7], [0., 1.]])
    exempt = torch.tensor([0., 1., 0.])
    result = gain_field(observed, observed, strength=gain, exempt=exempt)
    torch.testing.assert_close(result.content[0], (1.-gain)*observed[0])
    torch.testing.assert_close(result.content[1], observed[1])
    torch.testing.assert_close(result.expected, observed)
    assert not result.omission.any()


def test_omission_is_residual_only_and_content_has_no_predictor_credit():
    from Expectation import gain_field
    observed = torch.zeros(3, 2)
    expected = torch.ones(3, 2, requires_grad=True)
    result = gain_field(observed, expected, strength=1.)
    assert not result.content.any() and not result.content.requires_grad
    torch.testing.assert_close(result.omission, expected)






def test_retired_expectation_surfaces_are_absent():
    import Meaning, Layers
    for name in ('negative_image', 'closing_gain', 'expectation_surprise'):
        assert not hasattr(Meaning, name)
    for name in ('BracketExpectation', 'SentenceExpectation'):
        assert not hasattr(Layers, name)
    model = layer()
    for name in ('set_inter_contrastive', 'consume_inter_contrastive_loss', 'stage_prediction',
                 'clear_staged_prediction', 'consume_expectation_policy_outcomes'):
        assert not hasattr(model, name)
    with pytest.raises(TypeError):
        Layers.SymbolExpectation(4, 4, 4, p=1)
    with pytest.raises(TypeError):
        Layers.SymbolExpectation(4, 4, 4, expectation_scope='root')


def _retired_thought_chooser(context_dim, hidden=16):
    """The parameters a checkpoint of the retired thought chooser held:
    one hidden block over the context and two action flags."""
    module = torch.nn.Module()
    module.mlp = torch.nn.Sequential(torch.nn.Linear(context_dim + 2, hidden),
                                     torch.nn.GELU(), torch.nn.Linear(hidden, 1))
    return module
