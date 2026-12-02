"""Persistence, credit and invalid-history boundaries for the existing owner."""

from dataclasses import replace
from types import MappingProxyType

import pytest
import torch

from Layers import WhatInteractionMemory
from Meaning import ConceptualMeaning
from Models import BaseModel
from Queries import ThoughtResult


def _meaning(value=1, *, width=8):
    return ConceptualMeaning(
        torch.ones(3, width) * value,
        torch.ones(3, dtype=torch.bool), sentence_kind="relation",

    )


def _memory():
    memory = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    memory.begin_thought_episode(_meaning(), work_budget=12)
    memory.descend_thought(_meaning(2))
    return memory


def _model(memory):
    model = BaseModel()
    model.name = "LevelledHistoryCheckpoint"
    model.spaces = []
    model.conceptualSpaces = []
    model.wholeSpace = None
    model.symbolSpace = torch.nn.Module()
    model.symbolSpace.what_memory = memory
    return model


def test_integrated_checkpoint_retains_the_one_memory_owner_and_active_history(tmp_path):
    source = _model(_memory())
    path = tmp_path / "thoughts.ckpt"
    source.save_weights(path)
    memory = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    target = _model(memory)
    assert target.load_weights(path)
    assert target.symbolSpace.what_memory is memory
    state = memory.thought_state()
    assert state is not None and state.level == 1 and state.work_spent == 1
    assert __import__("ThoughtReferences").has_open_slots(memory.thought_history()[0].meaning)
    assert memory.thought_state(b=1) is None


def test_integrated_checkpoint_restores_a_typed_checked_result(tmp_path):
    """Thought-result evidence is portable without restoring a reader graph."""
    memory = WhatInteractionMemory(batch=1, capacity=32, detach_mode="episode")
    request = _meaning()
    result = ThoughtResult(
        semantic_id="part", domain="conceptual-taxonomy",
        result_kind="truth", evidence_kind="taxonomy",
        request=request.detached(), evidence=MappingProxyType({
            "support_true": 1.0,
            "support_false": 0.0,
            "incomplete": (),
        }))
    memory.begin_thought_episode(request, work_budget=4)
    memory.commit_thought(
        request, operation="part", result=result,
        support_true=1.0, evidence_kind="taxonomy")
    memory.finish_thought(
        request, result=result, support_true=1.0,
        evidence_kind="taxonomy")
    memory.end_what_episode()

    source = _model(memory)
    path = tmp_path / "typed-thought.ckpt"
    source.save_weights(path)
    restored_memory = WhatInteractionMemory(
        batch=1, capacity=32, detach_mode="episode")
    target = _model(restored_memory)
    assert target.load_weights(path)
    replayed = next(
        record for record in restored_memory.thought_history()
        if record.kind == "thought" and record.operation == "part")
    assert replayed.result is not None
    assert replayed.result.semantic_id == "part"
    assert replayed.result.evidence["support_true"] == 1.0
    assert not replayed.result.request.roles.requires_grad


def test_typed_result_checkpoint_rehydrates_nested_meaning_evidence(tmp_path):
    """A retained set result keeps complete typed record meaning on restore."""
    memory = WhatInteractionMemory(batch=1, capacity=32, detach_mode="episode")
    request = _meaning()
    nested_roles = torch.randn(3, 8, requires_grad=True)
    nested = ConceptualMeaning(
        nested_roles, torch.tensor([True, True, False]),
         polarity=False,
        bindings={"source": "catalogue"}, scope={"document": "d1"})
    result = ThoughtResult(
        semantic_id="lookup", domain="ltm-lookup", result_kind="set",
        evidence_kind="retrieval", request=request.detached(),
        evidence=MappingProxyType({
            "value": ({"meaning": nested, "reference": ("ltm", "occ-1")},),
            "incomplete": (),
        }))
    memory.begin_thought_episode(request, work_budget=4)
    memory.commit_thought(
        request, operation="lookup", result=result,
        evidence_kind="retrieval")
    memory.finish_thought(
        request, result=result, evidence_kind="retrieval")
    memory.end_what_episode()
    assert memory.thought_extras()["version"] == 7

    source = _model(memory)
    path = tmp_path / "nested-result.ckpt"
    source.save_weights(path)
    restored_memory = WhatInteractionMemory(
        batch=1, capacity=32, detach_mode="episode")
    target = _model(restored_memory)
    assert target.load_weights(path)
    replayed = next(
        record for record in restored_memory.thought_history()
        if record.kind == "thought" and record.operation == "lookup")
    restored = replayed.result.value[0]["meaning"]
    assert isinstance(restored, ConceptualMeaning)
    assert "mode" not in restored.metadata() and restored.polarity is False
    assert restored.bindings == nested.bindings and restored.scope == nested.scope
    assert not restored.roles.requires_grad
    torch.testing.assert_close(restored.roles, nested.roles.detach())


def test_v1_thought_history_checkpoint_is_rejected_before_reading_its_rows():
    """Older history has no typed result and restores as the same history."""
    source = _memory()
    legacy = source.thought_extras()
    legacy["version"] = 1
    legacy["namespace"] = "0123456789abcdef0123456789abcdef"
    for row in legacy["rows"]:
        for record in row:
            record.pop("address", None)
    for row in legacy["rows"]:
        for record in row:
            if "legacy" not in record:
                record.pop("result")
    target = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    with pytest.raises(ValueError, match="checkpoint"):
        target.load_thought_extras(legacy)
    assert target.thought_state() is None


def test_v2_thought_history_checkpoint_is_rejected_even_with_a_typed_result():
    """The v3 nested-evidence tag does not invalidate ordinary v2 results."""
    memory = WhatInteractionMemory(batch=1, capacity=16, detach_mode="episode")
    request = _meaning()
    result = ThoughtResult(
        semantic_id="part", domain="conceptual-taxonomy",
        result_kind="truth", evidence_kind="taxonomy",
        request=request.detached(), evidence=MappingProxyType({
            "support_true": 1.0,
            "support_false": 0.0,
            "incomplete": (),
        }))
    memory.begin_thought_episode(request, work_budget=4)
    memory.commit_thought(
        request, operation="part", result=result,
        support_true=1.0, evidence_kind="taxonomy")
    memory.finish_thought(
        request, result=result, support_true=1.0,
        evidence_kind="taxonomy")
    memory.end_what_episode()
    legacy = memory.thought_extras()
    assert legacy["version"] == 7
    legacy["version"] = 2
    legacy["namespace"] = "0123456789abcdef0123456789abcdef"
    for row in legacy["rows"]:
        for record in row:
            record.pop("address", None)

    restored = WhatInteractionMemory(batch=1, capacity=16, detach_mode="episode")
    with pytest.raises(ValueError, match="checkpoint"):
        restored.load_thought_extras(legacy)
    assert restored.thought_state() is None


def test_restored_active_episode_keeps_new_computations_live_until_optimizer_boundary():
    source = _memory()
    memory = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    memory.load_thought_extras(source.thought_extras())
    assert not memory.thought_state().contexts[-1].meaning.roles.requires_grad
    roles = torch.randn(3, 8, requires_grad=True)
    value = ConceptualMeaning(roles, torch.ones(3, dtype=torch.bool), sentence_kind="relation")
    memory.commit_thought(value, operation="refine")
    assert memory.thought_history()[-1].meaning.roles.requires_grad
    memory.return_thought(value)
    memory.finish_thought(value)
    memory.thought_history()[-1].meaning.roles.square().sum().backward()
    assert roles.grad is not None and roles.grad.abs().sum() > 0


def test_credit_boundary_cannot_detach_an_unfinished_thought_episode():
    memory = _memory()
    with pytest.raises(RuntimeError, match="unfinished|finish|active"):
        memory.end_what_episode()
    assert memory.in_episode() and memory.thought_state().level == 1


def test_nested_meaning_cannot_silently_change_concept_width():
    memory = _memory()
    before = memory.thought_history()
    with pytest.raises(ValueError, match="width"):
        memory.descend_thought(_meaning(width=4))
    assert memory.thought_history() == before


def _returned_memory():
    """Row 0 mid-episode: descended, a result returned, descended again.
    Row 1 finished after a budget cutoff and its bounded drain."""
    memory = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    memory.begin_thought_episode(_meaning(), work_budget=12)
    memory.descend_thought(_meaning(2))
    memory.commit_thought(_meaning(3), operation="refine")
    memory.return_thought(_meaning(4), support_true=0.5)
    memory.descend_thought(_meaning(5))
    memory.begin_thought_episode(_meaning(6), b=1, work_budget=2)
    memory.descend_thought(_meaning(7), b=1)
    memory.commit_thought(_meaning(8), b=1, operation="refine")
    memory.return_thought(_meaning(9), b=1)
    memory.finish_thought(_meaning(10), b=1)
    memory.end_what_episode(b=1)
    return memory


def _held(memory, b):
    return memory._thought_held[b]


@pytest.mark.parametrize("corruption", [
    "duplicate_id", "bad_namespace", "result_outside_row", "result_not_return",
    "meaning_outside_row", "spent_as_text", "episode_not_begin", "previous_moved",
    "missing_held"])
def test_malformed_history_load_is_atomic(corruption):
    source = _returned_memory()
    saved = source.thought_extras()
    held = saved["held"][0]["state"]
    if corruption == "duplicate_id":
        saved["rows"][0][1]["id"] = saved["rows"][0][0]["id"]
    elif corruption == "bad_namespace":
        saved["namespace"] = "z" * 32
    elif corruption == "result_outside_row":
        held["contexts"][0]["results"] = [saved["rows"][1][0]["id"]]
    elif corruption == "result_not_return":
        held["contexts"][0]["results"] = [saved["rows"][0][0]["id"]]
    elif corruption == "meaning_outside_row":
        held["contexts"][-1]["meaning"] = {"record": saved["rows"][1][0]["id"]}
    elif corruption == "spent_as_text":
        held["work_spent"] = str(held["work_spent"])
    elif corruption == "episode_not_begin":
        held["episode"] = saved["rows"][0][1]["id"]
    elif corruption == "previous_moved":
        saved["held"][0]["previous"] -= 1
    else:
        saved.pop("held")
    target = _memory()
    before, held_before = target.thought_history(), list(target._thought_held)
    with pytest.raises(ValueError):
        target.load_thought_extras(saved)
    assert target.thought_history() == before
    assert all(a is b for a, b in zip(target._thought_held, held_before))
    assert target.in_episode() and target.batch == 2


def test_version_6_thought_history_is_refused():
    saved = _returned_memory().thought_extras()
    saved["version"] = 6
    saved.pop("held")
    target = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    with pytest.raises(ValueError, match="checkpoint"):
        target.load_thought_extras(saved)
    assert target.thought_state() is None and not target.in_episode()


def _same_meaning(left, right):
    assert left.metadata() == right.metadata()
    assert torch.equal(left.roles.detach(), right.roles.detach())
    assert torch.equal(left.role_mask, right.role_mask)


def _same_record(left, right):
    for name in ("id", "episode", "kind", "level", "operation", "cost", "budget",
                 "pressure", "forced", "support_true", "support_false",
                 "evidence_kind", "reason", "address"):
        assert getattr(left, name) == getattr(right, name), name
    assert left.semantic_delta == pytest.approx(right.semantic_delta, abs=0)
    assert (left.meaning is None) == (right.meaning is None)
    if left.meaning is not None:
        _same_meaning(left.meaning, right.meaning)


def _same_progress(left, right):
    assert (left.previous, dict(left.implicit)) == (right.previous, dict(right.implicit))
    a, b = left.state, right.state
    for name in ("episode", "work_budget", "work_spent", "pressure", "finished",
                 "cutoff_depth", "drain_count", "focus_when", "level"):
        assert getattr(a, name) == getattr(b, name), name
    assert len(a.contexts) == len(b.contexts)
    for old, new in zip(a.contexts, b.contexts):
        _same_meaning(old.initial, new.initial)
        _same_meaning(old.meaning, new.meaning)
        assert len(old.results) == len(new.results)
        for x, y in zip(old.results, new.results):
            _same_record(x, y)


def test_a_held_meaning_no_record_holds_is_saved_by_value():
    source = _returned_memory()
    saved = source.thought_extras()
    assert saved["held"][0]["state"]["contexts"][-1]["meaning"] == {
        "record": saved["rows"][0][-1]["id"]}
    saved["held"][0]["state"]["contexts"][-1]["meaning"] = {
        "meaning": saved["rows"][0][-1]["meaning"]}
    target = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    target.load_thought_extras(saved)
    restored = target.thought_state().contexts[-1].meaning
    assert restored is not target.thought_history()[-1].meaning
    _same_progress(_held(source, 0), _held(target, 0))


def test_saved_progress_restores_the_held_state_and_the_next_step():
    source = _returned_memory()
    target = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    target.load_thought_extras(source.thought_extras())
    for b in (0, 1):
        _same_progress(_held(source, b), _held(target, b))
    state = target.thought_state()
    assert state.level == 1 and len(state.contexts[0].results) == 1
    # The restored contexts read the loaded records, not copies of them.
    history = target.thought_history()
    assert state.contexts[0].results[0] is history[3]
    assert state.contexts[-1].meaning is history[4].meaning
    assert state.contexts[0].initial is history[0].meaning
    finished = target.thought_state(b=1)
    assert finished.finished and finished.cutoff_depth == 1 and finished.drain_count == 2
    assert target.in_episode(b=0) and not target.in_episode(b=1)
    # Mid-episode row: the same next steps give the same records and state.
    for memory in (source, target):
        memory.commit_thought(_meaning(11), operation="refine")
        memory.return_thought(_meaning(12))
        memory.finish_thought(_meaning(13))
    for left, right in zip(source.thought_history()[-3:], target.thought_history()[-3:]):
        _same_record(left, right)
    _same_progress(_held(source, 0), _held(target, 0))
    # Finished row: no further thought is accepted on either.
    for memory in (source, target):
        with pytest.raises(RuntimeError, match="absent or finished"):
            memory.commit_thought(_meaning(14), b=1, operation="refine")
        with pytest.raises(RuntimeError, match="absent or finished"):
            memory.finish_thought(_meaning(14), b=1)
    _same_progress(_held(source, 1), _held(target, 1))


def test_occurrence_reads_are_row_local_and_keep_live_payloads():
    memory = _memory()
    occurrence = memory.thought_reference(memory.thought_history()[0])
    with pytest.raises(ValueError, match="row|unavailable"):
        memory.resolve_thought(occurrence, b=1)
    with pytest.raises(ValueError, match="limit|unavailable"):
        memory.resolve_thought(occurrence, max_records=0)
    value, cost = memory.resolve_thought(occurrence, max_records=1)
    assert cost == 1
    torch.testing.assert_close(value.roles, memory.thought_history()[0].meaning.roles)


def test_trim_cannot_remove_an_occurrence_referenced_by_the_active_root():
    memory = WhatInteractionMemory(capacity=7)
    memory.begin_thought_episode(_meaning(), work_budget=3)
    result = memory.finish_thought(replace(_meaning(2)))
    reference = memory.thought_reference(result)
    memory.end_what_episode()
    root = replace(_meaning(3), role_refs=(reference, None, None))
    memory.begin_thought_episode(root, work_budget=20)
    memory.commit_thought(_meaning(4), operation="refine")
    memory.commit_thought(_meaning(5), operation="refine")
    with pytest.raises(OverflowError, match="referenced|capacity"):
        memory.commit_thought(_meaning(6), operation="refine")
    value, _ = memory.resolve_thought(reference)
    torch.testing.assert_close(value.roles, result.meaning.roles)
