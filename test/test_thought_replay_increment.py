"""The memory holds each row's thinking and advances it by each record it
stores: after every step the held state is the state a fold over the whole
history gives (item 1.75)."""
import pytest
import torch
from Layers import WhatInteractionMemory
import Thoughts
from Meaning import ConceptualMeaning
from test_levelled_thought_history import _meaning
from thought_fold import fold


def _steps(memory):
    return (lambda: memory.begin_thought_episode(_meaning(scope={"place": "root"}), work_budget=20),
            lambda: memory.descend_thought(_meaning(1, scope={"place": "child"})),
            lambda: memory.commit_thought(_meaning(2), operation="refine"),
            lambda: memory.descend_thought(_meaning(3)),
            lambda: memory.return_thought(_meaning(4, question=False), support_true=.6, support_false=.2),
            lambda: memory.return_thought(_meaning(5, question=False), support_true=.4),
            lambda: memory.commit_thought(_meaning(6), operation="question"),
            lambda: memory.finish_thought(_meaning(7, question=False), support_true=0, support_false=0))


def test_each_step_of_a_history_holds_the_state_of_a_fold_from_the_start():
    memory = WhatInteractionMemory(capacity=64)
    for step in _steps(memory):
        step()
        assert memory.thought_state() == fold(memory.thought_history())
    assert memory.thought_state().finished


def test_a_bad_record_after_the_held_progress_is_still_refused():
    memory = WhatInteractionMemory(capacity=64)
    memory.begin_thought_episode(_meaning(), work_budget=8)
    memory.commit_thought(_meaning(1), operation="refine")
    history = memory.thought_history()
    held = memory._thought_held[0]
    with pytest.raises(ValueError, match="chronological"):
        Thoughts.advance(held, history[-1])
    with pytest.raises(ValueError, match="chronological"):
        fold(list(history) + [history[-1]])
    assert memory._thought_held[0] is held and memory.thought_history() == history


def test_the_held_state_follows_detaching_eviction_and_resets():
    memory = WhatInteractionMemory(batch=2, capacity=8, detach_mode="episode")
    roles = torch.randn(3, 8, requires_grad=True)
    live = ConceptualMeaning(roles, torch.ones(3, dtype=torch.bool), sentence_kind="relation")
    memory.begin_thought_episode(live, work_budget=4)
    memory.commit_thought(live, operation="refine")
    memory.finish_thought(live)
    assert memory.thought_state().contexts[0].meaning.roles.requires_grad
    memory.end_what_episode()
    # The detached records' meanings are the held state's.
    assert memory.thought_state() == fold(memory.thought_history())
    assert not memory.thought_state().contexts[0].meaning.roles.requires_grad
    # Episodes past the capacity evict whole closed prefixes.
    for _ in range(3):
        memory.begin_thought_episode(_meaning(), work_budget=4)
        memory.commit_thought(_meaning(1), operation="refine")
        memory.finish_thought(_meaning(2))
        memory.end_what_episode()
        assert memory.thought_state() == fold(memory.thought_history())
    memory.begin_thought_episode(_meaning(), b=1, work_budget=4)
    memory.reset(0)
    assert memory.thought_state(b=0) is None and fold(memory.thought_history(b=0)) is None
    assert memory.thought_state(b=1) == fold(memory.thought_history(b=1))
    memory.ensure_batch(3)
    assert all(memory.thought_state(b=b) is None for b in range(3))
