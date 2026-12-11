"""Hard-path provenance and the exploration runtime transaction."""
from types import SimpleNamespace

import pytest
import torch

from Models import BasicModel


def test_incomplete_forest_keeps_its_slots_for_reconstruction():
    buffer = torch.tensor([[[2., 3.], [5., 7.], [0., 0.]]])
    from chunk_fixtures import from_stack
    state = from_stack(buffer, torch.tensor([2]), torch.zeros(1, 3, dtype=torch.long),
        torch.zeros(1, 3, dtype=torch.long), torch.full((1, 3), -1, dtype=torch.long),
        torch.ones(1, 3))
    model = SimpleNamespace(conceptualSpace=SimpleNamespace(
        stm=SimpleNamespace(_buffer=buffer, state=state)))
    slots, depth = BasicModel._final_end_state(model, buffer[:, 1], torch.tensor([-2]))
    torch.testing.assert_close(slots, buffer)
    assert depth.tolist() == [-1]  # still ineligible for memory


def test_parallel_completion_guards_memory_without_serial_depths():
    model = SimpleNamespace(word_brackets=False, symbolSpace=SimpleNamespace(languageLayer=SimpleNamespace(
        _last_derivation={'complete': torch.tensor([True, False])})))
    assert BasicModel._compose_completed_rows(model).tolist() == [True, False]
    # A previous serial sentence has a different batch width. Parallel
    # context must use its own completion mask, not the stale serial depth.
    model._stm_post_depth = torch.tensor([-2])
    assert BasicModel._compose_completed_rows(model).tolist() == [True, False]
    model.word_brackets = True
    model._stm_post_depth = torch.tensor([-2, 1])
    assert BasicModel._compose_completed_rows(model).tolist() == [False, True]
