"""The sentence's path and the optimizer share one answer reader."""
import pytest


@pytest.mark.usefixtures('taught_models')
def test_sentence_advantage_and_optimizer_use_the_same_reader(monkeypatch):
    from test_supplied_answer_training import test_real_supplied_paths_cost_before_updates_and_reach_understanding
    test_real_supplied_paths_cost_before_updates_and_reach_understanding(monkeypatch)
