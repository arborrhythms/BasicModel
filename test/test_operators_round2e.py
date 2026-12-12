"""Whole paths share one answer reader, exposed to the trial kept in each stream."""
import pytest
import torch


def test_answer_exposure_requires_its_departure_draw():
    import pytest
    from SentenceCredit import reader_weights
    with pytest.raises(ValueError, match='departure draw'):
        reader_weights(torch.zeros(1, 2, 3), torch.ones(1, dtype=torch.bool), None)


@pytest.mark.usefixtures('taught_models')
def test_sentence_advantage_and_optimizer_use_the_same_reader(monkeypatch):
    from test_supplied_answer_training import test_real_supplied_paths_cost_before_updates_and_reach_understanding
    test_real_supplied_paths_cost_before_updates_and_reach_understanding(monkeypatch)
