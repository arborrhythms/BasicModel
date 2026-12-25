"""Predict the observed partner field of an admitted word or intensity."""
import pytest
import torch

from ModelAttention import stage_symbol_bank
from SymbolField import opening_symbol_reading, opening_transition_loss
from reading_fixtures import use_eager_reading
from test_item16_naming import naming_model
from test_item16_scene_field import known, present


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_word_and_intensity_predict_their_partners_observed_fields(tmp_path, monkeypatch, sigma_pi):
    import test_compiled_word_chunk as built
    tiny = built._tiny_canonical_model

    def predictors(*args, **kwargs):
        kwargs['architecture_overrides'] = dict(kwargs.get('architecture_overrides') or {},
                                                sigmaPiPredictors=sigma_pi)
        return tiny(*args, **kwargs)
    monkeypatch.setattr(built, '_tiny_canonical_model', predictors)
    model = naming_model(tmp_path, monkeypatch)
    use_eager_reading(monkeypatch)
    cases = [dict(text='two', scene=None), dict(text='', scene=[[3, 2, 0, 50]]),
             dict(text='five', scene=None), dict(text='', scene=[[3, 2, 0, 125]])]
    owner = model._concept_owner()

    def presentations():
        previous, arrivals = [], []
        for first, second in ((0, 1), (1, 0), (2, 3), (3, 2)):
            # Each observed transition starts a fresh stream. The closing
            # state of an unrelated pair must not prime its first cue.
            model.dispatch_per_row_reset([True])
            present(model, [cases[first]], train=False)
            previous.append(opening_symbol_reading(owner, owner._concept_delay_opening).clone())
            present(model, [cases[second]], train=False)
            arrivals.append(opening_symbol_reading(owner, owner._concept_delay_opening).clone())
        return torch.cat(previous, 1), torch.cat(arrivals, 1)

    try:
        for case in cases:
            known(model, [case])
        train_before, train_after = presentations()
        cue, observed = presentations()
        predictor = model.symbolSpace.expectation
        stage_symbol_bank(model, predictor)
        active = torch.ones(train_before.shape[1], dtype=torch.bool, device=train_before.device)
        assert predictor.word_predictor.use_sigma_pi is sigma_pi
        # A linear predictor is an optimizer's: the model holds its own
        # parameters without gradients (4011121613), so the test's optimizer
        # opens them. A Sigma/Pi one is taught by local proposals, as sleep's
        # rehearsal teaches it (``SymbolField.replay_transitions``).
        from LocalLearning import LocalTrainingStep
        session = getattr(predictor.word_predictor, '_local_session', None)
        optimizer = None if sigma_pi else torch.optim.Adam(
            predictor.requires_grad_(True).parameters(), lr=.015)
        predictor.train()
        # Replay only the two observed fields. No labels or referents enter the objective.
        # Rare native readings can have less than .02 total activation
        # across the entire bank. Replay until the training predictions
        # distinguish every partner before testing the fresh observations.
        seats = predictor._bank_addresses
        training = train_after[seats].transpose(0, 1)
        self_pair = torch.eye(len(cases), device=training.device, dtype=torch.bool)
        for step in range(8192):
            if sigma_pi:
                with torch.no_grad():
                    local = LocalTrainingStep(.015)
                    predictor.sequence_logits(train_before[seats].transpose(0, 1),
                                              credit=(training, local.expectation, active))
                    local.publish_offline(session)
            else:
                loss, live = opening_transition_loss(predictor, train_before, train_after, active)
                optimizer.zero_grad()
                loss[live].mean().backward()
                optimizer.step()
            if (step + 1) % 128 == 0:
                with torch.no_grad():
                    fitted = predictor.predict_sequence(train_before[seats].transpose(0, 1), 1)[:, 0]
                    errors = torch.cdist(fitted.flatten(1), training.flatten(1))
                    if bool((errors.diagonal() < errors.masked_fill(self_pair, torch.inf).amin(1)).all()):
                        break
        with torch.no_grad():
            forecast = predictor.predict_sequence(cue[seats].transpose(0, 1), 1)[:, 0]
            candidates = observed[seats].transpose(0, 1)
            distance = torch.cdist(forecast.flatten(1), candidates.flatten(1))
        for i in range(len(cases)):
            alternatives = torch.arange(len(cases), device=distance.device) != i
            assert distance[i, i] < distance[i, alternatives].min()
    finally:
        model.End()


def test_opening_read_uses_covered_symbol_and_preserves_concept_delay():
    from test_item17_symbols import _small_space
    space, store, ids, seats = _small_space()
    _, cats, dogs, _, _ = seats
    opening = torch.zeros(space.nVectors, 2, 2)
    opening[cats] = torch.tensor([[.8, .1], [.6, .4]])
    opening[dogs] = torch.tensor([[.5, .2], [0., .7]])
    original = opening.clone()
    torch.testing.assert_close(opening_symbol_reading(space, opening)[cats], opening[cats])
    store.symbol_table.admit(cats, ids[2], 1., lanes=(1, 0))
    reading = opening_symbol_reading(space, opening)
    torch.testing.assert_close(reading[cats], torch.tensor([[.16, .05], [.42, 0.]]))
    torch.testing.assert_close(reading[dogs], opening[dogs])
    torch.testing.assert_close(opening, original)


def test_covered_symbols_can_hide_distinct_preceding_concept_states():
    from test_item17_symbols import _small_space

    space, store, ids, seats = _small_space()
    _, cats, dogs, _, _ = seats
    store.symbol_table.admit(cats, ids[2], 1.)
    store.symbol_table.admit(dogs, ids[1], 1.)
    first = torch.zeros(space.nVectors, 1, 2)
    first[cats, 0], first[dogs, 0] = torch.tensor([.25, .75]), torch.tensor([.5, .5])
    second = first.clone()
    second[cats], second[dogs] = first[dogs], first[cats]
    assert not torch.equal(first, second)
    torch.testing.assert_close(opening_symbol_reading(space, first),
                               opening_symbol_reading(space, second), rtol=0, atol=0)
