"""The forecast at a look depends on observations outside its extent."""
from dataclasses import replace
import pytest
import torch


def test_inside_changes_the_read_but_not_the_forecast(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    model = lesson(tmp_path, monkeypatch)
    try:
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ['alpha gamma'])
        read(model, 'alpha gamma')
        recorded = model._sentence_look_fields[0]
        assert all('surprise' in entry for entry in recorded)
        from LookForecast import LookForecast
        owner = model._concept_owner()
        opened = recorded[0]['field']
        readings = opened.evidence.shape[2]
        extent = torch.zeros(1, readings, dtype=torch.bool)
        extent[0, 0] = True
        changed = replace(opened, evidence=torch.where(extent[None, ..., None],
                                                       1 - opened.evidence, opened.evidence))
        shared = owner._expected_knowing.clone()
        first = LookForecast(owner, opened, opened.where)
        second = LookForecast(owner, changed, opened.where)
        torch.testing.assert_close(first.forecast(extent), second.forecast(extent), rtol=0, atol=0)
        actual = first.read(first._located(opened), extent)
        other = second.read(second._located(changed), extent)
        assert not torch.equal(actual, other)
        torch.testing.assert_close(owner._expected_knowing, shared, rtol=0, atol=0)
        assert first.latest.shape == (1, 2)
        # A look's surprise replaces the latest; a stream with no look keeps it.
        replacement = first.observe(opened, extent, torch.ones_like(first.forecast(extent)))
        torch.testing.assert_close(first.latest, replacement)
        before = first.latest.clone()
        first.observe(opened, torch.zeros_like(extent), first.forecast(extent))
        torch.testing.assert_close(first.latest, before)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_excess_and_omission_keep_independent_lanes_and_magnitudes():
    from LookForecast import LookForecast
    look = torch.tensor([[True]])
    read = torch.tensor([[[.5, 0.], [0., .375]]])
    torch.testing.assert_close(LookForecast.surprise(read, read, look), torch.zeros(1, 2))
    silent = torch.zeros_like(read)
    torch.testing.assert_close(LookForecast.surprise(read, silent, look), torch.tensor([[.875, 0.]]))
    torch.testing.assert_close(LookForecast.surprise(silent, read, look), torch.tensor([[0., .875]]))
    forecast = torch.tensor([[[.25, .5], [0., .125]]])
    torch.testing.assert_close(LookForecast.surprise(read, forecast, look), torch.tensor([[.5, .5]]))


def test_glance_predicts_each_stream_in_one_batch(tmp_path, monkeypatch):
    from LookForecast import LookForecast
    from test_item18_expect import lesson, read

    model = lesson(tmp_path, monkeypatch)
    try:
        read(model, 'alpha gamma')
        owner = model._concept_owner()
        field = model._sentence_open_fields[0]
        spans = torch.cat((field.where, torch.zeros_like(field.where[:, :1])), 1)
        batches = []
        original = owner.concept_expectation.forecast_concepts

        def observe_call(keys, activation, **kwargs):
            batches.append(activation.shape[0])
            return original(keys, activation, **kwargs)

        monkeypatch.setattr(owner.concept_expectation, 'forecast_concepts', observe_call)
        forecast = LookForecast(owner, field, spans)
        assert batches == [1]
        assert forecast.latest.shape == (1, 2)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_percept_and_concept_targets_cover_the_same_place(tmp_path, monkeypatch):
    from LookForecast import LookForecast
    from PerceptField import PerceptField
    from test_item18_expect import lesson, read
    import ConceptSpread

    model = lesson(tmp_path, monkeypatch)
    try:
        # Only the Sigma/Pi predictor has a local learner.
        assert model._concept_owner().concept_expectation.predictor.use_sigma_pi
        # Reading creates no words (b6ee83f84e), and a concept with no
        # definition has an empty code, which no predictor learns from.
        from test_item17_places import nominate
        nominate(model, ('alpha', 'gamma'))
        read(model, 'alpha gamma')
        owner = model._concept_owner()
        opened = model._sentence_open_fields[0]
        places = torch.tensor([[[0, 1], [1, 2]]])
        field = replace(opened, where=places, when=places,
                        evidence=opened.evidence[:, :, :1].expand(-1, -1, 2, -1))
        forecast = LookForecast(owner, field, places)
        extent = torch.tensor([[True, False]])
        values = torch.tensor([[[[.375, .25], [1., .875]]]])
        percept = PerceptField((('bp', 0),), values, values, places, places, places)

        concept_targets = []
        original_loss = owner.concept_expectation.loss_concepts

        def capture_loss(keys, activation, target, **kwargs):
            concept_targets.append(target.clone())
            return original_loss(keys, activation, target, **kwargs)

        def forbid_flow(*args, **kwargs):
            raise AssertionError('ConceptSpread._flow should not run during LookForecast.stage_costs')

        monkeypatch.setattr(owner.concept_expectation, 'loss_concepts', capture_loss)
        monkeypatch.setattr(ConceptSpread, '_flow', forbid_flow)

        # A read stages these costs only while training, where the local
        # session takes the expectation's proposals.
        session = model.getOptimizer(lr=.003)
        session.clear()
        owner.concept_expectation.train()
        first = forecast.stage_costs(field, percept, extent)
        changed = replace(field, evidence=torch.cat((field.evidence[:, :, :1],
                                                     1 - field.evidence[:, :, 1:]), dim=2))
        elsewhere = replace(percept, values=torch.tensor([[[[.375, .25], [0., 0.]]]]))
        second = forecast.stage_costs(changed, elsewhere, extent)
        torch.testing.assert_close(concept_targets[0], concept_targets[1], rtol=0, atol=0)
        for earlier, later in zip(first, second, strict=True):
            torch.testing.assert_close(earlier, later, rtol=0, atol=0)
        # The concept cost reaches the expectation's learners: the session
        # holds an expectation proposal for the predictor's own weights.
        held = {id(p) for p in owner.concept_expectation.parameters()}
        credit = {id(p): float(group['E'].norm()) for p, group in session.changes.items()
                  if id(p) in held and 'E' in group}
        assert any(0 < value < float('inf') for value in credit.values()), credit
    finally:
        model.End()
        model.symbolSpace.soft_reset()
