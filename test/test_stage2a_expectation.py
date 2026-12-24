"""Stage 2A tests: shared ExpectationBase and neural ConceptExpectation."""
import torch
import pytest


@pytest.mark.usefixtures('property_wholes')
def test_all_three_spaces_share_expectation_base_with_distinct_weights():
    from Expectation import ActivationPredictor, ConceptExpectation, ExpectationBase, PerceptExpectation
    from Layers import SymbolExpectation
    from test_math_chain import build_model

    pe = PerceptExpectation(8, streams=1, capacity=4)
    ce = ConceptExpectation(8, orders=3)
    se = SymbolExpectation(4, 4, 8, concept_dim=8)
    for mod in (pe, ce, se):
        assert isinstance(mod, ExpectationBase)
        assert isinstance(mod.expectation_predictor, ActivationPredictor)

    model = build_model()
    try:
        owner = model._concept_owner()
        space_expecters = (
            model.perceptualSpace.percept_expectation,
            owner.concept_expectation,
            model.symbolSpace.subspace.expectation,
        )
        for mod in space_expecters:
            assert isinstance(mod, ExpectationBase)
            assert isinstance(mod.expectation_predictor, ActivationPredictor)

        ptr_sets = [
            {p.data_ptr() for p in mod.expectation_predictor.parameters()}
            for mod in space_expecters
        ]
        assert len(ptr_sets[0] & ptr_sets[1]) == 0
        assert len(ptr_sets[1] & ptr_sets[2]) == 0
        assert len(ptr_sets[0] & ptr_sets[2]) == 0
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_only_concept_owner_owns_concept_expectation_and_checkpoint_migrates():
    from test_math_chain import build_model

    model = build_model()
    try:
        owner = model._concept_owner()
        assert model.concept_expectation is owner.concept_expectation
        for cs in model.conceptualSpaces:
            assert (cs.concept_expectation is not None) == (cs is owner)

        opt = model.getOptimizer(lr=0.003)
        # Its one learner is the local session bound to its predictor: no
        # parameter of it is under autograd or in any objective's group.
        reader = owner.concept_expectation
        assert reader.predictor._local_session is opt
        ce_ids = {id(p) for p in reader.parameters()}
        assert ce_ids and not any(p.requires_grad for p in reader.parameters())
        groups = model.objective_parameter_groups(opt)
        assert not any(ce_ids & {id(p) for p in group} for group in groups.values())

        state = model.state_dict()
        legacy = {k: v for k, v in state.items() if '.concept_expectation.' not in k}
        assert len(legacy) < len(state)
        model.load_state_dict(legacy, strict=True)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_concept_expectation_learns_partners_and_compiles_with_parity():
    from Expectation import ConceptExpectation

    torch.manual_seed(0)
    D, M = 16, 6
    ce = ConceptExpectation(D, hidden=32, orders=3)
    keys = torch.eye(D)[:M]
    orders = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)

    # Pair (0 -> 1) and (2 -> 3) in outside vs target activations.
    outside = torch.zeros(2, M, 2)
    outside[0, 0, 0] = 1.0
    outside[1, 2, 0] = 1.0
    target = torch.zeros(2, M, 2)
    target[0, 1, 0] = 1.0
    target[1, 3, 0] = 1.0

    opt = torch.optim.Adam(ce.parameters(), lr=0.03)
    initial_loss = float(ce.loss_concepts(keys, outside, target, key_orders=orders).mean().detach())
    for _ in range(80):
        opt.zero_grad()
        loss = ce.loss_concepts(keys, outside, target, key_orders=orders).mean()
        loss.backward()
        opt.step()
    final_loss = float(ce.loss_concepts(keys, outside, target, key_orders=orders).mean().detach())
    assert final_loss < initial_loss * 0.25

    with torch.no_grad():
        preds = ce.forecast_concepts(keys, outside, key_orders=orders)
        assert float(preds[0, 1, 0]) > 0.75
        assert float(preds[0, 3, 0]) < 0.25
        assert float(preds[1, 3, 0]) > 0.75
        assert float(preds[1, 1, 0]) < 0.25

        empty_out = torch.zeros(2, M, 2)
        empty_preds = ce.forecast_concepts(keys, empty_out, key_orders=orders)
        torch.testing.assert_close(empty_preds, torch.zeros_like(empty_preds))

    if hasattr(torch, 'compile'):
        def fn(k, act, tgt, ko):
            return ce.forecast_concepts(k, act, key_orders=ko), ce.loss_concepts(k, act, tgt, key_orders=ko)

        compiled = torch.compile(fn, fullgraph=True, backend='eager')
        with torch.no_grad():
            e_pred, e_loss = fn(keys, outside, target, orders)
            c_pred, c_loss = compiled(keys, outside, target, orders)
            torch.testing.assert_close(c_pred, e_pred, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(c_loss, e_loss, atol=1e-6, rtol=1e-6)


def test_look_forecast_skips_concept_spread_flow(tmp_path, monkeypatch):
    import ConceptSpread
    from LookForecast import LookForecast
    from test_item18_expect import lesson, read

    model = lesson(tmp_path, monkeypatch)
    try:
        read(model, 'alpha gamma')
        owner = model._concept_owner()
        opened = model._sentence_open_fields[0]
        forecast = LookForecast(owner, opened, opened.where)
        extent = torch.zeros(1, opened.evidence.shape[2], dtype=torch.bool)
        extent[0, 0] = True

        def forbid_flow(*args, **kwargs):
            raise AssertionError('ConceptSpread._flow must not be invoked when ConceptExpectation is active')

        monkeypatch.setattr(ConceptSpread, '_flow', forbid_flow)
        pred = forecast.forecast(extent)
        concepts, percepts = forecast.stage_costs(opened, None, extent)
        assert pred.shape == (1, forecast.width, 2)
        assert concepts.shape == (1,)
        assert float(percepts[0]) == 0.0
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_forecast_context_preserves_weak_readings_beside_strong_shared_cues():
    from LookForecast import LookForecast
    evidence = torch.zeros(1, 3, 3, 2)
    evidence[0, 0, 0] = torch.tensor([1., .5]) / 1024
    evidence[0, 1, 1, 0] = 1.
    evidence[0, 2, 2, 0] = 1.
    visible = torch.tensor([[True, True, False]])
    context = LookForecast._context(evidence, visible)
    expected = torch.tensor([[[1., .5], [1., 0.], [0., 0.]]])
    torch.testing.assert_close(context, expected, rtol=0, atol=0)
    assert not LookForecast._context(torch.zeros_like(evidence), visible).any()


def test_forecast_context_preserves_prefix_evidence_on_shared_rows():
    from LookForecast import LookForecast
    readings = torch.zeros(2, 2, 2, 2)
    # Both concepts respond to the shared delimiter. Only the first
    # concept responds to the first prefix, and only the second to the other.
    readings[:, 1, :, 0] = 1.
    readings[0, 0, 0, 0] = .1
    readings[1, 0, 1, 0] = .2
    visible = torch.ones(2, 2, dtype=torch.bool)
    context = LookForecast._context(readings, visible)
    torch.testing.assert_close(context[:, :, 0], torch.tensor([[1., .5], [.5, 1.]]), rtol=0, atol=0)
    assert not context[:, :, 1].any()
