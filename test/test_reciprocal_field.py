"""Cross-modal evidence before lexical resolution or motor selection."""
from types import SimpleNamespace

import pytest
import torch

from IntuitionField import learn_pairs


def test_shared_features_cannot_claim_a_different_partner_in_one_batch():
    # Shared first feature and unequal total mass in the two modalities.
    weights = torch.full((4, 8), .5 / 8)
    sigma = SimpleNamespace(candidate_start=0, candidate_weight=weights,
                            candidate_against=torch.zeros_like(weights))
    owner = SimpleNamespace(order_zero=sigma, _frozen_rows=lambda: {0})
    pairs = torch.zeros(3, 2, 8)
    pairs[:, 0, 0] = 8
    pairs[:, 0, 1:4] = torch.eye(3) * 8
    pairs[:, 1, 4:7] = torch.eye(3)
    baseline = weights.clone()
    learn_pairs(owner, [(torch.arange(8), pairs)])
    gain = weights[1:] - .5 * baseline[1:]
    torch.testing.assert_close(gain[:, :4].sum(1), gain[:, 4:].sum(1), rtol=0, atol=0)
    winners = weights[:, 4:7].argmax(0)
    assert winners.unique().numel() == 3
    assert torch.equal(winners, weights[:, 1:4].argmax(0))
    learn_pairs(owner, [(torch.arange(8), pairs.flip(0))])
    assert torch.equal(winners, weights[:, 4:7].argmax(0))
    assert torch.equal(weights[0], baseline[0])


@pytest.mark.parametrize('budget', [False, True])
def test_sleep_respects_budget_and_restores_saved_candidates(tmp_path, monkeypatch, budget):
    import CandidateBudget
    from test_item11_joint_candidates import student
    from probe_word_object import candidate_state
    from pretrain_to_age import save_checkpoint
    from test_reference_close import known_concept
    model = student()
    path = tmp_path / 'student.ckpt'
    try:
        model.normalize_candidates = budget
        owner = model._concept_owner()
        ltm = model.symbolSpace.ltm_store
        idea = torch.nn.functional.normalize(torch.rand(ltm.slots.shape[-1]), dim=0)
        # The order's Pi reads concept activations, so a recalled idea
        # teaches through a concept it resembles.
        known_concept(owner, idea, order=0)
        ltm.append_idea(idea, trust=0.)
        before = candidate_state(owner)
        project = CandidateBudget.project
        calls = []

        def track(cs, **kwargs):
            calls.append(cs)
            return project(cs, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(CandidateBudget, 'project', track)
            save_checkpoint(model, str(path))
        saved = candidate_state(owner)
        assert bool(calls) == budget
        assert any(not torch.equal(a, b) for a, b in zip(before, saved, strict=True))
    finally:
        model.End()
    fresh = student()
    try:
        fresh.normalize_candidates = budget
        assert fresh.load_weights(str(path), require_match=True)
        actual = candidate_state(fresh._concept_owner())
        for expected, loaded in zip(saved, actual, strict=True):
            assert torch.equal(expected, loaded)
    finally:
        fresh.End()


def test_log_pi_has_a_floor_and_preserves_weak_cue_ratios():
    from Layers import EPS_LOG
    powers = torch.full((1, 8), 1 / 8)
    cues = torch.zeros(3, 8)
    cues[1, 0] = 1 / 128
    cues[2, 0] = 2 / 128
    empty, weak, stronger = torch.ops.basicmodel.order_field_pi_dense(cues, powers).flatten()
    assert empty == 0  # has_field masks the exact zero input.
    torch.testing.assert_close(weak, weak.new_tensor((EPS_LOG ** 7 / 128) ** (1 / 8)), atol=0., rtol=1e-5)
    torch.testing.assert_close(stronger / weak, weak.new_tensor(2 ** (1 / 8)))
    assert 0 < stronger - weak < 1 / 128


def test_event_band_backward_uses_the_coordinates_seen_at_forecast():
    from BasicPercepts import WHERE_WIRES, WHEN_WIRES
    from Salience import event_band_asked
    width = WHERE_WIRES + WHEN_WIRES
    codes = torch.rand(8, width + 1)
    owner = SimpleNamespace(similarity_codebook=SimpleNamespace(
        W=codes, mereology=SimpleNamespace(percept_width=1, percept_event_width=width + 1)))
    down = torch.full((8, 1, 2), 1 / 16, requires_grad=True)
    expected = codes[:, 1:].sum(1)[:, None, None].expand_as(down)
    band = event_band_asked(owner, down)
    codes.zero_()
    grad, = torch.autograd.grad(band.sum(), down)
    torch.testing.assert_close(grad, expected)


def test_two_lifts_reuse_source_columns_without_touching_frozen_rows():
    from Layers import OrderFieldPi
    from IntuitionField import _lift_pair
    def sigma(start, lo):
        return SimpleNamespace(candidate_start=start, source_range=(lo, lo+4),
                               candidate_weight=torch.full((4, 16), 1/64),
                               candidate_against=torch.full((4, 16), 1/64))
    first, second = sigma(4, 0), sigma(8, 4)
    layers = [OrderFieldPi(8, 4, 4) for _ in range(2)]
    for i, pi in enumerate(layers):
        pi.seat_candidates(i, 4*i)
        pi.full_start = 0
    store = SimpleNamespace(field_pi=layers, orders=[first, second])
    owner = SimpleNamespace(_concept_allocator=SimpleNamespace(layer=lambda _: store))
    with torch.no_grad():
        for _ in range(4):
            for source in (0, 1):
                _lift_pair(owner, torch.tensor([source]), {4, 8}, torch.tensor([[.5]]))
    for layer in (first, second):
        assert torch.equal(layer.candidate_weight[0], torch.full((16,), 1/64))
        assert layer.candidate_weight.ge(0).all() and layer.candidate_against.ge(0).all()
        assert (layer.candidate_weight.amax(1) > .5).sum() == 2
    field = torch.full((2, 1, 2, 8), .125)
    stated = torch.zeros(4, 2, 1, 2)
    stated[0, 0, 0, 0] = stated[1, 1, 0, 0] = 1.
    result = layers[0](field, stated)[0]
    assert result[0, 0, 0, 0] > result[0, 1, 0, 0]
    assert result[1, 1, 0, 0] > result[1, 0, 0, 0]


def test_motor_repeat_counts_once_and_distinct_readings_keep_union():
    from MotorCortex import _combine_evidence
    x = torch.tensor([[[.25, .5]], [[.25, .5]], [[.25, .5]]], requires_grad=True)
    y = torch.tensor([[[.25, .5]], [[.5, .25]], [[0., 0.]]], requires_grad=True)
    overlap = torch.tensor([1., 0., 0.])[:, None, None]
    result = _combine_evidence(x, y, overlap)
    assert torch.equal(result[0], x[0])
    assert torch.equal(result[1], x[1] + y[1] - x[1] * y[1])
    assert torch.equal(result[2], x[2])
    for grad in torch.autograd.grad(result.sum(), (x, y)):
        assert torch.equal(grad[0], torch.full_like(grad[0], .5))


def test_atomic_association_retains_unrelated_columns_and_reuses_the_same_row():
    width = 256
    weights = torch.rand(4, width) / (2 * width)
    opposite = torch.rand_like(weights) / (2 * width)
    sigma = SimpleNamespace(candidate_start=0, candidate_weight=weights,
                            candidate_against=opposite)
    owner = SimpleNamespace(order_zero=sigma, _frozen_rows=lambda: {0})
    columns = torch.arange(4)
    pairs = torch.eye(4).view(2, 2, 4)
    original, contrary = weights.clone(), opposite.clone()
    learn_pairs(owner, [(columns, pairs, True)])
    changed = weights != original
    assert not changed[0].any() and changed.sum() == 4
    assert torch.equal(changed[:, 0], changed[:, 1])
    assert torch.equal(changed[:, 2], changed[:, 3])
    assert not (changed[:, 0] & changed[:, 2]).any()
    learn_pairs(owner, [(columns, pairs.flip(0), True)])
    assert torch.equal(weights != original, changed)
    assert torch.equal(opposite, contrary)
    assert (weights.sum(1) + opposite.sum(1) <= 1.).all()
