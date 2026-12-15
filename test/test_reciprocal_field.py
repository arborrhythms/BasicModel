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
    model = student()
    path = tmp_path / 'student.ckpt'
    try:
        model.normalize_candidates = budget
        owner = model._concept_owner()
        ltm = model.symbolSpace.ltm_store
        ltm.append_idea(torch.rand(ltm.slots.shape[-1]), trust=0.)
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


def test_fractional_pi_has_a_floor_and_compresses_small_differences():
    from Layers import _dense_products
    powers = torch.full((1, 8), 1 / 8)
    cues = torch.zeros(3, 8)
    cues[1, 0] = 1 / 128
    cues[2, 0] = 2 / 128
    empty, weak, stronger = _dense_products(cues, powers, fractional=True).flatten()
    assert empty == 0  # has_field masks the exact zero input.
    assert weak > (7 / 8) ** 8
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
