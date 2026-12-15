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


def test_prelexical_motor_pair_needs_both_addresses_and_a_read():
    from Articulation import opening
    basic = SimpleNamespace(form_rows={b'elm': [0], b'ash': [1]},
                            promoted_rows={2, 3, 4}, level_seats=torch.tensor([-9]),
                            occurrences=[None, None, ((-7,), ()), ((-8,), ()), ((-9,), ())],
                            is_value=lambda i: i >= 2)
    weights = torch.tensor([[.5, 0., .5, 0., 0.], [0., .5, 0., .5, 0.]])
    sigma = SimpleNamespace(n_candidates=2, candidate_weight=weights,
                            candidate_seats=torch.tensor([0, 1]))
    observed = SimpleNamespace(keys=[('bp', 1)], values=torch.ones(1, 2, 1, 2))
    owner = SimpleNamespace(order_zero=sigma, basic_percepts=basic, _percept_field=observed,
                            _word_definition_ids=lambda: (), _concept_allocator=SimpleNamespace(brought={}))
    model = SimpleNamespace(_concept_owner=lambda: owner, _scalar_present={1: {'percept': 2}},
                            motor_network=SimpleNamespace(selection=torch.full((2, 2), .001)))
    live = torch.tensor([[True], [False]])
    path = opening(model, torch.full((2, 1), -1), live)
    assert path.percepts[:, 0].tolist() == [[1, 3], [0, 2]]
    assert path.with_reading(~live).live.tolist() == [[False], [True]]
    broad = torch.zeros(5, 2)
    made = path.with_reading(live).activity(broad)
    assert (made > 0).T.tolist() == [[False, True, False, True, False],
                                    [True, False, True, False, False]]
    # A known lexical symbol wins its own lane without disabling the
    # scalar response in another lane.
    model.inputSpace = SimpleNamespace()
    model.motor_network.rows = 2
    owner._concept_allocator.brought[0] = 0
    owner._word_definition_ids = lambda: (11,)
    owner.symbol_seat = lambda word: 0
    owner.definitions = SimpleNamespace(objects=lambda word: ())
    mixed = opening(model, torch.tensor([[11], [-1]]), live)
    assert mixed.symbols[0, 0] == 11
    assert mixed.percepts[:, 0].tolist() == [[0, -1], [0, 2]]
    assert mixed.live.all()
    # Tied competitors and a pixel level cannot stand in for a known scalar.
    weights[0] = weights[1]
    model._scalar_present[1]['percept'] = 4
    assert not opening(model, torch.full((2, 1), -1), live).live.any()


def test_observed_empty_scalar_is_distinct_from_absence_and_unpaired_motor_noise():
    from Articulation import opening
    from Output import intensity
    from Places import definition_keys
    from Understanding import MotorCortex

    grid = torch.eye(2)
    key, = definition_keys(grid[:1], 1 - grid[:1], None)
    basic = SimpleNamespace(form_rows={b'elm': [0]}, promoted_rows=set(),
                            index={key: 1}, level_seats=torch.empty(0))
    sigma = SimpleNamespace(n_candidates=1, candidate_weight=torch.tensor([[.5, .5, 0.]]),
                            candidate_seats=torch.tensor([0]))
    owner = SimpleNamespace(order_zero=sigma, basic_percepts=basic,
                            where_registry=SimpleNamespace(grid=grid, slices={'scalar': (0, 1)}),
                            _word_definition_ids=lambda: (), _concept_allocator=SimpleNamespace(brought={}))
    model = SimpleNamespace(_concept_owner=lambda: owner, _empty_scalar_places={0: 1},
                            answers_intensity=True, motor_network=SimpleNamespace(selection=torch.ones(1, 2)),
                            outputSpace=SimpleNamespace(read_field=lambda *_: torch.full((2, 1), .25)))
    path = opening(model, torch.full((2, 1), -1), torch.zeros(2, 1, dtype=torch.bool))
    assert path.live.tolist() == [[True], [False]]
    activity = path.activity(torch.zeros(3, 2))
    # The second lane has an unrelated pair of equally strong addresses.
    activity[[0, 2], 1] = 1.
    field = MotorCortex(None, None, None, None, None, motor_activity=activity[..., None])
    answer = SimpleNamespace(answer_field=field, derivation=SimpleNamespace())
    assert intensity(model, answer).tolist() == [[0.], [.25]]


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
