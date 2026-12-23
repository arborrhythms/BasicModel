"""Tests for reversible bias-neuron normalization and inherited unexplained activation mass."""
import pytest
import torch

from PerceptField import PerceptField
from SigmaPiOperator import (
    DivisiveState,
    MIN_BIAS,
    concept_softmax,
    divider,
    restore_concepts,
    unexplained_bias,
    unused_outgoing_mass,
)


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64, torch.bfloat16))
def test_dividing_neuron_unit_and_variable_bias_round_trip(dtype):
    dev = 'cpu' if dtype == torch.float64 else None
    x = torch.tensor([[[[2.0, 1.0]], [[0.5, 3.0]]], [[[0.0, 0.0]], [[4.0, 0.5]]]], dtype=dtype, device=dev)
    # Unit bias (default memoryless bijection).
    y_u, g_u = divider(x, enabled=True, bias=True)
    assert isinstance(g_u, torch.Tensor)
    total_u = y_u.float().sum((0, -1), keepdim=True) + g_u
    torch.testing.assert_close(total_u, torch.ones_like(total_u), atol=1e-2 if dtype == torch.bfloat16 else 1e-6, rtol=0)
    rec_u = divider.reverse(y_u, g_u)
    torch.testing.assert_close(rec_u.float(), x.float(), atol=5e-2 if dtype == torch.bfloat16 else 1e-5, rtol=5e-2 if dtype == torch.bfloat16 else 1e-5)

    # Variable bias carries DivisiveState(gain=b/d, bias=b).
    b = torch.tensor([[[[0.25]], [[2.5]]]], dtype=torch.float32, device=dev)
    y_v, state = divider(x, enabled=True, bias=True, incoming_bias=b)
    assert isinstance(state, DivisiveState)
    total_v = y_v.float().sum((0, -1), keepdim=True) + state.gain
    torch.testing.assert_close(total_v, torch.ones_like(total_v), atol=1e-2 if dtype == torch.bfloat16 else 1e-6, rtol=0)
    # Polarity / evidence ratio across (For, Against) lanes is strictly preserved.
    ratio_x = x[0, 0, 0, 0].float() / x[0, 0, 0, 1].float()
    ratio_y = y_v[0, 0, 0, 0].float() / y_v[0, 0, 0, 1].float()
    torch.testing.assert_close(ratio_y, ratio_x, atol=2e-2 if dtype == torch.bfloat16 else 1e-6, rtol=2e-2 if dtype == torch.bfloat16 else 1e-6)
    rec_v = divider.reverse(y_v, state)
    torch.testing.assert_close(rec_v.float(), x.float(), atol=5e-2 if dtype == torch.bfloat16 else 1e-5, rtol=5e-2 if dtype == torch.bfloat16 else 1e-5)

    # Zero input produces y=0, gain=1 with no NaNs.
    z = torch.zeros(3, 2, 1, 2, dtype=dtype, device=dev)
    yz, sz = divider(z, enabled=True, bias=True, incoming_bias=b)
    assert torch.isfinite(yz).all() and (yz == 0).all()
    torch.testing.assert_close(sz.gain, torch.ones_like(sz.gain))


def test_concept_softmax_and_restore_unit_and_variable_bias():
    x = torch.tensor([
        [[[1.5, 0.0]], [[0.0, 0.0]]],
        [[[0.0, 2.2]], [[0.7, 0.3]]],
        [[[0.4, 0.8]], [[0.0, 0.0]]],
    ], dtype=torch.float32)

    gains_u = []
    p_u = concept_softmax(x, gains=gains_u, bias=True)
    assert isinstance(gains_u[0], torch.Tensor)
    torch.testing.assert_close(p_u.sum((0, -1), keepdim=True) + gains_u[0], torch.ones_like(gains_u[0]), atol=1e-6, rtol=0)
    assert (p_u[x == 0] == 0).all()
    torch.testing.assert_close(restore_concepts(p_u, gains_u[0]), x, atol=1e-5, rtol=1e-5)

    b = torch.tensor([[[[0.2]], [[1.8]]]], dtype=torch.float32)
    gains_v = []
    p_v = concept_softmax(x, gains=gains_v, bias=True, incoming_bias=b)
    assert isinstance(gains_v[0], DivisiveState)
    torch.testing.assert_close(p_v.sum((0, -1), keepdim=True) + gains_v[0].gain, torch.ones_like(gains_v[0].gain), atol=1e-6, rtol=0)
    assert (p_v[x == 0] == 0).all()
    torch.testing.assert_close(restore_concepts(p_v, gains_v[0]), x, atol=1e-5, rtol=1e-5)


def test_initialization_equivalence_mastery_sharpening_and_overlapping_pi_clamp():
    raw = torch.tensor([[[[1.2, 0.4], [0.0, 2.0]]], [[[0.6, 0.3], [1.5, 0.5]]]], dtype=torch.float32)
    normed, g_prev = divider(raw, enabled=True, bias=True)
    # Unassigned weights (u_j = 1) on a normalized lower layer yield b_next == 1.0 identically.
    u_init = unused_outgoing_mass(torch.zeros(4, 2))
    assert (u_init == 1.0).all()
    b_init = unexplained_bias(normed, u_init, prev_gain=g_prev)
    torch.testing.assert_close(b_init, torch.ones_like(b_init), atol=1e-6, rtol=0)

    y_unit, _ = divider(raw, enabled=True, bias=True)
    y_unexp, state_unexp = divider(raw, enabled=True, bias=True, incoming_bias=b_init)
    torch.testing.assert_close(y_unexp, y_unit, atol=1e-6, rtol=0)
    torch.testing.assert_close(state_unexp.gain, g_prev, atol=1e-6, rtol=0)

    # Mastery sharpening: as u_j -> 0, b_next shrinks toward g_prev and outputs sharpen.
    u_learned = unused_outgoing_mass(torch.full((2, 2), 0.5))
    assert (u_learned == 0.0).all()
    b_sharp = unexplained_bias(normed, u_learned, prev_gain=g_prev)
    torch.testing.assert_close(b_sharp, g_prev, atol=1e-6, rtol=0)
    assert (b_sharp < b_init).all()
    y_sharp, st_sharp = divider(raw, enabled=True, bias=True, incoming_bias=b_sharp)
    assert (y_sharp.sum((0, -1)) > y_unit.sum((0, -1))).all()
    torch.testing.assert_close(divider.reverse(y_sharp, st_sharp), raw, atol=1e-5, rtol=1e-5)

    # Overlapping Pi weights (column sum > 1) clamp u_j to 0, never negative.
    u_overlap = unused_outgoing_mass(torch.tensor([[0.9, 0.2], [0.8, 0.1]]))
    assert (u_overlap >= 0.0).all()
    assert u_overlap[0].item() == 0.0
    assert u_overlap[1].item() == pytest.approx(0.7, abs=1e-6)

    # Quiet deep layer hits MIN_BIAS floor without NaN/Inf.
    b_floor = unexplained_bias(torch.zeros_like(normed), torch.zeros(2), prev_gain=torch.zeros_like(g_prev))
    assert (b_floor == MIN_BIAS).all()
    assert torch.isfinite(b_floor).all()


def test_divisive_state_slicing_and_percept_field_restore_presence():
    vals = torch.tensor([[[[1.0, 0.5], [2.0, 1.0]]]], dtype=torch.float32)
    b = torch.tensor([[[[0.4], [1.6]]]], dtype=torch.float32)
    normed, state = divider(vals, enabled=True, bias=True, incoming_bias=b)
    assert isinstance(state, DivisiveState)
    assert state.shape == (1, 1, 2, 1)
    assert state[:, :, -1:].shape == (1, 1, 1, 1)
    assert state.clone().detach()[..., 0].shape == (1, 1, 2)

    pf = PerceptField(
        keys=(('p', 0),), values=vals, events=vals.new_zeros(1, 1, 2, 1),
        spans=torch.tensor([[[0, 1], [1, 2]]]), where=torch.zeros(1, 2, 2, dtype=torch.long),
        when=torch.zeros(1, 2, 2, dtype=torch.long), percept_where=None,
        gain=state,
    )
    # PerceptField.restore_presence operates on signed [percept, batch, reading] (3D),
    # matching scale = self.gain[..., 0]. An appended scalar slot at index 2 pads with 1.0.
    signed_normed = normed[..., 0] - normed[..., 1]
    signed_vals = vals[..., 0] - vals[..., 1]
    padded = torch.cat((signed_normed, torch.tensor([[[0.3]]])), dim=2)
    restored = pf.restore_presence(padded)
    torch.testing.assert_close(restored[:, :, :2], signed_vals, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(restored[:, :, 2:], torch.tensor([[[0.3]]]), atol=1e-6, rtol=0)


def test_real_model_runs_with_unexplained_mass_enabled(tmp_path, monkeypatch, eager_reading):
    from test_item17_places import model_for
    model = model_for(
        tmp_path, monkeypatch,
        architecture_overrides={
            'sceneShape': '4 4 1',
            'NormalizePercepts': 'true',
            'NormalizeConcepts': 'true',
            'normalizationBias': 'true',
            'normalizationUnexplainedMass': 'true',
        },
    )
    try:
        assert model.conceptualSpace.normalization_unexplained_mass is True
        with torch.no_grad():
            understood = model.understand(model.inputSpace.prepInput(['hello world']))
        assert understood is not None
        rec = understood.input_reconstruction
        if rec is not None and getattr(rec, 'idea_cost', None) is not None and rec.idea_cost.numel():
            assert torch.isfinite(rec.idea_cost).all()
    finally:
        model.End()


@pytest.mark.parametrize('rows', [0, 1, 7, 16])
def test_ordered_reference_softmax_preserves_pairs_and_padding(rows):
    from SigmaPiOperator import _ordered_softmax
    logits = torch.randn(3, 2 * rows + 1)
    result = _ordered_softmax(logits)
    torch.testing.assert_close(result, logits.softmax(-1))
    # Physically different occurrences of the same input must tie exactly.
    repeated = logits[:, None].expand(-1, 2, -1).contiguous()
    pair = _ordered_softmax(repeated)
    assert torch.equal(pair[:, 0], pair[:, 1])
    if rows:
        masked = logits.clone()
        masked[:, :-1] = -torch.finfo(masked.dtype).max
        assert torch.equal(_ordered_softmax(masked)[:, -1], torch.ones(3))
