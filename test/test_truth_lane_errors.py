"""Unit tests for dual truth-lane LuminosityError and ReconstructionError."""
import torch

from GraphPump import truth_discrepancies
from Proprioception import summit_width
from SensoryField import truth_lane_errors


def test_open_attention_preserves_evidence_without_luminosity_error():
    evidence = torch.tensor([0.8, 0.0])
    attention = torch.tensor([1.0, 1.0])
    got = truth_lane_errors(evidence, attention)
    torch.testing.assert_close(got.luminosity, evidence)
    assert not got.luminosity_error.any()
    torch.testing.assert_close(got.reconstruction_error, torch.tensor([0.04, 1.0]))


def test_exact_attention_has_zero_errors():
    evidence = torch.tensor([0.7, 0.2])
    got = truth_lane_errors(evidence, evidence.clone())
    torch.testing.assert_close(got.luminosity, evidence)
    assert not got.luminosity_error.any()
    assert not got.reconstruction_error.any()


def test_confirmation_bias_incurs_luminosity_and_reconstruction_error():
    evidence = torch.tensor([0.8, 0.0])
    attention = torch.tensor([0.0, 1.0])
    got = truth_lane_errors(evidence, attention)
    torch.testing.assert_close(got.luminosity, torch.tensor([0.0, 0.0]))
    torch.testing.assert_close(got.luminosity_error, torch.tensor([0.64, 0.0]))
    torch.testing.assert_close(got.reconstruction_error, torch.tensor([0.64, 1.0]))


def test_magical_thinking_incurs_only_reconstruction_error():
    evidence = torch.tensor([0.0, 0.0])
    attention = torch.tensor([0.8, 0.0])
    got = truth_lane_errors(evidence, attention)
    torch.testing.assert_close(got.luminosity, evidence)
    assert not got.luminosity_error.any()
    torch.testing.assert_close(got.reconstruction_error, torch.tensor([0.64, 0.0]))


def test_pythagorean_decomposition():
    evidence = torch.rand(12, 7, 2)
    attention = torch.rand(12, 7, 2) * 1.4 - 0.2  # exercises clamping to [0, 1]
    a = attention.clamp(0.0, 1.0)
    got = truth_lane_errors(evidence, attention)
    torch.testing.assert_close(
        got.reconstruction_error,
        got.luminosity_error + (a - evidence).relu().square(),
    )


def test_truth_discrepancies_shape_mask_and_empty():
    observed = torch.tensor([[[0.8, 0.0], [0.2, 0.5]], [[0.1, 0.9], [0.0, 0.0]]])
    expected = torch.tensor([[[0.0, 1.0], [0.2, 0.5]], [[1.0, 1.0], [0.0, 0.0]]])
    live = torch.tensor([True, False])
    values = truth_discrepancies(observed, expected, live)
    assert values.shape == (2, 2)
    torch.testing.assert_close(values[0], torch.tensor([0.64, 1.0]))
    assert not values[1].any()

    empty = torch.empty(0, 2, 2)
    assert torch.equal(truth_discrepancies(empty, empty, live), torch.zeros(2, 2))


def test_summit_width_includes_four_discrepancy_scalars():
    assert summit_width(dim=8, heads=2) == (8 + 1) * 2 + 4


def test_surprise_remember_gate_and_config_default():
    from pathlib import Path
    import tempfile
    from Models import BaseModel
    from SensoryField import surprise_remember_gate
    from data import Data

    # Shape is [V, B, 2] matching GraphPump.discrepancies / truth_discrepancies.
    p = torch.tensor([[[0.8, 0.0], [0.2, 0.5]]])
    live = torch.tensor([True, True])
    assert not surprise_remember_gate(p, p, 0.1, live).any()

    # Open attention A=(1,1) on P=(0.8,0.0): lum_err=(0,0), recon_err=(0.04,1.0), mean_max=0.5.
    ev = torch.tensor([[[0.8, 0.0], [0.0, 0.0]]])
    open_a = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    assert torch.equal(
        surprise_remember_gate(ev, open_a, 0.4, live),
        torch.tensor([True, False]),
    )
    assert not surprise_remember_gate(ev, open_a, 0.6, live).any()
    # Threshold >= 1.0 disables forcing entirely.
    assert not surprise_remember_gate(ev, open_a, 1.0, live).any()
    # Masked out by live=False.
    assert not surprise_remember_gate(ev, open_a, 0.1, torch.tensor([False, False])).any()
    # Empty tensor returns all-False.
    assert not surprise_remember_gate(torch.empty(0, 2, 2), torch.empty(0, 2, 2), 0.1, live).any()

    # Config default is 1.0 and custom XML threshold is parsed cleanly.
    base = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    xml = base.read_text().replace('<architecture>', '<architecture><surpriseRememberThreshold>0.35</surpriseRememberThreshold>')
    with tempfile.NamedTemporaryFile('w', suffix='.xml') as f:
        f.write(xml)
        f.flush()
        model, _ = BaseModel.from_config(f.name, data=Data())
        try:
            assert model.surprise_remember_threshold == 0.35
        finally:
            model.End()
