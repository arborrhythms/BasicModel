"""Guardrails for unified Sigma/Pi usage across active paths and legacy moves."""
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))


def test_default_model_instantiates_no_nn_linear(tmp_path_factory):
    from bench_sentence_speed import _build_model_and_data
    from test_word_store import _build

    models = [
        ("BasicModel_dev4096", _build_model_and_data(ROOT / "data/BasicModel_dev4096.xml", "math_chain", seed=1)[0]),
        ("test_word_store._build", _build(tmp_path_factory)),
    ]
    for label, model in models:
        try:
            linears = [name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]
            assert linears == [], f"{label} unexpectedly instantiated nn.Linear modules: {linears}"
        finally:
            model.End()


def test_signed_sigma_map_matches_linear_and_learns_from_zero():
    from SigmaPiOperator import SignedSigmaMap

    for bias in (True, False):
        layer = SignedSigmaMap(5, 3, bias=bias)
        assert not isinstance(layer, nn.Linear)
        x = torch.randn(4, 5, requires_grad=True)
        y = layer(x)
        expected = F.linear(x, layer.weight, layer.bias)
        torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)

        dy = torch.randn_like(y)
        grads = torch.autograd.grad(y, (x, layer.weight), dy)
        ref_grads = torch.autograd.grad(expected, (x, layer.weight), dy)
        for a, b in zip(grads, ref_grads, strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    zero_layer = SignedSigmaMap(4, 2, bias=True)
    with torch.no_grad():
        zero_layer.weight.zero_()
        zero_layer.bias.zero_()
    x = torch.randn(3, 4)
    y = zero_layer(x)
    assert torch.equal(y, torch.zeros(3, 2))
    (y.square().sum() + (y - 1.0).square().sum()).backward()
    assert zero_layer.weight.grad is not None and zero_layer.weight.grad.abs().sum() > 0


def test_field_readout_paired_forward_backward_and_legacy_load():
    from Spaces import FieldReadout

    readout = FieldReadout(capacity=6, width=3, candidates=2)
    assert not isinstance(readout, nn.Linear)
    assert readout.weight.shape == (3, 12)
    assert readout.anonymous.shape == (3, 4)
    with torch.no_grad():
        readout.weight.normal_()
        readout.bias.normal_()
        readout.anonymous.normal_()
        # Equal-sign for/against weights must stay independent to compute |d|.
        readout.weight[0, 0] = 1.5
        readout.weight[0, 1] = 1.5
        readout.bias[0] = 0.0

    pairs = torch.rand(4, 6, 2, requires_grad=True)
    y = readout(pairs)
    y_flat = readout(pairs.flatten(1))
    torch.testing.assert_close(y, y_flat, atol=1e-6, rtol=1e-6)
    expected = F.linear(pairs.flatten(1), readout.weight, readout.bias)
    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)

    d = torch.tensor([-0.7, 0.4, 0.0, -0.2])
    collapsed = torch.stack((d.relu(), (-d).relu()), -1)
    only_row0 = torch.zeros(4, 6, 2)
    only_row0[:, 0] = collapsed
    torch.testing.assert_close(readout(only_row0)[:, 0], 1.5 * d.abs(), atol=1e-6, rtol=1e-5)

    ext_pairs = torch.rand(4, 8, 2, requires_grad=True)
    y_ext = readout(ext_pairs)
    w_full = torch.cat((readout.weight, readout.anonymous), 1)
    expected_ext = F.linear(ext_pairs.flatten(1), w_full, readout.bias)
    torch.testing.assert_close(y_ext, expected_ext, atol=1e-6, rtol=1e-5)

    dy = torch.randn_like(y_ext)
    g_x, g_w, g_a, g_b = torch.autograd.grad(y_ext, (ext_pairs, readout.weight, readout.anonymous, readout.bias), dy)
    assert g_w.abs().sum() > 0 and g_a.abs().sum() > 0 and g_b.abs().sum() > 0
    assert torch.isfinite(g_x).all()

    legacy_w = torch.randn(3, 12)
    legacy_b = torch.randn(3)
    restored = FieldReadout(capacity=6, width=3, candidates=2)
    restored.load_state_dict({"weight": legacy_w, "bias": legacy_b})
    torch.testing.assert_close(restored.weight, legacy_w)
    torch.testing.assert_close(restored.bias, legacy_b)
    assert torch.equal(restored.anonymous, torch.zeros(3, 4))


def test_superseded_sigma_pi_classes_moved_to_legacy():
    import Layers
    import SigmaPi4
    import Legacy

    moved_from_layers = ("PiLayer2", "SigmaLayer2", "PiLayer3", "SigmaLayer3")
    # The fused legacy pair and its stack are removed outright.
    assert not hasattr(Legacy, "SigmaPiLayer") and not hasattr(Layers, "SigmaPiLayer")
    moved_from_sp4 = ("SequentialHouseholder", "GivensButterflyOrthogonal", "OrthogonalSVDLinear")
    for name in moved_from_layers:
        assert hasattr(Legacy, name)
        assert not hasattr(Layers, name)
    for name in moved_from_sp4:
        assert hasattr(Legacy, name)
        assert not hasattr(SigmaPi4, name)
        assert not hasattr(Layers, name)
