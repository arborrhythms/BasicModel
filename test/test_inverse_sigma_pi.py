"""Tests for zero-autograd inverse-remainder Pi/Sigma learning and plausibility audit."""
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BIN = os.path.join(_ROOT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

from InverseLearning import (
    InverseConceptualOrderTrainer,
    InverseSigmaPiConfig,
    InverseSigmaPiStackTrainer,
    audit_pi_sigma_coverage,
    format_plausibility_report,
    givens_local_step,
    householder_local_step,
)
from Layers import OrderFieldPi
from OrderZero import SparsePositivePi
from SigmaPi4 import (
    GivensButterflyOrthogonal,
    OrthogonalSVDLinear,
    SequentialHouseholder,
    SigmaPi4Stack,
)


def _no_grad_populated(module) -> bool:
    return all(p.grad is None for p in module.parameters())


def test_householder_local_step_matches_single_layer_autograd():
    for reverse in (False, True):
        layer = SequentialHouseholder(6, n_reflections=4)
        x = torch.randn(5, 6, requires_grad=True)
        signal_out = torch.randn(5, 6)

        dv_local, dx_local = householder_local_step(layer, x.detach(), signal_out, reverse=reverse)

        y = layer.reverse(x) if reverse else layer.forward(x)
        scalar = (y * signal_out).sum()
        g_v, g_x = torch.autograd.grad(scalar, (layer.vs, x))

        torch.testing.assert_close(dv_local, g_v, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dx_local, g_x, rtol=1e-4, atol=1e-4)


def test_givens_local_step_matches_single_layer_autograd():
    # Use dim=10 (non-power-of-two) to verify padding / valid_pairs handling.
    for reverse in (False, True):
        layer = GivensButterflyOrthogonal(10, n_sweeps=2)
        x = torch.randn(4, 10, requires_grad=True)
        signal_out = torch.randn(4, 10)

        dt_local, dx_local = givens_local_step(layer, x.detach(), signal_out, reverse=reverse)

        y = layer.reverse(x) if reverse else layer.forward(x)
        scalar = (y * signal_out).sum()
        g_t, g_x = torch.autograd.grad(scalar, (layer.theta, x))

        torch.testing.assert_close(dt_local, g_t, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dx_local, g_x, rtol=1e-4, atol=1e-4)


def test_svd_s_max_enforces_energy_and_orthogonality():
    for zero in (False, True):
        svd = OrthogonalSVDLinear(6, 4, s_max=1.0, zero=zero)
        with torch.no_grad():
            if zero:
                svd.raw_sigma.fill_(2.5)
            else:
                svd.raw_sigma.fill_(5.0)
            s = svd.singular_values()
            assert float(s.abs().max()) <= 1.0 + 1e-6

            x = torch.randn(8, 6)
            a = svd.forward(x)
            e = svd.reverse(a)
            r = x - e
            # Energy split must stay non-expansive under sigma <= 1.
            assert float((a * a).sum() + (r * r).sum()) <= float((x * x).sum()) + 1e-4
            # With sigma == 1 (non-zero path saturated at s_max=1), E and r are orthogonal.
            if not zero:
                dot = float((e * r).sum())
                assert abs(dot) < 1e-4


def test_sigmapi4_stack_inverse_trains_xor_without_autograd():
    x_signed = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    x_lanes = torch.stack((
        torch.where(x_signed > 0, x_signed, 0.1),
        torch.where(x_signed < 0, -x_signed, 0.1),
    ), dim=-2)
    y_target = torch.tensor([[-1.0], [1.0], [1.0], [-1.0]])

    stack = SigmaPi4Stack(2, 1, hidden=12, pairs=2, mode="householder", s_max=1.0)
    # Remove stack's internal fixed-seed construction determinism bias by re-initializing Pi4 if needed,
    # keeping zero autograd state.
    cfg = InverseSigmaPiConfig(
        lr=0.25,
        layer_lr_ratio=0.5,
        settle_steps=2,
        settle_rate=0.4,
        svd_s_max=1.0,
        weight_decay=1e-4,
        use_readout_gain=True,
        readout_gain_lr=0.1,
    )
    trainer = InverseSigmaPiStackTrainer(stack, cfg)
    start_loss = float((trainer.forward(x_lanes) - y_target).square().mean())
    for _ in range(300):
        stats = trainer.step(x_lanes, y_target)
    end_loss = float((trainer.forward(x_lanes) - y_target).square().mean())
    pred = trainer.forward(x_lanes)
    acc = float(((pred > 0) == (y_target > 0)).float().mean())

    assert _no_grad_populated(stack)
    assert stats["max_sigma"] <= 1.0 + 1e-5
    assert end_loss < start_loss * 0.25
    assert acc == 1.0


def test_conceptual_orders_inverse_reduces_reconstruction_error_without_autograd():
    from test_open_attend import _read_kind

    cs, (x, y, A), _ = _read_kind()
    store = cs._concept_allocator.layer(0)
    with torch.no_grad():
        # Perturb order_zero and order-1 routes so initial reconstruction has non-zero error.
        if cs.order_zero.four_routes is not None:
            cs.order_zero.four_routes.mul_(0.6)
        if store.orders[0].four_routes is not None:
            store.orders[0].four_routes.mul_(0.6)

    p = torch.zeros(2, 1, 1, 2)
    p[0, 0, 0, 0] = 0.35
    p[1, 0, 0, 0] = 0.70

    trainer = InverseConceptualOrderTrainer(
        cs,
        InverseSigmaPiConfig(lr=0.05, layer_lr_ratio=0.4, settle_steps=2, settle_rate=0.4, svd_s_max=1.0),
    )
    first = trainer.step(p, [0, 1])
    last = first
    for _ in range(25):
        last = trainer.step(p, [0, 1])

    assert _no_grad_populated(cs)
    assert last["percept_recon_mse"] < first["percept_recon_mse"]
    assert last["max_row_norm"] <= 1.0 + 1e-5
    for param in cs.parameters():
        assert torch.isfinite(param).all()


def test_sparse_positive_pi_and_order_field_pi_local_update():
    from test_open_attend import _read_kind

    cs, _, _ = _read_kind()
    store = cs._concept_allocator.layer(0)
    bpi = SparsePositivePi(rows=4, entries=16)
    bpi.append(["a", "b"], weight=0.6)
    bpi.append(["c", "d"], weight=0.6)
    memberships = torch.full((1, bpi.nInput), 0.75)

    p = torch.zeros(2, 1, 1, 2)
    p[0, 0, 0, 0] = 0.4
    p[1, 0, 0, 0] = 0.6

    # Populate one OrderFieldPi row with a live coordinate.
    fp = store.field_pi[0]
    with torch.no_grad():
        fp.coordinates[0, 0] = 0
        fp.exponents[0, 0] = 0.5
    field_inputs = torch.rand(cs.nVectors, 1, 1, 2) * 0.8 + 0.1

    trainer = InverseConceptualOrderTrainer(cs, InverseSigmaPiConfig(lr=0.03), basic_pi=bpi)
    bpi_before = bpi.raw_values.clone()
    fp_before = fp.exponents.clone()
    trainer.step(p, [0, 1], basic_memberships=memberships, field_inputs=field_inputs)

    assert _no_grad_populated(bpi)
    assert _no_grad_populated(fp)
    assert not torch.equal(bpi.raw_values, bpi_before)
    assert not torch.equal(fp.exponents, fp_before)


def test_audit_pi_sigma_coverage_accounts_for_all_parameters():
    from Models import BasicModel

    cfg_path = os.path.join(_ROOT, "data", "BasicModel_dev4096.xml")
    model, _ = BasicModel.from_config(cfg_path, target_device="cpu")
    audit = audit_pi_sigma_coverage(model)
    assert audit["sigma_pi_elems"] + audit["non_sigma_pi_elems"] == audit["total_trainable_elems"]
    assert audit["total_trainable_elems"] > 0
    subsystems = set(audit["non_sigma_pi_by_subsystem"].keys())
    assert any("LookNetwork" in s for s in subsystems)
    assert any("AttentionNetwork" in s for s in subsystems)
    assert any("LaneKernel" in s for s in subsystems)
    report = format_plausibility_report(audit)
    assert "Total trainable parameters:" in report
