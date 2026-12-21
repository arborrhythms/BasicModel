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
from SigmaPi4 import SigmaPi4Stack
from Legacy import (
    GivensButterflyOrthogonal,
    OrthogonalSVDLinear,
    SequentialHouseholder,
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
    # The paired maps treat both poles alike, so a signed output of the two
    # inputs alone changes sign when both inputs do, and XOR does not. A
    # constant "true", for on one pole only, lets a product tell the poles apart.
    x_lanes = torch.cat((x_lanes, torch.tensor([1.0, 0.0]).view(1, 2, 1).expand(4, 2, 1)), dim=-1)
    y_target = torch.tensor([[-1.0], [1.0], [1.0], [-1.0]])

    stack = SigmaPi4Stack(3, 1, hidden=12, pairs=2, mode="householder", s_max=1.0)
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


def test_local_bridge_keeps_input_credit_and_defers_parameter_updates():
    from InverseLearning import InverseSession
    from SigmaPi4 import SigmaPi4Layer
    stage = SigmaPi4Layer(4, 4, 3, reduce_output=True)
    session = InverseSession(stage, .001)
    x = torch.rand(8, 2, 4, requires_grad=True)
    before = stage.pi.raw.detach().clone()
    y = torch.compile(stage, backend='aot_eager', fullgraph=True)(x)
    y.sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in stage.parameters())
    assert torch.equal(before, stage.pi.raw)
    session.commit()
    assert stage._inverse_receipt.grad is None
    assert not torch.equal(before, stage.pi.raw)


def test_local_model_optimizer_excludes_inverse_weights(tmp_path):
    from Models import BaseModel
    from pathlib import Path
    from data import Data
    from InverseLearning import SIGMA_PI_MODULE_CLASSES
    config = tmp_path / 'inverse.xml'
    # Exercise mixed ownership with the conventional Look predictor.
    config.write_text((Path(_ROOT) / 'data/MM_early.xml').read_text().replace(
        '<architecture>', '<architecture><sigmaPiPredictors>false</sigmaPiPredictors>').replace(
        '<training>', '<training><inverseSigmaPi>true</inverseSigmaPi>'))
    model, _ = BaseModel.from_config(str(config), data=Data())
    try:
        optimizer = model.getOptimizer()
        owned = {id(p) for g in optimizer.param_groups for p in g['params']}
        assert model._inverse_session.dense and model._inverse_session.sparse
        for layer in model.modules():
            if type(layer).__name__ in SIGMA_PI_MODULE_CLASSES - {'LinearLayer'}:
                for p in layer.parameters(recurse=False):
                    assert not p.requires_grad and id(p) not in owned
        assert id(model.inputSpace.look_network.first.weight) in owned
    finally:
        model.End()


def test_projection_collects_local_credit_without_optimizer_ownership():
    from GradientProjection import backward
    from InverseLearning import InverseSession
    from SigmaPi4 import SigmaPi4Layer

    model = torch.nn.Module()
    model.conceptualSpaces = ()
    model.upstream = torch.nn.Linear(4, 4)
    model.stage = SigmaPi4Layer(4, 4, 3, reduce_output=True)
    model._inverse_session = InverseSession(model, .001)
    optimizer = torch.optim.Adam(model.upstream.parameters())
    x = torch.rand(8, 2, 4)
    before = model.stage.pi.raw.clone()
    y = model.stage(model.upstream(x).sigmoid())
    backward(model, {'output': y.square().mean()}, optimizer, 1.)
    assert model.upstream.weight.grad.isfinite().all()
    assert model.upstream.weight.grad.abs().sum() > 0
    assert torch.equal(before, model.stage.pi.raw)
    optimizer.step()
    model._inverse_session.commit()
    assert not torch.equal(before, model.stage.pi.raw)
    assert all(p.grad is None for p in model.stage.parameters())


def test_sparse_input_bridge_reassembles_selected_rows():
    from test_open_attend import _read_kind
    cs, _, _ = _read_kind()
    sigma = cs.order_zero
    sigma._inverse_local = True
    sigma.train()
    sigma.requires_grad_(False)
    x = torch.rand(2, 1, 1, 2, requires_grad=True)
    ids = torch.arange(2)
    rows = torch.tensor([1, 0, 1])
    output = sigma.read_lanes(x, ids, rows)
    error = torch.rand_like(output)
    output.backward(error)
    expected = error.new_zeros(sigma.nOutput, 1, 1, 2).index_add_(0, rows, error)
    torch.testing.assert_close(x.grad, sigma.back_rows_lanes(expected, ids))


def test_opening_descent_drives_active_routes_once_without_replay(monkeypatch):
    from types import SimpleNamespace
    import Salience
    from InverseLearning import InverseSession
    from test_open_attend import _kind

    cs, sigma, (x, y, _), concepts = _kind()
    model = torch.nn.Module()
    model.conceptualSpaces = (cs,)
    session = InverseSession(model, .01)
    trainer, = session.sparse
    concepts[x, 0, 0, 0] = .3
    obs = torch.tensor([[[[.4, 0.]]]])
    cs._percept_field = SimpleNamespace(row_tensor=torch.tensor([0]), values=obs)
    concepts[y:] = 0.
    before = sigma.four_routes.detach().view(sigma.nOutput, -1).clone()
    # Decode in a different order from the observation and include a spare.
    expected = Salience.reverse(cs, concepts, [1, 0])
    held = Salience.reverse(cs, concepts, [1, 0], learning=session.receipts)
    assert torch.equal(expected, held)
    assert torch.equal(before, sigma.four_routes.view_as(before))
    def replay(*args, **kwargs):
        raise AssertionError("optimizer must not replay the opening")
    monkeypatch.setattr(Salience, 'descend_orders', replay)
    monkeypatch.setattr(trainer, 'step', replay)
    session.commit()
    after = sigma.four_routes.detach().view_as(before).clone()
    assert (before != after).any(1).nonzero().flatten().tolist() == [x]
    session.commit()
    assert torch.equal(after, sigma.four_routes.view_as(before))
    monkeypatch.undo()
    final = Salience.reverse(cs, concepts, [1, 0])
    assert abs(final[1].item() - .4) < abs(expected[1].item() - .4)


def test_product_receipts_touch_only_witnessed_rows():
    from test_open_attend import _read_kind
    cs, _, values = _read_kind()
    trainer = InverseConceptualOrderTrainer(cs)
    layer = trainer.store.field_pi[0]
    with torch.no_grad():
        layer.coordinates[:2, 0] = 0
        layer.exponents[:2, 0] = .5
    field = torch.full((1, 1, 2, layer.nInput), .75)
    before = layer.exponents.detach().clone()
    logs = torch.zeros(2, 1, 1, 2)
    logs[1] = .25
    with torch.no_grad():
        trainer._products(torch.arange(2), logs, values, [field], .01)
    assert (before != layer.exponents).nonzero().tolist() == [[1, 0]]
    assert layer.exponents[1, 0] < before[1, 0]


def test_upper_sigma_and_symbol_pi_share_the_same_descent():
    import Salience
    from test_open_attend import _read_kind
    cs, (x, y, a), values = _read_kind()
    trainer = InverseConceptualOrderTrainer(cs)
    sigma = trainer.store.orders[0]
    pi = trainer.store.symbol_table.pi
    before = pi.value.detach().clone()
    routes = sigma.four_routes.detach().clone()
    target = values.detach().clone()
    target[a, ..., 0] = .125
    receipts = []
    expected = Salience.descend_orders(cs, target, charted=True)
    result = Salience.descend_orders(cs, target, charted=True, learning=receipts)
    assert torch.equal(result, expected)
    for owner, order, receipt in receipts:
        assert owner is cs
        trainer.apply_receipt(order, receipt)
    assert not torch.equal(routes, sigma.four_routes)
    changed = (before != pi.value).nonzero().flatten()
    assert set(pi.entry_row[changed].tolist()) == {x, y}
    assert (pi.value[changed] > before[changed]).all()
    assert pi.value.grad is None and sigma.four_routes.grad is None


def test_brick_repeated_descent_does_not_multiply_sigma_or_pi_step():
    import Salience
    from test_open_attend import _read_kind
    cs, (_, _, a), values = _read_kind()
    trainer = InverseConceptualOrderTrainer(cs)
    sigma = trainer.store.orders[0].four_routes
    pi = trainer.store.symbol_table.pi.value
    target = values.detach().clone()
    target[a, ..., 0] = .125
    receipts = []
    Salience.descend_orders(cs, target, charted=True, learning=receipts)
    batch = [(order, data) for _, order, data in receipts]
    initial = sigma.detach().clone(), pi.detach().clone()
    trainer.apply_brick(batch)
    expected = sigma.detach().clone(), pi.detach().clone()
    assert all(not torch.equal(x, y) for x, y in zip(initial, expected))
    with torch.no_grad():
        sigma.copy_(initial[0])
        pi.copy_(initial[1])
    trainer._rms_state.clear()
    trainer.apply_brick(batch * 4)
    assert torch.equal(sigma, expected[0])
    assert torch.equal(pi, expected[1])
    assert trainer._pending is None
