"""Tests for solve-free 4-value Sigma4, Pi4, SparseSigma4, SparsePi4, and MeaningAction."""
import os
import sys

import pytest
import torch
import torch.nn.functional as F

_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

import Layers
from Layers import (
    Pi4,
    SelectedSigma,
    Sigma4,
    SigmaPi4Layer,
    SigmaPi4Stack,
    SparsePi4,
    SparsePiLDU,
    SparseSigma4,
)
from Legacy import GivensButterflyOrthogonal, SequentialHouseholder
from MeaningKernels import MeaningAction


def _device():
    dev = os.environ.get("BASICMODEL_DEVICE", "cpu").strip().lower()
    if dev == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _forbid_solves(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("live solve-free path invoked a forbidden solve/unit_solve")

    for name in ("solve", "solve_ex", "solve_triangular", "pinv", "lstsq"):
        monkeypatch.setattr(torch.linalg, name, boom)
    monkeypatch.setattr(Layers, "unit_solve", boom)


# ---------------------------------------------------------------------------
# 1. 4-value unsigned evidence-pair semantics & operators
# ---------------------------------------------------------------------------

def test_sigma4_and_pi4_preserve_four_corners_and_disputed_both():
    # NEITHER (0,0), FOR (1,0), AGAINST (0,1), BOTH (1,1), DISPUTED (0.2, 0.2)
    corners = torch.tensor([
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.2, 0.2], [0.7, 0.3]],
    ], dtype=torch.float32)  # [1, 6, 2]

    def within_one(pairs):
        """One reading's evidence adds up to one at most: only then is the
        normalized map not capped, and has an inverse."""
        return pairs / pairs.sum((-1, -2), keepdim=True).clamp_min(1.)

    # Orthogonal SVD Sigma4 (Householder, dim <= 512)
    sig_svd = Sigma4(6, 8, nonlinear=False, lane_dim=-1)
    y_svd = sig_svd(corners)
    rec_svd = sig_svd.reverse(y_svd)
    torch.testing.assert_close(rec_svd, corners, rtol=1e-4, atol=1e-5)
    # Disputed (0.2, 0.2) is NOT collapsed to (0, 0).
    assert float(rec_svd[0, 4, 0]) > 0.15 and float(rec_svd[0, 4, 1]) > 0.15

    # Non-negative cone Sigma4 (LDU + CGLS)
    sig_nn = Sigma4(6, 6, nonlinear=False, lane_dim=-1, nonneg=True, cgls_steps=16)
    y_nn = sig_nn(corners)
    assert (y_nn >= -1e-7).all()
    rec_nn = sig_nn.reverse(y_nn)
    torch.testing.assert_close(rec_nn, corners, rtol=1e-3, atol=1e-4)

    # Contractive Pi4: log-domain product over [0, 1]^2 pairs
    pi_in = within_one(corners.clamp(0.05, 1.0)).transpose(-1, -2)  # [1, 2, 6]
    pi = Pi4(6, 6, lane_dim=-2, free=False, contractive=True, cgls_steps=16)
    z = pi(pi_in)
    assert (z <= pi_in + 1e-6).all()
    torch.testing.assert_close(pi.reverse(z), pi_in, rtol=1e-3, atol=1e-4)

    # Fused SigmaPi4Layer roundtrip (no early collapse inside layer):
    # left-invertible when 2*nOutput >= nHidden >= 2*nInput (unsigned products).
    sp = SigmaPi4Layer(6, 16, 10, mode="householder", reduce_output=False)
    # Its Pi starts at exponents of a half, so the products of squares add up to one.
    x_sp = within_one(corners.clamp(0.05, 0.95)).square().transpose(-1, -2)
    torch.testing.assert_close(sp.reverse(sp(x_sp)), x_sp, rtol=1e-3, atol=1e-6)


def test_sigma4_negate_and_measure():
    pair = torch.tensor([[0.2, 0.2], [0.8, 0.1], [0.1, 0.8], [0.0, 0.0]])
    flipped = Sigma4.negate(pair)
    assert torch.equal(Sigma4.negate(flipped), pair)
    torch.testing.assert_close(flipped[1], torch.tensor([0.1, 0.8]))

    measured = Sigma4.measure(pair)
    # After Measure(), one lane is always zero and equal (0.2, 0.2) collapses to (0, 0).
    assert torch.allclose(measured[..., 0] * measured[..., 1], torch.zeros(4))
    torch.testing.assert_close(measured[0], torch.zeros(2))
    # Einstein subtraction matches tanh(F - A) for raw F, A passed as (tanh F, tanh A).
    raw = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    m_raw = Sigma4.measure(torch.tanh(raw))
    expected_v = torch.tanh(raw[:, 0] - raw[:, 1])
    expected = torch.stack((expected_v.clamp_min(0.0), (-expected_v).clamp_min(0.0)), -1)
    torch.testing.assert_close(m_raw, expected, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Exactness vs naive=True & zero-solve enforcement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape,mode", [
    ((6, 6), "householder"),
    ((6, 10), "householder"),
    ((10, 6), "householder"),
    ((6, 10), "givens"),
    ((10, 6), "givens"),
])
def test_sigma4_svd_matches_naive_pinv_and_forbids_solves(monkeypatch, shape, mode):
    n_in, n_out = shape
    sig = Sigma4(n_in, n_out, nonlinear=True, hasBias=True, mode=mode, naive=False)
    sig_naive = Sigma4(n_in, n_out, nonlinear=True, hasBias=True, mode=mode, naive=True)
    sig_naive.load_state_dict(sig.state_dict())

    x = torch.rand(5, n_in, 2) * 0.6 + 0.1
    x = x / x.sum((-1, -2), keepdim=True)  # one unit of evidence a reading, so no cap
    # Test forward + reverse against naive=True first
    y = sig(x)
    y_naive = sig_naive(x)
    torch.testing.assert_close(y, y_naive, rtol=1e-5, atol=1e-6)

    rx = sig.reverse(y)
    rx_naive = sig_naive.reverse(y)
    torch.testing.assert_close(rx, rx_naive, rtol=1e-4, atol=1e-5)
    if n_out >= n_in:
        torch.testing.assert_close(rx, x, rtol=1e-4, atol=1e-5)

    # Now forbid every torch.linalg solve + unit_solve on the live path.
    _forbid_solves(monkeypatch)
    x_g = x.detach().clone().requires_grad_(True)
    y_live = sig(x_g)
    rx_live = sig.reverse(y_live)
    (y_live.sum() + rx_live.sum()).backward()
    assert x_g.grad is not None and torch.isfinite(x_g.grad).all()


def test_pi4_matches_naive_and_enforces_contraction_without_solves(monkeypatch):
    pi = Pi4(6, 8, lane_dim=-2, free=False, contractive=True, cgls_steps=16, naive=False)
    pi_naive = Pi4(6, 8, lane_dim=-2, free=False, contractive=True, cgls_steps=16, naive=True)
    pi_naive.load_state_dict(pi.state_dict())

    m = torch.rand(4, 2, 6) * 0.8 + 0.1
    m = m / m.sum((-1, -2), keepdim=True)  # one unit of evidence a reading, so no cap
    z = pi(m)
    torch.testing.assert_close(z, pi_naive(m), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pi.reverse(z), pi_naive.reverse(z), rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(pi.reverse(z), m, rtol=1e-3, atol=1e-4)

    # Square contractive: identity 1, absorber 0, and z <= m elementwise
    pi_sq = Pi4(5, 5, lane_dim=-2, free=False, contractive=True, cgls_steps=16)
    m_sq = torch.rand(4, 2, 5)
    assert (pi_sq(m_sq) <= m_sq.clamp_min(1e-7) + 1e-6).all()
    abs_m = m_sq.clone()
    abs_m[:, 0, 2] = 0.0
    assert (pi_sq(abs_m)[:, 0, 2] <= 2e-6).all()

    _forbid_solves(monkeypatch)
    m_g = m.detach().clone().requires_grad_(True)
    (pi(m_g).sum() + pi.reverse(pi(m_g)).sum()).backward()
    assert m_g.grad is not None and torch.isfinite(m_g.grad).all()
    assert pi.d.grad is not None and torch.isfinite(pi.d.grad).all()


def test_sparse_pi4_and_sparse_sigma4_match_v3_without_unit_solve(monkeypatch):
    # Build SparsePi4 vs SparsePiLDU
    pi4 = SparsePi4(6, 6, 32, cgls_steps=16, naive=False)
    pi3 = SparsePiLDU(6, 6, 32)
    for row in range(6):
        pi4.add(row, row, 1.0)
        pi3.add(row, row, 1.0)
    edges = [(0, 2, 0.3), (1, 3, 0.25), (2, 4, 0.2), (3, 5, 0.35), (4, 1, 0.15)]
    for r, c, w in edges:
        pi4.add(r, c, w)
        pi3.add(r, c, w)
    pi3.load_state_dict(pi4.state_dict())

    m = torch.rand(6, 2) * 0.7 + 0.2
    inputs = torch.arange(6)
    rows = torch.arange(6)
    z4 = pi4(m, inputs, rows)
    z3 = pi3(m, inputs, rows)
    torch.testing.assert_close(z4, z3, rtol=1e-6, atol=1e-6)
    back4 = pi4.reverse(z4, inputs)
    back3 = pi3.reverse(z3, inputs)
    torch.testing.assert_close(back4, back3, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(back4, m, rtol=1e-3, atol=1e-4)

    # Build SparseSigma4 vs SelectedSigma (including L, D, U, twins, and floating owners)
    sig4 = SparseSigma4(6, 4, 4, symbols=6, cgls_steps=16, naive=False)
    sig3 = SelectedSigma(6, 4, 4, symbols=6)
    owners = torch.tensor([0, 1, 2, 3, 4, 5])
    sig4.owners = lambda: owners
    sig3.owners = lambda: owners
    table = torch.tensor([[0, 1, 7, 2], [1, 2, 8, 3], [2, 3, 9, -1], [3, 4, 5, -1]])
    sig4.select([0, 1, 2, 3], table)
    sig3.select([0, 1, 2, 3], table)
    with torch.no_grad():
        sig4.value.copy_(sig3.value)

    a = torch.randn(4, 3) * 0.25
    b4 = sig4.back(a)
    b3 = sig3.back(a)
    torch.testing.assert_close(b4, b3, rtol=1e-3, atol=1e-4)

    br4 = sig4.back_rows(a, torch.arange(6))
    br3 = sig3.back_rows(a, torch.arange(6))
    torch.testing.assert_close(br4, br3, rtol=1e-3, atol=1e-4)

    # Test 4-value lane back preserving disputed BOTH=(0.2, 0.2)
    lanes_4 = torch.tensor([[[0.2, 0.2]], [[0.6, 0.1]], [[0.1, 0.5]], [[0.3, 0.4]]])
    b4_lanes = sig4.back_lanes_4(lanes_4, torch.arange(6), charted=False)
    assert torch.isfinite(b4_lanes).all()
    assert b4_lanes[0, 0].abs().sum() > 0.01  # Not collapsed!

    # Enforce zero solves / zero unit_solve calls
    _forbid_solves(monkeypatch)
    sig4_g = sig4.back_rows(a.requires_grad_(True), torch.arange(6))
    pi4_g = pi4.reverse(z4.detach().requires_grad_(True), inputs)
    (sig4_g.sum() + pi4_g.sum()).backward()
    assert sig4.value.grad is not None and torch.isfinite(sig4.value.grad).all()


def _pcg_and_naive_actions(size, dtype):
    act_pcg = MeaningAction(2 * size, capacity=4, reflections=4).to(dtype)
    act_pcg.naive = False
    act_ref = MeaningAction(2 * size, capacity=4, reflections=4).to(dtype)
    act_ref.naive = True
    with torch.no_grad():
        act_pcg.readout.normal_(0.0, 0.6)
        act_pcg.groups.vectors.normal_(0.0, 1.0)
        act_ref.load_state_dict(act_pcg.state_dict())
    raw_val = (torch.rand(3, 2 * size) * 0.4 + 0.3).to(dtype)
    # Test coordinate masking by zeroing some input entries
    raw_val[1, 2] = 0.0
    raw_val[1, size + 5] = 0.0
    return act_pcg, act_ref, raw_val, torch.randn(3, 2 * size).to(dtype)


def test_meaning_action_householder_pcg_matches_naive_solve_ex(monkeypatch):
    size = 8
    group = torch.tensor([0, 1, 2], dtype=torch.long)

    # The whole spectrum, gains from exp(-4) to exp(4): the two solvers of one
    # system agree. Double precision, because at that condition neither
    # solver holds the bar in single precision.
    act_pcg, act_ref, raw_val, verb = _pcg_and_naive_actions(size, torch.float64)
    fwd = act_pcg(raw_val, verb, group=group, inverse=False)
    torch.testing.assert_close(act_pcg(fwd, verb, group=group, inverse=True),
                               act_ref(fwd, verb, group=group, inverse=True), rtol=1e-4, atol=1e-4)

    # The way back returns what went in where the way out stays inside the
    # cube: a gain of at most e on a chart of norm about one keeps every
    # coordinate clear of the rails, where single precision holds no value.
    act_pcg, act_ref, raw_val, verb = _pcg_and_naive_actions(size, torch.float32)
    with torch.no_grad():
        verb = verb / F.linear(verb, act_pcg.readout).abs().max().clamp_min(1.0)
    fwd = act_pcg(raw_val, verb, group=group, inverse=False)
    inv_pcg = act_pcg(fwd, verb, group=group, inverse=True)
    inv_ref = act_ref(fwd, verb, group=group, inverse=True)
    torch.testing.assert_close(inv_pcg, inv_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(inv_pcg, raw_val, rtol=1e-4, atol=1e-4)

    _forbid_solves(monkeypatch)
    fwd_g = fwd.detach().clone().requires_grad_(True)
    inv_live = act_pcg(fwd_g, verb, group=group, inverse=True)
    inv_live.sum().backward()
    assert torch.isfinite(act_pcg.readout.grad).all()
    assert torch.isfinite(act_pcg.groups.vectors.grad).all()


# ---------------------------------------------------------------------------
# 3. Fullgraph Dynamo & MPS Inductor compilation + gradient flow
# ---------------------------------------------------------------------------

def test_sigma4_pi4_stack_and_sparse_compile_fullgraph():
    from torch._dynamo.testing import CompileCounter
    dev = _device()

    torch._dynamo.reset()
    stack = SigmaPi4Stack(8, 6, hidden=12, pairs=2, reduce_output=True).to(dev)
    x = torch.rand(4, 2, 8, device=dev) * 0.8 + 0.1
    # Initially outputs exact zeros (zero=True on final stage)
    assert torch.equal(stack(x), torch.zeros(4, 6, device=dev))
    # One gradient step teaches non-zero outputs and exercises reverse
    opt = torch.optim.Adam(stack.parameters(), lr=0.05)
    target = torch.tanh(torch.randn(4, 6, device=dev))
    for _ in range(3):
        opt.zero_grad()
        loss = (stack(x) - target).square().mean()
        loss.backward()
        opt.step()
    assert float(stack(x).abs().sum()) > 0.0
    assert torch.isfinite(stack.reverse(stack(x))).all()

    counter = CompileCounter()
    compiled = torch.compile(stack, backend=counter, fullgraph=True, dynamic=True)
    for b in (3, 5, 8, 17):
        xb = torch.rand(b, 2, 8, device=dev) * 0.8 + 0.1
        torch.testing.assert_close(compiled(xb), stack(xb), rtol=1e-5, atol=1e-5)
    assert counter.frame_count == 1
    torch._dynamo.reset()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_sigma4_pi4_mps_inductor_fullgraph():
    os.environ.setdefault("BASICMODEL_MPS_IOBUF", "16")
    os.environ.setdefault("BASICMODEL_MPS_FUSE", "64")
    os.environ.setdefault("BASICMODEL_MPS_REALIZE", "8")
    import util
    import torch._inductor.config as inductor_config
    util.configure_metal_fusion(inductor_config, lambda *_a: None)

    torch.compiler.reset()
    dev = torch.device("mps")
    sig = Sigma4(16, 24, mode="householder", lane_dim=-1).to(dev)
    pi = Pi4(16, 16, lane_dim=-2, free=False, cgls_steps=8).to(dev)
    x_s = torch.rand(4, 16, 2, device=dev) * 0.6 + 0.1
    x_p = torch.rand(4, 2, 16, device=dev) * 0.7 + 0.2
    # One unit of evidence a reading, so that the cap does not act.
    x_s, x_p = ((x / x.sum((-1, -2), keepdim=True)).requires_grad_(True) for x in (x_s, x_p))

    c_sig = torch.compile(lambda t: sig.reverse(sig(t)), backend="inductor", fullgraph=True)
    c_pi = torch.compile(lambda t: pi.reverse(pi(t)), backend="inductor", fullgraph=True)

    out_s = c_sig(x_s)
    out_p = c_pi(x_p)
    torch.testing.assert_close(out_s, x_s, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_p, x_p, rtol=1e-3, atol=1e-4)
    (out_s.sum() + out_p.sum()).backward()
    assert torch.isfinite(x_s.grad).all() and torch.isfinite(x_p.grad).all()
    torch.compiler.reset()


def test_free_pi4_holds_each_products_exponents_to_an_l1_budget_of_one():
    """FormalSpec 3.2.3.3: every product row of a free Pi obeys
    ``sum_j |w_ij| <= 1``, on both the direct read and the frame a local
    session publishes. A row within the budget is not rescaled, a
    disconnected exponent stays zero, and each product stays in ``[0, 1]``."""
    from LocalLearning import LocalLearningSession

    stage = SigmaPi4Layer(3, 5, 2)
    pi = stage.pi
    with torch.no_grad():
        pi.raw.copy_(torch.rand_like(pi.raw) * 4. - 2.)
        pi.raw[0, :, 0] = torch.tensor([.25, 0., -.25, 0., 0., .125])
        pi.raw[0, 2, 1] = 0.
    stored = pi.raw[0].T.detach().abs()
    assert stored.sum(-1)[1:].min() > 1.

    def check(w, exact=True):
        assert w.min() >= 0.
        assert w.sum(-1).max() <= 1. + 1e-6
        torch.testing.assert_close(w[0], stored[0], atol=1e-6, rtol=0)
        # A frame rebuilds a zero from its factors, to rounding.
        assert w[1, 2] == 0. if exact else w[1, 2] < 1e-6
        over = stored.sum(-1) > 1.
        torch.testing.assert_close(w[over], stored[over] / stored[over].sum(-1, keepdim=True),
                                   atol=1e-6, rtol=0)

    check(pi.coefficients().detach())
    with torch.no_grad():
        check(pi.operator().weight)
        x = torch.rand(7, 2, 3)
        out = pi(x)
        assert out.min() >= 0. and out.max() <= 1.

    LocalLearningSession(stage, .1)
    assert getattr(pi, '_factor_learning', False)
    with torch.no_grad():
        check(pi.operator().weight.to(stored), exact=False)
        out = pi(x)
        assert out.min() >= 0. and out.max() <= 1.
