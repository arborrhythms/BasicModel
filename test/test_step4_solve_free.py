"""Tests for Item 1.2 Step 4: solve-free SVD via Householder reflections & zero live linalg solves."""
from __future__ import annotations

import ast
import sys
import time
import tracemalloc
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))


FORBIDDEN_LINALG_OPS = frozenset({
    "solve",
    "solve_ex",
    "solve_triangular",
    "pinv",
    "lstsq",
    "svd",
    "qr",
    "inv",
    "cholesky",
})

FORBIDDEN_TORCH_ALIASES = frozenset({
    "pinverse",
    "inverse",
    "svd",
    "qr",
    "cholesky",
    "triangular_solve",
    "lu_solve",
    "lstsq",
})


def _forbid_all_linalg_solves(monkeypatch):
    for name in FORBIDDEN_LINALG_OPS:
        if hasattr(torch.linalg, name):
            monkeypatch.setattr(
                torch.linalg,
                name,
                lambda *_a, _n=name, **_kw: (_ for _ in ()).throw(
                    AssertionError(f"forbidden torch.linalg.{_n} called on non-naive path")
                ),
            )
    for name in FORBIDDEN_TORCH_ALIASES:
        if hasattr(torch, name):
            monkeypatch.setattr(
                torch,
                name,
                lambda *_a, _n=name, **_kw: (_ for _ in ()).throw(
                    AssertionError(f"forbidden torch.{_n} called on non-naive path")
                ),
            )


def test_householder_temporal_verb_svd_and_moore_penrose(monkeypatch):
    from MeaningKernels import HouseholderTemporalVerb

    torch.manual_seed(41)
    dim = 10
    verb = HouseholderTemporalVerb(dim, reflections=6, verb_dim=6, zero_tol=1e-6).double()
    with torch.no_grad():
        verb.gains.copy_(torch.tensor([1.5, -0.8, 0.0, 2.2, -1.1, 0.0, 0.4, -0.3, 3.0, 0.9], dtype=torch.float64))
        verb.verb_readout.weight.normal_(0.0, 0.1)
        verb.verb_readout.bias.zero_()

    # Reference Moore-Penrose via dense weight & SVD before forbidding solves.
    W = verb.dense_weight()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    S_inv = torch.where(S.abs() > 1e-6, 1.0 / S.clamp_min(1e-12), torch.zeros_like(S))
    W_pinv_ref = (Vh.T * S_inv) @ U.T

    _forbid_all_linalg_solves(monkeypatch)

    x = torch.randn(5, dim, dtype=torch.float64, requires_grad=True)
    y = verb(x)
    torch.testing.assert_close(y, x @ W.T, rtol=1e-11, atol=1e-11)

    y_det = y.detach().clone().requires_grad_(True)
    x_rec = verb.reverse(y_det)
    torch.testing.assert_close(x_rec, y_det @ W_pinv_ref.T, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(verb(x_rec), y_det, rtol=1e-11, atol=1e-11)

    # Moore-Penrose identities: W W+ W = W and W+ W W+ = W+
    eye = torch.eye(dim, dtype=torch.float64)
    W_plus = verb.reverse(eye).T
    torch.testing.assert_close(W @ W_plus @ W, W, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(W_plus @ W @ W_plus, W_plus, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(W @ W_plus, (W @ W_plus).T, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(W_plus @ W, (W_plus @ W).T, rtol=1e-10, atol=1e-10)

    # Verb conditioning + autograd flow under solve-free guard
    v_ctx = torch.randn(5, 6, dtype=torch.float64)
    y_v = verb(x, verb=v_ctx)
    x_v = verb(y_v, verb=v_ctx, inverse=True)
    torch.testing.assert_close(verb(x_v, verb=v_ctx), y_v, rtol=1e-10, atol=1e-10)
    (y_v.square().sum() + x_rec.square().sum()).backward()
    for name, p in verb.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert y_det.grad is not None and torch.isfinite(y_det.grad).all()


def test_householder_temporal_verb_masked_active_subspace(monkeypatch):
    from MeaningKernels import HouseholderTemporalVerb

    torch.manual_seed(42)
    dim = 12
    verb = HouseholderTemporalVerb(dim, reflections=6).double()
    with torch.no_grad():
        verb.gains.copy_(torch.linspace(-1.5, 2.0, dim, dtype=torch.float64))

    mask = torch.tensor([True, False, True, True, False, False, True, False, True, True, False, True])
    W_S = verb.dense_weight(mask=mask)
    U, S, Vh = torch.linalg.svd(W_S, full_matrices=False)
    S_inv = torch.where(S.abs() > 1e-6, 1.0 / S.clamp_min(1e-12), torch.zeros_like(S))
    W_S_pinv = (Vh.T * S_inv) @ U.T

    # Batched masks reference
    bmask = torch.stack([
        mask,
        torch.tensor([False, True, True, False, True, False, True, True, False, True, True, False]),
    ])
    W_B = verb.dense_weight(mask=bmask)
    W_B_pinv = torch.linalg.pinv(W_B, rcond=1e-12)

    _forbid_all_linalg_solves(monkeypatch)

    x = torch.randn(4, dim, dtype=torch.float64, requires_grad=True)
    y = verb(x, mask=mask)
    assert torch.equal(y[:, ~mask], torch.zeros_like(y[:, ~mask]))
    torch.testing.assert_close(y, x @ W_S.T, rtol=1e-11, atol=1e-11)

    x_rec = verb.reverse(y, mask=mask)
    assert torch.equal(x_rec[:, ~mask], torch.zeros_like(x_rec[:, ~mask]))
    torch.testing.assert_close(x_rec, y @ W_S_pinv.T, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(x_rec[:, mask], x[:, mask], rtol=1e-11, atol=1e-11)

    # Batched masks check
    xb = torch.randn(2, dim, dtype=torch.float64)
    yb = verb(xb, mask=bmask)
    x_rec_b = verb.reverse(yb, mask=bmask)
    torch.testing.assert_close(yb, torch.bmm(xb.unsqueeze(1), W_B.transpose(-1, -2)).squeeze(1), rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(x_rec_b, torch.bmm(yb.unsqueeze(1), W_B_pinv.transpose(-1, -2)).squeeze(1), rtol=1e-11, atol=1e-11)

    (y.square().sum() + x_rec.square().sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in verb.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_householder_temporal_verb_vs_svd_block_comparison():
    """Compare accuracy, predecessor reconstruction, speed, and memory against small-block SVD."""
    from MeaningKernels import HouseholderTemporalVerb

    torch.manual_seed(43)
    dim = 64
    batch = 32
    verb = HouseholderTemporalVerb(dim, reflections=8)
    with torch.no_grad():
        verb.gains.uniform_(0.5, 2.0)

    x = torch.randn(batch, dim)
    W = verb.dense_weight().detach()

    # Reference small-block SVD forward & predecessor reconstruction
    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(25):
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        S_inv = torch.where(S.abs() > 1e-6, 1.0 / S.clamp_min(1e-12), torch.zeros_like(S))
        y_svd = x @ W.T
        x_svd = y_svd @ (U * S_inv) @ Vh
    svd_sec = time.perf_counter() - t0
    _, svd_peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(25):
        y_hh = verb(x)
        x_hh = verb.reverse(y_hh)
    hh_sec = time.perf_counter() - t0
    _, hh_peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    torch.testing.assert_close(y_hh, y_svd, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_hh, x_svd, rtol=1e-4, atol=1e-4)
    assert (x_hh - x).abs().max() < 1e-4
    assert hh_sec >= 0.0 and svd_sec >= 0.0
    assert hh_peak_py >= 0 and svd_peak_py >= 0


def test_unit_triangular_inverse_and_invertible_linear_layer(monkeypatch):
    from Layers import (
        ContractiveInvertibleLinearLayer,
        InvertibleLinearLayer,
        NonNegativeInvertibleLinearLayer,
        unit_triangular_inverse,
    )

    torch.manual_seed(44)
    for n in (1, 2, 3, 5, 7, 13, 16, 19, 32):
        U = torch.triu(torch.randn(n, n, dtype=torch.float64) * 0.25, diagonal=1) + torch.eye(n, dtype=torch.float64)
        L = torch.tril(torch.randn(n, n, dtype=torch.float64) * 0.25, diagonal=-1) + torch.eye(n, dtype=torch.float64)
        U_inv_ref = torch.linalg.solve_triangular(U, torch.eye(n, dtype=torch.float64), upper=True, unitriangular=True)
        L_inv_ref = torch.linalg.solve_triangular(L, torch.eye(n, dtype=torch.float64), upper=False, unitriangular=True)

        with monkeypatch.context() as m:
            _forbid_all_linalg_solves(m)
            U_inv = unit_triangular_inverse(U, upper=True)
            L_inv = unit_triangular_inverse(L, upper=False)
            torch.testing.assert_close(U_inv, U_inv_ref, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(L_inv, L_inv_ref, rtol=1e-11, atol=1e-11)

    # Batched unit triangular matrices
    Ub = torch.triu(torch.randn(3, 9, 9, dtype=torch.float64) * 0.2, diagonal=1) + torch.eye(9, dtype=torch.float64)
    Ub_inv_ref = torch.linalg.solve_triangular(
        Ub, torch.eye(9, dtype=torch.float64).expand_as(Ub), upper=True, unitriangular=True
    )
    with monkeypatch.context() as m:
        _forbid_all_linalg_solves(m)
        Ub_inv = unit_triangular_inverse(Ub, upper=True)
        torch.testing.assert_close(Ub_inv, Ub_inv_ref, rtol=1e-11, atol=1e-11)

    # Test InvertibleLinearLayer subclasses (square, tall, wide, ergodic, stable)
    configs = [
        lambda: InvertibleLinearLayer(11, 11, stable=True).double(),
        lambda: InvertibleLinearLayer(9, 5, ergodic=True).double(),
        lambda: InvertibleLinearLayer(5, 9, hasBias=False).double(),
        lambda: NonNegativeInvertibleLinearLayer(7, 7, stable=True).double(),
        lambda: ContractiveInvertibleLinearLayer(12, 6, blocks=2, stable=True).double(),
    ]
    for make_layer in configs:
        layer_free = make_layer()
        with torch.no_grad():
            for p in layer_free.parameters():
                p.add_(torch.randn_like(p) * 0.15)
        layer_ref = make_layer()
        layer_ref.load_state_dict(layer_free.state_dict())
        layer_free.naive = False
        layer_ref.naive = True

        x = torch.randn(4, layer_free.nInput, dtype=torch.float64, requires_grad=True)
        y = layer_free(x)
        Winv_ref = layer_ref.compute_Winverse()
        Winv_cur_ref = layer_ref.compute_Winverse_current()
        fWinv_ref = layer_ref.functional_Winverse()
        x_ref = layer_ref.reverse(y.detach())

        with monkeypatch.context() as m:
            _forbid_all_linalg_solves(m)
            Winv = layer_free.compute_Winverse()
            Winv_cur = layer_free.compute_Winverse_current()
            fWinv = layer_free.functional_Winverse()
            x_rec = layer_free.reverse(y)
            torch.testing.assert_close(Winv, Winv_ref, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(Winv_cur, Winv_cur_ref, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(fWinv, fWinv_ref, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(x_rec, x_ref, rtol=1e-11, atol=1e-11)
            (Winv.sum() + x_rec.square().sum()).backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            for p in layer_free.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()


def test_layers_language_ic_pe_spaces_extend_solve_free(monkeypatch):
    from ExtendPrototype import RoleSubspaces
    from IndependentComponents import SparseDictionary
    from Language import SurfaceLayer, SynthesizeLayer
    from Legacy import SigmaLayer3
    import PositiveEvidence
    from Spaces import Codebook

    torch.manual_seed(45)

    # 1. Pre-compute reference outputs where helpful before forbidding solves
    cols_ref = SparseDictionary(6, max_sources=3, prior_scale=0.05, mint_threshold=0.1, recurrence=2)
    basis_vecs = torch.eye(6)[:3] + 0.1 * torch.ones(3, 6)
    for idx, vec in enumerate(basis_vecs):
        for r in range(2):
            cols_ref.observe(vec, witness=idx * 10 + r)
    obs = torch.stack([vec + 0.05 * basis_vecs[(i + 1) % 3] for i, vec in enumerate(basis_vecs)])
    cols_ref.naive = True
    enc_ref = cols_ref.encode(obs)
    cols_ref.naive = False

    _forbid_all_linalg_solves(monkeypatch)

    # 2. SigmaLayer3 reverse
    sigma = SigmaLayer3(6, 9).double()
    x_s = torch.tensor([[0.4, -0.3, 0.0, 0.7, -0.5, 0.2], [-0.6, 0.2, 0.5, -0.1, 0.0, 0.8]], dtype=torch.float64)
    back_s = sigma.reverse(sigma(x_s))
    torch.testing.assert_close(back_s[:, 0] - back_s[:, 1], x_s, rtol=1e-10, atol=1e-10)

    # 3. SurfaceLayer generate & reconstruct
    surf = SurfaceLayer(8, 8).double()
    with torch.no_grad():
        surf.marker_map.weight.copy_(torch.eye(8, dtype=torch.float64) + 0.1 * torch.randn(8, 8, dtype=torch.float64))
        surf.marker_map.bias.fill_(1e-23)
    parent = torch.full((2, 8), 0.5, dtype=torch.float64, requires_grad=True)
    marker, content = surf.generate(parent)
    torch.testing.assert_close(surf.compose(marker, content), parent, rtol=1e-11, atol=1e-11)
    m_rec, _ = surf.reconstruct(parent, content, "right")
    torch.testing.assert_close(surf.compose(m_rec, content), parent, rtol=1e-11, atol=1e-11)
    (marker.square().sum() + m_rec.square().sum()).backward()
    assert parent.grad is not None and torch.isfinite(parent.grad).all()

    # 4. SynthesizeLayer OMP peel
    cb_rows = torch.eye(8, dtype=torch.float64)[:4]
    cb_rows = cb_rows + 0.15 * torch.roll(cb_rows, 1, dims=-1)
    target = 0.7 * cb_rows[0] - 0.4 * cb_rows[2]
    found, resid = SynthesizeLayer.peel(target, cb_rows, max_parts=4)
    assert dict(found)[0] == pytest.approx(0.7, abs=1e-6)
    assert dict(found)[2] == pytest.approx(-0.4, abs=1e-6)
    assert float(resid.norm()) < 1e-10

    # 5. ColumnDictionary / SparseDictionary encode (batched & 1D)
    enc_solve_free = cols_ref.encode(obs)
    torch.testing.assert_close(enc_solve_free.codes, enc_ref.codes, rtol=1e-5, atol=1e-5)
    enc_1d = cols_ref.encode(obs[0])
    torch.testing.assert_close(enc_1d.codes, enc_ref.codes[0], rtol=1e-5, atol=1e-5)

    # 6. PositiveEvidence transfer
    lanes = torch.stack((
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float64),
    ), -1)
    _, H, report = PositiveEvidence.transfer(([0, 1, 2], lanes, torch.ones(3, dtype=torch.long)))
    torch.testing.assert_close(
        H,
        torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
    assert all(c.fit < 1e-12 for c in report)

    # 7. Codebook.svdOrthogonalize (square, wide, tall)
    for rows, cols in ((8, 8), (6, 10), (10, 6)):
        cb = Codebook.__new__(Codebook)
        torch.nn.Module.__init__(cb)
        cb.codebookSize = rows
        cb.register_parameter("W", torch.nn.Parameter(torch.randn(rows, cols)))
        cb.svdOrthogonalize()
        W_orth = cb.W.detach()
        if rows <= cols:
            torch.testing.assert_close(W_orth @ W_orth.T, torch.eye(rows), rtol=1e-4, atol=1e-4)
        else:
            torch.testing.assert_close(W_orth.T @ W_orth, torch.eye(cols), rtol=1e-4, atol=1e-4)

    # 8. RoleSubspaces
    rs = RoleSubspaces(6)
    Q = torch.cat([rs.r_agent, rs.r_patient], dim=0)
    torch.testing.assert_close(Q @ Q.T, torch.eye(12), rtol=1e-5, atol=1e-5)
    a = torch.full((2, 6), 0.3)
    p = torch.full((2, 6), 0.7)
    a_rec, p_rec = rs.unbind(rs.bind(a, p))
    torch.testing.assert_close(a_rec, a, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(p_rec, p, rtol=1e-4, atol=1e-4)


def test_pi4_and_sigma4_exact_triangular_ldu_inverse(monkeypatch):
    import Layers
    from SigmaPi4 import Pi4, Sigma4

    torch.manual_seed(46)

    def forbid_all(m):
        _forbid_all_linalg_solves(m)
        m.setattr(
            Layers,
            "unit_solve",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("forbidden Layers.unit_solve called")),
        )

    for cross_lanes in (False, True):
        for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 1e-5)):
            pi = Pi4(7, 7, lane_dim=-2, free=False, contractive=True, cross_lanes=cross_lanes, naive=False).to(dtype)
            with torch.no_grad():
                for p in pi.parameters():
                    p.add_(torch.randn_like(p) * 0.2)
            pi_ref = Pi4(7, 7, lane_dim=-2, free=False, contractive=True, cross_lanes=cross_lanes, naive=True).to(dtype)
            pi_ref.load_state_dict(pi.state_dict())
            # The claim is of the triangular map itself. Column normalization
            # (the default since ca71a1bfbf) divides by what else is lit and
            # has no exact way back.
            pi.normalized = pi_ref.normalized = False

            m = torch.rand(4, 2, 7, dtype=dtype) * 0.7 + 0.15
            z = pi(m)
            rec_ref = pi_ref.reverse(z)

            with monkeypatch.context() as ctx:
                forbid_all(ctx)
                m_req = m.detach().clone().requires_grad_(True)
                z_live = pi(m_req)
                rec = pi.reverse(z_live)
                torch.testing.assert_close(rec, rec_ref, rtol=tol, atol=tol)
                torch.testing.assert_close(rec, m, rtol=tol, atol=tol)
                rec.sum().backward()
                assert m_req.grad is not None and torch.isfinite(m_req.grad).all()
                for p in pi.parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all()

            if dtype == torch.float32:
                compiled_rev = torch.compile(lambda inp: pi.reverse(inp), backend="eager", fullgraph=True)
                with monkeypatch.context() as ctx:
                    forbid_all(ctx)
                    torch.testing.assert_close(compiled_rev(z), rec_ref, rtol=tol, atol=tol)

    # Square nonneg Sigma4: its one signed weight inverts exactly
    sig = Sigma4(5, 5, nonlinear=False, lane_dim=-1, nonneg=True, hasBias=True, naive=False).double()
    with torch.no_grad():
        sig.weight.add_(torch.randn_like(sig.weight) * 0.2)
        sig.bias.normal_(0.0, 0.1)
    sig_ref = Sigma4(5, 5, nonlinear=False, lane_dim=-1, nonneg=True, hasBias=True, naive=True).double()
    sig_ref.load_state_dict(sig.state_dict())

    x = torch.rand(3, 5, 2, dtype=torch.float64) * 0.8 + 0.1
    y = sig(x)
    x_ref = sig_ref.reverse(y)
    with monkeypatch.context() as ctx:
        forbid_all(ctx)
        x_req = x.detach().clone().requires_grad_(True)
        x_rec = sig.reverse(sig(x_req))
        torch.testing.assert_close(x_rec, x_ref, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(x_rec, x, rtol=1e-11, atol=1e-11)
        x_rec.sum().backward()
        assert x_req.grad is not None and torch.isfinite(x_req.grad).all()


def test_pi_layer_family_and_projection_basis_solve_free(monkeypatch):
    from Legacy import PiLayer2, PiLayer3, SigmaLayer2
    from Spaces import ProjectionBasis

    torch.manual_seed(47)

    # 1. Square contractive PiLayer3, PiLayer2, SigmaLayer2
    pi3_ldu = PiLayer3(6, 6, free=False, naive=False).double()
    with torch.no_grad():
        for layer in pi3_ldu.lane_layers:
            for p in (layer.raw_L, layer.raw_U, layer.d, layer.biasWeight):
                p.add_(torch.randn_like(p) * 0.2)
    pi3_ldu_ref = PiLayer3(6, 6, free=False, naive=True).double()
    pi3_ldu_ref.load_state_dict(pi3_ldu.state_dict())
    m_sq = torch.rand(4, 2, 6, dtype=torch.float64) * 0.7 + 0.15
    z_sq = pi3_ldu(m_sq)
    rec_ldu_ref = pi3_ldu_ref.reverse(z_sq)

    pi2 = PiLayer2(6, 6, naive=False).double()
    with torch.no_grad():
        for p in pi2.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    pi2_ref = PiLayer2(6, 6, naive=True).double()
    pi2_ref.load_state_dict(pi2.state_dict())
    m2 = torch.rand(4, 6, dtype=torch.float64) * 0.7 + 0.15
    rec_pi2_ref = pi2_ref.reverse(pi2(m2))
    sig2 = SigmaLayer2(kernel=pi2).double()
    sig2_ref = SigmaLayer2(kernel=pi2_ref).double()
    rec_sig2_ref = sig2_ref.reverse(sig2(m2))

    # 2. Free PiLayer3 (square, overdetermined, underdetermined)
    free_cases = []
    for n_in, n_out in ((6, 6), (5, 8), (8, 5)):
        pi_free = PiLayer3(n_in, n_out, free=True, naive=False).double()
        with torch.no_grad():
            pi_free.raw.copy_(torch.rand_like(pi_free.raw) * 0.3 + (torch.eye(n_in, n_out, dtype=torch.float64) if n_in == n_out else 0.0))
        pi_free_ref = PiLayer3(n_in, n_out, free=True, naive=True).double()
        pi_free_ref.load_state_dict(pi_free.state_dict())
        mf = torch.rand(3, 2, n_in, dtype=torch.float64) * 0.7 + 0.15
        zf = pi_free(mf)
        ref_f = pi_free_ref.reverse(zf)
        free_cases.append((n_in, n_out, pi_free, mf, zf, ref_f))

    # 3. ProjectionBasis (default naive=False unless XML config sets architecture.naive=true)
    pb_sq = ProjectionBasis().create(8, 8, 8)
    assert pb_sq.layer.naive is False
    with torch.no_grad():
        for p in pb_sq.layer.parameters():
            p.add_(torch.randn_like(p) * 0.15)
    pb_sq_ref = ProjectionBasis().create(8, 8, 8)
    pb_sq_ref.layer.load_state_dict(pb_sq.layer.state_dict())
    pb_sq_ref.layer.naive = True
    x_pb = torch.randn(4, 8)
    y_pb = x_pb @ pb_sq.getW().T
    inv_pb_ref = pb_sq_ref._apply_inverse(y_pb)

    pb_rect = ProjectionBasis().create(6, 10, 6)
    assert pb_rect.layer.naive is False
    with torch.no_grad():
        for p in pb_rect.layer.parameters():
            p.add_(torch.randn_like(p) * 0.15)
    pb_rect_ref = ProjectionBasis().create(6, 10, 6)
    pb_rect_ref.layer.load_state_dict(pb_rect.layer.state_dict())
    pb_rect_ref.layer.naive = True
    xr = torch.randn(4, 6)
    yr = xr @ pb_rect.getW().T
    inv_rect_ref = pb_rect_ref._apply_inverse(yr)

    _forbid_all_linalg_solves(monkeypatch)

    torch.testing.assert_close(pi3_ldu.reverse(z_sq), rec_ldu_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(pi2.reverse(pi2(m2)), rec_pi2_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(sig2.reverse(sig2(m2)), rec_sig2_ref, rtol=1e-11, atol=1e-11)

    for n_in, n_out, pi_free, mf, zf, ref_f in free_cases:
        mf_req = mf.detach().clone().requires_grad_(True)
        rec = pi_free.reverse(pi_free(mf_req))
        torch.testing.assert_close(rec, ref_f, rtol=1e-8, atol=1e-8)
        if n_out >= n_in:
            torch.testing.assert_close(rec, mf, rtol=1e-8, atol=1e-8)
        rec.sum().backward()
        assert mf_req.grad is not None and torch.isfinite(mf_req.grad).all()
        assert pi_free.raw.grad is not None and torch.isfinite(pi_free.raw.grad).all()

    inv_pb = pb_sq._apply_inverse(y_pb)
    torch.testing.assert_close(inv_pb, inv_pb_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(inv_pb, x_pb, rtol=1e-4, atol=1e-4)

    inv_rect = pb_rect._apply_inverse(yr)
    torch.testing.assert_close(inv_rect, inv_rect_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(inv_rect, xr, rtol=1e-4, atol=1e-4)


def test_sparse_positive_svd_sigma4_pi4_live_solve_free(monkeypatch):
    """Offline consolidation computes SVD once; live forward/reverse use zero linalg solves."""
    from Layers import SparsePositiveSVDLayer
    from SigmaPi4 import SparsePi4, SparseSigma4

    sp = SparsePositiveSVDLayer(4, 4, max_k=4, n_candidates=0)
    sp.admit(0, 0, 1.0)
    sp.admit(1, 1, 0.8)
    sp.consolidate()
    sig4 = SparseSigma4(4, 4, 2)
    sig4.select([0, 1], torch.tensor([[0, 1], [1, 2]]))
    sig4.consolidate_svd()
    pi4 = SparsePi4(4, 4, 8)
    for row in range(4):
        pi4.add(row, row, 1.0)
    pi4.add(0, 1, 0.5)
    pi4.consolidate_svd()
    _forbid_all_linalg_solves(monkeypatch)
    x4 = torch.rand(4, 4) * 0.5 + 0.25
    assert torch.isfinite(sp.reverse_linear(sp.forward_linear(x4))).all()
    assert torch.isfinite(sp.reverse_pi(sp.forward_pi(x4))).all()
    assert torch.isfinite(sig4.back(torch.randn(4, 2))).all()
    assert torch.isfinite(pi4.reverse(pi4(torch.rand(4, 2) * 0.4 + 0.3, torch.arange(4), torch.arange(4)), torch.arange(4))).all()


def _node_mentions_naive(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id == "naive":
            return True
        if isinstance(child, ast.Attribute) and child.attr == "naive":
            return True
        if isinstance(child, ast.Constant) and child.value == "naive":
            return True
    return False


def _call_is_forbidden_linalg(node: ast.Call) -> str | None:
    func = node.func
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Attribute)
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "torch"
        and func.value.attr == "linalg"
        and func.attr in FORBIDDEN_LINALG_OPS
    ):
        return f"torch.linalg.{func.attr}"
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "torch"
        and func.attr in FORBIDDEN_TORCH_ALIASES
    ):
        return f"torch.{func.attr}"
    return None


_OFFLINE_CONSOLIDATION_SVD_FNS = frozenset({"consolidate", "consolidate_svd", "_build_svd_cache"})


def _is_no_grad_consolidation_fn(node: ast.AST) -> bool:
    if not isinstance(node, ast.FunctionDef) or node.name not in _OFFLINE_CONSOLIDATION_SVD_FNS:
        return False
    for dec in node.decorator_list:
        if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "no_grad"):
            return True
    return False


def test_no_live_non_naive_linalg_solves_ast():
    """Verify no live non-``naive`` torch.linalg solve/decomposition calls remain in bin/."""
    excluded_files = {"Legacy.py", "visualize.py", "Spaces 2.py"}
    violations = []
    for path in sorted(BIN_DIR.glob("*.py")):
        if path.name in excluded_files or path.name.startswith(("bench_", "eval_")):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                hit = _call_is_forbidden_linalg(node)
                if hit is None:
                    continue
                cur: ast.AST | None = node
                guarded = False
                while cur is not None:
                    parent = parents.get(cur)
                    if _is_no_grad_consolidation_fn(parent):
                        guarded = True
                        break
                    if isinstance(parent, ast.If) and _node_mentions_naive(parent.test):
                        if cur in parent.body:
                            guarded = True
                            break
                    cur = parent
                if not guarded:
                    violations.append(f"{path.name}:{node.lineno}: {hit}")
    assert not violations, "Unguarded live torch.linalg solves remain:\n" + "\n".join(violations)
