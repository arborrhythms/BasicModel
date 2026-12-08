"""Tests for the shared SparsePositiveSVDLayer on Layer and architecture.candidateNodes."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch._dynamo
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(ROOT / "bin"))

from Layers import SparsePositiveSVDLayer
import util


def _init_default_xml():
    model_xml = ROOT / "data" / "model.xml"
    util.init_config(path=str(model_xml), defaults_path=str(model_xml))


def test_sparse_positive_svd_sigma_pi_monotonicity_and_reverse():
    _init_default_xml()
    # Sigma mode (K=8), including unit pass-through and non-negative monotonicity
    sigma_layer = SparsePositiveSVDLayer(8, 8, max_k=8)
    assert sigma_layer.n_candidates == 8
    sigma_layer.admit(0, 0, 0.5)
    sigma_layer.admit(0, 1, 0.5)
    sigma_layer.admit(1, 2, 1.0)
    sigma_layer.admit(2, 3, 0.25)
    sigma_layer.admit(2, 4, 0.5)
    sigma_layer.consolidate()
    assert sigma_layer._svd_active

    x_low = torch.tensor([[0.25, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5, 0.5]])
    x_high = torch.tensor([[0.5, 0.5, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5]])
    with torch.no_grad():
        y_low = sigma_layer(x_low, mode="sigma")
        y_high = sigma_layer(x_high, mode="sigma")
        assert (y_high[:, :3] >= y_low[:, :3]).all()
        assert (y_low[:, 3:] == 0.0).all()

        x_active = torch.tensor([[0.5, 0.25, 0.75, 0.5, 0.5, 0.0, 0.0, 0.0]])
        y_sig = sigma_layer.forward_linear(x_active)
        x_rec = sigma_layer.reverse_linear(y_sig)
        w_dense = sigma_layer.forward_linear(torch.eye(8))[:, :8].T.contiguous()
        pinv_ref = y_sig[:, :8] @ torch.linalg.pinv(w_dense, rcond=sigma_layer.rcond).T
        torch.testing.assert_close(x_rec, pinv_ref, rtol=2.0 ** -12, atol=2.0 ** -12)
        torch.testing.assert_close(sigma_layer.forward_linear(x_rec), y_sig, rtol=2.0 ** -12, atol=2.0 ** -12)
        assert float(x_rec[0, 2]) == pytest.approx(0.75, abs=2.0 ** -12)

    # Pi mode (K=16) log-domain product, unit pass-through, absorber, and reverse
    pi_layer = SparsePositiveSVDLayer(8, 4, max_k=16)
    pi_layer.admit(0, 0, 0.5)
    pi_layer.admit(0, 1, 0.5)
    pi_layer.admit(1, 2, 1.0)
    pi_layer.admit(2, 3, 0.25)
    pi_layer.admit(2, 4, 0.5)
    pi_layer.consolidate()

    with torch.no_grad():
        m_low = pi_layer(x_low, mode="pi")
        m_high = pi_layer(x_high, mode="pi")
        assert (m_high[:, :3] >= m_low[:, :3]).all()
        assert float(m_low[0, 1]) == pytest.approx(0.5, abs=2.0 ** -16)
        assert (m_low[:, 3:] == 0.0).all()

        zeroed = x_low.clone()
        zeroed[0, 1] = 0.0
        assert float(pi_layer.forward_pi(zeroed)[0, 0]) == 0.0
        assert float(pi_layer.forward_pi(zeroed)[0, 1]) == pytest.approx(0.5, abs=2.0 ** -16)

        y_pi = pi_layer.forward_pi(x_high)
        rec_m = pi_layer.reverse_pi(y_pi)
        assert float(rec_m[0, 2]) == pytest.approx(float(x_high[0, 2]), rel=2.0 ** -8, abs=2.0 ** -8)
        re_pi = pi_layer.forward_pi(rec_m.clamp(0.0, 1.0))[:, :3]
        torch.testing.assert_close(re_pi, y_pi[:, :3], rtol=2.0 ** -8, atol=2.0 ** -8)


def test_compact_occupied_submatrix_consolidate_and_static_buffers():
    _init_default_xml()
    layer = SparsePositiveSVDLayer(256, 128, max_k=8, tied_headroom=128)
    orig_shapes = (layer.svd_u.shape, layer.svd_s_inv.shape, layer.svd_vh.shape)

    occ_rows = torch.randperm(128)[:16].tolist()
    occ_cols = torch.randperm(256)[:16].tolist()
    for i, r in enumerate(occ_rows):
        for offset in range(4):
            c = occ_cols[(i + offset) % 16]
            layer.admit(r, c, 0.5 if offset % 2 == 0 else 0.25)

    layer.consolidate()
    assert layer._svd_active
    assert (layer.svd_u.shape, layer.svd_s_inv.shape, layer.svd_vh.shape) == orig_shapes

    with torch.no_grad():
        eye = torch.eye(256)
        w_dense = layer.forward_linear(eye)[:, :128].T.contiguous()
        x = torch.rand(8, 256).clamp_min(2.0 ** -4)
        y = layer.forward_linear(x)
        pinv_ref = y[:, :128] @ torch.linalg.pinv(w_dense, rcond=layer.rcond).T
        x_rec = layer.reverse_linear(y)
        torch.testing.assert_close(x_rec, pinv_ref, rtol=2.0 ** -10, atol=2.0 ** -10)


def test_rank_cap_fallback_uses_cgls_without_failing():
    _init_default_xml()
    layer = SparsePositiveSVDLayer(32, 16, max_k=8, max_svd_rank=4)
    for r in range(16):
        layer.admit(r, (2 * r) % 32, 0.5)
        layer.admit(r, (2 * r + 1) % 32, 0.25)

    layer.consolidate()
    assert not layer._svd_active
    assert not bool(layer._svd_active_buf)

    with torch.no_grad():
        x = torch.rand(4, 32).clamp_min(2.0 ** -4)
        y = layer.forward_linear(x)
        x_rec = layer.reverse_linear(y)
        y_back = layer.forward_linear(x_rec)
        rel_res = float((y_back - y).norm() / y.norm().clamp_min(layer.EPS))
        assert rel_res < 2.0 ** -6


def test_candidate_pool_forgetting_tied_extension_and_state_dict(tmp_path):
    _init_default_xml()
    layer = SparsePositiveSVDLayer(16, 8, max_k=8)
    assert layer.n_candidates == 8 and tuple(layer.candidate_weight.shape) == (8, 16)

    layer.admit(0, 0, 0.5)
    opt = torch.optim.Adam([layer.raw_values, layer.candidate_weight], lr=2.0 ** -4)
    x_seed = torch.eye(16)[:1]
    loss0 = (layer.forward_linear(x_seed)[0, 0] - 0.75).square()
    opt.zero_grad()
    loss0.backward()
    opt.step()

    with torch.no_grad():
        layer.candidate_weight.zero_()
        layer.candidate_weight[0, 1] = -0.875
        assert layer.promote_candidates([1], optimizer=opt) == []
        assert not bool(layer.mask[1].any())

        layer.candidate_weight[3, 4] = 2.0
        layer.candidate_weight[3, 5] = 0.5
    probe = torch.zeros(1, 16)
    probe[0, 4] = 1.0
    cand_out = layer.forward_candidates(probe, competitive=True)
    cand_out.sum().backward()
    opt.step()
    opt.zero_grad()
    assert float(opt.state[layer.candidate_weight]["exp_avg"][3].abs().max()) > 0.0

    with torch.no_grad():
        layer.candidate_weight[3].zero_()
        layer.candidate_weight[3, 4] = 0.75
        layer.candidate_weight[3, 5] = 0.5
    sparse_state_before = opt.state[layer.raw_values]["exp_avg"].clone()
    promoted = layer.promote_candidates([1], optimizer=opt)
    assert len(promoted) == 1
    cand_idx, dest, entries = promoted[0]
    assert cand_idx == 3 and dest == 1 and {inp for _, _, inp, _ in entries} == {4, 5}
    assert float(opt.state[layer.candidate_weight]["exp_avg"][3].abs().max()) == 0.0
    assert float(opt.state[layer.candidate_weight]["exp_avg_sq"][3].abs().max()) == 0.0
    torch.testing.assert_close(opt.state[layer.raw_values]["exp_avg"], sparse_state_before)

    # Tied extension at full K=8 preserves existing 8 entries and links extension chain
    for i in range(8):
        layer.admit(2, i, 0.25 + 0.0625 * i)
    w_before = layer.raw_values[2].detach().clone()
    ext_row, ext_slot = layer.admit(2, 11, 0.5)
    assert ext_row != 2 and layer.tied_chain(2) == [2, ext_row]
    assert int(layer.indices[ext_row, ext_slot]) == 11
    torch.testing.assert_close(layer.raw_values[2], w_before)

    # Forgetting removes zeroed entries
    with torch.no_grad():
        layer.raw_values[2, 3] = 0.0
    assert layer.forget_zeroed() == 1
    remaining_2 = sorted(int(layer.indices[2, k]) for k in range(8) if layer.mask[2, k])
    assert remaining_2 == [0, 1, 2, 4, 5, 6, 7]

    layer.consolidate()
    ckpt_path = tmp_path / "layer_state.pt"
    torch.save(layer.state_dict(), ckpt_path)

    restored = SparsePositiveSVDLayer(16, 8, max_k=8)
    restored.load_state_dict(torch.load(ckpt_path, weights_only=True), strict=True)
    assert restored.tied_chain(2) == [2, ext_row]
    assert restored._svd_active == layer._svd_active
    torch.testing.assert_close(restored.svd_s_inv, layer.svd_s_inv)

    # Missing candidate_weight in legacy dict loads cleanly under strict=True
    legacy = {k: v.clone() for k, v in layer.state_dict().items() if k != "candidate_weight"}
    restored.load_state_dict(legacy, strict=True)
    assert tuple(restored.candidate_weight.shape) == (8, 16)


def test_sparse_positive_svd_fullgraph_compile():
    _init_default_xml()
    layer = SparsePositiveSVDLayer(16, 8, max_k=8)
    for r in range(8):
        layer.admit(r, (2 * r) % 16, 0.5)
        layer.admit(r, (2 * r + 1) % 16, 0.25)
    layer.consolidate()

    x = torch.rand(4, 16).clamp_min(2.0 ** -4)
    y = layer.forward_linear(x).detach()

    for name, fn, inp in (
        ("forward_linear", layer.forward_linear, x),
        ("forward_pi", layer.forward_pi, x),
        ("forward_candidates", layer.forward_candidates, x),
        ("reverse_linear", layer.reverse_linear, y),
    ):
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        c_out = compiled(inp)
        e_out = fn(inp)
        breaks = dict(torch._dynamo.utils.counters.get("graph_break", {}))
        stats = dict(torch._dynamo.utils.counters.get("stats", {}))
        assert not breaks, f"graph breaks in {name}: {breaks}"
        assert stats.get("unique_graphs", 0) == 1, f"expected 1 graph in {name}: {stats}"
        torch.testing.assert_close(c_out, e_out, rtol=2.0 ** -16, atol=2.0 ** -16, msg=name)


def test_sparse_sigma4_consolidate_svd_cauchy_compile_and_fallback():
    _init_default_xml()
    from SigmaPi4 import SparseSigma4

    # Diagonal & lower/upper chain over 4 symbols/concepts: floating=True so both back() and _compact_back() run.
    sigma = SparseSigma4(4, 4, 4, symbols=4, nonlinear=False)
    ref = SparseSigma4(4, 4, 4, symbols=4, nonlinear=False, naive=True)
    owners = torch.arange(4)
    sigma.owners = ref.owners = (lambda o=owners: o)
    lists = [[0, 1, -1, -1], [1, 2, -1, -1], [2, 3, -1, -1], [3, -1, -1, -1]]
    sigma.select([0, 1, 2, 3], lists)
    with torch.no_grad():
        for place, val in ((0, 1.0), (1, 0.5), (4, 1.25), (5, 0.25), (8, 1.0), (9, 0.5), (12, 1.5)):
            sigma.value.data[place] = val
    ref.load_state_dict(sigma.state_dict())

    assert sigma.consolidate_svd()
    assert sigma._svd_full is not None and sigma._svd_compact is not None

    a = torch.tensor([[0.5, 0.25], [0.75, -0.5], [-0.25, 0.5], [1.0, 0.125]])
    with torch.no_grad():
        torch.testing.assert_close(sigma.back(a), ref.back(a), atol=1e-5, rtol=1e-5)
        layout = sigma._compact_layout(a.device)
        torch.testing.assert_close(
            sigma._compact_back(a, layout),
            ref._compact_back(a, layout),
            atol=1e-5,
            rtol=1e-5,
        )

    # Fullgraph compile on SparseSigma4.back
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled_back = torch.compile(sigma.back, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled_back(a), sigma.back(a), atol=1e-5, rtol=1e-5)
    assert not dict(torch._dynamo.utils.counters.get("graph_break", {}))

    # Weight drift without re-consolidating: Cauchy 1-step maintains gradient flow through sigma.value
    with torch.no_grad():
        sigma.value.data[1] = 0.75
    sigma.zero_grad()
    loss = sigma.back(a).square().sum()
    loss.backward()
    assert sigma.value.grad is not None and torch.isfinite(sigma.value.grad).all()
    assert float(sigma.value.grad.abs().sum()) > 0.0

    # Topology change invalidates cached SVD -> seamless CGLS fallback matching naive ref
    sigma.select([3], [[3, 0, -1, -1]])
    ref.load_state_dict(sigma.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(sigma.back(a), ref.back(a), atol=1e-4, rtol=1e-4)

    # max_svd_rank exceeded -> returns False and falls back cleanly
    assert not sigma.consolidate_svd(max_svd_rank=2)
    assert sigma._svd_full is None and sigma._svd_compact is None
    with torch.no_grad():
        torch.testing.assert_close(sigma.back(a), ref.back(a), atol=1e-4, rtol=1e-4)


def test_sparse_pi4_consolidate_svd_cauchy_compile_and_fallback():
    _init_default_xml()
    from SigmaPi4 import SparsePi4

    pi = SparsePi4(4, 4, 16)
    ref = SparsePi4(4, 4, 16, naive=True)
    for row in range(4):
        pi.add(row, row, 1.0)
    pi.add(1, 0, 0.5)
    pi.add(2, 1, 0.25)
    pi.add(3, 0, 0.5)
    with torch.no_grad():
        ref.load_state_dict(pi.state_dict())
        ref._index_entries()

    assert pi.consolidate_svd()
    assert pi._svd_factors is not None

    y = torch.tensor([
        [[0.25, -0.125], [0.5, 0.25]],
        [[-0.5, 0.25], [0.125, -0.5]],
        [[0.75, 0.5], [-0.25, 0.25]],
        [[0.125, -0.25], [0.5, 0.75]],
    ])
    with torch.no_grad():
        torch.testing.assert_close(pi.back(y), ref.back(y), atol=1e-5, rtol=1e-5)

    # Fullgraph compile on SparsePi4.back via bucketed back_logs_at (exercises occ_slots < bucket_slots)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    rows = torch.arange(4, device=y.device)
    def run_back_logs(y_sub):
        _, out = pi.back_logs_at(rows, y_sub)
        return out[:4]
    compiled_back = torch.compile(run_back_logs, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled_back(y), run_back_logs(y), atol=1e-5, rtol=1e-5)
    assert not dict(torch._dynamo.utils.counters.get("graph_break", {}))

    # Weight drift without re-consolidating -> finite non-zero grad through pi.value
    with torch.no_grad():
        pi.value.data[:pi.nnz] += 0.125
    pi.zero_grad()
    loss = pi.back(y).square().sum()
    loss.backward()
    assert pi.value.grad is not None and torch.isfinite(pi.value.grad).all()
    assert float(pi.value.grad.abs().sum()) > 0.0

    # Topology change or rank cap -> clean CGLS fallback
    pi.add(3, 2, 0.25)
    ref.add(3, 2, 0.25)
    with torch.no_grad():
        ref.load_state_dict(pi.state_dict())
        ref._index_entries()
        torch.testing.assert_close(pi.back(y), ref.back(y), atol=1e-4, rtol=1e-4)

    assert not pi.consolidate_svd(max_svd_rank=2)
    assert pi._svd_factors is None
    with torch.no_grad():
        torch.testing.assert_close(pi.back(y), ref.back(y), atol=1e-4, rtol=1e-4)
