"""Smoke tests for solve-free rectangular Sigma/Pi pseudoinverse candidates."""
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))

from bench_pseudoinverse import (  # noqa: E402
    GivensButterflyOrthogonal,
    GivensRoundRobinOrthogonal,
    ModifiedLDUOperator,
    OrthogonalSVDOperator,
    SequentialHouseholder,
    WYHouseholder,
    build_candidate,
    configure_mps_inductor,
)


def _device():
    if os.environ.get("BASICMODEL_DEVICE") == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.mark.parametrize("ortho_cls", [
    lambda d: SequentialHouseholder(d, k=d),
    lambda d: WYHouseholder(d, k=d, block_size=8),
    lambda d: GivensRoundRobinOrthogonal(d),
    lambda d: GivensButterflyOrthogonal(d, num_sweeps=2),
])
def test_orthogonal_factors_and_masked_moore_penrose(ortho_cls):
    device = _device()
    n_in, n_out = 24, 32
    torch.manual_seed(0)
    op = OrthogonalSVDOperator(n_in, n_out, ortho_cls, ortho_cls).to(device)
    eye_in = torch.eye(n_in, device=device)
    eye_out = torch.eye(n_out, device=device)
    W = op.forward(eye_in)
    W_back = op.reverse(eye_out)
    # Moore-Penrose axioms: W W+ W == W and W+ W W+ == W+
    assert torch.allclose(W @ W_back @ W, W, atol=1e-4, rtol=1e-4)
    assert torch.allclose(W_back @ W @ W_back, W_back, atol=1e-4, rtol=1e-4)

    # Masked active-subspace Moore-Penrose check (no solve)
    m_in = torch.arange(n_in, device=device) < 12
    m_out = torch.arange(n_out, device=device) < 16
    W_m = op.forward(eye_in, mask_in=m_in, mask_out=m_out)
    Wb_m = op.reverse(eye_out, mask_in=m_in, mask_out=m_out)
    assert torch.allclose(W_m @ Wb_m @ W_m, W_m, atol=1e-4, rtol=1e-4)
    assert torch.allclose(Wb_m @ W_m @ Wb_m, Wb_m, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name", [
    "householder_seq_32",
    "householder_wy_32",
    "householder_block",
    "givens_roundrobin_32",
    "givens_butterfly_2",
    "ldu_col_scaled_T",
    "ldu_landweber_4",
    "ldu_cgls_4",
])
def test_candidates_fullgraph_compile_and_backward(name):
    device = _device()
    if device.type == "mps":
        configure_mps_inductor()
    torch.manual_seed(1)
    op = build_candidate(name, 32, 64, device)
    x = torch.randn(8, 32, device=device)

    def step(inp):
        y = op.forward(inp)
        xr = op.reverse(y)
        return F.mse_loss(xr, inp) + 0.1 * y.square().mean()

    torch.compiler.reset()
    compiled = torch.compile(step, backend="inductor" if device.type != "cpu" else "eager", fullgraph=True)
    loss = compiled(x)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in op.parameters())
