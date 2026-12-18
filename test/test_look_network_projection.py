"""Peak live CPU tensor storage and numerical checks for the LookNetwork centroid."""
import json

import pytest
import torch

import torch.nn.functional as F

from LookNetwork import LookNetwork, _centroid, _normalized_linear
from chooser_fixtures import randomize_head

#: Both request heads: linear (``sigmaPiPredictors`` false) and Sigma/Pi.
predictors = pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))


@pytest.fixture(autouse=True, scope='module')
def _on_the_host():
    """These are the host's peaks and the host's bf16 autocast: every tensor
    is made on the CPU, whatever device the run is on (conftest restores
    the run's device after the module). On another device a CPU autocast
    region does not cast, and a dense head's bf16-by-fp32 product aborts
    the MPS process (an MPSNDArrayMatrixMultiplication assertion)."""
    from util import init_device
    init_device('cpu')


def peak_bytes(call, path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True, record_shapes=True, with_stack=True) as trace:
        output = call()
    trace.export_memory_timeline(str(path), device="cpu")
    _, sizes = json.loads(path.read_text())
    return max(map(sum, sizes)) - sum(sizes[0]), output


def test_bf16_projection_has_a_smaller_peak(tmp_path):
    # Non-divisible vocabulary, sixteen evidence lanes (batch eight).
    weights = torch.randn(17003, 257)
    evidence = torch.rand(16, len(weights))
    with torch.autocast("cpu", torch.bfloat16):
        old_peak, expected = peak_bytes(lambda: evidence @ weights, tmp_path / "dense.json")
        peak, actual = peak_bytes(lambda: _centroid(evidence, weights), tmp_path / "tiled.json")
    assert 0 < peak < old_peak / 2, (peak, old_peak)
    assert actual.dtype == expected.dtype == torch.bfloat16
    # Compare the norm of the error for a signed, cancellation-prone bank.
    error = torch.linalg.vector_norm(actual.float() - expected.float())
    assert error < torch.finfo(torch.bfloat16).eps * torch.linalg.vector_norm(expected.float())
    torch.testing.assert_close(_centroid(evidence, weights), evidence @ weights, atol=0, rtol=0)


@pytest.mark.parametrize("amp", [False, True])
def test_compiled_centroid_reuses_graph_and_preserves_gradient(amp):
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_centroid, backend=counter, fullgraph=True)
    weights = torch.rand(4201, 257)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        for _ in range(3):
            evidence = torch.rand(16, len(weights), requires_grad=True)
            actual = compiled(evidence, weights)
            expected = evidence @ weights
            torch.testing.assert_close(actual, expected)
            grad = torch.rand_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, evidence, grad)[0],
                                       torch.autograd.grad(expected, evidence, grad)[0])
    assert counter.frame_count == 1


def test_given_reads_both_fields_from_native_bank_in_bf16():
    from LookNetwork import LookNetwork

    book = torch.nn.Module()
    book.register_buffer("W", torch.rand(4201, 257))
    reader = LookNetwork(len(book.W), 8, concept_dim=book.W.shape[1], codebook=book)
    opened = torch.rand(8, len(book.W), 2)
    memory = torch.rand_like(opened)
    expected = reader.given(opened, memory)
    for opened_grad in (True, False):
        result = reader.given(opened.bfloat16().requires_grad_(opened_grad), memory.bfloat16())
        torch.testing.assert_close(result, expected.bfloat16())
        bank = reader.encoding._inv_norm_cache[1]
        assert bank.dtype == book.W.dtype
        assert bank.data_ptr() != book.W.data_ptr()


@predictors
def test_request_backward_uses_forward_bank_after_online_update(sigma_pi):
    book = torch.nn.Module()
    book.register_buffer("W", torch.randn(4201, 257))
    reader = LookNetwork(len(book.W), 8, concept_dim=257, codebook=book, sigma_pi=sigma_pi)
    randomize_head(reader.ask)
    h = torch.randn(3, 8, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", torch.bfloat16):
        output = reader.request(h)
        upstream = torch.randn_like(output)
        expected, = torch.autograd.grad(output, h, upstream, retain_graph=True)
        book.W.neg_()
        actual, = torch.autograd.grad(output, h, upstream)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert not torch.equal(reader.request(h), output)


def test_bf16_normalized_linear_has_a_smaller_peak(tmp_path):
    weights = torch.randn(17003, 257)
    inv_norm = weights.norm(dim=-1).clamp_min(1e-12).reciprocal().bfloat16()
    q = torch.randn(8, weights.shape[1])
    with torch.autocast("cpu", torch.bfloat16):
        old_peak, expected = peak_bytes(
            lambda: F.linear(q, weights) * inv_norm[None, :], tmp_path / "dense_req.json"
        )
        peak, actual = peak_bytes(
            lambda: _normalized_linear(q, weights, inv_norm), tmp_path / "tiled_req.json"
        )
    assert 0 < peak < old_peak / 2, (peak, old_peak)
    assert actual.dtype == expected.dtype == torch.bfloat16
    error = torch.linalg.vector_norm(actual.float() - expected.float())
    assert error < torch.finfo(torch.bfloat16).eps * torch.linalg.vector_norm(expected.float())
    weights_fp32 = weights.float()
    inv_fp32 = inv_norm.float()
    torch.testing.assert_close(_normalized_linear(q, weights_fp32, inv_fp32),
                               F.linear(q, weights_fp32) * inv_fp32[None, :], atol=0, rtol=0)


@pytest.mark.parametrize("amp", [False, True])
def test_compiled_normalized_linear_reuses_graph_and_preserves_gradient(amp):
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_normalized_linear, backend=counter, fullgraph=True)
    weights = torch.randn(4201, 257)
    inv_norm = weights.norm(dim=-1).clamp_min(1e-12).reciprocal()
    if amp:
        inv_norm = inv_norm.bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        for _ in range(3):
            q = torch.randn(8, weights.shape[1], requires_grad=True)
            actual = compiled(q, weights, inv_norm)
            expected = F.linear(q, weights) * inv_norm[None, :]
            torch.testing.assert_close(actual, expected)
            grad = torch.randn_like(actual)
            actual_grad = torch.autograd.grad(actual, q, grad)[0]
            expected_grad = torch.autograd.grad(expected, q, grad)[0]
            if amp:
                err = torch.linalg.vector_norm(actual_grad - expected_grad)
                assert err < torch.finfo(torch.bfloat16).eps * torch.linalg.vector_norm(expected_grad)
            else:
                torch.testing.assert_close(actual_grad, expected_grad)
    assert counter.frame_count == 1


@predictors
def test_look_networks_from_native_bank_in_bf16(sigma_pi):
    book = torch.nn.Module()
    book.register_buffer("W", torch.randn(17003, 257))
    reader = LookNetwork(len(book.W), 16, concept_dim=book.W.shape[1], codebook=book, sigma_pi=sigma_pi)
    randomize_head(reader.ask, std=0.05)
    with torch.no_grad():
        reader.ask_bias.fill_(-0.2)

    h_fp32 = torch.randn(4, 16, requires_grad=True)
    out_fp32 = reader.request(h_fp32)
    grad_out = torch.randn_like(out_fp32)
    (grad_fp32,) = torch.autograd.grad(out_fp32, h_fp32, grad_out)

    bf16_eps = torch.finfo(torch.bfloat16).eps
    for h_in in (
        h_fp32.detach().clone().requires_grad_(True),
        h_fp32.detach().bfloat16().requires_grad_(True),
    ):
        with torch.autocast("cpu", torch.bfloat16):
            out_auto = reader.request(h_in)
            (grad_auto,) = torch.autograd.grad(out_auto, h_in, grad_out.to(out_auto.dtype))
        assert reader._inv_norm_cache[1].data_ptr() == book.W.data_ptr()
        assert torch.linalg.vector_norm(out_auto.float() - out_fp32) <= 2 * bf16_eps * torch.linalg.vector_norm(out_fp32)
        assert torch.linalg.vector_norm(grad_auto.float() - grad_fp32) <= 2 * bf16_eps * torch.linalg.vector_norm(grad_fp32)


def test_gradient_projection_and_occurrence_credit_release_graph():
    import gc
    import weakref
    from torch.utils.checkpoint import checkpoint
    import GradientProjection as GP

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 4, bias=False)
            self.conceptualSpaces = ()

    class _Tracker:
        def __init__(self, owner):
            self.owner = owner
            self.scale = 1.5
            self.terms = []

    model = _Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    x = torch.randn(3, 8)
    target_r = torch.randn(3, 4)
    target_a = torch.randn(3, 4)

    # Expected R and A gradients computed independently on detached clones.
    w_ref = model.linear.weight.detach().clone().requires_grad_(True)
    y_ref = F.linear(x, w_ref)
    r_ref = (F.linear(torch.tanh(y_ref), w_ref[:4, :4]) - target_r).square().sum() * 1.5
    a_ref = (y_ref + target_a).square().sum()
    (r_grad_exp,) = torch.autograd.grad(r_ref, w_ref, retain_graph=True)
    (a_grad_exp,) = torch.autograd.grad(a_ref, w_ref)
    adjusted_exp, _ = GP.project(r_grad_exp, a_grad_exp, torch.ones_like(w_ref))
    expected_grad = r_grad_exp + adjusted_exp

    def _run():
        tracker = _Tracker(model)
        y = model.linear(x)
        w = model.linear.weight[:4, :4]
        scale = tracker.scale
        ckpt_term = checkpoint(lambda h, weight: (F.linear(torch.tanh(h), weight) - target_r).square().sum() * scale,
                               y, w, use_reentrant=False)
        tracker.terms.append(ckpt_term)
        a_loss = (y + target_a).square().sum()
        costs = {"reconstruction": ckpt_term, "output": a_loss}
        GP.backward(model, costs, optimizer, 1.0)
        ref = weakref.ref(tracker)
        tracker.terms.clear()
        return ref

    tracker_ref = _run()
    gc.collect()
    assert tracker_ref() is None
    torch.testing.assert_close(model.linear.weight.grad, expected_grad, atol=1e-5, rtol=1e-5)
