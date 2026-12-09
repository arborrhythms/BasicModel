"""Peak live CPU tensor storage and numerical checks for the RequestRead centroid."""
import json

import pytest
import torch

from RequestRead import _centroid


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
    from RequestRead import RequestRead

    book = torch.nn.Module()
    book.register_buffer("W", torch.rand(4201, 257))
    reader = RequestRead(len(book.W), 8, concept_dim=book.W.shape[1], codebook=book)
    opened = torch.rand(8, len(book.W), 2)
    memory = torch.rand_like(opened)
    found = torch.arange(8) % 2 == 0
    expected = reader.given(opened, memory, found)
    for opened_grad in (True, False):
        result = reader.given(opened.bfloat16().requires_grad_(opened_grad), memory.bfloat16(), found)
        torch.testing.assert_close(result, expected.bfloat16())
        assert reader._inv_norm_cache[1].data_ptr() == book.W.data_ptr()
