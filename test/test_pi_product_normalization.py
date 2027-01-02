"""Tests for decoupled multiplicative product-to-unity normalization on Pi."""
import math
import pytest
import torch

from SigmaPiOperator import (
    K,
    DividingNeuron,
    DivisiveState,
    MultiplyingNeuron,
    ProductState,
    multiplier,
    rms_support_mask,
    unexplained_log_bias,
)


def test_product_to_unity_and_exact_inverse():
    # Well-separated sparse activations with exact zeros included.
    for shape in ((12, 2, 1, 2), (6, 3, 2, 2)):
        y = torch.zeros(shape, dtype=torch.float32)
        flat = y.view(-1, shape[-1])
        # Populate a few active entries across poles.
        n_active = min(4, len(flat))
        vals = torch.linspace(0.25, 0.9, n_active)
        for i in range(n_active):
            flat[i, i % 2] = vals[i]

        a, state = multiplier(y, dims=(0, -1))
        assert isinstance(state, ProductState)
        assert (state.gain >= 1.0 - 1e-6).all() and (state.gain <= math.e + 1e-5).all()
        assert (state.bias >= 1.0 - 1e-6).all() and (state.bias <= math.e + 1e-5).all()

        # Zero entries stay strictly zero; active entries satisfy g_Pi * prod_A(a) == 1.
        assert not a[~state.active].any()
        assert (a[state.active] > 0).all() and (a[state.active] <= 1.0 + 1e-6).all()
        log_prod = torch.where(state.active, a.float().clamp_min(1e-30).log(), torch.zeros_like(a)).sum((0, -1), keepdim=True)
        product_with_bias = (log_prod + state.gain.float().log()).exp()
        torch.testing.assert_close(product_with_bias, torch.ones_like(product_with_bias), atol=1e-5, rtol=1e-5)

        # Exact inverse recovers y on active support.
        restored = MultiplyingNeuron.reverse(a, state)
        torch.testing.assert_close(restored, y, atol=1e-5, rtol=1e-5)


def test_rms_support_mask_filters_background_noise_without_magic_threshold():
    # N > K with tiny unstructured background noise and 2 strong peaks.
    x = torch.full((32, 1, 1, 2), 1e-4, dtype=torch.float32)
    x[3, 0, 0, 0] = 0.85
    x[17, 0, 0, 1] = 0.60
    x[0, 0, 0, 0] = 0.0
    mask = rms_support_mask(x, dims=(0, -1), k=K)
    assert bool(mask[3, 0, 0, 0]) and bool(mask[17, 0, 0, 1])
    assert not bool(mask[0, 0, 0, 0])
    assert int(mask.sum()) == 2

    # N <= K: floor is 0, so exact positive entries survive without a cutoff.
    small = torch.tensor([[0.0, 1e-5], [0.5, 0.0]], dtype=torch.float32)
    small_mask = rms_support_mask(small, dims=(0, 1), k=K)
    assert small_mask.tolist() == [[False, True], [True, False]]


def test_unexplained_log_bias_conserves_mass_with_unused_edge_mass():
    y = torch.zeros((6, 2, 1, 2), dtype=torch.float32)
    y[0, :, 0, 0] = torch.tensor([0.3, 0.7])
    y[1, :, 0, 1] = torch.tensor([0.5, 0.4])
    a, state = multiplier(y, dims=(0, -1))

    # u_j == 1 everywhere => log(B_next) == 1 => B_next == e identically.
    u_full = torch.ones(6, dtype=torch.float32)
    b_full = unexplained_log_bias(a, unused_mass=u_full, prev_state=state, dims=(0, -1))
    torch.testing.assert_close(b_full, torch.full_like(b_full, math.e), atol=1e-5, rtol=1e-5)

    # u_j == 0 everywhere => log(B_next) == 1 - log(g_Pi).
    u_zero = torch.zeros(6, dtype=torch.float32)
    b_zero = unexplained_log_bias(a, unused_mass=u_zero, prev_state=state, dims=(0, -1))
    expected = (1.0 - state.gain.float().log()).clamp(1e-6, 1.0).exp()
    torch.testing.assert_close(b_zero, expected, atol=1e-5, rtol=1e-5)


def test_decoupled_bias_and_edge_cases():
    # All-zero input produces zeros cleanly with no NaNs.
    zeros = torch.zeros((8, 2, 1, 2), dtype=torch.float32)
    a0, s0 = multiplier(zeros, dims=(0, -1))
    assert not a0.any() and torch.isfinite(s0.gain).all() and torch.isfinite(s0.bias).all()
    assert not MultiplyingNeuron.reverse(a0, s0).any()

    # DividingNeuron.reverse dispatches cleanly to MultiplyingNeuron.reverse on ProductState.
    y = torch.zeros((4, 1, 1, 2), dtype=torch.float32)
    y[1, 0, 0, 0] = 0.6
    y[2, 0, 0, 1] = 0.8
    a, state = multiplier(y, dims=(0, -1))
    torch.testing.assert_close(DividingNeuron.reverse(a, state), y, atol=1e-5, rtol=1e-5)

    # ProductState supports slicing, detach, clone, and metadata accessors.
    sliced = state[:, :1]
    assert sliced.shape == state.shape
    assert torch.equal(sliced.detach().clone().gain, state.gain)

    # DivisiveState remains intact and unaffected.
    d_state = DivisiveState(torch.tensor([0.5]), torch.tensor([1.0]))
    assert torch.isclose(d_state.scale(), torch.tensor([0.5]))


def test_sparse_graph_window_core_with_product_norm_leaves_bias_column_untouched():
    from SparseGraph import _window_core
    stated = torch.zeros((6, 1, 1, 2), dtype=torch.float32)
    stated[0, 0, 0, 0] = 0.7
    stated[2, 0, 0, 1] = 0.5
    y = torch.zeros((0, 1, 1, 2), dtype=torch.float32)
    replace = torch.zeros(0, dtype=torch.long)
    current_weight = torch.eye(6, dtype=torch.float32)
    suffix_weight = torch.ones((6, 1), dtype=torch.float32)
    suffix = torch.ones((1, 1, 1, 2), dtype=torch.float32)
    slot_idx = torch.arange(6, dtype=torch.long)
    valid_mask = torch.ones(6, dtype=torch.bool)
    out = _window_core(
        stated, y, replace, None, current_weight, suffix_weight, suffix,
        slot_idx, valid_mask, capture=True, normalized=True, product_norm=True,
    )
    selected, _mean, _ymean, norm_current, total, reference = out
    assert isinstance(reference, ProductState)
    assert torch.isfinite(selected).all() and torch.isfinite(total).all()
    assert (suffix == 1.0).all()
    # Active normalized products satisfy g_Pi * prod_A(norm_current) == 1.
    log_prod = torch.where(reference.active, norm_current.float().clamp_min(1e-30).log(), torch.zeros_like(norm_current)).sum((0, -1), keepdim=True)
    torch.testing.assert_close((log_prod + reference.gain.float().log()).exp(),
                               torch.ones_like(reference.gain), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_product_empty_and_small_bias_do_not_lose_divisor(dtype):
    from SigmaPiOperator import product_metrics
    page = torch.full((64, 2, 1, 2), 1e-4, dtype=dtype)
    page[:, 0] = 0
    page[:3, 1, 0, 0] = torch.tensor([.75, .5, .25], dtype=dtype)
    y, state = multiplier(page, incoming_bias=torch.ones(1, 2, 1, 1))
    active, zero, residual = product_metrics(y, state)
    assert active == 3 / page.numel() and zero == 1 - active
    assert residual < 1e-5 and torch.equal(y > 0, state.active)
    assert state.gain[0, 0].item() == 1.
    torch.testing.assert_close(DividingNeuron.reverse(y, state),
                               torch.where(state.active, page.float(), 0.), atol=1e-5, rtol=1e-5)


def test_bf16_capture_keeps_reversible_aggregate_and_excludes_it_from_samples():
    from SparseGraph import window_tensors
    page = torch.zeros(6, 2, 3, 2, dtype=torch.bfloat16)
    page[0, :, 0, 0] = .25
    page[2, :, 1, 1] = .75
    page[:, :, 2] = page.amax(2)
    slots = torch.arange(6)[:, None].expand(-1, 2)
    suffix = torch.ones(1, 2, 1, 2)
    result = window_tensors(page.clone(), page[:0], torch.empty(0, dtype=torch.long), None,
                            torch.eye(6), torch.zeros(6, 1), suffix, slots, slots >= 0,
                            normalized=True, product_norm=True, normalization_bias=True,
                            incoming_bias=torch.ones(1, 2, 2, 1), capture=True)
    selected, mean, _, held, _, *receipt = result
    state = ProductState(*receipt)
    assert selected.shape == (6, 2, 2, 2)
    assert state.active.shape == page.shape
    torch.testing.assert_close(mean, multiplier(page[:, :, :2], incoming_bias=torch.ones(1, 2, 2, 1))[0].mean((1, 2)))
    torch.testing.assert_close(DividingNeuron.reverse(held, state[:, :, -1:]), page[:, :, -1:].float())
