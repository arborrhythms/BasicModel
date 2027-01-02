"""Exercise the actual MLX lowering and eager MPS with identical bf16 evidence."""
import torch
from SigmaPiOperator import divider, multiplier, product_metrics


def circuit(x, bias):
    a, state = multiplier(x, incoming_bias=bias)
    return a, state.active, state.gain, divider.reverse(a, state)


def fused(x, bias):
    from ProductPage import product_page
    from SigmaPiOperator import ProductState
    y, gain, divisor = product_page(x.float(), bias)
    active = y > 0
    return y, active, gain, divider.reverse(y, ProductState(gain, bias, active, divisor))


def check(x, bias):
    import mlx.core as mx
    from NativeScan import compile_step
    from SigmaPiOperator import ProductState
    expected = circuit(x, bias)
    with torch.autocast('mps', dtype=torch.bfloat16):
        actual = circuit(x.to('mps'), bias.to('mps'))
    step = compile_step(fused, (x, bias))
    *native, valid = step(mx.array(x.float().numpy()).astype(mx.bfloat16), mx.array(bias.numpy()))
    assert valid.item()
    for name, values in [('cpu', expected), ('mps', actual), ('mlx-native', [torch.tensor(t.tolist()) for t in native])]:
        a, active, gain, recovered = (t.cpu() for t in values)
        torch.testing.assert_close(a, expected[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gain, expected[2], atol=1e-5, rtol=1e-5)
        assert torch.equal(active, expected[1])
        assert torch.equal(a > 0, active) and torch.isfinite(a).all()
        torch.testing.assert_close(recovered, torch.where(active, x.float(), 0.), atol=1e-5, rtol=1e-5)
        metrics = product_metrics(a, ProductState(gain, bias, active))
        assert metrics[2] < 1e-5
        print(name, 'active, zero, max_log_residual', metrics.tolist())


if __name__ == '__main__':
    x = torch.full((64, 3, 1, 2), 1e-4, dtype=torch.bfloat16)
    x[:, 0] = 0
    x[:3, 1:, 0, 0] = torch.tensor([.5, .25, .75])[:, None]
    check(x, torch.tensor([1., 1., 2.]).reshape(1, 3, 1, 1))

    # Production width, tied maxima, two poles and noncontiguous batches.
    x = torch.full((242, 3, 4, 2), 1e-5, dtype=torch.bfloat16)
    x[::31, :, :, 1] = .75
    x[2::73, :, :, 0] = .25
    x[:, :, 1] = 0
    x[:, :, 2] = 1
    check(x.transpose(1, 2), torch.linspace(1., 2.7, 12).reshape(1, 4, 3, 1))
