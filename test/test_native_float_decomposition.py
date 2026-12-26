"""Native float lowering preserves exponent boundaries and IEEE special values."""
import numpy as np
import pytest
import torch
from NativeScan import _lower


class ArrayBackend:
    """Exercise the pure lowering arithmetic on CPU without requiring Metal."""
    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def view(value, dtype):
        return value.view(dtype)


def edge_values(dtype):
    lo, hi = (-14, 16) if dtype == torch.float16 else (-126, 128)
    powers = torch.ldexp(torch.ones(hi-lo), torch.arange(lo, hi)).to(dtype)
    edges = torch.cat((powers, torch.nextafter(powers, torch.zeros_like(powers)),
                       torch.nextafter(powers, torch.full_like(powers, torch.inf))))
    specials = torch.tensor([0., -0., 1.e-45, 1.e-40, torch.finfo(dtype).max,
                             torch.inf, -torch.inf, torch.nan], dtype=dtype)
    return torch.cat((edges, -edges, specials))


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_frexp_matches_exact_mantissas_exponents_and_signed_zero(dtype):
    x = edge_values(dtype)
    expected = torch.frexp(x)
    actual = _lower(ArrayBackend(), 'frexp', (x.numpy(),), {}, None, None)
    np.testing.assert_array_equal(actual[0], expected[0].numpy())
    np.testing.assert_array_equal(actual[1], expected[1].numpy())
    np.testing.assert_array_equal(np.signbit(actual[0]), np.signbit(expected[0].numpy()))
    assert actual[0].dtype == x.numpy().dtype
    assert actual[1].dtype == np.int32


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_ldexp_matches_correctly_rounded_underflow_and_overflow(dtype):
    powers = torch.tensor([-1000,-278,-149,-128,-127,-126,-24,-1,0,1,24,126,127,128,149,278,1000])
    x = edge_values(dtype)[:, None]
    expected = torch.ldexp(x.expand(-1, len(powers)).contiguous(), powers).numpy()
    with np.errstate(over='ignore', invalid='ignore'):
        actual = _lower(ArrayBackend(), 'ldexp', (x.numpy(), powers.numpy()), {}, x.numpy().dtype, expected.shape)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def test_bfloat16_result_is_rounded_in_bits_without_a_flushing_float_cast():
    from NativeScan import _restore_float
    class BfloatBits(ArrayBackend):
        # Keep the packed result as words so NumPy need not provide bfloat16.
        bfloat16 = np.dtype('uint16')
    x = edge_values(torch.float32)
    x = x[~x.isnan()]
    expected = x.to(torch.bfloat16).view(torch.uint16).numpy()
    actual = _restore_float(BfloatBits(), x.numpy().view(np.uint32), np.dtype('uint16'))
    np.testing.assert_array_equal(actual, expected)
