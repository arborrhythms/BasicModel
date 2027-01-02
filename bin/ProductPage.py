"""Fused MLX implementation of a bounded field Π competition."""
from functools import cache
import math

import torch

from SigmaPiOperator import K, MIN_BIAS


@torch.library.custom_op('basicmodel::product_page', mutates_args=())
def product_page(x: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference for the native recorder. The support is exactly output > 0."""
    from SigmaPiOperator import multiplier
    out, state = multiplier(x, incoming_bias=bias)
    return out, state.gain, state.divisor


@product_page.register_fake
def _meta(x, bias):
    return torch.empty_like(x), torch.empty_like(bias), torch.empty_like(bias)


@cache
def _kernel(mx):
    # One SIMD group owns one (batch, reading) competition. Remove one
    # occurrence per rank even when the maximum is shared by many lanes.
    return mx.fast.metal_kernel(
        name='pi_product_page', input_names=['x', 'bias', 'constants'],
        output_names=['out', 'gain', 'divisor'], source="""
        const int lane = thread_position_in_grid.x % 32;
        const int page = thread_position_in_grid.x / 32;
        float tail[W];
        for (int j = 0; j < W; ++j) {
            int i = j*32 + lane;
            tail[j] = i < N ? max(x[(i/2)*P*2 + page*2 + i%2], 0.f) : 0.f;
        }
        for (int rank = 0; rank < TOP; ++rank) {
            int best = 0;
            for (int j = 1; j < W; ++j)
                if (tail[j] > tail[best]) best = j;
            float peak = simd_max(tail[best]);
            int winner = simd_min(tail[best] == peak ? lane : 32);
            if (lane == winner) tail[best] = 0.f;
        }
        float sq = 0.f;
        for (int j = 0; j < W; ++j) sq += tail[j] * tail[j];
        float threshold = constants[0] * sqrt(simd_sum(sq) / float(N - TOP));
        float total = 0.f;
        for (int j = 0; j < W; ++j) {
            int i = j*32 + lane;
            float v = i < N ? x[(i/2)*P*2 + page*2 + i%2] : 0.f;
            tail[j] = v > max(threshold, constants[2]) ? -log(min(v, 1.f)) : -1.f;
            total += max(tail[j], 0.f);
        }
        float b = clamp(log(max(bias[page], 1.f)), constants[1], 1.f);
        float d = b + simd_sum(total);
        if (lane == 0) {
            gain[page] = exp(1.f - b / d);
            divisor[page] = d;
        }
        for (int j = 0; j < W; ++j) {
            int i = j*32 + lane;
            if (i < N)
                out[(i/2)*P*2 + page*2 + i%2] = tail[j] >= 0.f ? exp(-tail[j]/d) : 0.f;
        }
        """)


def mlx_product_page(mx, x, bias):
    n = x.shape[0] * 2
    pages = x.shape[1] * x.shape[2]
    constants = mx.array([1.25 * math.sqrt(2 * math.log(n)), MIN_BIAS, torch.finfo(torch.float32).tiny])
    return tuple(_kernel(mx)(
        inputs=[x, bias, constants],
        template=[('N', n), ('P', pages), ('TOP', K), ('W', (n+31)//32)],
        grid=(pages*32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[x.shape, bias.shape, bias.shape], output_dtypes=[mx.float32]*3))
