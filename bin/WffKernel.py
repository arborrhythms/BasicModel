"""Native tail of the plain WFF evaluator. No predicate leaves the kernel."""
import ctypes
from functools import cache
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch


@cache
def cpu_compiler():
    return shutil.which('cc')


@cache
def _cpu():
    source = Path(__file__).with_name('wff_frontier.metal')
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'frontier.so'
        subprocess.run([cpu_compiler(), '-x', 'c', '-std=c11', '-O3', '-ffp-contract=off',
                        '-fPIC', '-shared', str(source), '-o', str(path)], check=True)
        fn = ctypes.CDLL(str(path)).wff_tail
    fn.argtypes = [ctypes.c_void_p]*15 + [ctypes.c_int]*5
    fn.restype = None
    return fn


@torch.library.custom_op('basicmodel::wff_tail', mutates_args=(), device_types=('cpu', 'mps'))
def tail(values: torch.Tensor, ready: torch.Tensor, links: torch.Tensor, valid: torch.Tensor,
         wanted: torch.Tensor, negate: torch.Tensor, identity: torch.Tensor, code: torch.Tensor,
         weights: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run(values, ready, links, valid, wanted, negate, identity, code, weights, target)


@torch.library.custom_op('basicmodel::bound_tail', mutates_args=(), device_types=('cpu', 'mps'))
def bound_tail(values: torch.Tensor, ready: torch.Tensor, links: torch.Tensor, valid: torch.Tensor,
               wanted: torch.Tensor, negate: torch.Tensor, identity: torch.Tensor, code: torch.Tensor,
               weights: torch.Tensor, target: torch.Tensor,
               routes: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run(values, ready, links, valid, wanted, negate, identity, code, weights, target, routes)


def _run(values, ready, links, valid, wanted, negate, identity, code, weights, target, routes=None):
    if routes is None:
        b, n, d, poles = values.shape
        assignments = 0
        extra = (target, target, weights, target)
    else:
        b, n, assignments, d, poles = values.shape
        l, r, mass, quant = routes
        if (not 1 <= assignments <= 16 or l.shape != (b,n,assignments) or r.shape != l.shape
                or mass.shape != (b,n,assignments,assignments) or quant.shape != (b,n)
                or any(x.device != values.device for x in routes)):
            raise ValueError('invalid WFF assignment routes')
        extra = (l.int().contiguous(), r.int().contiguous(), mass.float().contiguous(), quant.int().contiguous())
    flags = ready, valid, wanted, negate, identity
    tensors = (*flags, links, code, weights, target)
    if (not 0 < n <= 256 or poles != 2 or d < 1 or values.numel() >= 2**31
            or any(x.device != values.device or x.layout != torch.strided for x in (*tensors, values))
            or any(x.shape != (b,n) or x.dtype != torch.bool for x in flags)
            or links.shape != (b,n,2) or target.shape != (b,)
            or code.shape != (b,n,d) or weights.shape != (2,4,d) or values.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError('invalid plain WFF kernel inputs')
    bf16 = int(values.dtype == torch.bfloat16)
    out = values.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
    done = ready.clone(memory_format=torch.contiguous_format)
    steps = ready.new_empty(b, dtype=torch.int32)
    args = (out, done, steps, links.int().contiguous(), valid.contiguous(), wanted.contiguous(),
            negate.contiguous(), identity.contiguous(), code.float().contiguous(),
            weights.float().contiguous(), target.int().contiguous(), *extra)
    if b and values.device.type == 'cpu':
        _cpu()(*(v.data_ptr() for v in args), n, d, bf16, assignments, b)
    elif b:
        from MetalNumerics import shader
        shader('wff_frontier').wff_tail(*args, n, d, bf16, assignments, threads=[b*128], group_size=[128])
    return out.to(values.dtype), done, steps


@bound_tail.register_fake
def _bound_meta(values, ready, links, valid, wanted, negate, identity, code, weights, target, routes):
    return (values.new_empty(values.shape), ready.new_empty(ready.shape),
            ready.new_empty(ready.size(0), dtype=torch.int32))


@tail.register_fake
def _(values, ready, links, valid, wanted, negate, identity, code, weights, target):
    return (values.new_empty(values.shape), ready.new_empty(ready.shape),
            ready.new_empty(ready.size(0), dtype=torch.int32))


@cache
def _mlx_kernel(mx):
    # Reuse the CPU/Metal dependency schedule, including assignment routing.
    # MLX outputs are fresh, whereas the Torch shader updates cloned inputs.
    source = Path(__file__).with_name('wff_frontier.metal').read_text()
    header = source.split('kernel void wff_tail(', 1)[0] + '\n#endif\n'
    body = source.split('// MLX_FRONTIER_BEGIN')[1].split('// MLX_FRONTIER_END')[0]
    return mx.fast.metal_kernel(
        name='wff_frontier',
        input_names=['initial', 'known', 'links', 'valid', 'wanted', 'negate',
                     'identity', 'code', 'weights', 'target', 'left_route',
                     'right_route', 'mass', 'quant'],
        output_names=['values', 'ready', 'steps'],
        header=header,
        source="""
        const int lane = threadgroup_position_in_grid.x;
        const int tid = thread_index_in_threadgroup;
        const int stride = 128;
        const int span = nodes * (assignments ? assignments : 1) * width * 2;
        for (int i = tid; i < span; i += stride)
            values[lane * span + i] = initial[lane * span + i];
        for (int i = tid; i < nodes; i += stride)
            ready[lane * nodes + i] = known[lane * nodes + i];
        threadgroup_barrier(mem_flags::mem_device);
        """ + body)


def mlx_tail(mx, values, ready, links, valid, wanted, negate, identity, code,
             weights, target, routes=None):
    b, n = ready.shape
    d = values.shape[-2]
    a = 0 if routes is None else values.shape[2]
    if not (0 < n <= 256 and 0 <= a <= 16 and d > 0 and
            values.dtype in (mx.float32, mx.bfloat16)):
        raise ValueError('unsupported MLX frontier layout')
    left, right, mass, quant = (target, target, weights, target) if routes is None else routes
    out, done, steps = _mlx_kernel(mx)(
        inputs=[values, ready, links.astype(mx.int32), valid, wanted, negate,
                identity, code.astype(mx.float32), weights.astype(mx.float32),
                target.astype(mx.int32), left.astype(mx.int32), right.astype(mx.int32),
                mass.astype(mx.float32), quant.astype(mx.int32)],
        template=[('nodes', n), ('width', d), ('bf16', int(values.dtype == mx.bfloat16)),
                  ('assignments', a)],
        grid=(128*b, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[values.shape, ready.shape, (b,)],
        output_dtypes=[mx.float32, mx.bool_, mx.int32])
    return out.astype(values.dtype), done, steps
