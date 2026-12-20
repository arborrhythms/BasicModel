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
