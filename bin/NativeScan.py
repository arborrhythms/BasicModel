"""Optional native MLX scan. FX runs once while tracing, never per tick."""

import operator
import os
import sys
import time
from contextlib import contextmanager

import torch


def _torch_port(x):
    """DLPack layout for MLX. contiguous() alone can retain a slice offset."""
    if x.storage_offset():
        return x.clone(memory_format=torch.contiguous_format)
    return x.contiguous()


def _from_mlx(mx, x):
    """Share packed arrays. A contiguous view can still start inside a buffer."""
    packed = mx.contiguous(x)
    try:
        return torch.from_dlpack(packed)
    except ValueError as exc:
        if 'byte_offset' not in str(exc):
            raise
        # An identity gather produces fresh storage even for a contiguous
        # slice. Unlike arithmetic copies it preserves signed zeros and NaNs.
        flat = packed.reshape((1, -1))
        copied = mx.take(flat, mx.arange(1), axis=0).reshape(packed.shape)
        mx.eval(copied)
        return torch.from_dlpack(copied)


def _axis(x, dim, index):
    return (slice(None),) * (dim % x.ndim) + (index,)


# IEEE-754 decomposition avoids log2 rounding and intermediate power overflow.
# All decisions remain device tensor operations, including subnormal rounding.
def _frexp(mx, x):
    """Exact binary32 decomposition; lower-precision inputs promote losslessly."""
    work = x.astype(mx.float32)
    bits = mx.view(work, mx.uint32)
    fraction = bits & 0x7fffff
    exponent = ((bits >> 23) & 255).astype(mx.int32)
    shifted, position = fraction, mx.zeros_like(exponent)
    for shift in (16, 8, 4, 2, 1):
        high = shifted >= (1 << shift)
        shifted = mx.where(high, shifted >> shift, shifted)
        position = position + mx.where(high, shift, 0)
    normal = exponent != 0
    payload = mx.where(normal, fraction, (fraction << (23 - position).astype(mx.uint32)) & 0x7fffff)
    mantissa = mx.view((bits & 0x80000000) | (126 << 23) | payload, mx.float32)
    finite_nonzero = (exponent != 255) & (normal | (fraction != 0))
    e = mx.where(finite_nonzero, mx.where(normal, exponent - 126, position - 148), 0).astype(mx.int32)
    m = mx.where(finite_nonzero, mantissa, work).astype(x.dtype)
    return m, e


def _restore_float(mx, bits, dtype):
    """Preserve bfloat16 subnormals instead of using Metal's flushing cast."""
    if dtype == getattr(mx, 'bfloat16', None):
        rounded = bits + 0x7fff + ((bits >> 16) & 1)
        return mx.view((rounded >> 16).astype(mx.uint16), dtype)
    return mx.view(bits, mx.float32).astype(dtype)


def _ldexp(mx, x, power):
    """Scale by a binary exponent, rounding subnormal results to nearest even."""
    work = x.astype(mx.float32)
    m, e = _frexp(mx, work)
    bits = mx.view(m, mx.uint32)
    raw = mx.view(work, mx.uint32)
    # Beyond these bounds every finite nonzero binary32 value has already
    # overflowed or rounded to zero. Clip before narrowing an int64 power.
    target = e + mx.clip(power, -1000, 1000).astype(mx.int32)
    sign, fraction = bits & 0x80000000, bits & 0x7fffff
    normal = sign | ((target + 126).astype(mx.uint32) << 23) | fraction
    shift = mx.clip(-target - 125, 1, 24).astype(mx.uint32)
    significant = fraction | 0x800000
    whole = significant >> shift
    remainder = significant & ((mx.ones_like(shift) << shift) - 1)
    half = mx.ones_like(shift) << (shift - 1)
    rounding = (remainder > half) | ((remainder == half) & ((whole & 1) != 0))
    tiny = sign | mx.where(target >= -149, whole + rounding.astype(mx.uint32), mx.zeros_like(whole))
    packed = mx.where(target > 128, sign | 0x7f800000, mx.where(target < -125, tiny, normal))
    special = ((raw & 0x7fffffff) == 0) | ((raw & 0x7f800000) == 0x7f800000)
    return _restore_float(mx, mx.where(special, raw, packed), x.dtype)


def _lower(mx, op, args, kw, dtype, shape):
    """Functional ATen subset emitted by the recurrent body. Fail closed."""
    x, *a = args
    if op in ("wff_tail", "bound_tail"):
        from WffKernel import mlx_tail
        return mlx_tail(mx, *args)
    if op == "bias_pair":
        # Preserve the fp32 gain and reciprocal as distinct outputs. A
        # variable reference cannot be recovered from its normalized gain.
        denominator = x + a[0]
        inv = mx.ones_like(denominator) / denominator
        return inv, x * inv
    if op == "view" and isinstance(a[0], torch.dtype):
        # aten.view.dtype reinterprets storage. Numeric casting here destroys
        # the fractional place keys carried in the integer break packet.
        return x.view(dtype)
    # Vector @ matrix can leave squeeze_.dim on the fresh mm result
    # after functionalization. FX supplies its post-view shape.
    if op in ("view", "_unsafe_view", "unsqueeze", "squeeze", "squeeze_", "unsqueeze_"):
        return mx.reshape(x, shape)
    if op in ("detach", "alias", "clone", "_to_copy"):
        return x
    if op in ("copy", "copy_"):
        return mx.broadcast_to(a[0], shape)
    if op == "scalar_tensor":
        return mx.array(x, dtype)
    if op in ("new_zeros", "zeros_like", "empty_like", "zeros", "zero", "empty", "new_empty", "empty_strided"):
        return mx.zeros(shape, dtype)
    if op in ("new_ones", "ones_like", "ones"):
        return mx.ones(shape, dtype)
    if op in ("fill", "full", "full_like", "new_full"):
        return mx.full(shape, a[-1], dtype)
    if op == "eye":
        return mx.eye(x, dtype=dtype)
    if op == "arange":
        return mx.arange(*args, dtype=dtype)
    if op == "repeat":
        return mx.tile(x, tuple(a[0]))
    if op == "expand":
        return mx.broadcast_to(x, shape)
    if op == "permute":
        return mx.transpose(x, a[0])
    if op == "t":
        return x.T
    if op == "unfold":
        dim, size, stride = a
        dim %= x.ndim
        indices = mx.arange(shape[dim])[:, None] * stride + mx.arange(size)
        return mx.moveaxis(mx.take(x, indices, axis=dim), dim + 1, -1)
    if op == "diag_embed":
        return x[..., None, :] * mx.eye(x.shape[-1], dtype=x.dtype)
    if op in ("triu", "tril"):
        return getattr(mx, op)(x, *a)
    if op == "transpose":
        return mx.swapaxes(x, *a)
    if op in ("cat", "stack"):
        return (mx.concatenate if op == "cat" else mx.stack)(x, a[0] if a else 0)
    if op in ("slice", "select", "slice_scatter", "select_scatter"):
        update = op.endswith("_scatter")
        if update:
            src = a.pop(0)
        dim = a.pop(0)
        if op.startswith("slice"):
            # MLX and Python slices clamp a long ATen stop to the extent.
            index = slice(*slice(*a).indices(x.shape[dim])) if a else slice(None)
        else:
            index = a[0]
        key = _axis(x, dim, index)
        if not update:
            return x[key]
        # An int64 payload may carry ledger sentinels. A contiguous
        # replacement has no data-dependent indices and needs no narrowing.
        if dtype == mx.int64:
            dim %= x.ndim
            at = key[dim]
            if isinstance(at, int):
                start = at % x.shape[dim]
                stop = start + 1
                src = mx.expand_dims(src, dim)
            else:
                start, stop, stride = at.indices(x.shape[dim])
                if stride != 1:
                    raise ValueError('noncontiguous int64 slice update')
            pieces = [src]
            if start:
                pieces.insert(0, x[_axis(x, dim, slice(start))])
            if stop < x.shape[dim]:
                pieces.append(x[_axis(x, dim, slice(stop, None))])
            return src if len(pieces) == 1 else mx.concatenate(pieces, axis=dim)
        out = mx.array(x)
        out[key] = src
        return out
    if op in ("split", "split_with_sizes", "unbind"):
        if op == "unbind":
            d = a[0] if a else 0
            return tuple(x[_axis(x, d, i)] for i in range(x.shape[d]))
        d = a[1] if len(a) > 1 else 0
        cuts = (
            list(range(a[0], x.shape[d], a[0]))
            if op == "split"
            else [sum(a[0][:i]) for i in range(1, len(a[0]))]
        )
        return mx.split(x, cuts, axis=d)
    if op == "index":
        return x[tuple(slice(None) if v is None else v for v in a[0])]
    if op == "index_select":
        return mx.take(x, a[1], axis=a[0])
    if op == "gather":
        return mx.take_along_axis(x, a[1], a[0])
    if op in ("index_add", "index_copy", "index_fill", "index_put"):
        if op == "index_put":
            key, value = tuple(slice(None) if v is None else v for v in a[0]), a[1]
        else:
            key, value = _axis(x, a[0], a[1]), a[2]
        if op == "index_add" or (op == "index_put" and len(a) > 2 and a[2]):
            return x.at[key].add(value)
        out = mx.array(x)
        out[key] = value
        return out
    if op in ("scatter", "scatter_add", "scatter_reduce"):
        d, idx, src = a[:3]
        d %= x.ndim
        if op == "scatter":
            return mx.put_along_axis(x, idx, mx.broadcast_to(mx.array(src, dtype), idx.shape), d)
        key = tuple(
            idx if i == d else mx.arange(n).reshape([1] * i + [n] + [1] * (x.ndim - i - 1))
            for i, n in enumerate(idx.shape)
        )
        if op == "scatter_add":
            return x.at[key].add(src)
        if a[3] not in ("amin", "amax"):
            raise ValueError(a[3])
        if not kw.get("include_self", True):
            init = mx.finfo(dtype) if mx.issubdtype(dtype, mx.floating) else mx.iinfo(dtype)
            x = mx.put_along_axis(
                x, idx, mx.full(idx.shape, init.max if a[3] == "amin" else init.min, dtype), d
            )
        return getattr(x.at[key], a[3][1:] + "imum")(src)
    if op == "bucketize":
        x, a = a[0], [x]
        op = "searchsorted"
    if op == "searchsorted":
        if not x.size:
            return mx.zeros(shape, dtype)
        lo = mx.zeros_like(a[0], dtype=mx.int32)
        for power in reversed(range(x.shape[-1].bit_length())):
            j = lo + (1 << power)
            idx = mx.minimum(j, x.shape[-1]) - 1
            v = mx.take(x, idx) if x.ndim == 1 else mx.take_along_axis(x, idx, -1)
            lo = mx.where((j <= x.shape[-1]) & (v <= a[0] if kw.get("right") else v < a[0]), j, lo)
        return lo
    if op in ("sort", "topk"):
        if op == "topk":
            d = a[1] if len(a) > 1 else -1
            desc = a[2] if len(a) > 2 else True
        else:
            d = kw.get("dim", a[0] if a else -1)
            desc = kw.get("descending", a[1] if len(a) > 1 else False)
        if op == "topk" and a[0] == 1 and x.shape[d] > 0:
            order = (mx.argmax(x, axis=d, keepdims=True) if desc
                     else mx.argmin(x, axis=d, keepdims=True))
            return mx.take_along_axis(x, order, d), order.astype(mx.int64)
        if op == "sort" and kw.get("stable") and x.shape[d] > 1:
            # The stable span sorts in merge_occurrences compose two keys
            # and then partition duplicate nominations. A backend tie here
            # changes which place reaches the first Pi and member learner.
            # Restore original order within each equal run without encoding
            # potentially large input values in the key.
            order = mx.argsort(x, axis=d)
            if desc:
                order = order[_axis(x, d, slice(None, None, -1))]
            ordered = mx.take_along_axis(x, order, d)
            different = ordered[_axis(x, d, slice(1, None))] != ordered[_axis(x, d, slice(None, -1))]
            n = x.shape[d]
            index_type = mx.int32 if n <= 46340 else mx.int64
            first = mx.zeros_like(ordered[_axis(x, d, slice(1))], dtype=index_type)
            runs = mx.cumsum(mx.concatenate((first, different.astype(index_type)), axis=d), axis=d)
            key = runs * n + order.astype(index_type)
            order = mx.take_along_axis(order, mx.argsort(key, axis=d), d)
        else:
            order = mx.argsort(-x if desc else x, axis=d)
        if op == "topk":
            order = order[_axis(x, d, slice(a[0]))]
        return mx.take_along_axis(x, order, d), order.astype(mx.int64)
    if op == "constant_pad_nd":
        pad = [(0, 0)] * x.ndim
        for i in range(0, len(a[0]), 2):
            pad[-1 - i // 2] = tuple(a[0][i : i + 2])
        return mx.pad(x, pad, constant_values=a[1] if len(a) > 1 else 0)
    if op == "flip":
        return x[
            tuple(slice(None, None, -1 if i in [v % x.ndim for v in a[0]] else 1) for i in range(x.ndim))
        ]
    if op == "max":
        return mx.max(x, *a), mx.argmax(x, *a).astype(mx.int64)
    if op in ("sum", "mean", "any", "all", "amax", "amin", "argmax", "argmin"):
        if a and a[0] == []:
            a[0] = None
        if op == "sum" and x.dtype != dtype:
            x = x.astype(dtype)
        return getattr(mx, {"amin": "min", "amax": "max"}.get(op, op))(x, *a)
    if op in ("cummax", "cummin"):
        d = a[0] % x.ndim
        values = getattr(mx, op)(x, axis=d)
        ids = mx.arange(x.shape[d]).reshape([1] * d + [-1] + [1] * (x.ndim - d - 1))
        return values, mx.cummax(mx.where(x == values, ids, 0), axis=d).astype(mx.int64)
    if op in ("cumsum", "cumprod"):
        return getattr(mx, op)(x.astype(dtype), *a)
    if op in ("mm", "bmm", "mv"):
        # ATen has already inserted the AMP conversions in the recorded
        # program. MLX does no additional autocasting here.
        return x @ a[0]
    if op in ("linalg_vector_norm", "norm"):
        keep = a[2] if len(a) > 2 else False
        axes = (a[1] or None) if len(a) > 1 else None
        if not a or a[0] == 2:
            # MemberCut's small float32 MPS kernel reduces adjacent
            # pairs. Larger matrices use a different reduction order.
            if (x.shape == (256, 8) and x.dtype == mx.float32 and
                    axes is not None and tuple(axes) in ((-1,), (1,))):
                squares = x * x
                pairs = squares[:, ::2] + squares[:, 1::2]
                halves = pairs[:, ::2] + pairs[:, 1::2]
                length = mx.sqrt(halves[:, :1] + halves[:, 1:])
                return length if keep else length[:, 0]
            return mx.sqrt(mx.sum(x * x, axis=axes, keepdims=keep))
        return mx.linalg.norm(x, ord=a[0], axis=axes, keepdims=keep)
    if op == "_softmax":
        return mx.softmax(x, axis=a[0], precise=True)
    if op == "exp2":
        return mx.power(2.0, x)
    if op == "frexp":
        return _frexp(mx, x)
    if op == "ldexp":
        return _ldexp(mx, x, a[0])
    if op == "div" and kw.get("rounding_mode") == "floor":
        return mx.floor_divide(x, a[0])
    if op == "logit":
        eps = a[0] if a else kw.get("eps")
        p = x if eps is None or eps < 0 else mx.clip(x, eps, 1. - eps)
        return mx.log(p / (1. - p))
    if op == "relu":
        return mx.maximum(x, 0)
    if op == "clamp":
        return mx.clip(x, a[0], a[1] if len(a) > 1 else None)
    if op in ("masked_fill", "where"):
        return mx.where(a[0], a[1], x) if op == "masked_fill" else mx.where(*args)
    if op == "lerp":
        return x + (a[0] - x) * a[1]
    if op == "rsub":
        return a[0] - x
    if op in ("add", "sub") and kw.get("alpha", 1) != 1:
        a[0] = a[0] * kw["alpha"]
    names = {
        "mul": "multiply",
        "sub": "subtract",
        "div": "divide",
        "neg": "negative",
        "atan2": "arctan2",
        "atanh": "arctanh",
        "pow": "power",
        "ge": "greater_equal",
        "gt": "greater",
        "le": "less_equal",
        "lt": "less",
        "ne": "not_equal",
        "eq": "equal",
        "clamp_min": "maximum",
        "clamp_max": "minimum",
        "bitwise_left_shift": "left_shift",
        "__lshift__": "left_shift",
        "bitwise_not": "bitwise_invert",
    }
    if op in names or op in (
        "add", "cos", "sin", "logical_and", "logical_or", "prod", "rsqrt", "sqrt", "tanh",
        "abs",
        "sign",
        "round",
        "remainder",
        "floor",
        "floor_divide",
        "minimum",
        "maximum",
        "exp",
        "log",
        "log2",
        "log1p",
        "expm1",
        "exp2",
        "sigmoid",
        "reciprocal",
        "bitwise_or",
        "bitwise_and",
    ):
        return getattr(mx, names.get(op, op))(x, *a)
    raise NotImplementedError(op)


def compiled_round(step, examples, cache):
    """Share recurrent code across different opening and publication programs."""
    if cache is None:
        return compile_step(step, examples)
    from MLXTraining import Runtime
    # A recurrent module has no captured weights. Only reuse pure port
    # programs. Identical source with different get_attr constants is unsafe.
    if any(n.op not in ('placeholder', 'call_function', 'output') for n in step.graph.nodes):
        return compile_step(step, examples)
    key = (Runtime.signature(step, examples), tuple((x.device, x.stride()) for x in examples))
    if key not in cache:
        advance = compile_step(step, examples)
        if len(cache) >= _layout_limit():
            del cache[next(iter(cache))]
        cache[key] = advance
    return cache[key]


_INTEGER_WRITES = frozenset((
    "scatter_reduce", "scatter", "scatter_add", "index_add", "index_fill", "index_copy", "index_put",
))


def lowering_counts(body):
    """Static costs per invocation of a functionalized region, independent of tick count."""
    counts = dict(narrow=0, checks=0, concat64=0, search=0, search_steps=0, topk_sort=0)
    masks = set()
    counts["three_piece"] = 0
    # Logical outputs per tick. Views, fusion and allocator reuse make
    # this a comparison of graph shapes, not a peak memory measurement.
    counts.update(nodes=len(body.graph.nodes), mm=0, bmm=0, cat=0, stack=0,
                  mm_bytes=0, bmm_bytes=0, cat_bytes=0, stack_bytes=0)
    for node in body.graph.nodes:
        if node.op != 'call_function' or not hasattr(node.target, '_schema'):
            continue
        op = node.target._schema.name.split('::')[-1]
        value = node.meta.get('val')
        if op in ('mm', 'bmm', 'cat', 'stack'):
            counts[op] += 1
            if torch.is_tensor(value):
                counts[op + '_bytes'] += value.numel() * value.element_size()
        if torch.is_tensor(value) and value.dtype == torch.int64:
            if op in _INTEGER_WRITES:
                counts['narrow'] += 1
                masks.update(tuple(a.meta['val'].shape) for a in node.all_input_nodes
                             if getattr(a.meta.get('val'), 'dtype', None) == torch.int64)
                counts['checks'] += sum(isinstance(a, torch.fx.Node)
                                        and getattr(a.meta.get('val'), 'dtype', None) == torch.int64
                                        for a in node.args)
            elif op in ('slice_scatter', 'select_scatter'):
                counts['concat64'] += 1
                dim = node.args[2]
                n = value.shape[dim]
                if op == 'select_scatter':
                    start = node.args[3] % n
                    stop = start + 1
                else:
                    bounds = node.args[3:]
                    start, stop, _ = slice(*bounds).indices(n) if bounds else (0, n, 1)
                counts['three_piece'] += int(start > 0 and stop < n)
        if op in ('searchsorted', 'bucketize'):
            counts['search'] += 1
            counts['search_steps'] += node.args[int(op == 'bucketize')].meta['val'].shape[-1].bit_length()
        if op == 'topk':
            counts['topk_sort'] += 1
    counts['grouped_checks'] = len(masks)
    return counts


def audit_lowering(body):
    if os.getenv('BASICMODEL_MLX_AUDIT') == '1':
        print('MLX lowering', lowering_counts(body), flush=True)


def _run_steps(mx, fn, state, fixed, count, valid):
    eval_every = int(os.getenv("BASICMODEL_MLX_EVAL_EVERY", "16"))
    if eval_every < 0:
        raise ValueError("BASICMODEL_MLX_EVAL_EVERY must be >= 0")
    step_k = getattr(fn, "superstep_fn", None)
    k = getattr(fn, "superstep", 1)
    i = 0
    next_eval = eval_every if eval_every else count + 1
    if step_k is not None and k > 1:
        while i + k <= count:
            result = step_k(*state, *fixed)
            state = result[:-1]
            valid = valid & result[-1]
            i += k
            if i >= next_eval and i < count:
                mx.async_eval(state, valid)
                next_eval += eval_every
    while i < count:
        result = fn(*state, *fixed)
        state = result[:-1]
        valid = valid & result[-1]
        i += 1
        if i >= next_eval and i < count:
            mx.async_eval(state, valid)
            next_eval += eval_every
    return state, valid


def _prune_overwrites(body):
    """Elide complete, same-dtype slice updates in a functional MLX graph."""
    for node in list(body.graph.nodes):
        if node.target is torch.ops.aten.slice_scatter.default:
            dst, src = node.args[:2]
            x, y = dst.meta.get('val'), src.meta.get('val')
            if (torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape
                    and x.dtype == y.dtype and y.stride() == node.meta['val'].stride()):
                node.replace_all_uses_with(src)
        elif node.target in (torch.ops.aten.slice.Tensor, torch.ops.aten.alias.default):
            src = node.args[0]
            x, y = src.meta.get('val'), node.meta.get('val')
            if (torch.is_tensor(x) and torch.is_tensor(y)
                    and x.shape == y.shape and x.stride() == y.stride()
                    and x.storage_offset() == y.storage_offset()):
                node.replace_all_uses_with(src)
    def keep(node):
        return node.is_impure() or str(node.target).startswith(("aten._assert", "basicmodel.native_rounds"))
    body.graph.eliminate_dead_code(is_impure_node=keep)


# Products whose rounding is bounded by the same product of magnitudes.
_PRODUCTS = {"mm": torch.mm, "bmm": torch.bmm, "mv": torch.mv}


def _survey(drift, node, target, x, y, operands=()):
    """Keep the worst disagreement of one op over a whole recurrence.

    A float op whose order of summation differs is off by rounding: ``ulps``
    counts it in units of the largest magnitude in the output. A product
    that cancels is measured element by element against ``|a| @ |b|``, the
    sum of its terms' magnitudes, which bounds any order's rounding.
    ``discrete`` counts differing integer and boolean entries, and
    ``nonfinite`` entries finite on one side only.
    """
    key = (target._schema.name.split("::")[1], tuple(x.shape), str(x.dtype).split(".")[-1])
    row = drift.setdefault(key, dict(checks=0, drifted=0, max_abs=0., ulps=0., discrete=0,
                                     nonfinite=0, node=node.name))
    row['checks'] += 1
    if torch.equal(x, y):
        return
    if not x.is_floating_point():
        row['drifted'] += 1
        row['discrete'] += int((x != y).sum())
        return
    a, b = x.cpu().double(), y.cpu().double()
    finite = a.isfinite() & b.isfinite()
    row['nonfinite'] += int(((a != b) & ~finite & ~(a.isnan() & b.isnan())).sum())
    peak = float((a - b).abs()[finite].amax()) if bool(finite.any()) else 0.
    if peak:
        row['drifted'] += 1
        eps = torch.finfo(x.dtype).eps
        product = _PRODUCTS.get(key[0])
        if product is not None:
            bound = product(*(t.cpu().double().abs() for t in operands[:2]))
            gap = (a - b).abs()[finite] / (bound[finite] * eps)
            ulps = float(gap.nan_to_num(0., posinf=float('inf')).amax())
        else:
            ulps = peak / ((float(a[finite].abs().amax()) or peak) * eps)
        row['max_abs'] = max(row['max_abs'], peak)
        row['ulps'] = max(row['ulps'], ulps)


def _write_survey(drift, path):
    import json
    rows = [dict(op=op, shape=list(shape), dtype=dtype, **row) for (op, shape, dtype), row in drift.items()]
    rows.sort(key=lambda r: (-r['discrete'], -r['nonfinite'], -r['ulps']))
    with open(path, 'w') as out:
        json.dump(rows, out, indent=1)


_DRIFT = {}


def _check_lowering(node, args, kwargs, result, convert, drift=None):
    """Debug one functional op on identical inputs, stopping at the first bit
    of drift, or recording it in ``drift`` and going on."""
    target = node.target
    if target._schema.is_mutable or target._schema.name.split("::")[1] in (
            "empty", "new_empty", "empty_like", "empty_strided", "view", "_unsafe_view"):
        # An uninitialized destination has no numerical contract. MLX arrays
        # imported for the check may also have lost their original strides.
        return
    from torch.utils._pytree import tree_map, tree_leaves
    operands, options = tree_map(convert, (args, kwargs))
    expected = target(*operands, **options)
    for i, (x, y) in enumerate(zip(tree_leaves(expected), tree_leaves(result), strict=True)):
        if not torch.is_tensor(x):
            continue
        y = convert(y)
        where = f"{node.name} ({target}) output {i} reference={x.device}"
        if x.shape != y.shape or x.dtype != y.dtype:
            raise RuntimeError(f"{where} ATen {x.shape} {x.dtype}, MLX {y.shape} {y.dtype}")
        if x.device != y.device:
            y = y.to(x.device)
        if drift is not None:
            _survey(drift, node, target, x, y, operands)
            continue
        if not torch.equal(x, y):
            x, y = x.cpu().reshape(-1), y.cpu().reshape(-1)
            first = int((x != y).int().argmax())
            peak = (x.double() - y.double()).abs().amax().item()
            raise RuntimeError(f"{where} flat[{first}] ATen={x[first].item()} "
                               f"MLX={y[first].item()} max_abs={peak} inputs={node.args} "
                               f"shapes={[tuple(t.shape) for t in tree_leaves(operands) if torch.is_tensor(t)]}")


def compile_step(step, inputs, *, loop=None, round_methods=None, allow_superstep=True):
    import mlx.core as mx
    from torch.fx.experimental.proxy_tensor import make_fx

    # Preserve inner recurrences as cuts, rather than unrolling their bodies
    # into every outer sentence tick. Their bounds are host layout metadata.
    from MLXScan import Rounds
    nested = {name: child for name, child in step.named_children()
              if isinstance(child, Rounds)} if isinstance(step, torch.nn.Module) else {}
    for index, (name, child) in enumerate(nested.items()):
        setattr(step, name, _BoundedMarker(child.width, child.count, index))
    try:
        # Resolve view mutations once, using metadata only.
        with torch.autocast(inputs[0].device.type, enabled=False):
            body = make_fx(torch.func.functionalize(step), tracing_mode="fake", _allow_non_fake_inputs=True)(
                *inputs
            )
    finally:
        for name, child in nested.items():
            setattr(step, name, child)
    nested = tuple(nested.values())

    # Remove dead view writebacks before unrolling. FX preserves mutations
    # and assertions. A whole-axis slice_scatter is just its source when
    # both dtype and shape agree, irrespective of the layout of the base.
    _prune_overwrites(body)
    audit_lowering(body)
    if loop is not None:
        marker, = [node for node in body.graph.nodes
                   if node.target == torch.ops.basicmodel.native_rounds.default]
        specs = [node.meta['val'] for node in marker.args[0]]
        examples = tuple(torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)
                         for x in specs)
        advance = compiled_round(loop.step, examples, round_methods)

    # Whole-brick FX tracing uses CPU specs even when the actual
    # sequential kernels run on MPS. Select the comparison device explicitly.
    audit_mode = os.getenv('BASICMODEL_MLX_FIRST_DIFF')
    survey = os.getenv('BASICMODEL_MLX_DRIFT_SURVEY')
    if survey:
        # Every op against MPS on the values the recurrence really carries.
        audit_mode = 'mps'
        if not _DRIFT:
            import atexit
            atexit.register(_write_survey, _DRIFT, survey)
    audit = audit_mode in ('1', 'mps')
    device = torch.device('mps') if audit_mode == 'mps' else inputs[0].device

    def reference_input(x):
        if isinstance(x, torch.device) and audit_mode == 'mps':
            return device
        if not isinstance(x, mx.array):
            return x
        mx.eval(x)
        # MLX 0.33 can request a nonexistent g0_copyint64int64 kernel
        # when exporting a selected scalar with a byte offset to DLPack.
        # Only the per-op diagnostic synchronizes for a scalar read.
        if x.ndim == 0 and x.dtype == mx.int64:
            return torch.tensor(x.item(), dtype=torch.long, device=device)
        return _from_mlx(mx, x).to(device)

    class Trace(torch.fx.Interpreter):
        def run_node(self, node):
            if node.op != "call_function" or node.target is operator.getitem:
                return super().run_node(node)
            args, kwargs = self.fetch_args_kwargs_from_env(node)
            op = node.target._schema.name.split("::")[1]
            if op == "_assert_async":
                self.valid = self.valid & args[0]
                return None
            value = node.meta.get("val")
            single = torch.is_tensor(value)
            dtype = (
                (mx.bool_ if value.dtype == torch.bool else getattr(mx, str(value.dtype).split(".")[-1]))
                if single
                else None
            )
            original = args
            work = dtype
            if (
                single
                and dtype == mx.int64
                and op in _INTEGER_WRITES
            ):

                def bounded(v):
                    if isinstance(v, mx.array) and v.dtype == mx.int64:
                        short = v.astype(mx.int32)
                        # AND commutes with all. Fuse equal-shaped predicates
                        # before reduction, retaining checks on indices AND values.
                        ok = short.astype(mx.int64) == v
                        key = tuple(v.shape)
                        prior = self.bounds.get(key)
                        self.bounds[key] = ok if prior is None else prior & ok
                        return short
                    return v

                args = tuple(bounded(v) for v in args)
                work = mx.int32
            out = _lower(mx, op, args, kwargs, work, tuple(value.shape) if single else None)
            if single and out.shape != tuple(value.shape):
                raise ValueError(f"{op} produced {out.shape}, expected {tuple(value.shape)}")
            result = out.astype(dtype) if single and out.dtype != dtype else out
            if audit:
                # The FX graph already includes its AMP casts.
                with torch.no_grad(), torch.autocast(device.type, enabled=False):
                    _check_lowering(node, original, kwargs, result, reference_input,
                                    _DRIFT if survey else None)
            return result

    def _superstep():
        raw = os.getenv("BASICMODEL_MLX_SUPERSTEP", "4")
        k = int(raw)
        if k < 1:
            raise ValueError("BASICMODEL_MLX_SUPERSTEP must be >= 1")
        return k

    def compile_region(module, *, allow_superstep=False):
        for node in module.graph.nodes:
            if node.target == torch.ops.basicmodel.native_bounded.default:
                child = nested[node.args[3]]
                return split_bounded(module, node, child.step, compile_region, mx, runtime_limit=child.runtime_limit)
            if str(node.target) == 'basicmodel.member_scan.default':
                return split_members(
                    module, node, compile_region,
                    lambda f, ex: compile_step(f, ex, allow_superstep=False), mx)
        def run(*args):
            trace = Trace(module)
            trace.valid = mx.array(True)
            trace.bounds = {}
            result = trace.run(*args)
            for ok in trace.bounds.values():
                trace.valid = trace.valid & mx.all(ok)
            return (*result, trace.valid)
        if audit:
            # Force one op at a time only in the diagnostic. Evaluating
            # intermediate arrays inside mx.compile would leak tracers.
            return run
        step_1 = mx.compile(run)
        k = _superstep() if allow_superstep else 1
        if k <= 1:
            return step_1
        out_nodes = module.graph.output_node().args[0]
        placeholders = [n for n in module.graph.nodes if n.op == 'placeholder']
        width = len(out_nodes)
        if width > len(placeholders):
            return step_1
        for i in range(width):
            ov = out_nodes[i].meta.get('val')
            pv = placeholders[i].meta.get('val')
            if not (torch.is_tensor(ov) and torch.is_tensor(pv)
                    and ov.shape == pv.shape and ov.dtype == pv.dtype):
                return step_1
        def run_k(*args):
            state, fixed = args[:width], args[width:]
            valid = mx.array(True)
            bounds = {}
            for _ in range(k):
                trace = Trace(module)
                trace.valid = valid
                trace.bounds = bounds
                state = trace.run(*state, *fixed)
                valid = trace.valid
            for ok in bounds.values():
                valid = valid & mx.all(ok)
            return (*state, valid)
        step_k = mx.compile(run_k)
        class _CompiledStep:
            __slots__ = ("step_1", "superstep", "superstep_fn")
            def __init__(self, s1, kk, sk):
                self.step_1 = s1
                self.superstep = kk
                self.superstep_fn = sk
            def __call__(self, *args):
                return self.step_1(*args)
        return _CompiledStep(step_1, k, step_k)

    if loop is None:
        return compile_region(body, allow_superstep=allow_superstep)
    return ResidentStages(body, marker, compile_region, advance, loop.width)


def _port(graph, original):
    # An FX placeholder created by a graph split has no source metadata
    # unless we copy it explicitly. Keep the original FakeTensor mode.
    port = graph.placeholder(original.name)
    port.meta.update(original.meta)
    return port


def bounded_invariants(module, width):
    """Separate pure fixed-input work from a bounded recurrence's carried state."""
    nodes = tuple(module.graph.nodes)
    ports = tuple(n for n in nodes if n.op == 'placeholder')
    invariant = set(ports[width:])
    for node in nodes:
        if (node.op == 'call_function' and not node.is_impure()
                and all(parent in invariant for parent in node.all_input_nodes)):
            invariant.add(node)
    lifted = tuple(n for n in nodes if n in invariant and n.op != 'placeholder'
                   and any(user not in invariant for user in n.users))
    if not lifted:
        return None, module, ()
    opening, inner = torch.fx.Graph(), torch.fx.Graph()
    before = {n: _port(opening, n) for n in ports}
    after = {n: _port(inner, n) for n in ports}
    for node in lifted:
        after[node] = _port(inner, node)
    for node in nodes:
        if node.op == 'placeholder':
            continue
        if node in invariant:
            before[node] = opening.node_copy(node, before.__getitem__)
        else:
            after[node] = inner.node_copy(node, after.__getitem__)
    opening.output(tuple(before[n] for n in lifted))
    prepare = torch.fx.GraphModule(module, opening)
    prepare.graph.eliminate_dead_code()
    prepare.recompile()
    return prepare, torch.fx.GraphModule(module, inner), tuple(n.meta['val'] for n in lifted)


def compile_bounded(step, specs, width):
    """Hoist invariant expressions once; retain every state-dependent operation."""
    from torch.fx.experimental.proxy_tensor import make_fx
    with torch.autocast(specs[0].device.type, enabled=False):
        body = make_fx(torch.func.functionalize(step), tracing_mode='fake',
                       _allow_non_fake_inputs=True)(*specs)
    _prune_overwrites(body)
    opening, inner, lifted = bounded_invariants(body, width)
    prepare = None if opening is None else compile_step(opening, specs, allow_superstep=False)
    advance = compile_step(inner, (*specs, *lifted), allow_superstep=True)
    return prepare, advance


def split_bounded(module, marker, step, compile_region, mx, *, runtime_limit=False):
    """Execute a bounded inner recurrence with device predicates in its carry."""
    nodes = tuple(module.graph.nodes)
    cut = nodes.index(marker)
    before, after = nodes[:cut], nodes[cut+1:]
    args, width, count, _ = marker.args
    needed = {n for inst in after for n in inst.all_input_nodes}
    ports = tuple(n for n in before if n.op == 'placeholder')
    direct = tuple(i for i, n in enumerate(ports) if n in needed)
    saved = tuple(n for n in before if n.op != 'placeholder' and n in needed)
    graph, env = torch.fx.Graph(), {}
    for node in before:
        env[node] = graph.node_copy(node, env.__getitem__)
    graph.output(tuple(env[n] for n in (*args, *saved)))
    enter = compile_region(torch.fx.GraphModule(module, graph))
    graph = torch.fx.Graph()
    env = {n: _port(graph, n) for n in (marker, *(ports[i] for i in direct), *saved)}
    for node in after:
        env[node] = graph.node_copy(node, env.__getitem__)
    leave = compile_region(torch.fx.GraphModule(module, graph))
    specs = tuple(node.meta['val'] for node in args)
    prepare, advance = compile_bounded(step, specs, width)

    def apply(*values):
        opened = enter(*values)
        # Only at execution, after recording and compilation. The first carry
        # gives a proven upper bound on productive steps across all lanes.
        turns = int(opened[0].item()) if runtime_limit else count
        if not 0 <= turns <= count:
            raise ValueError('bounded recurrence limit exceeds capacity')
        frozen = () if not turns or prepare is None else prepare(*opened[:len(args)])
        fixed = (*opened[width:len(args)], *frozen[:-1]) if frozen else opened[width:len(args)]
        valid = opened[-1] & frozen[-1] if frozen else opened[-1]
        state, valid = _run_steps(mx, advance, opened[:width], fixed, turns, valid)
        closed = leave(list(state), *(values[i] for i in direct), *opened[len(args):-1])
        return (*closed[:-1], valid & closed[-1])
    return apply


def split_members(module, marker, compile_region, compile_tile, mx):
    """Keep the member learner's recurrence out of the outer FX/MLX unroll.

    Each block reads exactly the state its predecessor wrote. All random
    draws are external and the original order is part of the contract.
    """
    from MemberCut import observe_ordered
    nodes = tuple(module.graph.nodes)
    cut = nodes.index(marker)
    before, after = nodes[:cut], nodes[cut+1:]
    args, rate, keep = marker.args
    needed = {n for inst in after for n in inst.all_input_nodes}
    # Pass unchanged opening inputs straight to the continuation. Returning
    # them from every member prefix materializes repeated identity outputs.
    ports = tuple(n for n in before if n.op == 'placeholder')
    direct = tuple(i for i, n in enumerate(ports) if n in needed)
    saved = tuple(n for n in before if n.op != 'placeholder' and n in needed)
    g = torch.fx.Graph()
    env = {}
    for n in before:
        env[n] = g.node_copy(n, env.__getitem__)
    g.output(tuple(env[n] for n in (*args, *saved)))
    enter = compile_region(torch.fx.GraphModule(module, g))
    g = torch.fx.Graph()
    env = {n: _port(g, n) for n in (marker, *(ports[i] for i in direct), *saved)}
    for n in after:
        env[n] = g.node_copy(n, env.__getitem__)
    leave = compile_region(torch.fx.GraphModule(module, g))

    def tile(*xs):
        return tuple(observe_ordered(xs, rate, keep))

    specs = []
    for n in args:
        value = n.meta.get('val')
        if not isinstance(value, torch.Tensor):
            raise ValueError(f'member scan argument {n.name} lacks tensor metadata')
        specs.append(value)
    length = specs[5].size(0)
    width = 16
    programs = {}
    for size in {min(length, width), length % width} - {0}:
        example = tuple(torch.empty(x.shape if i < 5 else (size, *x.shape[1:]),
                                    dtype=x.dtype, device='cpu') for i, x in enumerate(specs))
        programs[size] = compile_tile(tile, example)

    def apply(*values):
        outputs = enter(*values)
        carry, traces, valid = outputs[:5], [], outputs[-1]
        for start in range(0, length, width):
            size = min(width, length-start)
            page = tuple(x[start:start+size] for x in outputs[5:len(args)])
            result = programs[size](*carry, *page)
            carry = result[:5]
            traces.append(result[5])
            valid = valid & result[-1]
            if len(traces) % 4 == 0:
                mx.async_eval(carry, traces[-4:], valid)
        flags = mx.concatenate(traces, 0)
        closed = leave((*carry, flags), *(values[i] for i in direct), *outputs[len(args):-1])
        return (*closed[:-1], valid & closed[-1])
    return apply


class ResidentStages:
    """Keep the recurrence out of the opening and publication compilers."""
    def __init__(self, module, marker, compile_region, advance, width):
        # After functionalization a complete, same-layout overwrite reads
        # no destination data. Preserve independent storage, but do not
        # retain the scan's opening journal just to describe that storage.
        # Leave casts, broadcasting and real copy_ publications intact.
        for node in module.graph.nodes:
            if node.target != torch.ops.aten.copy.default:
                continue
            dst, src = node.args[:2]
            a, b = dst.meta.get('val'), src.meta.get('val')
            if (torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape
                    and a.dtype == b.dtype and a.device == b.device
                    and a.is_contiguous() and a.stride() == b.stride()):
                node.target = torch.ops.aten.clone.default
                node.args, node.kwargs = (src,), {}
        # Functionalization repeatedly slices the whole concept directory.
        # Such a read aliases an existing input and needs no separate port
        # or recurrent instruction. Retain proper subsets and strided reads.
        for node in tuple(module.graph.nodes):
            if node.target != torch.ops.aten.slice.Tensor:
                continue
            src = node.args[0]
            before_value, after_value = src.meta.get('val'), node.meta.get('val')
            if (isinstance(before_value, torch.Tensor) and isinstance(after_value, torch.Tensor)
                    and before_value.shape == after_value.shape
                    and before_value.stride() == after_value.stride()
                    and before_value.storage_offset() == after_value.storage_offset()):
                node.replace_all_uses_with(src)
                module.graph.erase_node(node)
        nodes = tuple(module.graph.nodes)
        self.width = width
        split = nodes.index(marker)
        before, after = nodes[:split], nodes[split + 1:]
        # Recreate literal fills needed only by publication at publication.
        # Keeping them live across the scan can pin an entire blank journal.
        # Never move a factory with tensor inputs, random draws or mutations.
        fills = {torch.ops.aten.zeros.default, torch.ops.aten.ones.default,
                 torch.ops.aten.full.default}
        later = set(after)
        # A publication-only expanded view can dwarf its entire source.
        # Replay cheap view chains at commit, retaining only their base.
        # Do not move a mutation or postpone a value needed by the scan.
        views = {torch.ops.aten.expand.default, torch.ops.aten.view.default,
                 torch.ops.aten.permute.default, torch.ops.aten.transpose.int,
                 torch.ops.aten.unsqueeze.default, torch.ops.aten.squeeze.dim,
                 torch.ops.aten.detach.default, torch.ops.aten.alias.default,
                 torch.ops.aten.t.default, torch.ops.aten._unsafe_view.default,
                 torch.ops.aten.unfold.default}
        # Recreate publication-only scratch updates only when their base
        # is a literal fill or an existing input. Otherwise retaining two
        # computed operands can cost more than retaining the result.
        scatter = {torch.ops.aten.slice_scatter.default, torch.ops.aten.select_scatter.default}
        clone = torch.ops.aten.clone.default
        # Functionalizing repeated journal writes produces a chain of
        # slice_scatter nodes. Follow the whole private scratch lineage,
        # never across a scan dependency or an arbitrary computation.
        scratch = set()
        for n in before:
            if n.op == 'placeholder' or n.target in fills:
                scratch.add(n)
            elif (n.target in scatter or n.target == clone or n.target in views
                  or n.target == torch.ops.aten.slice.Tensor) and n.args[0] in scratch:
                scratch.add(n)
        move = []
        for n in reversed(before):
            rebuild = n in scratch and (n.target in scatter or n.target == torch.ops.aten.slice.Tensor)
            if (rebuild or n.target == clone or n.target in views or
                    (n.target in fills and not n.all_input_nodes)) and (
                    n.users and later.issuperset(n.users)):
                move.append(n)
                later.add(n)
        deferred = tuple(reversed(move))
        if deferred:
            moved = set(deferred)
            before = tuple(n for n in before if n not in moved)
            after = deferred + after
        self.deferred = sum(n.target in fills for n in deferred)
        self.deferred_views = sum(n.target in views for n in deferred)
        self.deferred_scratch = len(deferred) - self.deferred - self.deferred_views
        # The functionalized graph has explicit dependencies even for
        # mutations through views. Only carry tensors used after the loop.
        reads = {x for n in after for x in n.all_input_nodes}
        across = tuple(n for n in before if n in reads)
        arguments = {n: i for i, n in enumerate(before) if n.op == 'placeholder'}
        saved = tuple(n for n in across if n not in arguments)
        ports = tuple(marker.args[0])
        self.cut = len(ports)
        self.pass_through = tuple(arguments[n] for n in across if n in arguments)
        self.saved_names = tuple(n.name for n in saved)
        # Keep only names, never FX nodes or their example storage. This
        # distinguishes a scan operand from commit-only journal scratch.
        scan_inputs = set(ports)
        self.saved_sources = {
            n.name: (n in scan_inputs, tuple(x.name for x in n.all_input_nodes),
                     tuple(x.name for x in n.users)[:4])
            for n in saved if n.target in scatter}

        def region(inputs, instructions, outputs=None):
            g = torch.fx.Graph()
            env = {n: _port(g, n) for n in inputs}
            for n in instructions:
                if n.op != 'placeholder':
                    env[n] = g.node_copy(n, env.__getitem__)
            if outputs is not None:
                g.output(tuple(env[n] for n in outputs))
            return compile_region(torch.fx.GraphModule(module, g))

        # Bind direct inputs from the original array directory. Emit each
        # computed value once, even when both the scan and commit read it.
        destinations = (*ports, *saved)
        computed = tuple(dict.fromkeys(n for n in destinations if n not in arguments))
        offsets = {n: i for i, n in enumerate((*arguments, *computed))}
        wiring = tuple(offsets[n] for n in destinations)
        used = {x for n in before for x in n.all_input_nodes}
        opening_inputs = tuple(n for n in arguments if n in used)
        indices = tuple(arguments[n] for n in opening_inputs)
        enter = region(opening_inputs, before, computed)

        def open_stage(*arrays):
            out = enter(*(arrays[i] for i in indices))
            directory = arrays + out
            return (*(directory[i] for i in wiring), out[-1])

        self.open = open_stage
        self.bypassed = len(destinations) - len(computed)
        self.round = advance
        self.commit = region((marker, *(n for n in across if n in arguments), *saved), after)

    def __call__(self, arrays, ticks, profile):
        import mlx.core as mx
        return self.execute(mx, arrays, ticks, profile)

    def execute(self, mx, arrays, ticks, profile):
        start = time.perf_counter()
        opening = self.open(*arrays)
        state, fixed = opening[:self.width], opening[self.width:self.cut]
        # Drop references to opening-only arrays before the recurrent call.
        through = tuple(arrays[i] for i in self.pass_through)
        del arrays
        valid = opening[-1]
        saved = opening[self.cut:-1]
        if profile:
            mx.eval(opening)
            def mib(xs):
                return sum(x.nbytes for x in torch.utils._pytree.tree_leaves(xs)) / 2**20
            # Report duplicate references separately from the logical ABI.
            # No value reads or additional synchronization are needed.
            largest = sorted(((mib(x), key) for key, x in zip(self.saved_names, saved, strict=True)),
                             reverse=True)[:8]
            distinct = {id(x): x for x in (*state, *fixed)}
            retained = {id(x): x for x in saved if id(x) not in distinct}
            shapes = {key: tuple(x.shape) for key, x in zip(self.saved_names, saved, strict=True)
                      if key in self.saved_sources}
            scatters = {key: (shapes[key], *self.saved_sources[key])
                        for _, key in largest if key in shapes}
            layout = dict(saved_largest=largest, saved_scatters=scatters,
                          saved_exclusive_mib=mib(tuple(retained.values())),
                          open_bypassed=self.bypassed, deferred_fills=self.deferred,
                          deferred_views=self.deferred_views, deferred_scratch=self.deferred_scratch,
                          carry_mib=mib(state),
                          fixed_mib=mib(fixed), saved_mib=mib(saved),
                          open_active_mib=mx.get_active_memory()/2**20)
        del opening
        opened = time.perf_counter()
        state, valid = _run_steps(mx, self.round, state, fixed, ticks, valid)
        if profile:
            mx.eval(state, valid)
            layout['scan_active_mib'] = mx.get_active_memory()/2**20
        scanned = time.perf_counter()
        del fixed
        result = self.commit(state, *through, *saved)
        del saved, through, state
        valid = valid & result[-1]
        mx.eval(result, valid)
        end = time.perf_counter()
        self.timings = dict(open_ms=1000*(opened-start), scan_ms=1000*(scanned-opened),
                            commit_ms=1000*(end-scanned), synchronized=profile,
                            peak_mib=mx.get_peak_memory()/2**20)
        if profile:
            self.timings.update(layout)
        return (*result[:-1], valid)


def _pad_history(x):
    n = x.size(0)
    capacity = (n + 31) // 32 * 32
    if capacity == n:
        return x
    padded = x.new_zeros((capacity, *x.shape[1:]))
    padded[:n].copy_(x)
    return padded


def _history_ports(child, order, width, count, args, draws):
    """Bucket write-only leading clocks, never an axis read by a reduction.

    Require the complete use chain source -> index_copy -> [where] -> same
    carried output, and no other reads. The caller crops the inactive suffix.
    """
    from ResidentMLX import Slot
    candidates = {slot: i for i, slot in enumerate(order[:width])
                  if args[i].ndim >= 2 and count <= args[i].size(0) <= count + 2
                  and args[i].size(0) >= 32}
    # Exploration draws are addressed only by the private scan cursor.
    # Pad after drawing so the RNG consumes exactly the logical prefix.
    padded, sizes = list(args), {}
    def pad(i):
        padded[i] = _pad_history(args[i])
        if padded[i] is not args[i]:
            sizes[i] = args[i].size(0)
    for slot in draws:
        pad(order.index(slot))
    if not candidates:
        return tuple(padded), sizes
    uses = {}
    def visit(x, consumer):
        if type(x) is Slot:
            uses.setdefault(x, []).append(consumer)
        elif isinstance(x, (list, tuple)):
            for y in x:
                visit(y, consumer)
        elif isinstance(x, dict):
            for y in x.values():
                visit(y, consumer)
    for j, item in enumerate(child.slots):
        if item is not None:
            visit(item[1], j)
            if item[2]:
                visit(item[2], j)
    for i, slot in enumerate(child.results):
        visit(slot, -1-i)
    for slot, i in candidates.items():
        users = uses.get(slot, ())
        if not users or users[0] < 0:
            continue
        write = users[0]
        op, a, kw = child.slots[write]
        if op != torch.ops.aten.index_copy.default or kw or a[:2] != (slot, 0):
            continue
        result = child.results[i]
        if result == write:
            if users != [write] or uses[write] != [-1-i]:
                continue
        else:
            if users != [write, result] or uses[write] != [result] or uses[result] != [-1-i]:
                continue
            op, a, kw = child.slots[result]
            if op != torch.ops.aten.where.self or kw or a[1:] != (write, slot):
                continue
            # A per-row predicate might include the unpadded clock axis.
            # Only the scalar all-lanes activity gate broadcasts unconditionally.
            condition = child.slots[a[0]]
            if condition is None or condition[0] != torch.ops.aten.any.default:
                continue
        pad(i)
    return tuple(padded), sizes


def _layout_limit():
    # Unbounded reuse is explicit: each distinct program owns GPU resources.
    number = int(os.getenv("BASICMODEL_MLX_LAYOUT_CAPACITY", "64"))
    if number < 0:
        raise ValueError('negative MLX layout capacity')
    return number or sys.maxsize


def _keep_cache(allocator, legacy, *, native=False):
    """An explicit 0 or 1 for one pool overrides the old joint switch."""
    flag = os.getenv(f'BASICMODEL_{allocator}_KEEP_CACHE')
    if flag is None:
        if native and allocator == 'MPS' and 'BASICMODEL_MLX_KEEP_CACHES' not in os.environ:
            return True
        return legacy
    if flag not in ('0', '1'):
        raise ValueError(f'Invalid {allocator} cache retention flag')
    return flag == '1'


@contextmanager
def _allocator(mx, *, page):
    """Restore process-wide MLX limits even after a failed launch."""
    def mib(key, default):
        raw = os.getenv('BASICMODEL_MLX_' + key + '_LIMIT_MIB', default)
        if raw is None:
            return None
        if int(raw) < 0:
            raise ValueError('negative MLX memory limit')
        return int(raw) << 20

    # A page uses MLX's own cache limit, as the native scan does. A 128 MiB
    # cap made a resident scan free and reallocate its buffers every step:
    # about 1.7 times the native scan of the same round at B=48 S=4.
    cache = mib('CACHE', None)
    wired = mib('WIRED', None)
    keep = os.getenv('BASICMODEL_MLX_KEEP_CACHES') == '1'
    old_cache = old_wired = None
    try:
        if cache is not None:
            # MLX interprets zero as disabling reuse. The harness uses
            # zero to request no cap on the free list.
            old_cache = mx.set_cache_limit(cache or sys.maxsize)
        if wired is not None:
            old_wired = mx.set_wired_limit(wired)
        yield keep
    finally:
        if old_wired is not None:
            mx.set_wired_limit(old_wired)
        if old_cache is not None:
            mx.set_cache_limit(old_cache)


class NativeRuntime:
    """Cache one compiled function per layout. The tick count is not a shape."""

    backend = "mlx-native"

    def __init__(self, capacity=None):
        if capacity is None:
            capacity = _layout_limit()
        if capacity < 1:
            raise ValueError("positive native layout capacity required")
        self.capacity = capacity
        self.methods = {}
        self._admissions = {}
        from pathlib import Path
        audit = os.getenv('BASICMODEL_MLX_LAYOUTS')
        if audit:
            self.audit_layouts = Path(audit)
            self.audit_layouts.mkdir(parents=True, exist_ok=True)
            self._sequence = 0

    def __call__(self, graph, inputs):
        from MLXTraining import Runtime

        loop = graph.rounds_0
        device = inputs[0].device
        start = time.perf_counter()
        # Reconstruct empty constant ports omitted by the recording boundary.
        bindings = dict(zip((n for n in graph.graph.nodes if n.op == "placeholder"), inputs, strict=True))
        for n in graph.graph.nodes:
            if n.op == "call_module":
                break
            if n.op == "call_function":
                if n.target != torch.ops.aten.full.default:
                    raise ValueError(n.target)
                bindings[n] = n.target(*n.args, **n.kwargs)
        args = tuple(bindings[v] for v in n.args)
        live = [v.args[1] for v in graph.graph.output_node().args[0]]
        key = (device, Runtime.signature(loop.step, args))
        return self._run(key, lambda: loop.step, args, live, loop.width, loop.count, start)

    def scan(self, directory, args, live):
        """Lower the recurrent subgraph on first contact with its tensor ABI."""
        start = time.perf_counter()
        # Repeated layouts need only the live input positions and padding
        # recipe. Never cache a page, an input tensor or a Python closure.
        raw, *binding = directory.rounds
        admission = (raw.signature(), *binding,
                     tuple((x.device, x.dtype, x.shape, x.stride()) for x in args))
        cached = self._admissions.get(admission)
        if cached is not None and cached[0] in self.methods and not getattr(self, 'audit_layouts', False):
            key, positions, sizes = cached
            count, width = binding[-2:]
            args = tuple(_pad_history(args[j]) if i in sizes else args[j]
                         for i, j in enumerate(positions))
            build = None  # the method is resident
        else:
            plan, positions = directory.scan_ports(range(len(args)))
            child, order, draws, cursor, count, width = plan
            args = tuple(args[j] for j in positions)
            args, sizes = _history_ports(child, order, width, count, args, draws)
            key = (child.signature(), order, draws, cursor, width,
                   tuple((x.device, x.dtype, x.shape, None if x.is_contiguous() else x.stride())
                         for x in args))
            if len(self._admissions) >= self.capacity:
                del self._admissions[next(iter(self._admissions))]
            self._admissions[admission] = key, positions, sizes
            build = lambda: child.module(order, draws, cursor)
        # Canonicalize arbitrary singleton strides for tracing and DLPack.
        args = tuple(x.view(-1).view(x.shape) if x.is_contiguous() else x for x in args)
        if getattr(self, 'audit_layouts', False):
            import hashlib
            import json
            receipt = dict(code=key[0].hex(), bindings=repr(key[1:5]),
                           layouts=[str(item) for item in key[-1]],
                           instructions=[repr(op) for op in child.slots],
                           outputs=repr(child.results))
            fingerprint = hashlib.sha256(repr(key).encode()).hexdigest()
            self.audit_layouts.joinpath(f'{self._sequence:04}-{fingerprint}.json').write_text(
                json.dumps(receipt, indent=2))
            self._sequence += 1
        results = self._run(key, build,
                            args, live, width, count, start, getattr(directory, "waves", None))
        return [x[:sizes[i]] if i in sizes else x for i, x in zip(live, results, strict=True)]

    def _compile(self, body, args):
        return compile_step(body, args)

    def _method(self, key, build, args):
        rebuild = key not in self.methods
        if rebuild:
            if len(self.methods) >= self.capacity:
                del self.methods[next(iter(self.methods))]
            self.methods[key] = self._compile(build(), args)
        fn = self.methods.pop(key)
        self.methods[key] = fn
        return fn, rebuild

    def _run(self, key, build, args, live, width, count, start, waves=None):
        import mlx.core as mx
        with _allocator(mx, page=False) as keep:
            return self._execute(mx, keep, key, build, args, live, width, count, start, waves)

    def _execute(self, mx, keep, key, build, args, live, width, count, start, waves=None):
        from BreakPacket import current
        device = args[0].device
        fn, rebuild = self._method(key, build, args)
        if waves is not None:
            durations, boundary, indices, changed, constants = waves
            def bind(state, fixed):
                values = iter(fixed)
                return tuple(state[i] if i is not None else next(values) for i in indices)
            example = bind(args, constants)
            signature = ('eos', boundary.signature(), tuple((x.device, x.dtype, x.shape) for x in example))
            finish, cold = self._method(signature, boundary.module, example)
            rebuild |= cold
            split = len(args)
            args = (*args, *constants)
        args = tuple(_torch_port(x) for x in args)
        # MPS and MLX submit to distinct command queues. DLPack shares
        # storage, not command order. Synchronize once at the handoff.
        if device.type == "mps":
            torch.mps.synchronize()
            if not _keep_cache('MPS', keep, native=True):
                torch.mps.empty_cache()
        bound = time.perf_counter()
        caller = time.thread_time()
        arrays = tuple(
            mx.from_dlpack(x)
            if x.numel()
            else mx.zeros(
                x.shape, mx.bool_ if x.dtype == torch.bool else getattr(mx, str(x.dtype).split(".")[-1])
            )
            for x in args
        )
        state, fixed = arrays[:width], arrays[width:]
        valid = mx.array(True)
        if waves is None:
            state, valid = _run_steps(mx, fn, state, fixed, count, valid)
        else:
            # Only the word program advances the exploration cursor and journal.
            # Feed each EOS result directly into the next word on the same queue.
            for duration in durations:
                state, valid = _run_steps(mx, fn, state, arrays[width:split], duration, valid)
                # Complete the full word carry together. Otherwise evaluating the
                # AST limit can retain the other word outputs' intermediate graph.
                mx.async_eval(state, valid)
                outputs = finish(*bind(state, arrays[split:]))
                valid = valid & outputs[-1]
                state = list(state)
                for i, value in zip(changed, outputs[:-1], strict=True):
                    state[i] = value
                state = tuple(state)
        live_arrays = tuple(state[j] for j in live)
        mx.eval(*live_arrays, valid)
        valid_t = _from_mlx(mx, valid)
        if valid_t.device != device:
            valid_t = valid_t.to(device, non_blocking=True)
        current().require(valid_t, "MLX scan assertion or index overflow")
        outputs = []
        for a in live_arrays:
            t = _from_mlx(mx, a)
            outputs.append(t if t.device == device else t.to(device, non_blocking=True))
        elapsed = time.perf_counter() - bound
        self.last_call = {
            "rebuilt": rebuild,
            "prepare_s": bound - start,
            "execute_s": elapsed,
            "caller_execute_s": time.thread_time() - caller,
            "ticks": count,
            "sentence_waves": len(durations) if waves is not None else 0,
            "scan_ms": 1000 * elapsed / count,
            "mlx_peak_mib": mx.get_peak_memory() / 2**20,
        }
        # The allocators share the same physical pool, but cannot reuse
        # one another's cached buffers during publication.
        del arrays, state, fixed
        if not _keep_cache('MLX', keep):
            mx.clear_cache()
        return outputs


@torch.library.custom_op('basicmodel::native_bounded', mutates_args=())
def _bounded(inputs: list[torch.Tensor], width: int, count: int, program: int) -> list[torch.Tensor]:
    raise RuntimeError('bounded recurrence must be lowered during MLX compilation')


@_bounded.register_fake
def _bounded_metadata(inputs, width, count, program):
    return [x.contiguous().clone() for x in inputs[:width]]


class _BoundedMarker(torch.nn.Module):
    def __init__(self, width, count, program):
        super().__init__()
        self.width, self.count, self.program = width, count, program

    def forward(self, *inputs):
        return _bounded(list(inputs), self.width, self.count, self.program)


@torch.library.custom_op('basicmodel::native_rounds', mutates_args=())
def _rounds(inputs: list[torch.Tensor], width: int) -> list[torch.Tensor]:
    raise RuntimeError('native rounds must be lowered during MLX compilation')


@_rounds.register_fake
def _metadata(inputs, width):
    return [x.contiguous().clone() for x in inputs[:width]]


class _Marker(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, *inputs):
        return _rounds(list(inputs), self.width)


def compile_page(graph, inputs, *, round_methods=None):
    """Compile three separate regions sharing MLX arrays by position."""
    import mlx.core as mx
    loop = graph.rounds_0
    graph.rounds_0 = _Marker(loop.width)
    try:
        # The outer page includes CPU-created constants and explicit
        # transfers. Trace metadata in one device domain. The MLX arrays
        # are still imported directly from their original storage.
        for module in (*graph.modules(), *loop.step.modules()):
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                if 'device' in node.kwargs:
                    node.kwargs = dict(node.kwargs, device=torch.device('cpu'))
            module.recompile()
        specs = tuple(torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device='cpu')
                      for x in inputs)
        fn = compile_step(graph, specs, loop=loop, round_methods=round_methods)
    finally:
        graph.rounds_0 = loop

    def execute(*values, ticks=loop.count):
        with _allocator(mx, page=True) as keep:
            values = tuple(_torch_port(x) for x in values)
            if any(x.device.type == 'mps' for x in values):
                torch.mps.synchronize()
                if not _keep_cache('MPS', keep):
                    torch.mps.empty_cache()
            try:
                result = fn(tuple(mx.from_dlpack(x) for x in values), ticks,
                            os.getenv("BASICMODEL_PROFILE_STAGES") == "1")
                execute.timings = fn.timings
                return tuple(_from_mlx(mx, x) for x in result)
            finally:
                if not _keep_cache('MLX', keep):
                    mx.clear_cache()

    return execute
