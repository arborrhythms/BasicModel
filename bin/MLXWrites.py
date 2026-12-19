"""Decompositions for fixed-shape indexed updates in the exported pump.

Use additive scatter only on Metal-supported element widths. Resolve repeated
assignments in source order and never build a destination-by-source matrix.
"""
import torch


def add(x, dim, index, src):
    if x.dtype != torch.long:
        if x.dtype == torch.bool:
            return torch.scatter_add(x.int(), dim, index, src.int()) != 0
        return torch.scatter_add(x, dim, index, src)
    # Metal scatter cannot accumulate 64-bit elements. Accumulate unsigned
    # limbs small enough even if every update lands at the same destination.
    bits = 16
    while bits > 1 and index.size(dim) * ((1 << bits) - 1) > torch.iinfo(torch.int32).max:
        bits //= 2
    if bits == 1:
        raise ValueError("scatter axis too long for 32-bit limb accumulation")
    result = x
    zeros = torch.zeros_like(x, dtype=torch.int32)
    for shift in range(0, 64, bits):
        radix = 1 << min(bits, 64 - shift)
        chunk = src if not shift else torch.div(src, 1 << shift, rounding_mode='floor')
        part = torch.scatter_add(zeros, dim, index, (chunk % radix).int())
        result = result + part.long() * (1 << shift)
    return result


def index_add(x, dim, index, source, *, alpha=1):
    shape = [1] * x.ndim
    shape[dim] = -1
    return add(x, dim, index.reshape(shape).expand_as(source),
               source if alpha == 1 else source * alpha)


def index_fill(x, dim, index, value):
    dim %= x.ndim
    slots = index.flatten() % x.size(dim)
    mask = torch.zeros(x.size(dim), dtype=torch.int32, device=x.device)
    mask = mask.scatter_add(0, slots, torch.ones_like(slots, dtype=torch.int32))
    shape = [1] * x.ndim
    shape[dim] = -1
    return torch.where(mask.view(shape) > 0, torch.full_like(x, value), x)


def index_copy(x, dim, index, source):
    if not index.numel():
        return x
    dim %= x.ndim
    # A 1-D journal update shares addresses across all trailing columns.
    keys = index.reshape(-1)
    pos = torch.arange(keys.numel(), device=x.device)
    order = (keys * keys.numel() + pos).argsort()
    from PumpExport import searchsorted
    destinations = torch.arange(x.size(dim), device=x.device)
    ordered = keys.index_select(0, order)
    at = (searchsorted(ordered, destinations, right=True) - 1).clamp_min(0)
    selected = order.index_select(0, at)
    shape = [1] * x.ndim
    shape[dim] = -1
    live = (keys.index_select(0, selected) == destinations).reshape(shape)
    return torch.where(live, source.index_select(dim, selected), x)


def scatter(x, dim, index, src, reduce=None, include_self=True):
    """Read the last sorted source of each destination, preserving untouched rows."""
    from PumpExport import gather, searchsorted
    dim %= x.ndim
    if not index.numel():
        return x
    if not torch.is_tensor(src):
        src = torch.full_like(index, src, dtype=x.dtype)
    keys = index.movedim(dim, -1)
    values = src[tuple(slice(0, n) for n in index.shape)].movedim(dim, -1)
    if reduce in ('amax', 'amin'):
        order = values.argsort(descending=reduce == 'amin')
        keys = gather(keys, -1, order)
        values = gather(values, -1, order)
    elif reduce is not None:
        raise ValueError(f'unhandled reduction {reduce}')
    pos = torch.arange(keys.size(-1), device=x.device)
    permutation = (keys * keys.size(-1) + pos).argsort()
    ordered = gather(keys, -1, permutation)
    before = x.movedim(dim, -1)
    dest = torch.arange(x.size(dim), device=x.device).expand(*keys.shape[:-1], -1)
    at = (searchsorted(ordered, dest, right=True) - 1).clamp_min(0)
    used = gather(ordered, -1, at) == dest
    picked = gather(values, -1, gather(permutation, -1, at))
    if any(k != n for k,n in zip(used.shape, before.shape)):
        pads = tuple(v for k,n in reversed(list(zip(used.shape, before.shape))) for v in (0,n-k))
        used = torch.nn.functional.pad(used, pads)
        picked = torch.nn.functional.pad(picked, pads)
    if include_self and reduce is not None:
        picked = (torch.maximum if reduce == 'amax' else torch.minimum)(picked, before)
    return torch.where(used, picked, before).movedim(-1, dim).contiguous()


def put(x, indices, values, accumulate=False):
    """Coalesce adjacent advanced indexing axes into one row address."""
    axes = [i for i, v in enumerate(indices) if v is not None]
    if not axes or axes != list(range(axes[0], axes[-1]+1)):
        raise ValueError("expected consecutive tensor indices")
    dim, last = axes[0], axes[-1]
    flat = 0
    for axis in axes:
        index = indices[axis]
        if index.dtype not in (torch.int32, torch.int64):
            raise ValueError("a data-dependent boolean write must use a fixed mask")
        flat = flat * x.size(axis) + index % x.size(axis)
    updates = values.expand(*x.shape[:dim], *flat.shape, *x.shape[last+1:])
    page = x.flatten(dim, last)
    updates = updates.reshape(*page.shape[:dim], flat.numel(), *page.shape[dim+1:])
    write = index_add if accumulate else index_copy
    return write(page, dim, flat.reshape(-1), updates).reshape_as(x)


def any_dims(x, dim=None, keepdim=False):
    if isinstance(dim,(tuple,list)) and not dim:
        return x.bool()
    return ((x != 0).int().sum(dim, keepdim) > 0).to(
        x.dtype if x.dtype == torch.uint8 else torch.bool)


def all_dims(x, dim=None, keepdim=False):
    if isinstance(dim,(tuple,list)) and not dim:
        return x.bool()
    return ((x == 0).int().sum(dim, keepdim) == 0).to(
        x.dtype if x.dtype == torch.uint8 else torch.bool)


def copy(x, src, non_blocking=False):
    return src.to(x).expand_as(x).contiguous().clone()


def max_dim(x, dim, keepdim=False):
    return x.amax(dim, keepdim=keepdim), x.argmax(dim, keepdim=keepdim)


def cumprod(x, dim, *, dtype=None):
    parts = x.unbind(dim)
    if not parts:
        return x.to(dtype=dtype)
    out = [parts[0].to(dtype=dtype)]
    for part in parts[1:]:
        out.append(out[-1] * part)
    return torch.stack(out, dim)


def bucketize(x, boundaries, *, out_int32=False, right=False):
    from PumpExport import searchsorted
    return searchsorted(boundaries, x, out_int32=out_int32, right=right)


def index(x, indices):
    """A same-rank integer subscript selects blocks, not aligned elements.

    The delegate interprets a single equal-rank subscript as take_along_axis.
    Flatten the subscript first and restore all its axes after the block read.
    """
    axes = [axis for axis, ix in enumerate(indices) if ix is not None]
    if len(axes) != 1:
        return NotImplemented
    axis = axes[0]
    ix = indices[axis]
    if ix.ndim < 2 or ix.ndim != x.ndim or ix.dtype not in (torch.int32, torch.int64):
        return NotImplemented
    flat = ix.flatten()
    if x.size(axis):
        flat = torch.where(flat < 0, flat + x.size(axis), flat)
    return x.index_select(axis, flat).unflatten(axis, ix.shape)


def rules():
    aten = torch.ops.aten
    from PumpExport import power_of_two
    return {aten.index.Tensor: index, aten.new_empty.default: scratch, aten.empty_like.default: torch.zeros_like,
            aten.cummax.default: cummax,
            aten.view.dtype: place_bits, aten.__lshift__.Scalar: scalar_shift, aten.bitwise_left_shift.Scalar_Tensor: tensor_shift,
            aten.unfold.default: unfold, aten.cummin.default: cummin, aten.pow.Scalar: scalar_power,
            aten.bucketize.Tensor: bucketize, aten.exp2.default: power_of_two,
            aten.index_add.default: index_add, aten.index_copy.default: index_copy,
            aten.index_fill.int_Scalar: index_fill, aten.index_put.default: put,
            aten.scatter.src: scatter, aten.scatter.value: scatter,
            aten.scatter_reduce.two: scatter, aten.scatter_add.default: add_long,
            aten.any.default: any_dims, aten.any.dim: any_dims, aten.any.dims: any_dims,
            aten.all.default: all_dims, aten.all.dim: all_dims, aten.all.dims: all_dims,
            aten.copy.default: copy, aten.max.dim: max_dim, aten.cumprod.default: cumprod}


def add_long(x, dim, index, src):
    # Re-enter the native kernel on supported types when tracing a
    # functional graph. No decompositions run during ordinary training.
    return add(x, dim, index, src) if x.dtype == torch.long else NotImplemented


def unfold(x, dimension, size, step):
    axis = dimension % x.ndim
    starts = torch.arange(0, x.size(axis)-size+1, step, device=x.device)
    cols = starts[:, None] + torch.arange(size, device=x.device)
    return x.index_select(axis, cols.flatten()).unflatten(axis, cols.shape).movedim(axis+1, -1)


def scratch(x, size, **options):
    # MLX has no uninitialized allocator. These destinations are overwritten.
    return x.new_zeros(size, **options)


def cummin(x, dim):
    return prefix_extreme(x, dim, False)


def cummax(x, dim):
    return prefix_extreme(x, dim, True)


def prefix_extreme(x, dim, maximum):
    # Parallel prefix, choosing the latest index on a tie.
    axis = dim % x.ndim
    loc = torch.arange(x.size(axis), device=x.device)
    shape = [1]*x.ndim
    shape[axis] = -1
    pos = loc.view(shape).expand_as(x)
    for bit in range((len(loc)-1).bit_length()):
        previous = (loc - (1 << bit)).clamp_min(0)
        before = x.index_select(axis, previous)
        pos = torch.where(before > x if maximum else before < x, pos.index_select(axis, previous), pos)
        x = torch.maximum(x, before) if maximum else torch.minimum(x, before)
    return x, pos


def scalar_shift(x, amount):
    return x * (1 << amount)


def tensor_shift(value, amount):
    width = torch.iinfo(amount.dtype).bits
    powers = torch.arange(width-1, device=amount.device, dtype=torch.float32)
    limbs = torch.full_like(powers, 2.).pow(powers).to(amount.dtype)
    sign = torch.full_like(limbs[:1], torch.iinfo(amount.dtype).min)
    table = torch.cat((limbs, sign, torch.zeros_like(sign)))
    index = torch.where((amount >= 0) & (amount < width), amount, width)
    return value * table.index_select(0, index.long().flatten()).reshape_as(amount)


def scalar_power(value, powers):
    dtype = powers.dtype if powers.is_floating_point() else torch.get_default_dtype()
    return torch.full_like(powers, value, dtype=dtype).pow(powers)


def place_bits(x, dtype):
    """Translate finite binary32 place coordinates and their int32 wire format.

    Place storage and the packet use bit identity, including signed zero. The
    exponent estimate is corrected on both sides of a power of two before a
    significand is extracted. All scaling factors are exact powers of two.
    """
    if x.dtype == dtype:
        return x
    unit = 1 << 23
    if x.dtype == torch.float32 and dtype == torch.int32:
        a = x.abs()
        exponent = a.clamp_min(2.**-126).log2().floor().clamp(-126, 127)
        scale = torch.full_like(exponent, 2.).pow(exponent)
        exponent = torch.where((a < scale) & (exponent > -126), exponent-1, exponent)
        exponent = torch.where((a >= scale*2) & (exponent < 127), exponent+1, exponent)
        fraction = a / torch.full_like(exponent, 2.).pow(exponent)
        positive = (exponent.int()+126)*unit + (fraction*unit).int()
        sign = (x < 0) | ((x == 0) & (x.reciprocal() < 0))
        return torch.where(sign, positive | torch.iinfo(torch.int32).min, positive)
    if x.dtype == torch.int32 and dtype == torch.float32:
        u = x & torch.iinfo(torch.int32).max
        exponent = torch.div(u, unit, rounding_mode='floor')
        fraction = (u % unit).float() / unit
        significand = torch.where(exponent == 0, fraction, fraction+1.)
        power = (exponent - 127).clamp_min(-126).float()
        magnitude = significand * torch.full_like(power, 2.).pow(power)
        return torch.where(x < 0, -magnitude, magnitude)
    raise ValueError(f"unsupported wire types {x.dtype} to {dtype}")
