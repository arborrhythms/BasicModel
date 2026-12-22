"""Dyadic spatial pyramid reduction with runtime-sized levels.

The compiler sees the two batchwise reductions. Power-of-two padding and
the number of pair sums are properties of the concrete field in a call.
"""
import torch
import torch.nn.functional as F


def _lane_sum(x):
    flat = x.flatten(1)
    # OpenMP changes the reduction tree when one lane is presented alone.
    # Use that same single-lane kernel for large CPU reductions in tiles.
    if x.device.type == 'cpu' and flat.size(1) >= 32768:
        return torch.cat([row.sum(-1) for row in flat.split(1)])
    return flat.sum(-1)


def match(put: torch.Tensor, wanted: torch.Tensor, axes: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    # Pad one lane tile at a time. The dyadic tree never crosses lanes.
    if put.size(0) == wanted.size(0) and put.size(0) > 1 and 0 not in axes:
        width = 1
        for axis, (left, right) in enumerate(zip(put.shape[1:], wanted.shape[1:]), 1):
            n = max(left, right)
            width *= 1 << max(0, (n - 1).bit_length()) if axis in axes else n
        tile = max(1, (1 << 22) // max(1, width))
        if tile < put.size(0):
            parts = [match(a, b, axes) for a, b in zip(put.split(tile), wanted.split(tile))]
            return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    put, wanted = put.clamp_min(0), wanted.clamp_min(0)
    for axis in axes:
        size = 1 << max(0, (max(put.shape[axis], wanted.shape[axis]) - 1).bit_length())
        pads = lambda t: [0, 0] * (t.ndim - 1 - axis) + [0, size - t.shape[axis]]
        put, wanted = F.pad(put, pads(put)), F.pad(wanted, pads(wanted))
    total = _lane_sum(wanted)
    levels = max(put.shape[axis].bit_length() - 1 for axis in axes)
    overlap = lambda: _lane_sum(torch.minimum(put, wanted))
    if levels == 0:
        return overlap(), total
    # Collect one scalar per lane per level. Fold coarse to fine so
    # the small dyadic corrections are combined before the largest term.
    # Dividing first keeps even a near-limit intersection representable.
    intersections = [overlap()]
    for level in range(levels - 1, -1, -1):
        for axis in axes:
            if put.shape[axis] > 1:
                shape = list(put.shape)
                shape[axis:axis + 1] = [shape[axis] // 2, 2]
                put, wanted = put.reshape(shape).sum(axis + 1), wanted.reshape(shape).sum(axis + 1)
        intersections.append(overlap())
    K = intersections.pop()
    for finer in reversed(intersections):
        K = K * 0.5 + finer * 0.5
    return K, total


# Keep the variable-depth reduction in one operator. Neither its result
# shapes nor the shape of its cotangent depend on the number of levels.
compiled_match = torch.library.custom_op('basicmodel::pyramid_match', mutates_args=())(match)


@compiled_match.register_fake
def _match_shapes(put, wanted, axes):
    batch = torch.broadcast_shapes(put.shape[:1], wanted.shape[:1])
    dtype = torch.promote_types(put.dtype, wanted.dtype)
    if not dtype.is_floating_point:
        # Integral sums become floating only when divided by a level weight.
        singleton = all(torch.sym_max(put.shape[axis], wanted.shape[axis]) == 1 for axis in axes)
        dtype = torch.int64 if singleton else torch.get_default_dtype()
    total_dtype = wanted.dtype if wanted.is_floating_point() else torch.int64
    return put.new_empty(batch, dtype=dtype), wanted.new_empty(wanted.shape[:1], dtype=total_dtype)


@torch.library.custom_op('basicmodel::pyramid_match_vjp', mutates_args=())
def _match_vjp(put: torch.Tensor, wanted: torch.Tensor, axes: list[int],
               grad_match: torch.Tensor, grad_total: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Replay the same pair sums. In particular, minimum splits the gradient
    # evenly at ties, including ties introduced by padding.
    if not put.is_floating_point():
        _, pullback = torch.func.vjp(lambda b: match(put, b, axes), wanted)
        grad_wanted, = pullback((grad_match, grad_total))
        grad_put = torch.zeros_like(put)
    elif not wanted.is_floating_point():
        _, pullback = torch.func.vjp(lambda a: match(a, wanted, axes)[0], put)
        grad_put, = pullback(grad_match)
        grad_wanted = torch.zeros_like(wanted)
    else:
        _, pullback = torch.func.vjp(lambda a, b: match(a, b, axes), put, wanted)
        grad_put, grad_wanted = pullback((grad_match, grad_total))
    return grad_put.contiguous(), grad_wanted.contiguous()


@_match_vjp.register_fake
def _vjp_shapes(put, wanted, axes, grad_match, grad_total):
    return put.new_empty(put.shape), wanted.new_empty(wanted.shape)


def _save_inputs(ctx, inputs, output):
    put, wanted, ctx.axes = inputs
    ctx.save_for_backward(put, wanted)


def _backward(ctx, grad_match, grad_total):
    put, wanted = ctx.saved_tensors
    if grad_total is None:
        grad_total = wanted.new_zeros(wanted.shape[:1])
    grad_put, grad_wanted = _match_vjp(put, wanted, ctx.axes, grad_match, grad_total)
    return (grad_put if ctx.needs_input_grad[0] else None,
            grad_wanted if ctx.needs_input_grad[1] else None, None)


compiled_match.register_autograd(_backward, setup_context=_save_inputs)
