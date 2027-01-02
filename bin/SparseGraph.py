"""Signed, paired receptive fields. All factor and admission work stays on device."""
from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F

from SigmaPiOperator import (DelayedColumns, K, Operator, paired, advance_frame,
                             frame_of, initialize_frame, materialize, stage_frame)


def initialize_pool(layer):
    """Reserve dormant rows in U. Fixed grammar edges are topology, not candidates."""
    w = layer.candidate_weight
    if hasattr(layer, 'candidate_against'):
        w = w - layer.candidate_against
    if hasattr(layer, 'source_range'):
        w = w * _source_mask(layer, w)
    initialize_frame(layer, w, getattr(layer, 'rf_capacity', 0))


def stage_pool(layer, updates, samples=None):
    """Advance the learned frame before applying the bank's support constraints."""
    p = layer.candidate_weight
    proposed = updates.get(p, p)
    if hasattr(layer, 'candidate_against'):
        neg = layer.candidate_against
        proposed = proposed - updates.get(neg, neg)
    count = getattr(layer, 'rf_capacity', 0)
    frame = frame_of(layer)
    decoded = materialize(frame)
    # Carry the last support projection (including shrinkage) into the
    # next local correction instead of reviving pruned coefficients.
    change = proposed - decoded[count:]
    if hasattr(layer, 'source_range'):
        change = change * _source_mask(layer, change)
    if samples is not None:
        x, y = samples
        current = Operator(decoded, frame=frame)
        with torch.autocast(x.device.type, enabled=False):
            if hasattr(layer, '_binding_percepts'):
                # Balance rare text words against frequent scene pixels/places on order zero.
                x = x.float() / x.float().norm(dim=1, keepdim=True).clamp_min(1.)
            frame = current.oja_frame(x, y[-len(frame[0]):], .01)
    triple = advance_frame(frame, F.pad(change, (0, 0, count, 0)))
    stage_frame(layer, triple, updates)
    weights = materialize(triple)
    if count:
        rf = weights[:count].gather(1, layer.rf_indices.clamp_min(0))
        if not hasattr(layer, 'candidate_against'):
            rf = rf.clamp_min(0)
        updates[layer.rf_weights] = rf.masked_fill(layer.rf_indices < 0, 0.)
    pool = weights[count:]
    if hasattr(layer, 'source_range'):
        pool = pool * _source_mask(layer, pool)
    updates[p] = pool.relu()
    if hasattr(layer, 'candidate_against'):
        updates[layer.candidate_against] = (-pool).relu()


def promote_frame(layer, updates, dest):
    """Rotate the promoted U rows into the unused seats, leaving a small seed.

    The disjoint two-row rotations preserve U.T @ U even when the selected
    candidate shares its modes with other rows. V and gains do not change.
    """
    u, s, v = (updates[p] for p in frame_of(layer))
    count = layer.rf_capacity
    reserved, pool = u[:count], u[count:]
    pick = dest.to(u)
    sine = (torch.rand(len(pool), 1, device=u.device) + .5) / 256
    cosine = (1. - sine.square()).sqrt()
    promoted = pick @ (cosine * pool) - (pick @ sine) * reserved
    fresh = sine * pool + cosine * (pick.T @ reserved)
    u = torch.cat((torch.where(dest.any(1, keepdim=True), promoted, reserved),
                   torch.where(dest.any(0)[:, None], fresh, pool)))
    updates[layer._local_u] = u
    return materialize((fresh, s, v))


def mark_empty(layer):
    w = layer.rf_weights
    if not w.is_inference():
        layer._empty_rf = (id(w), w._version)


def promotion_room(live, candidates):
    """Expose the next fixed page only when all earlier pages are full.

    Both banks use this one mask, and neither a Python page counter nor a
    checkpoint migration is needed. Holes are filled before new pages.
    """
    page = min(8, candidates)
    if len(live) <= page:
        return ~live
    slots = torch.arange(len(live), device=live.device)
    first_free = torch.where(live, len(live), slots).amin()
    return ~live & (slots // page <= first_free // page)


def reserve(layer, start, count):
    """Predeclare destinations so admission never reallocates during a brick."""
    device = layer.candidate_weight.device
    layer.rf_start = start
    layer.rf_capacity = count
    layer.register_buffer('rf_indices', torch.full((count, K), -1, dtype=torch.long, device=device))
    layer.register_buffer('rf_weights', torch.zeros(count, K, device=device))
    # Fresh storage is provably empty. A load or a write invalidates
    # this stamp even if the dimensions stay fixed.
    mark_empty(layer)
    layer.register_buffer('rf_live', torch.zeros(count, dtype=torch.bool, device=device))
    layer.register_buffer('rf_stability', torch.zeros(layer.n_candidates, dtype=torch.long, device=device))
    layer.register_buffer('rf_previous', torch.full((layer.n_candidates, K), -1, dtype=torch.long, device=device))


def _seats(layer, established):
    count = getattr(layer, 'rf_capacity', 0)
    promoted = torch.arange(count, device=established.device) + getattr(layer, 'rf_start', 0)
    pool = layer.candidate_indices() + layer.full_start if layer.n_candidates else established[:0]
    return torch.cat((established, promoted, pool))


def _bank(layer, rows, fixed, pool, delay, *, nonneg=False, independent=False):
    if getattr(layer, 'rf_capacity', 0):
        admitted = fixed.new_zeros(layer.rf_capacity, layer.nInput)
        admitted.scatter_add_(1, layer.rf_indices.clamp_min(0), layer.rf_weights)
        fixed = torch.cat((fixed, admitted))
    w = torch.cat((fixed, pool))
    # Only RF-enabled banks authorize pruning established Sigma routes.
    # Otherwise use dense execution when the topology could exceed K.
    bounded = (hasattr(layer, 'rf_capacity') or hasattr(layer, 'coordinates')
               or layer.nInput <= K or layer.nnz <= K)
    narrow = len(fixed) if bounded else 0
    if narrow and layer.nInput > K:
        top = fixed.abs().topk(K, dim=1).indices
        w[:len(fixed)] = torch.zeros_like(fixed).scatter(1, top, fixed.gather(1, top))
    if getattr(layer, 'normalized', False):
        from SigmaPiOperator import column_simplex
        if independent:
            # Only the current symbols have a shared activation budget.
            # Bias and delayed inputs keep their original column budgets.
            split = layer._bias_column
            suffix, unknown = column_simplex(w[:, split:], len(pool))
            # An established kind may overlap any other kind. Until
            # admission each candidate instead has one incoming L1 unit
            # across its current signed edges, shared by both poles.
            established = w[:len(fixed), :split].clamp(-1., 1.)
            candidates = w[len(fixed):, :split]
            candidates = candidates / candidates.abs().sum(1, keepdim=True).clamp_min(1.)
            w = torch.cat((torch.cat((established, candidates)), suffix), 1)
            unknown = F.pad(unknown, (split, 0))
        else:
            w, unknown = column_simplex(w, len(pool))
    held = slice(delay, 2 * delay) if delay else None
    # The factor tensors live across bricks. Invalidate on a changed source
    # parameter, topology, checkpoint restore, dtype or device migration.
    record = layer.training and hasattr(layer, "rf_capacity")
    stamp = (_stamp(layer, delay), independent)
    cached = layer.__dict__.get('_rf_operator')
    if cached is not None and cached[0] == stamp:
        op = cached[1]
        op.samples = [] if record else None
        return op
    # The legal support, fixed routes and gain gates form an execution
    # view of the learned frame. Its inverse must respect that projection.
    local = getattr(layer, '_factor_learning', False)
    op = Operator(w, rows, held=held, narrow=narrow, record=record,
                  frame=frame_of(layer) if local and hasattr(layer, '_local_s') else None,
                  projected=local or getattr(layer, 'normalized', False),
                  chart='pi' if hasattr(layer, 'coordinates') else 'sigma', nonneg=nonneg)
    if getattr(layer, 'normalized', False):
        op.unknown = unknown
    layer._rf_operator = stamp, op
    return op


def _direct_product(lanes, weights, edges, sample):
    """K adjacent ports per row. Zero is absorbing only on connected edges."""
    connected, has_edge = edges
    extra = (1,) * (lanes.ndim - 2)
    mask = connected.view(*connected.shape, *extra)
    safe_x = torch.where(mask, lanes.float().clamp_min(0.), 1.)
    w = weights.float().masked_fill(~connected, 0.).view(*weights.shape, *extra)
    terms = w * safe_x.log()
    out = torch.where(has_edge.view(-1, *extra), terms.sum(1).exp(), 0.)
    # In the finite learning chart missing factors contribute log(1).
    finite = torch.where(safe_x > 0., terms, 0.).sum(1) if sample else None
    return out, finite


def _pi_eval_core(field, w_wide, indices, weights_narrow, w_wide_sign, w_wide_mandatory,
                  chart, record, aggregate=False, edges=None):
    from Layers import membership_log
    work_dtype = w_wide.dtype
    x = field.movedim(-1, 0).to(work_dtype)
    n = indices.size(0)
    m = w_wide.size(0)
    y_parts = []
    hard_parts = []
    pres_parts = []
    direct = n and edges is not None and not torch.is_grad_enabled()
    if direct:
        established, finite = _direct_product(x[indices.clamp_min(0)], weights_narrow, edges, record)
    elif n:
        lanes = x[indices.clamp_min(0)]
        w = weights_narrow.masked_fill(indices < 0, 0.).view(*weights_narrow.shape, *([1] * (x.ndim - 1)))
        w_sign = w.sign()
        exact_lanes = torch.where(lanes > 0, lanes, 1.).log()
        y_parts.append((w * exact_lanes).sum(1))
        hard_parts.append((w_sign * (lanes <= 0).to(work_dtype)).sum(1))
        pres_parts.append((w_sign * (lanes > 0).to(work_dtype)).sum(1))
    logs = None
    if direct and not m:
        # Empty wide witnesses still carry their batch and pole dimensions.
        empty = established[:0]
        witness = (empty[:, :, -1:],) * 3 if aggregate else ()
        if not record:
            return established.to(field.dtype), None, None, *witness
        logs = membership_log(x) if chart is None else chart.movedim(-1, 0).to(work_dtype)
        if aggregate:
            logs, finite = logs[:, :, :-1], finite[:, :, :-1]
        return (established.to(field.dtype), logs.flatten(1, -2).mean(1),
                finite.flatten(1, -2).mean(1), *witness)
    if m:
        logs = membership_log(x) if chart is None else chart.movedim(-1, 0).to(work_dtype)
        with torch.autocast(x.device.type, enabled=False):
            y_w = (w_wide @ logs.flatten(1)).reshape(m, *x.shape[1:])
            hard_w = (w_wide_mandatory @ (x <= 0).to(work_dtype).flatten(1)).reshape(m, *x.shape[1:])
            pres_w = (w_wide_sign @ (x > 0).to(work_dtype).flatten(1)).reshape(m, *x.shape[1:])
        y_parts.append(y_w)
        hard_parts.append(hard_w)
        pres_parts.append(pres_w)
    y = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, 0)
    hard = hard_parts[0] if len(hard_parts) == 1 else torch.cat(hard_parts, 0)
    pres = pres_parts[0] if len(pres_parts) == 1 else torch.cat(pres_parts, 0)
    out = torch.where((pres > 0) & (hard == 0), y, -torch.inf).exp().to(field.dtype)
    witness = (y[:, :, -1:].clone(), hard[:, :, -1:].clone(), pres[:, :, -1:].clone()) if aggregate else ()
    if direct:
        out = torch.cat((established.to(field.dtype), out))
        if record:
            y = torch.cat((finite, y))
    if record:
        if logs is None:
            logs = membership_log(x) if chart is None else chart.movedim(-1, 0).to(work_dtype)
        if aggregate:
            logs, y = logs[:, :, :-1], y[:, :, :-1]
        return (out, logs.reshape(len(logs), -1, 2).mean(1), y.reshape(len(y), -1, 2).mean(1), *witness)
    return (out, None, None, *witness)


def product_support(weights, narrow):
    positive = weights > 0
    required = torch.cat((positive[:narrow], weights[narrow:] >= 1))
    count = required.sum(1)
    return torch.where((count > 0)[:, None], required, positive).float(), count.clamp_min(1)


@torch.compiler.assume_constant_result
def _log_epsilon():
    # This architectural constant must stay a literal. With dynamic shapes
    # Dynamo otherwise lifts the module float to a double scalar on Metal.
    from Layers import EPS_LOG
    return EPS_LOG


def activation_products(source, ids, weights, narrow, aggregate, rf=None):
    """Pi on occupied concept seats. Unseated inputs are exactly zero.

    An established edge always requires evidence, whatever its exponent.
    Wide candidates keep the log floor for soft factors. Account for every
    absent column analytically so no occurrence by inventory page is needed.
    """
    from Layers import membership_log
    epsilon = _log_epsilon()
    with torch.autocast(source.device.type, enabled=False):
        x = source.transpose(0, 1).float().clamp(0., 1.)
        at = ids.T
        valid = (at >= 0) & (at < weights.size(1))
        safe = at.clamp(0, weights.size(1)-1)
        # The occupied sources are unique. Select the columns once for
        # both poles, independent of the full inventory size. Empty promoted
        # banks retain their output seats without reading any established rows.
        skip = narrow if rf is not None and rf[2] else 0
        n = narrow - skip
        packed = rf is not None and len(rf) >= 4
        if packed:
            # The exponent and support test use the same input address.
            # Gather them as one contiguous record per occupied seat.
            # Published routes include a zero sentinel. Gather it directly
            # instead of masking a whole seat-by-output page every pump.
            sentinel = rf[3].size(0) == weights.size(1) + 1
            address = torch.where(valid, at, weights.size(1)) if sentinel else safe
            pair = rf[3].index_select(0, address.flatten()).view(*safe.shape, 2, len(weights)-skip)
            # Keep the paired layout through the candidate-only contraction.
            # Splitting and stacking again copies every selected edge.
            if not sentinel:
                pair = pair * valid[..., None, None]
            paired_rows = pair.transpose(1, 2).transpose(2, 3)
            w, checks = paired_rows.unbind(1)
        else:
            w = weights[skip:, safe].movedim(0, 1) * valid[:, None]
        # x is already clamped. The extra derivative mask in membership_log
        # is needed only on the autograd path.
        logs = x.clamp_min(epsilon).log() if not torch.is_grad_enabled() else membership_log(x)
        if packed and len(rf) == 6:
            floor, offset = rf[4:]
        else:
            floor = weights.new_full((), epsilon).log()
            offset = weights[narrow:].sum(1)*floor
        differences = (logs-floor).flatten(2)
        positive = (x > 0).float().flatten(2)
        if rf is None:
            support, minimum = product_support(weights, narrow)
        else:
            support, minimum = rf[:2]
        # A required edge is itself a presence witness. With none required,
        # one positive connected factor suffices. Both use one contraction.
        if not packed:
            checks = support[skip:, safe].movedim(0, 1) * valid[:, None]
        if not n and packed:
            # All occupied rows are candidates. Fold the two independent
            # contractions into one batch without mixing their operands.
            pages = torch.stack((differences, positive), 1)
            product, hits = (paired_rows @ pages).unbind(1)
        else:
            product, hits = w[:, n:] @ differences, checks @ positive
        wide = product + offset[None, :, None]
        mask = hits >= minimum[None, skip:, None]
        if n:
            strict = w[:, :n] @ torch.where(x > 0, x, 1.).log().flatten(2)
            y = torch.cat((strict, wide), 1)
        else:
            y = wide
        out = torch.where(mask, y.exp(), 0.)
        if skip:
            out = F.pad(out, (0, 0, skip, 0))

        out = out.transpose(0, 1).reshape(len(weights), *source.shape[1:])
        readings = source.size(2) - int(aggregate)
        avg = differences.view_as(logs)[:, :, :readings].mean(2) * valid[..., None]
        xm = weights.new_zeros(weights.size(1), 2).index_add(
            0, safe.flatten(), avg.flatten(0, 1)) / source.size(1) + floor
        ym = y.transpose(0, 1).reshape_as(out[skip:])[:, :, :readings].mean((1, 2))
        if skip:
            ym = F.pad(ym, (0, 0, skip, 0))
        return out.to(source), xm, ym


def write_products(page, products, replace, gain):
    """Pi[k] writes a response to a conceptual hypercone, without raising k.

    The reserved product slots start silent. A missing principal points
    at the first such slot. Blend before clearing any replaced principal.
    """
    first = len(page) - len(products)
    if gain is not None:
        split = len(products) - len(gain)
        inherited = page.index_select(0, replace[split:])
        dense = torch.lerp(products[split:], inherited, gain[:, None, None, None])
    page.index_fill_(0, replace, 0.)
    if gain is None:
        page[first:].copy_(products)
    else:
        page[first:first+split].copy_(products[:split])
        page[first+split:].copy_(dense)
    return page


def principal_window(source, addresses, principal, aggregate, output_slot=None, products=0):
    """Write unique packed concept seats along the existing sparse Pi edges."""
    if addresses.ndim == 1:
        addresses = addresses[:, None]
    addresses = addresses[:len(source)]
    lanes = torch.arange(source.size(1), device=source.device)
    if output_slot is not None:
        # field_seats emits every physical concept at most once per lane.
        # Padding and disconnected sources write only to the discarded row.
        slots = output_slot[addresses.clamp_min(0)]
        slots = slots.masked_fill((addresses < 0) | (slots < 0), len(principal) + products)
        values = torch.cat((source, source.amax(2, keepdim=True)), 2) if aggregate else source
        page = values.new_zeros(len(principal) + products + 1, *values.shape[1:])
        page[slots, lanes[None]] = values
        return page[:-1]
    # Standalone callers can supply repeated seats without a graph.
    if not len(source) or not len(principal):
        return source.new_zeros(len(principal), source.size(1),
                                source.size(2) + int(aggregate), 2)
    matches = addresses[:, None, :] == principal[None, :, None]
    positions = torch.arange(1, len(source)+1, device=source.device)
    last = (positions[:, None, None] * matches).amax(0)
    stated = source[(last-1).clamp_min(0), lanes[None]]
    valid = (principal[:, None] >= 0) & (last > 0)
    stated = torch.where(valid[..., None, None], stated, 0.)
    return torch.cat((stated, stated.amax(2, keepdim=True)), 2) if aggregate else stated


def window_tensors(*args, **kwargs):
    """Flat tensor ABI for compiled regions and the legacy round recorder.

    DivisiveState is a dataclass. Passing it through the recorder as an
    opaque Python leaf would pin the opening tick's gain on replay.
    """
    out = _window_core(*args, **kwargs)
    if len(out) == 6 and kwargs.get("product_norm"):
        r = out[5]
        return (*out[:5], r.gain, r.bias, r.active, r.divisor)
    if len(out) == 6 and kwargs.get('incoming_bias') is not None and kwargs.get('normalization_bias'):
        return (*out[:5], out[5].gain, out[5].bias)
    return out


@torch.compiler.assume_constant_result
def _window_floor():
    # Like _log_epsilon, this is a chart constant. Dynamic Dynamo can
    # otherwise pass the module-level Python float as a double input.
    from SigmaPiOperator import MIN_BIAS
    return MIN_BIAS


def _normalize_product_page(page, bias):
    from SigmaPiOperator import K, ProductState, multiplier
    if (not torch.compiler.is_compiling() and not torch.is_grad_enabled()
            and bias is not None and bias.shape == (1, page.size(1), page.size(2), 1)
            and K < 2 * len(page) <= 1024 and page.device.type == 'mps'):
        from BreakPacket import current
        scan = getattr(current(), 'mlx_scan', None)
        if getattr(getattr(scan, 'execute', None), 'backend', None) == 'mlx-native':
            from ProductPage import product_page
            symbols, gain, divisor = product_page(page, bias.float())
            return symbols, ProductState(gain, bias, symbols > 0, divisor)
    return multiplier(page, incoming_bias=bias)


def _window_core(stated, y, replace, gain, current_weight, suffix_weight, suffix, slot_idx, valid_mask,
                 capture=False, normalized=False, normalization_bias=False, incoming_bias=None,
                 product_norm=False, unused=None):
    if len(stated) != current_weight.size(1):
        # Unbound callers supply the principal rows alone.
        stated = F.pad(stated, (0, 0, 0, 0, 0, 0, 0, len(y)))
    current = write_products(stated, y, replace, gain)
    with torch.autocast(current.device.type, enabled=False):
        if product_norm and normalized:
            b = incoming_bias
            if b is not None and b.size(2) < current.size(2):
                b = torch.cat((b, b.amax(2, keepdim=True).expand(-1, -1, current.size(2) - b.size(2), -1)), 2)
            norm_current, reference = _normalize_product_page(current.float(), b)
            projected = paired(current_weight, norm_current)
            mean_src = norm_current[:, :, :-1] if capture else norm_current
            count = current.size(1) * (current.size(2) - int(capture))
            mean = mean_src.sum((1, 2)) / current.new_full((), max(1, count), dtype=torch.float32)
            current = norm_current
            total = projected + paired(suffix_weight, suffix.float())
        else:
            projected = paired(current_weight, current.float())
        if normalized and not product_norm:
            from SigmaPiOperator import variable_reference, partition_divisor, divider
            # The scale belongs to this reading only. Delay and bias do
            # not compete with this order's symbols for activation mass.
            if normalization_bias and incoming_bias is not None:
                b = incoming_bias.float().clamp_min(_window_floor())
                if b.size(2) < current.size(2):
                    # Match the aggregate reading appended by window() with no host read.
                    b = torch.cat((b, b.amax(2, keepdim=True).expand(-1, -1, current.size(2) - b.size(2), -1)), 2)
                inv_d, reference = variable_reference(b, current.float().sum((0, -1), keepdim=True))
                projected = projected * inv_d
                inv = inv_d.flatten()
            else:
                divisor = partition_divisor(current, (0, -1), bias=normalization_bias)
                reference = divider.reference(divisor)
                projected = projected * reference if normalization_bias else projected / divisor
                inv = reference.flatten()
            # Reduce the normalized inputs without writing a normalized
            # page. Each column of the small reduction matrix selects one
            # pole. The held reading is excluded from the learning sample.
            if capture:
                inv = F.pad(inv.view(current.size(1), -1)[:, :-1], (0, 1)).flatten()
            zero = torch.zeros_like(inv)
            scale = torch.stack((inv, zero, zero, inv), -1).reshape(-1, 2)
            count = current.size(1) * (current.size(2) - int(capture))
            # Keep the symbolic divisor inside the fp32 tensor domain.
            # Lowering a reciprocal of a symbolic integer can create a
            # double scalar on Metal even when the numerator is float.
            divisor_samples = current.new_full((), count, dtype=torch.float32)
            mean = ((current.float().flatten(1) @ scale) / divisor_samples).to(current)
        if not (product_norm and normalized):
            total = projected + paired(suffix_weight, suffix.float())
    if slot_idx.ndim == 1:
        selected = total.index_select(0, slot_idx)
    else:
        selected = total[slot_idx, torch.arange(total.size(1), device=total.device)[None]]
    selected = selected * valid_mask.view(*valid_mask.shape, *([1] * (selected.ndim - valid_mask.ndim)))
    if capture:
        # The final reading is the reduction used by at_rows. It is not
        # another occurrence for the Oja sample or for attention.
        held = current[:, :, -1:]
        # Keep normalized Π values in fp32 for the power inverse. A bf16
        # value near unity loses the information carried by its log.
        if normalized and not product_norm:
            if normalization_bias and incoming_bias is not None:
                held = (held * inv_d[:, :, -1:]).to(held)
            else:
                held = (held * reference[:, :, -1:]).to(held) if normalization_bias else held / divisor[:, :, -1:]
        elif not normalized:
            mean = current[:, :, :-1].mean((1, 2))
        result = (selected[:, :, :-1].to(stated), mean, total[:, :, :-1].mean((1, 2)),
                  held.contiguous(), total[:, :, -1:].contiguous())
        return (*result, reference.detach()) if normalized else result
    if not normalized:
        mean = current.flatten(1, 2).mean(1)
    result = selected.to(stated), mean, total.flatten(1, 2).mean(1)
    if unused is None:
        return result
    if normalized and product_norm:
        from SigmaPiOperator import sigma_from_product
        return (*result, sigma_from_product(current, unused))
    # The symbols' unexplained mass at each reading, without a normalized page.
    poles = current.float().sum(-1, keepdim=True)
    left = (poles * unused.float().view(-1, 1, 1, 1)).sum(0, keepdim=True)
    if normalized and normalization_bias and not product_norm:
        scale, free = (inv_d, reference.gain) if incoming_bias is not None else (reference, reference)
    else:
        # Product normalization has already written its symbols to the page.
        scale = reference if normalized and not product_norm else torch.ones_like(left)
        free = (1. - poles.sum(0, keepdim=True) * scale).clamp_min(0.)
    left = left * scale + free
    return (*result, left.clamp_min(_window_floor()))


def _stamp(layer, delay):
    tensors = (*layer.parameters(recurse=False), *layer.buffers(recurse=False))
    return (delay, getattr(layer, '_topology', None), tuple(
        (id(t), t.device, t.dtype, t._version) for t in tensors if not t.is_inference()))


class _WindowRead(torch.autograd.Function):
    """Sigma on occupied symbols and a single shared bias/delay column page."""
    @staticmethod
    def forward(ctx, current, suffix, bank):
        ctx.bank = bank
        op = bank.op
        with torch.autocast(current.device.type, enabled=False):
            y = paired(bank.current_weight, current.float()) + paired(bank.suffix_weight, suffix.float())
        y = y.to(current)
        if not torch.compiler.is_compiling() and op.observing:
            # Oja still sees the full input including masked source orders.
            mean = current.flatten(1, 2).mean(1)
            sample = mean.new_zeros(bank.layer.nInput, 2)
            sample.index_add_(0, bank.ids, mean)
            sample[bank.layer._bias_column:] = suffix.mean((1, 2))
            op.record_sample(sample, y.flatten(1, 2).mean(1))
        return y

    @staticmethod
    def backward(ctx, error):
        bank = ctx.bank
        m = bank.op.M
        dx = paired(m.index_select(0, bank.ids), error) if ctx.needs_input_grad[0] else None
        delay = (paired(m[bank.layer._bias_column:], error.sum(2, keepdim=True))
                 if ctx.needs_input_grad[1] else None)
        return dx, delay, None


class Sigma:
    @torch.no_grad()
    def __init__(self, layer, delay=None, *, independent=False):
        if layer.negation.scale:
            raise ValueError('paired Sigma requires independent evidence lanes')
        self.layer = layer
        device = layer.value.device
        valid, edges, dst, cols, src, count = layer._back_lanes_layout(device)
        fixed = layer._compact_layout(device)['act_out_rows']
        rows = _seats(layer, fixed)
        self.slot = rows.new_full((layer.nOutput,), -1)
        # An established route can share an output with a reserved seat.
        # Write the two disjoint *ranges of slots* separately so duplicate
        # destinations never race and the fixed matrix always owns its rows.
        positions = torch.arange(len(rows), device=device)
        self.slot[rows[len(fixed):]] = positions[len(fixed):]
        self.slot[fixed] = positions[:len(fixed)]
        w = layer.value.new_zeros(len(fixed), layer.nInput)
        if count:
            # Orthogonal projection of legacy route parameters onto the
            # symmetric signed family. No evidence enters this conversion.
            route = layer._pile_routes()
            sign = .5 * (route[:, 0, 0] + route[:, 1, 1] - route[:, 0, 1] - route[:, 1, 0])
            w[self.slot[dst], cols[src]] = sign.new_zeros(count).index_add(0, edges, sign * valid)
        pool = w[:0]
        if layer.n_candidates:
            pos, neg = layer._full_weights_lanes(torch.arange(layer.nInput, device=device))
            pool = pos - neg
        self.op = _bank(layer, rows, w, pool, delay, independent=independent)

    def prepare_window(self, store, products):
        # Principal symbols have one occupied slot each. Give each Pi output
        # a position too, suppressing any principal it replaces exactly once.
        pi = store.symbol_table.pi
        principal = pi.slot_output[:pi._slots]
        rows = products.op.rows + self.layer.source_range[0]
        slots = pi.output_slot[rows]
        self.replace = slots.masked_fill(slots < 0, len(principal))
        self.principal = principal
        self.ids = torch.cat((principal.clamp_min(0), rows))
        self.current_weight = self.op.weight.index_select(1, self.ids)
        self.suffix_weight = self.op.weight[:, self.layer._bias_column:]
        from SigmaPiOperator import mass_at
        unused = getattr(self.op, 'unknown', None)
        self.unused = (self.current_weight.new_ones(len(self.ids)) if unused is None
                       else mass_at(unused, self.ids))
        self.window_gain = products.layer.candidate_gain.detach().clamp(0, 1) if products.candidates else None

    def window(self, store, source, addresses, delay, products, rows, *, pi_core=None, window_core=None, principal_core=None, held=None, incoming_bias=None, unexplained=None):
        # ``unexplained`` receives the reference this Sigma's kinds inherit.
        # The no-grad pump owns a private page. Its addresses are fixed
        # for the weight version, independent of the current seat ordering.
        # Share the aggregate reading across principal and product routes.
        x = torch.cat((source, source.amax(2, keepdim=True)), 2) if held is not None else source
        if not torch.is_grad_enabled():
            gather = principal_core or principal_window
            stated = gather(x, addresses, self.principal, False,
                            store.symbol_table.pi.output_slot, len(self.replace))
        else:
            routes = self.principal
            stated = store._gather_field_rows(source, addresses, routes.clamp_min(0), store._room)
            stated = stated * (routes >= 0)[:, None, None, None]
            if held is not None:
                stated = torch.cat((stated, stated.amax(2, keepdim=True)), 2)
        # The last reading is only for descent. It never enters Oja's mean.
        fn = pi_core or activation_products
        op = products.op
        rf = products.routes() if not torch.is_grad_enabled() else None
        y, xm, ym = fn(x, addresses - self.layer.source_range[0], op.weight, op.narrow, held is not None, rf)
        if not torch.compiler.is_compiling() and op.observing:
            op.record_sample(xm.detach(), ym.detach())
        suffix = source.new_zeros(self.suffix_weight.size(1), source.size(1), 1, 2)
        suffix[0, ..., 0] = 1.
        if delay is not None and store.__dict__.get('_delayed_columns'):
            size = min(len(suffix)-1, len(delay))
            suffix[1:1+size, :, 0] = delay[:size]
        if not torch.is_grad_enabled():
            gain = self.window_gain.to(y) if self.window_gain is not None else None
            row_ids = torch.as_tensor(rows, device=stated.device, dtype=torch.long)
            slots = self.slot[row_ids.clamp(0, self.layer.nOutput - 1)]
            valid = (row_ids >= 0) & (row_ids < self.layer.nOutput) & (slots >= 0)
            fn = window_core if window_core is not None else _window_core
            if window_core is not None:
                if stated.size(2) >= 2:
                    torch._dynamo.maybe_mark_dynamic(stated, 2)
                if y.size(2) >= 2:
                    torch._dynamo.maybe_mark_dynamic(y, 2)
                if incoming_bias is not None and incoming_bias.size(2) >= 2:
                    torch._dynamo.maybe_mark_dynamic(incoming_bias, 2)
            extra = {'incoming_bias': incoming_bias} if incoming_bias is not None else {}
            if unexplained is not None and held is None:
                extra['unused'] = self.unused
            if getattr(products.layer, 'pi_product_normalization', False):
                extra['product_norm'] = True
            result = fn(
                stated, y, self.replace, gain, self.current_weight, self.suffix_weight,
                suffix, slots.clamp_min(0), valid, capture=held is not None,
                normalized=products.layer.normalized,
                normalization_bias=getattr(products.layer, 'normalization_bias', False),
                **extra)
            selected, mean, y_mean = result[:3]
            if unexplained is not None and held is None:
                unexplained.append(result[3])
            if held is not None:
                from GraphPump import HeldOrder
                current, sums = result[3:5]
                from SigmaPiOperator import divider
                from SigmaPiOperator import DivisiveState, ProductState
                reference = (ProductState(*result[5:]) if len(result) == 9 else
                             DivisiveState(*result[5:]) if len(result) == 7 else
                             result[5] if products.layer.normalized else divider.unity(current))
                # Principal rows replaced by products have already been
                # zeroed. Scatter the occupied columns once, never cache
                # a whole occurrence-by-inventory table.
                if unexplained is not None:
                    from SigmaPiOperator import unexplained_bias
                    if isinstance(reference, ProductState):
                        from SigmaPiOperator import sigma_from_product
                        unexplained.append(sigma_from_product(current, self.unused))
                    else:
                        unexplained.append(unexplained_bias(current, self.unused, prev_gain=reference))
                lanes = current.new_zeros(self.layer.nInput, *current.shape[1:])
                lanes.index_add_(0, self.ids, current)
                lanes[self.layer._bias_column:] = suffix
                held.append(HeldOrder(lanes.detach(), sums.detach(), None, current.detach(), reference))
            if not torch.compiler.is_compiling() and self.op.observing:
                sample = mean.new_zeros(self.layer.nInput, 2)
                sample.index_add_(0, self.ids, mean)
                sample[self.layer._bias_column:] = suffix.mean((1, 2))
                self.op.record_sample(sample, y_mean)
            return self.layer.negation.from_sums(selected, nonlinear=self.layer.nonlinear)
        padded = F.pad(stated, (0, 0, 0, 0, 0, 0, 0, 1))
        n = products.op.narrow
        if products.candidates:
            gain = products.layer.candidate_gain.detach().clamp(0, 1).to(y)
            dense = torch.lerp(y[n:], padded.index_select(0, self.replace[n:]), gain[:, None, None, None])
            y = torch.cat((y[:n], dense))
        current = torch.cat((padded.index_fill(0, self.replace, 0.)[:-1], y))
        product = products.layer.normalized and getattr(products.layer, 'pi_product_normalization', False)
        if product:
            from SigmaPiOperator import multiplier
            current, _ = multiplier(current, incoming_bias=incoming_bias)
        elif products.layer.normalized:
            from SigmaPiOperator import partition
            current = partition(current, (0, -1))
        if unexplained is not None:
            from SigmaPiOperator import unassigned_budget, unexplained_bias
            if product:
                from SigmaPiOperator import sigma_from_product
                unexplained.append(sigma_from_product(current, self.unused))
            else:
                unexplained.append(unexplained_bias(current, self.unused, prev_gain=unassigned_budget(current)))
        total = _WindowRead.apply(current, suffix, self)
        return self.layer.negation.from_sums(self.select(total, rows, True), nonlinear=self.layer.nonlinear)

    def columns(self, ids, presence, rows):
        """Sparse two-input case of forward, without a full [Pi,B,C] canvas."""
        op = self.op
        # Same signed paired product. Each column has one what and one
        # where pole, both positive. No other inputs have mass.
        weights = op.weight[:, ids]
        positive = (weights.relu() * presence).sum(1)
        negative = ((-weights).relu() * presence).sum(1)
        total = torch.stack((positive, negative), -1)
        if not torch.compiler.is_compiling() and op.observing:
            sample = presence.new_zeros(op.weight.size(1)).scatter_add(
                0, ids.flatten(), presence.detach().flatten()) / presence[0].numel()
            # One observation per pump tick. Add the effector poles to the
            # sensory sample without advancing the shared Oja clock twice.
            op.extend_sample(torch.stack((sample, torch.zeros_like(sample)), -1),
                             total.detach().mean((1, 2)))
        sums = self.select(total, rows, rows.ndim == 2)
        return self.layer.negation.from_sums(sums, nonlinear=self.layer.nonlinear)

    def forward(self, values, inputs, rows, stream_rows, *, filtered=False):
        from RoundTensors import index_range
        layer = self.layer
        ids = torch.as_tensor(inputs, device=values.device, dtype=torch.long)
        if ids is not index_range(layer.nInput, values.device):
            if not len(ids):
                return values.new_zeros(len(rows), *values.shape[1:])
            place, valid = layer._input_places(ids, index_range(layer.nInput, values.device))
            values = values.index_select(0, place) * valid.view(-1, *([1] * (values.ndim - 1)))
        total = self.op.forward(values, filtered=filtered)
        return self.select(total, rows, stream_rows)

    def select(self, total, rows, stream_rows):
        from RoundTensors import index_range
        layer = self.layer
        rows = torch.as_tensor(rows, device=total.device, dtype=torch.long)
        slots = self.slot[rows.clamp(0, layer.nOutput - 1)]
        valid = (rows >= 0) & (rows < layer.nOutput) & (slots >= 0)
        selected = (total[slots.clamp_min(0), index_range(total.size(1), total.device)[None]]
                    if stream_rows else total[slots.clamp_min(0)])
        return selected * valid.view(*valid.shape, *([1] * (selected.ndim - valid.ndim)))

    def reverse(self, error, rows, ids, known=None, support=None, *, filtered=False):
        slots = self.slot[rows]
        compact = error.new_zeros(len(self.op.rows) + 1, *error.shape[1:]).index_add(
            0, torch.where(slots >= 0, slots, len(self.op.rows)), error)[:-1]
        valid = (ids >= 0) & (ids < self.layer.nInput)
        cols = ids.clamp(0, self.layer.nInput - 1)
        if support is not None:
            selected = valid & support
            support = ids.new_zeros(self.layer.nInput).scatter_add(0, cols, selected.long()) > 0
            valid = selected
        structural = (isinstance(known, DelayedColumns) and self.op.held is not None
                      and len(known.ids) == self.op.held.stop - self.op.held.start)
        x = self.op.reverse(compact, known=known, conditional=structural,
                            columns=cols, support=support, filtered=filtered)
        return x * valid.view(-1, *([1] * (x.ndim - 1)))


class _LogRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logs, op):
        ctx.op = op
        return op.forward(logs)

    @staticmethod
    def backward(ctx, residual):
        return ctx.op.reverse(residual), None


class Pi:
    """Apply paired routes in the log chart with absorbing mandatory factors."""

    @torch.no_grad()
    def __init__(self, layer):
        self.layer = layer
        layout = layer.__dict__.get('_product_rows')
        if layout is None:
            layer.prepare_routes()
            layout = layer._product_rows
        rows = layout[2]
        coord = layer.coordinates[rows]
        power = layer.exponents[rows].clamp_min(0).masked_fill(coord < 0, 0)
        fixed = power.new_zeros(len(rows), layer.nInput).scatter_add_(1, coord.clamp_min(0), power)
        pool = layer.receptive_weights().clamp_min(0) if layer.n_candidates else fixed[:0]
        self.op = _bank(layer, _seats(layer, rows), fixed, pool, None, nonneg=True)
        self.rows = self.op.rows[:self.op.narrow]
        self.normalized = getattr(layer, 'normalized', False)
        self.candidates = len(pool)
        self.inverse_local = getattr(layer, '_inverse_local', False)

    def routes(self):
        """The operator invalidates this layout whenever it publishes new weights."""
        op = self.op
        if op.direct_routes is None:
            w = getattr(self.layer, 'rf_weights', None)
            empty = (w is not None and not w.is_inference() and op.narrow == len(w)
                     and self.layer.__dict__.get('_empty_rf') == (id(w), w._version))
            support, minimum = product_support(op.weight, op.narrow)
            start = op.narrow if empty else 0
            paired = torch.stack((op.weight[start:].T, support[start:].T), 1)
            paired = torch.nn.functional.pad(paired, (0, 0, 0, 0, 0, 1))
            from Layers import EPS_LOG
            floor = op.weight.new_full((), EPS_LOG).log()
            offset = op.weight[op.narrow:].sum(1)*floor
            op.direct_routes = (support, minimum, empty, paired, floor, offset)
        return op.direct_routes

    def evaluate(self, field, stated, *, chart=None, core_fn=None, aggregate=False, record_sample=True):
        if not torch.is_grad_enabled() or (not field.requires_grad and not self.inverse_local):
            op = self.op
            if op._pool_sign is None:
                pool = op.weight[op.narrow:]
                op._pool_sign = pool.sign()
                op._pool_mandatory = torch.where(pool.abs() >= 1., op._pool_sign, 0.)
            record = record_sample and not torch.compiler.is_compiling() and op.observing
            fn = core_fn if core_fn is not None else _pi_eval_core
            result = fn(
                field, op.weight[op.narrow:], op.indices, op.weights,
                op._pool_sign, op._pool_mandatory, chart, record, aggregate,
                op.pi_edges if not torch.is_grad_enabled() else None)
            out, x_mean, y_mean = result[:3]
            if record:
                op.record_sample(x_mean, y_mean)
            if self.normalized and not self.layer.activations:
                from SigmaPiOperator import partition
                out = partition(out, (0, -1))
            return (out.to(stated), result[3:]) if aggregate else out.to(stated)
        from Layers import membership_log
        x = field.movedim(-1, 0).float()
        logs = membership_log(x) if chart is None else chart.movedim(-1, 0)
        n = self.op.narrow
        if n:
            exact = torch.where(x > 0, x, 1.).log()
            logs = torch.stack((exact, logs), 1) if self.candidates else exact
        y = _LogRead.apply(logs, self.op) if self.inverse_local else self.op.forward(logs)
        if n and self.candidates:
            y = torch.cat((y[:n, 0], y[n:, 1]))
        out = self.op.product(y, x)
        if self.normalized:
            from SigmaPiOperator import partition
            out = partition(out, (0, -1))
        return out.to(stated)

    def adjust(self, held, pooled):
        """Transport the log-product and zero counts by the input change."""
        from Layers import membership_log
        old, new = (v.movedim(-1, 0).float() for v in (held.pooled, pooled))
        logs, missing, present = held.product
        n = self.op.narrow
        delta = (new > 0).float() - (old > 0).float()
        with torch.autocast(new.device.type, enabled=False):
            def project(weights, x):
                return (weights @ x.flatten(1)).reshape(len(weights), *x.shape[1:])
            w = self.op.weight
            change = project(w[n:], membership_log(new) - membership_log(old))
            direct = n and not torch.is_grad_enabled()
            if direct:
                established, _ = _direct_product(new[self.op.indices.clamp_min(0)],
                                                  self.op.weights, self.op.pi_edges, False)
            elif n:
                def exact(x):
                    return torch.where(x > 0, x, 1.).log()
                change = torch.cat((project(w[:n], exact(new) - exact(old)), change))
            supported = present + project(w[n:].sign() if direct else w.sign(), delta)
            mandatory = (self.op._pool_mandatory if direct else
                         torch.cat((w[:n].sign(), self.op._pool_mandatory)))
            blocked = missing - project(mandatory, delta)
            out = torch.where((supported > 0) & (blocked == 0), logs + change, -torch.inf).exp()
            if direct:
                out = torch.cat((established, out))
        if self.normalized:
            from SigmaPiOperator import partition
            out = partition(out, (0, -1))
        return out.to(pooled)

    def forward(self, field, stated, *, chart=None, core_fn=None):
        y = self.evaluate(field, stated, chart=chart, core_fn=core_fn)
        n = self.op.narrow
        return stated.index_copy(0, self.rows, y[:n]), y[n:] if self.candidates else None


@torch.no_grad()
def narrow_pool(layer, weights, active, shrink):
    """Project separated edges onto K slots, then confirm support on a second active read."""
    width = min(K, weights.size(1))
    magnitude = weights.abs()
    top, keep = magnitude.topk(width, 1)
    # A wide tail need never reach exact zero under repeated local updates.
    # Measure contrast against the background outside K, then project only
    # separated rows. A flat initialization supplies no evidence.
    tail_sq = (magnitude.square().sum(1, keepdim=True) - top.square().sum(1, keepdim=True)).clamp_min(0)
    tail_rms = (tail_sq / max(1, weights.size(1) - width)).sqrt()
    floor = 1.25 * math.sqrt(2. * math.log(max(2, weights.size(1)))) * tail_rms
    threshold = floor + shrink * top[:, :1]
    ready = active
    if getattr(layer, 'require_what_where', False):
        # Only order zero has this policy. Delayed copies, empty seats and
        # proprioception can fill other slots but cannot witness a binding.
        basic = layer._binding_percepts
        places = basic.place_mask.to(weights.device)
        what = torch.arange(basic.capacity, device=weights.device) < len(basic.index)
        what = what & ~places
        if basic.conjunctions:
            dorsal = [row for row in basic.conjunctions if basic.dorsal(row)]
            if dorsal:
                what[torch.tensor(dorsal, device=weights.device)] = False
        native = magnitude[:, :basic.capacity]
        content, word = native.masked_fill(~what, -torch.inf).max(1)
        location, place = native.masked_fill(~places, -torch.inf).max(1)
        ready = active & (content > threshold[:, 0]) & (location > threshold[:, 0])
        # Ranking only. Keep original edge signs and the original tail floor.
        anchors = torch.stack((word, place), 1)
        ranked = magnitude.scatter(1, anchors, torch.inf)
        keep = torch.where(ready[:, None], ranked.topk(width, 1).indices, keep)
        top = magnitude.gather(1, keep)
    values = weights.gather(1, keep).masked_fill(top <= threshold, 0.)
    ready = ready & values.ne(0).any(1)
    projected = torch.zeros_like(weights).scatter_(1, keep, values)
    shrunk = torch.where(ready[:, None], projected, weights)
    indices = keep.masked_fill(values == 0, -1)
    indices = F.pad(indices, (0, K-width), value=-1)
    values = F.pad(values, (0, K-width))
    stable = indices.sort(1).values
    same = (layer.rf_previous == stable).all(1)
    streak = torch.where(ready, (1 + layer.rf_stability * same).clamp_max(2), 0)
    layer.rf_stability.copy_(torch.where(active, streak, layer.rf_stability))
    layer.rf_previous.copy_(torch.where(active[:, None], stable, layer.rf_previous))
    return shrunk, indices, values, ready & (streak >= 2)


def _source_mask(layer, w):
    lo, hi = layer.source_range
    cols = torch.arange(layer.nInput, device=w.device)
    return ((cols >= lo) & (cols < hi)) | (cols >= layer._bias_column)


@torch.no_grad()
def adopt(banks, shrink, *, updates=None):
    """Sigma and its Pi share the same concept seat and move together."""
    originals = [b.layer for b in banks]
    if any(not b.op.samples for b in banks):
        return
    if updates is not None:
        # Admission touches topology as well as candidate values. Build a
        # private version so the packet can reject the entire publication.
        import copy
        staged = []
        for bank in banks:
            if hasattr(bank.layer, '_local_s'):
                samples = bank.op.sample_matrices()
                stage_pool(bank.layer, updates, samples)
            shadow = copy.copy(bank)
            layer = shadow.layer = copy.copy(bank.layer)
            layer._parameters = layer._parameters.copy()
            layer._buffers = layer._buffers.copy()
            for name in ('candidate_weight', 'candidate_against', 'candidate_gain',
                         'rf_weights', 'rf_indices', 'rf_live', 'rf_stability',
                         'rf_previous', '_candidate_activity'):
                p = getattr(bank.layer, name, None)
                if p is None:
                    continue
                value = updates.get(p, p).clone()
                updates[p] = value
                if name in layer._parameters:
                    layer._parameters[name] = value
                elif name in layer._buffers:
                    layer._buffers[name] = value
                else:
                    setattr(layer, name, value)
            staged.append(shadow)
        banks = staged
    layers = [b.layer for b in banks]
    first = layers[0]
    plans = []
    for b in banks:
        layer, op = b.layer, b.op
        if updates is not None and hasattr(layer, '_local_s'):
            active = torch.cat([y[-layer.n_candidates:] for x, y in op.samples], 1).ne(0).any(1)
            w = layer.candidate_weight
            if isinstance(b, Sigma):
                w = w - layer.candidate_against
        else:
            x, y = op.sample_matrices()
            active = y[op.narrow:].ne(0).any(1)
            old = op.weight
            proposed = op.oja(x, y, .01, defer_refresh=True)
            delta = proposed[op.narrow:] - old[op.narrow:]
            if layer.rf_capacity:
                # Previously adopted rows keep their support while their signed
                # weights learn on it. Never update unused padding slots.
                rf = proposed[op.narrow-layer.rf_capacity:op.narrow]
                selected = rf.gather(1, layer.rf_indices.clamp_min(0))
                if isinstance(b, Pi):
                    selected = selected.clamp_min(0)
                layer.rf_weights.copy_(selected.masked_fill(layer.rf_indices < 0, 0.))
            current = layer.candidate_weight
            if isinstance(b, Sigma):
                current = current.clamp_min(0) - layer.candidate_against.clamp_min(0)
            w = current + delta * active[:, None]
            if isinstance(b, Pi):
                w = w.clamp_min(0)
            if hasattr(layer, 'source_range'):
                w = w * _source_mask(layer, w)
        if updates is not None and hasattr(layer, '_local_s'):
            # A low-rank update materializes every background coefficient
            # again. Decay the regenerated tail relative to surviving
            # edges before comparing the next independently ranked support.
            held = layer.rf_previous
            mask = torch.zeros_like(w, dtype=torch.long).scatter_add_(
                1, held.clamp_min(0), (held >= 0).long()).bool()
            testing = (layer.rf_stability > 0) & active
            w = torch.where(testing[:, None] & ~mask, w * shrink, w)
        plans.append(narrow_pool(layer, w, active, shrink))
    eligible = torch.stack([p[-1] for p in plans]).all(0)
    free = promotion_room(first.rf_live, first.n_candidates)
    take = eligible & (eligible.long().cumsum(0) <= free.sum())
    dest = free[:, None] & take[None, :] & (free.long().cumsum(0)[:, None] == take.long().cumsum(0)[None])
    write = dest.any(1)
    source = dest.long().argmax(1)
    for original, b, (w, indices, values, _) in zip(originals, banks, plans):
        layer = b.layer
        layer.rf_indices.copy_(torch.where(write[:, None], indices[source], layer.rf_indices))
        layer.rf_weights.copy_(torch.where(write[:, None], values[source], layer.rf_weights))
        layer.rf_live.logical_or_(write)
        layer.rf_stability.masked_fill_(take, 0)
        layer.rf_previous.masked_fill_(take[:, None], -1)
        layer.candidate_gain.masked_fill_(take, 0.)
        layer._candidate_activity.masked_fill_(take, 0.)
        # Promotion consumes a reserved seat. Reuse the same small random
        # mode initialization as row growth, without extending U twice.
        # The bank applies its own support and exponent constraints before
        # publishing the simultaneously pruned and updated weights.
        if updates is not None and hasattr(original, '_local_s'):
            with torch.autocast(w.device.type, enabled=False):
                fresh = promote_frame(original, updates, dest)
            amplitude = 1. / 256
        else:
            _, amplitude, fresh = b.op.candidate_rows(len(w))
        if isinstance(b, Pi) and not layer.activations:
            from architecture import WHERE_WIRES, WHEN_WIRES
            if layer.nInput >= WHERE_WIRES + WHEN_WIRES:
                fresh[:, -WHEN_WIRES:] = 0.
        elif hasattr(layer, 'source_range'):
            fresh = fresh * _source_mask(layer, w)
        # A chosen mode can live entirely outside the admitted domain.
        # The just-promoted row already has nonempty legal support.
        fresh = torch.where(fresh.abs().amax(1, keepdim=True) > 0, fresh, amplitude * w)
        if isinstance(b, Pi):
            fresh = F.normalize(fresh.abs(), p=1, dim=1) * .25
        w = torch.where(take[:, None], fresh, w)
        layer.candidate_weight.copy_(w.relu())
        if isinstance(b, Sigma):
            layer.candidate_against.copy_((-w).relu())
        # Rebuild from the committed parameters (including gate, legal
        # columns and fresh slots). The next brick can reuse these factors.
        b.op.samples.clear()
        b.op.sample_count = 0
        if updates is not None:
            continue
        if isinstance(b, Sigma):
            Sigma(layer, b.op.held.start if b.op.held else None)
        else:
            Pi(layer)


@contextmanager
def opening_samples(owner):
    """Authorize the initial field and its upper-order refinement only."""
    store = owner._concept_allocator.layer(0)
    banks = [layer._graph_matrix.op for layer in (owner.order_zero, *store.orders, *store.field_pi)
             if hasattr(layer, '_graph_matrix') and getattr(layer._graph_matrix.op, 'pump_only', False)]
    try:
        for op in banks:
            op.pump_only = False
        yield
    finally:
        for op in banks:
            op.pump_only = True


@contextmanager
def prepared(model):
    owner = model._concept_owner()
    store = owner._concept_allocator.layer(0)
    installed = []
    try:
        for kind, layers in ((Sigma, (owner.order_zero, *store.orders)), (Pi, store.field_pi)):
            for layer in layers:
                delay = owner.basic_percepts.capacity if layer is owner.order_zero and owner.percept_delay else None
                if kind is Sigma:
                    if layer.negation.scale or (not layer.n_candidates and not layer.nnz):
                        continue
                    layer._graph_matrix = Sigma(layer, delay, independent=(
                        getattr(model, 'activation_placement', False) and layer is not owner.order_zero))
                else:
                    if not layer.n_candidates and not layer._product_rows[2].numel():
                        continue
                    layer._graph_matrix = Pi(layer)
                    if getattr(owner, 'normalization_unexplained_mass', False):
                        from SigmaPiOperator import unused_outgoing_mass
                        op = layer._graph_matrix.op
                        op.unassigned = unused_outgoing_mass(op.weight)
                if getattr(model, 'no_backprop', False):
                    op = layer._graph_matrix.op
                    op.bounded_samples = True
                    op.pump_only = bool(getattr(model, 'rounds_per_commit', 0)
                                        and getattr(model, '_packed_replay', None))
                    op.sample_mass = op.sample_live = None
                installed.append(layer)
        if not store.symbol_table.covered and all(
                hasattr(s, '_graph_matrix') and not s.nnz and hasattr(s, 'source_range')
                and s._observer is None and hasattr(store.field_pi[k-1], '_graph_matrix')
                for k, s in zip(store._order_of_sigma, store.orders)):
            for k, s in zip(store._order_of_sigma, store.orders):
                s._graph_matrix.prepare_window(store, store.field_pi[k-1]._graph_matrix)
        yield
    finally:
        for layer in installed:
            op = layer._graph_matrix.op
            op.pump_only = False
            op.sample_mass = op.sample_live = op.samples = None
            del layer._graph_matrix
