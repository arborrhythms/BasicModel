"""Signed, paired receptive fields. All factor and admission work stays on device."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from SigmaPiOperator import DelayedColumns, K, Operator, paired


def reserve(layer, start, count):
    """Predeclare destinations so admission never reallocates during a brick."""
    device = layer.candidate_weight.device
    layer.rf_start = start
    layer.rf_capacity = count
    layer.register_buffer('rf_indices', torch.full((count, K), -1, dtype=torch.long, device=device))
    layer.register_buffer('rf_weights', torch.zeros(count, K, device=device))
    layer.register_buffer('rf_live', torch.zeros(count, dtype=torch.bool, device=device))
    layer.register_buffer('rf_stability', torch.zeros(layer.n_candidates, dtype=torch.long, device=device))
    layer.register_buffer('rf_previous', torch.full((layer.n_candidates, K), -1, dtype=torch.long, device=device))


def _seats(layer, established):
    count = getattr(layer, 'rf_capacity', 0)
    promoted = torch.arange(count, device=established.device) + getattr(layer, 'rf_start', 0)
    pool = layer.candidate_indices() + layer.full_start if layer.n_candidates else established[:0]
    return torch.cat((established, promoted, pool))


def _bank(layer, rows, fixed, pool, delay, *, nonneg=False):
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
    held = slice(delay, 2 * delay) if delay else None
    # The factor tensors live across bricks. Invalidate on a changed source
    # parameter, topology, checkpoint restore, dtype or device migration.
    record = layer.training and hasattr(layer, "rf_capacity")
    stamp = _stamp(layer, delay)
    cached = layer.__dict__.get('_rf_operator')
    if cached is not None and cached[0] == stamp:
        op = cached[1]
        op.samples = [] if record else None
        return op
    op = Operator(w, rows, held=held, narrow=narrow, record=record,
                  chart='pi' if hasattr(layer, 'coordinates') else 'sigma', nonneg=nonneg)
    layer._rf_operator = stamp, op
    return op


def _pi_eval_core(field, w_wide, indices, weights_narrow, w_wide_sign, w_wide_mandatory, chart, record):
    from Layers import membership_log
    work_dtype = w_wide.dtype
    x = field.movedim(-1, 0).to(work_dtype)
    n = indices.size(0)
    m = w_wide.size(0)
    y_parts = []
    hard_parts = []
    pres_parts = []
    if n:
        lanes = x[indices.clamp_min(0)]
        w = weights_narrow.masked_fill(indices < 0, 0.).view(*weights_narrow.shape, *([1] * (x.ndim - 1)))
        w_sign = w.sign()
        exact_lanes = torch.where(lanes > 0, lanes, 1.).log()
        y_parts.append((w * exact_lanes).sum(1))
        hard_parts.append((w_sign * (lanes <= 0).to(work_dtype)).sum(1))
        pres_parts.append((w_sign * (lanes > 0).to(work_dtype)).sum(1))
    logs = None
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
    if record:
        if logs is None:
            logs = membership_log(x) if chart is None else chart.movedim(-1, 0).to(work_dtype)
        return out, logs.reshape(len(logs), -1, 2).mean(1), y.reshape(len(y), -1, 2).mean(1)
    return out, None, None


def _window_core(stated, y, replace, gain, current_weight, suffix_weight, suffix, slot_idx, valid_mask):
    padded = F.pad(stated, (0, 0, 0, 0, 0, 0, 0, 1))
    if gain is not None:
        n = y.size(0) - gain.size(0)
        dense = torch.lerp(y[n:], padded.index_select(0, replace[n:]), gain[:, None, None, None])
        y = torch.cat((y[:n], dense))
    current = torch.cat((padded.index_fill(0, replace, 0.)[:-1], y))
    with torch.autocast(current.device.type, enabled=False):
        total = paired(current_weight, current.float()) + paired(suffix_weight, suffix.float())
    selected = total[slot_idx, torch.arange(total.size(1), device=total.device)[None]]
    selected = selected * valid_mask.view(*valid_mask.shape, *([1] * (selected.ndim - valid_mask.ndim)))
    return selected.to(stated), current.flatten(1, 2).mean(1), total.flatten(1, 2).mean(1)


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
        if op.samples is not None and not torch.compiler.is_compiling():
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
    def __init__(self, layer, delay=None):
        if layer.negation.scale:
            raise ValueError('paired Sigma requires independent evidence lanes')
        self.layer = layer
        device = layer.value.device
        valid, edges, dst, cols, src, count = layer._back_lanes_layout(device)
        fixed = layer._compact_layout(device)['act_out_rows']
        rows = _seats(layer, fixed)
        self.slot = rows.new_full((layer.nOutput,), -1)
        self.slot[rows] = torch.arange(len(rows), device=device)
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
        self.op = _bank(layer, rows, w, pool, delay)

    def prepare_window(self, store, products):
        # Principal symbols have one occupied slot each. Give each Pi output
        # a position too, suppressing any principal it replaces exactly once.
        pi = store.symbol_table.pi
        principal = pi.slot_output[:pi._slots]
        rows = products.op.rows + self.layer.source_range[0]
        inverse = principal.new_full((store.nInput,), len(principal))
        at = torch.arange(len(principal), device=principal.device)
        inverse.scatter_(0, principal.clamp_min(0), at)
        self.replace = inverse[rows]
        self.principal = principal
        self.ids = torch.cat((principal.clamp_min(0), rows))
        self.current_weight = self.op.weight.index_select(1, self.ids)
        self.suffix_weight = self.op.weight[:, self.layer._bias_column:]

    def window(self, store, source, addresses, delay, products, pooled, rows, *, pi_core=None, window_core=None):
        stated = store._gather_field_rows(source, addresses, self.principal.clamp_min(0), store._room)
        stated = stated * (self.principal >= 0)[:, None, None, None]
        y = products.evaluate(pooled, stated, core_fn=pi_core)
        suffix = source.new_zeros(self.suffix_weight.size(1), source.size(1), 1, 2)
        suffix[0, ..., 0] = 1.
        if delay is not None and store.__dict__.get('_delayed_columns'):
            size = min(len(suffix)-1, len(delay))
            suffix[1:1+size, :, 0] = delay[:size]
        if not torch.is_grad_enabled():
            gain = products.layer.candidate_gain.detach().clamp(0, 1).to(y) if products.candidates else None
            row_ids = torch.as_tensor(rows, device=stated.device, dtype=torch.long)
            slots = self.slot[row_ids.clamp(0, self.layer.nOutput - 1)]
            valid = (row_ids >= 0) & (row_ids < self.layer.nOutput) & (slots >= 0)
            fn = window_core if window_core is not None else _window_core
            if window_core is not None:
                if stated.size(2) >= 2:
                    torch._dynamo.maybe_mark_dynamic(stated, 2)
                if y.size(2) >= 2:
                    torch._dynamo.maybe_mark_dynamic(y, 2)
            selected, mean, y_mean = fn(
                stated, y, self.replace, gain, self.current_weight, self.suffix_weight,
                suffix, slots.clamp_min(0), valid)
            if self.op.samples is not None and not torch.compiler.is_compiling():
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
        total = _WindowRead.apply(current, suffix, self)
        return self.layer.negation.from_sums(self.select(total, rows, True), nonlinear=self.layer.nonlinear)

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
        self.candidates = len(pool)
        self.inverse_local = getattr(layer, '_inverse_local', False)

    def evaluate(self, field, stated, *, chart=None, core_fn=None):
        if not torch.is_grad_enabled() or (not field.requires_grad and not self.inverse_local):
            op = self.op
            if op._pool_sign is None:
                pool = op.weight[op.narrow:]
                op._pool_sign = pool.sign()
                op._pool_mandatory = torch.where(pool.abs() >= 1., op._pool_sign, 0.)
            record = op.samples is not None and not torch.compiler.is_compiling()
            fn = core_fn if core_fn is not None else _pi_eval_core
            out, x_mean, y_mean = fn(
                field, op.weight[op.narrow:], op.indices, op.weights,
                op._pool_sign, op._pool_mandatory, chart, record)
            if record:
                op.record_sample(x_mean, y_mean)
            return out.to(stated)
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
        return self.op.product(y, x).to(stated)

    def forward(self, field, stated, *, chart=None, core_fn=None):
        y = self.evaluate(field, stated, chart=chart, core_fn=core_fn)
        n = self.op.narrow
        return stated.index_copy(0, self.rows, y[:n]), y[n:] if self.candidates else None


@torch.no_grad()
def narrow_pool(layer, weights, active, shrink):
    """Soft threshold the tail. Require two active observations of the same support."""
    width = min(K, weights.size(1))
    keep = weights.abs().topk(width, 1).indices
    penalty = shrink * weights.abs().amax(1, keepdim=True)
    shrunk = weights.sign() * (weights.abs() - penalty).relu()
    shrunk.scatter_(1, keep, weights.gather(1, keep))
    values = shrunk.gather(1, keep)
    indices = keep.masked_fill(values == 0, -1)
    indices = F.pad(indices, (0, K-width), value=-1)
    values = F.pad(values, (0, K-width))
    count = shrunk.ne(0).sum(1)
    stable = indices.sort(1).values
    same = (layer.rf_previous == stable).all(1)
    ready = active & (count > 0) & (count <= K)
    layer.rf_stability.copy_(torch.where(ready, 1 + layer.rf_stability * same, 0))
    layer.rf_previous.copy_(stable)
    return shrunk, indices, values, layer.rf_stability >= 2


@torch.no_grad()
def adopt(banks, shrink, *, updates=None):
    """Sigma and its Pi share the same concept seat and move together."""
    if updates is not None:
        # Admission touches topology as well as candidate values. Build a
        # private version so the packet can reject the entire publication.
        import copy
        staged = []
        for bank in banks:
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
    if any(not b.op.samples for b in banks):
        return
    plans = []
    for b in banks:
        layer, op = b.layer, b.op
        x, y = op.sample_matrices()
        active = y[op.narrow:].ne(0).any(1)
        old = op.weight
        proposed = op.oja(x, y, .01, defer_refresh=True)
        delta = proposed[op.narrow:] - old[op.narrow:]
        if layer.rf_capacity:
            # Previously adopted rows keep their support while their signed
            # weights learn on it. Never update unused padding slots.
            rf = proposed[op.narrow-layer.rf_capacity:op.narrow]
            updates = rf.gather(1, layer.rf_indices.clamp_min(0))
            if isinstance(b, Pi):
                updates = updates.clamp_min(0)
            layer.rf_weights.copy_(updates.masked_fill(layer.rf_indices < 0, 0.))
        current = layer.candidate_weight
        if isinstance(b, Sigma):
            current = current.clamp_min(0) - layer.candidate_against.clamp_min(0)
        w = current + delta * active[:, None]
        if isinstance(b, Pi):
            w = w.clamp_min(0)
        if hasattr(layer, 'source_range'):
            lo, hi = layer.source_range
            cols = torch.arange(layer.nInput, device=w.device)
            w = w * (((cols >= lo) & (cols < hi)) | (cols >= layer._bias_column))
        plans.append(narrow_pool(layer, w, active, shrink))
    eligible = torch.stack([p[-1] for p in plans]).all(0)
    free = ~first.rf_live
    take = eligible & (eligible.long().cumsum(0) <= free.sum())
    dest = free[:, None] & take[None, :] & (free.long().cumsum(0)[:, None] == take.long().cumsum(0)[None])
    write = dest.any(1)
    source = dest.long().argmax(1)
    for b, (w, indices, values, _) in zip(banks, plans):
        layer = b.layer
        layer.rf_indices.copy_(torch.where(write[:, None], indices[source], layer.rf_indices))
        layer.rf_weights.copy_(torch.where(write[:, None], values[source], layer.rf_weights))
        layer.rf_live.logical_or_(write)
        layer.rf_stability.masked_fill_(take, 0)
        layer.rf_previous.masked_fill_(take[:, None], -1)
        layer.candidate_gain.masked_fill_(take, 0.)
        layer._candidate_activity.masked_fill_(take, 0.)
        fresh = torch.randn_like(w)
        if isinstance(b, Pi):
            fresh = F.normalize(fresh.abs(), p=1, dim=1) * .25
        else:
            fresh *= layer._candidate_init_scale()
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
def prepared(model):
    if model.sparse_graph and (not model.single_pump or not model.inverse_sigma_pi):
        raise ValueError('sparseGraph needs singlePump and inverseSigmaPi')
    if not model.inverse_sigma_pi:
        yield
        return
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
                    layer._graph_matrix = Sigma(layer, delay)
                else:
                    if not layer.n_candidates and not layer._product_rows[2].numel():
                        continue
                    layer._graph_matrix = Pi(layer)
                if getattr(model, 'no_backprop', False):
                    layer._graph_matrix.op.bounded_samples = True
                installed.append(layer)
        if model.sparse_graph and not store.symbol_table.covered and all(
                hasattr(s, '_graph_matrix') and not s.nnz and hasattr(s, 'source_range')
                and s._observer is None and hasattr(store.field_pi[k-1], '_graph_matrix')
                for k, s in zip(store._order_of_sigma, store.orders)):
            for k, s in zip(store._order_of_sigma, store.orders):
                s._graph_matrix.prepare_window(store, store.field_pi[k-1]._graph_matrix)
        yield
    finally:
        for layer in installed:
            layer._graph_matrix.op.samples = None
            del layer._graph_matrix
