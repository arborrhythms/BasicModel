"""Signed, paired receptive fields. All factor and admission work stays on device."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F

K = 16


def orthogonalize(q):
    """Newton–Schulz retraction for a near-orthonormal frame."""
    return .5 * q @ (3 * torch.eye(q.size(1), device=q.device, dtype=q.dtype) - q.T @ q)


def _basis(w):
    """Parallel cyclic Jacobi rotations of the small row Gram matrix.

    Only used to initialize a bank or reconcile its projected support. Fixed
    sweeps avoid convergence reads and Metal linalg's CPU fallback.
    """
    n = w.size(0)
    eye = torch.eye(n, device=w.device, dtype=w.dtype)
    if n < 2:
        return eye
    width = n + n % 2
    # The final participant in an odd group is a bye.
    order = torch.arange(width, device=w.device)
    match = torch.stack([torch.cat((order[:1], order[1:].roll(t))) for t in range(width - 1)])
    partner = match.flip(1).gather(1, match.argsort(1))[:, :n]
    partner = torch.where(partner < n, partner, order[:n])
    a = w @ w.T
    q = eye
    for _ in range(7):
        for other in partner.unbind():
            diag = a.diagonal()
            b = a[order[:n], other]
            diff = diag - diag[other]
            sign = torch.where(diff == 0, torch.where(order[:n] < other, 1., -1.), diff.sign())
            tangent = 2 * b * sign / (diff.abs() + torch.hypot(diff, 2*b)).clamp_min(1e-30)
            tangent = torch.where(order[:n] == other, 0., tangent)
            c = torch.rsqrt(1 + tangent.square())
            rotation = eye * c + eye[:, other] * (tangent*c)
            q = q @ rotation
            a = rotation.T @ a @ rotation
            a = .5 * (a + a.T)
    return orthogonalize(q)


@torch.no_grad()
def factors(w):
    """Thin factors of a signed bank, including rank-deficient inputs."""
    if not w.numel():
        return w.new_empty(w.size(0), 0), w.new_empty(0), w.new_empty(w.size(1), 0)
    transposed = w.size(0) > w.size(1)
    a = w.T if transposed else w
    u = _basis(a)
    v = a.T @ u
    s = v.norm(dim=0)
    s, at = s.sort(descending=True)
    u, v = u[:, at], v[:, at]
    cutoff = (s.amax() * 2.**-12).clamp_min(2.**-20)
    live = s > cutoff
    v = v / s.clamp_min(cutoff)
    # Complete null directions with a projected coordinate. Only the
    # supported directions contribute to the reciprocal.
    cols = []
    for i in range(len(s)):
        vec = v[:, i]
        if i:
            prior = torch.stack(cols, 1)
            index = prior.square().sum(1).argmin().view(1)
            unit = torch.zeros_like(vec).scatter(0, index, 1.)
            vec = torch.where(live[i], vec, unit)
            vec = vec - prior @ (prior.T @ vec)
        else:
            vec = torch.where(live[i], vec, torch.zeros_like(vec).index_fill(0, at.new_zeros(1), 1.))
        cols.append(F.normalize(vec, dim=0))
    v = orthogonalize(torch.stack(cols, 1))
    s = torch.where(live, s, 0.)
    return (v, s, u) if transposed else (u, s, v)


def inverse_matrix(triple):
    u, s, v = triple
    if not s.numel():
        return v.new_zeros(v.size(0), u.size(0))
    cutoff = (s.amax() * 2.**-12).clamp_min(2.**-20)
    reciprocal = torch.where(s > cutoff, s.reciprocal(), 0.)
    return (v * reciprocal) @ u.T


def paired(w, x):
    """Split signed edges, never evidence. x is [source, ..., 2]."""
    flat = x.flatten(1, -2) if x.ndim > 2 else x[:, None]
    with torch.autocast(x.device.type, enabled=False):
        flat = flat.float()
        y = w.relu() @ flat.flatten(1) + (-w).relu() @ flat.flip(-1).flatten(1)
    return y.reshape(len(w), *x.shape[1:]).to(x)


def gather_dot(indices, weights, x):
    """Each promoted row reads just K addresses, independently on both poles."""
    lanes = x[indices.clamp_min(0)]
    shape = (*weights.shape, *([1] * (x.ndim - 1)))
    w = weights.masked_fill(indices < 0, 0.).view(shape)
    return (w.relu() * lanes + (-w).relu() * lanes.flip(-1)).sum(1).to(x)


class Operator:
    """One signed map, two execution layouts and one joint pseudoinverse."""

    @torch.no_grad()
    def __init__(self, weights, rows, *, held=None, narrow=0, record=False):
        self.rows, self.held, self.narrow = rows, held, narrow
        self.samples = [] if record else None
        self.refresh(weights.float())

    @torch.no_grad()
    def refresh(self, weights):
        self.weight = weights.detach().float()
        self.U, self.sigma, self.V = factors(self.weight)
        self.M = inverse_matrix((self.U, self.sigma, self.V))
        self.free_inverse = None
        if self.held is not None:
            free = self.weight.clone()
            free[:, self.held] = 0
            self.free_inverse = inverse_matrix(factors(free))
        if self.narrow and self.weight.size(1):
            self.indices = self.weight[:self.narrow].abs().topk(min(K, self.weight.size(1)), 1).indices
            self.weights = self.weight[:self.narrow].gather(1, self.indices)
        else:
            self.indices = self.weight.new_empty((self.narrow, 0), dtype=torch.long)
            self.weights = self.weight.new_empty((self.narrow, 0))

    def apply(self, x):
        with torch.autocast(x.device.type, enabled=False):
            y = self.weight @ x.flatten(1).float()
        return y.reshape(len(self.weight), *x.shape[1:]).to(x)

    def inverse(self, y, *, conditional=False, columns=None):
        m = self.free_inverse if conditional else self.M
        if columns is not None:
            m = m.index_select(0, columns)
        with torch.autocast(y.device.type, enabled=False):
            x = m @ y.flatten(1).float()
        return x.reshape(len(m), *y.shape[1:]).to(y)

    def forward(self, x):
        y = paired(self.weight[self.narrow:], x)
        if self.narrow:
            y = torch.cat((gather_dot(self.indices, self.weights, x), y))
        if self.samples is not None:
            # Keep a matched summary for each pole, never a full activation tape.
            self.samples.append((x.detach().reshape(len(x), -1, 2).mean(1),
                                 y.detach().reshape(len(y), -1, 2).mean(1)))
        return y

    def reverse(self, y, *, conditional=False, columns=None):
        m = self.free_inverse if conditional else self.M
        return paired(m if columns is None else m.index_select(0, columns), y)

    @torch.no_grad()
    def oja(self, x, y, rate, *, defer_refresh=False):
        """Matched input/output columns. Sanger updates and diagonal regression."""
        x, y = x.float().flatten(1), y.float().flatten(1)
        if not x.size(1) or not self.weight.numel():
            return self.weight if defer_refresh else None
        scale = torch.maximum(x.norm(dim=0), y.norm(dim=0)).clamp_min(1.)
        x, y = x / scale, y / scale
        a, b = self.V.T @ x, self.U.T @ y
        def step(q, samples, projections):
            update = samples @ projections.T - q @ (projections @ projections.T).triu()
            return orthogonalize(orthogonalize(q + (rate / x.size(1)) * update))
        self.V = step(self.V, x, a)
        self.U = step(self.U, y, b)
        self.sigma = (self.sigma + rate * ((b - self.sigma[:, None]*a)*a).mean(1)).clamp_min(0)
        w = (self.U * self.sigma) @ self.V.T
        if self.narrow:
            old = self.weight[:self.narrow]
            w[:self.narrow] = w[:self.narrow].masked_fill(old == 0, 0.)
        if defer_refresh:
            # Apply all brick-local support changes before retracting once.
            return w
        if self.narrow:
            self.refresh(w)
        else:
            self.weight = w
            self.M = inverse_matrix((self.U, self.sigma, self.V))
            if self.held is not None:
                free = w.clone()
                free[:, self.held] = 0
                self.free_inverse = inverse_matrix(factors(free))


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


def _bank(layer, rows, fixed, pool, delay):
    if getattr(layer, 'rf_capacity', 0):
        admitted = fixed.new_zeros(layer.rf_capacity, layer.nInput)
        admitted.scatter_add_(1, layer.rf_indices.clamp_min(0), layer.rf_weights)
        fixed = torch.cat((fixed, admitted))
    w = torch.cat((fixed, pool))
    # Constrain only the narrow bank. Existing wide candidates remain dense.
    if len(fixed) and layer.nInput > K:
        top = fixed.abs().topk(K, dim=1).indices
        w[:len(fixed)] = torch.zeros_like(fixed).scatter(1, top, fixed.gather(1, top))
    held = slice(delay, 2 * delay) if delay else None
    # The factor tensors live across bricks. Invalidate on a changed source
    # parameter, topology, checkpoint restore, dtype or device migration.
    stamp = _stamp(layer, delay)
    cached = layer.__dict__.get('_rf_operator')
    if cached is not None and cached[0] == stamp:
        op = cached[1]
        op.samples = [] if layer.training else None
        return op
    op = Operator(w, rows, held=held, narrow=len(fixed), record=layer.training)
    layer._rf_operator = stamp, op
    return op


def _stamp(layer, delay):
    tensors = (*layer.parameters(recurse=False), *layer.buffers(recurse=False))
    return (delay, getattr(layer, '_topology', None), tuple(
        (id(t), t.device, t.dtype, t._version) for t in tensors if not t.is_inference()))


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

    def forward(self, values, inputs, rows, stream_rows):
        from RoundTensors import index_range
        layer = self.layer
        ids = torch.as_tensor(inputs, device=values.device, dtype=torch.long)
        if ids is not index_range(layer.nInput, values.device):
            if not len(ids):
                return values.new_zeros(len(rows), *values.shape[1:])
            place, valid = layer._input_places(ids, index_range(layer.nInput, values.device))
            values = values.index_select(0, place) * valid.view(-1, *([1] * (values.ndim - 1)))
        total = self.op.forward(values)
        rows = torch.as_tensor(rows, device=values.device, dtype=torch.long)
        slots = self.slot[rows.clamp(0, layer.nOutput - 1)]
        valid = (rows >= 0) & (rows < layer.nOutput) & (slots >= 0)
        selected = (total[slots.clamp_min(0), index_range(values.size(1), values.device)[None]]
                    if stream_rows else total[slots.clamp_min(0)])
        return selected * valid.view(*valid.shape, *([1] * (selected.ndim - valid.ndim)))

    def reverse(self, error, rows, ids, known=None):
        slots = self.slot[rows]
        compact = error.new_zeros(len(self.op.rows) + 1, *error.shape[1:]).index_add(
            0, torch.where(slots >= 0, slots, len(self.op.rows)), error)[:-1]
        if known is not None:
            supplied, held = known
            if supplied.ndim < error.ndim:
                supplied = torch.stack((supplied, torch.zeros_like(supplied)), -1)
            compact = compact - paired(self.op.weight[:, held], supplied)
        valid = (ids >= 0) & (ids < self.layer.nInput)
        x = self.op.reverse(compact, conditional=known is not None,
                            columns=ids.clamp(0, self.layer.nInput - 1))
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
        self.op = _bank(layer, _seats(layer, rows), fixed, pool, None)
        self.rows = self.op.rows[:self.op.narrow]
        self.candidates = len(pool)
        self.inverse_local = getattr(layer, '_inverse_local', False)
        self.nonempty = self.op.weight.ne(0).any(1)

    def forward(self, field, stated):
        from Layers import membership_log
        x = field.movedim(-1, 0).float()
        logs = membership_log(x)
        n = self.op.narrow
        if n:
            exact = torch.where(x > 0, x, 1.).log()
            logs = torch.stack((exact, logs), 1) if self.candidates else exact
        y = _LogRead.apply(logs, self.op) if self.inverse_local else self.op.forward(logs)
        if n and self.candidates:
            y = torch.cat((y[:n, 0], y[n:, 1]))
        y = y.exp()
        absent = (x <= 0).float()
        hard = paired((self.op.weight[n:] >= 1).float(), absent)
        if n:
            hard = torch.cat((gather_dot(self.op.indices, self.op.weights.sign(), absent), hard))
        dims = (-1,) + (1,) * (y.ndim - 1)
        y = torch.where(self.nonempty.view(dims) & x.any(0) & (hard == 0), y, 0.).to(stated)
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
def adopt(banks, shrink):
    """Sigma and its Pi share the same concept seat and move together."""
    layers = [b.layer for b in banks]
    first = layers[0]
    if any(not b.op.samples for b in banks):
        return
    plans = []
    for b in banks:
        layer, op = b.layer, b.op
        x, y = (torch.cat(parts, 1) for parts in zip(*op.samples))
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
        if isinstance(b, Sigma):
            Sigma(layer, b.op.held.start if b.op.held else None)
        else:
            Pi(layer)


@contextmanager
def prepared(model):
    if not model.sparse_graph:
        yield
        return
    if not model.single_pump or not model.inverse_sigma_pi:
        raise ValueError('sparseGraph needs singlePump and inverseSigmaPi')
    owner = model._concept_owner()
    store = owner._concept_allocator.layer(0)
    installed = []
    try:
        for kind, layers in ((Sigma, (owner.order_zero, *store.orders)), (Pi, store.field_pi)):
            for layer in layers:
                delay = owner.basic_percepts.capacity if layer is owner.order_zero and owner.percept_delay else None
                if kind is Sigma:
                    if not layer.n_candidates and not layer.nnz:
                        continue
                    layer._graph_matrix = Sigma(layer, delay)
                else:
                    if not layer.n_candidates and not layer._product_rows[2].numel():
                        continue
                    layer._graph_matrix = Pi(layer)
                installed.append(layer)
        yield
    finally:
        for layer in installed:
            layer._graph_matrix.op.samples = None
            del layer._graph_matrix
