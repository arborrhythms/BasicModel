"""Brick-local execution matrices for the paired conceptual graph.

The editable seats and local learning records use stable physical addresses.
Only occupied seats and connected columns enter the SVD. Build before the packet.
"""
from contextlib import contextmanager

import torch


class _Multiply(torch.autograd.Function):
    """Keep the ordinary adjoint for paths outside local inverse credit."""

    @staticmethod
    def forward(ctx, values, matrix, adjoint):
        ctx.save_for_backward(adjoint)
        return torch.sparse.mm(matrix, values)

    @staticmethod
    def backward(ctx, error):
        # Transposing COO during backward leaves its indices unsorted.
        # Coalescing them on MPS needs a host scalar for the resulting nnz.
        adjoint, = ctx.saved_tensors
        return torch.sparse.mm(adjoint, error.contiguous()), None, None


class Operator:
    """One COO W for forward, thin left, singular and right factors for reverse."""

    def __init__(self, weights, rows, *, held=None, ordinary_credit=True):
        # CPU consolidation on MPS, as for SparsePositiveSVDLayer. A wide
        # rectangular row bank must never build the square input Gram matrix.
        self.rows = rows
        matrix = weights.detach().float().cpu().to_sparse().coalesce()
        self.weight = matrix.to(rows.device)
        self.adjoint = matrix.T.coalesce().to(rows.device) if ordinary_credit else None
        self.factors = self._factor(matrix)
        self.free_factors = None
        if held is not None:
            # Conditional reconstruction solves for the present columns
            # after subtracting the known delayed contribution.
            self.free_factors = self._factor(matrix, held)

    def _factor(self, matrix, held=None):
        i, j = matrix.indices()
        v = matrix.values()
        if held is not None:
            keep = (j < held.start) | (j >= held.stop)
            i, j, v = i[keep], j[keep], v[keep]
        columns, compact = torch.unique(j, sorted=True, return_inverse=True)
        # The factorization work array never includes the disconnected
        # inventory tail. Retain one zero column for an entirely silent map.
        work = v.new_zeros(matrix.size(0), max(1, len(columns)))
        work[i, compact] = v
        u, singular, vh = torch.linalg.svd(work, full_matrices=False)
        cutoff = (singular.amax() * 2. ** -12).clamp_min(2. ** -20)
        reciprocal = torch.where(singular > cutoff, singular.reciprocal(), 0.)
        # Scatter once at consolidation, so a reverse can select just its
        # requested coordinates before the final projection.
        right = vh.new_zeros(matrix.size(1), len(singular))
        right[columns] = vh.T[:len(columns)]
        device = self.rows.device
        return u.T.contiguous().to(device), reciprocal.to(device), right.to(device)

    def apply(self, x):
        with torch.autocast(x.device.type, enabled=False):
            values = x.flatten(1).float()
            if torch.is_grad_enabled() and values.requires_grad and self.adjoint is not None:
                y = _Multiply.apply(values, self.weight, self.adjoint)
            else:
                y = torch.sparse.mm(self.weight, values)
        return y.reshape(-1, *x.shape[1:]).to(x)

    def inverse(self, y, *, conditional=False, columns=None):
        left, scale, right = self.free_factors if conditional else self.factors
        with torch.autocast(y.device.type, enabled=False):
            component = left @ y.flatten(1).float()
            if columns is not None:
                right = right.index_select(0, columns)
            x = right @ (scale[:, None] * component)
        return x.reshape(len(right), *y.shape[1:]).to(y)


class Sigma:
    """Physical row i occupies scalar rows 2i and 2i+1. Both poles travel in W."""

    @torch.no_grad()
    def __init__(self, layer, delay=None):
        if layer.negation.scale:
            raise ValueError('sparseGraph requires independent evidence lanes')
        self.layer = layer
        device = layer.value.device
        valid, edges, dst, cols, src, count = layer._back_lanes_layout(device)
        established = dst.unique()
        candidates = (layer.candidate_indices() + layer.full_start
                      if layer.n_candidates else dst[:0])
        rows = torch.cat((established, candidates))
        if not len(rows):
            raise ValueError('cannot prepare an empty Sigma')
        self.slot = rows.new_full((layer.nOutput,), -1)
        self.slot[rows] = torch.arange(len(rows), device=device)
        # Editable parameters are edge coefficients. Materialize one
        # interleaved matrix, including both learned and candidate rows.
        # Emit scalar COO indices directly. Never allocate four dense
        # inventory-sized blocks for the four possible lane connections.
        chunks = []
        if count:
            routes = layer._pile_routes()
            pairs = routes.new_zeros(count, 2, 2).index_add(0, edges, routes * valid[:, None, None])
            edge, incoming, outgoing = pairs.nonzero(as_tuple=True)
            chunks.append((2 * self.slot[dst[edge]] + outgoing, 2 * cols[src[edge]] + incoming,
                           pairs[edge, incoming, outgoing]))
        if len(candidates):
            inputs = torch.arange(layer.nInput, device=device)
            for flip, lane in enumerate(layer._full_weights_lanes(inputs)):
                # A candidate lives at this address from the first read.
                # Pruning simply drops coefficients from its next COO.
                seat, column = lane.nonzero(as_tuple=True)
                value = lane[seat, column]
                for pole in (0, 1):
                    chunks.append((2 * (seat + len(established)) + pole,
                                   2 * column + (pole ^ flip), value))
        i, j, values = (torch.cat(parts).cpu() for parts in zip(*chunks))
        w = torch.sparse_coo_tensor(torch.stack((i, j)), values,
                                    (2 * len(rows), 2 * layer.nInput), check_invariants=True)
        held = slice(2 * delay, 4 * delay) if delay else None
        self.op = Operator(w, rows, held=held)

    def forward(self, values, inputs, rows, stream_rows):
        from RoundTensors import index_range
        layer = self.layer
        ids = torch.as_tensor(inputs, device=values.device, dtype=torch.long)
        if ids is not index_range(layer.nInput, values.device):
            if not len(ids):
                return values.new_zeros(len(rows), *values.shape[1:])
            place, valid = layer._input_places(ids, index_range(layer.nInput, values.device))
            values = values.index_select(0, place) * valid.view(-1, *([1] * (values.ndim - 1)))
        flat = values.movedim(-1, 1).flatten(0, 1)
        total = self.op.apply(flat).unflatten(0, (-1, 2)).movedim(1, -1)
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
            compact = compact - self.forward(supplied, held, self.op.rows, False)
        flat = compact.movedim(-1, 1).flatten(0, 1)
        valid = (ids >= 0) & (ids < self.layer.nInput)
        start = 2 * ids.clamp(0, self.layer.nInput - 1)
        columns = torch.stack((start, start + 1), -1).flatten()
        result = self.op.inverse(flat, conditional=known is not None, columns=columns)
        x = result.unflatten(0, (len(ids), 2)).movedim(1, -1)
        return x * valid.view(-1, *([1] * (x.ndim - 1)))


class _LogRead(torch.autograd.Function):
    """Local inverse credit for the linear operation in log coordinates.

    As in _SparseBridge, the trainable edge update belongs to the receipt.
    The upstream signal uses the Moore-Penrose map, not a transpose.
    """

    @staticmethod
    def forward(ctx, logs, op):
        ctx.op = op
        return op.apply(logs)

    @staticmethod
    def backward(ctx, residual):
        return ctx.op.inverse(residual), None


class Pi:
    """One exponent matrix in the log chart. Missing required factors absorb."""

    @torch.no_grad()
    def __init__(self, layer):
        indices = layer.coordinates
        rows = (indices[:, 0] >= 0).nonzero().flatten()
        candidates = (layer.candidate_indices() + layer.full_start
                      if layer.n_candidates else rows[:0])
        self.rows = rows
        coord = indices[rows]
        power = layer.exponents[rows].clamp_min(0).masked_fill(coord < 0, 0)
        fixed = power.new_zeros(len(rows), layer.nInput).scatter_add_(1, coord.clamp_min(0), power)
        dense = layer.receptive_weights().clamp_min(0) if layer.n_candidates else fixed[:0]
        weights = torch.cat((fixed, dense))
        self.inverse_local = getattr(layer, '_inverse_local', False)
        self.op = Operator(weights, torch.cat((rows, candidates)), ordinary_credit=not self.inverse_local)
        self.candidates = len(candidates)
        self.nonempty = weights.any(1)
        self.unit = (weights == 1).any(1) & ((weights > 0).sum(1) == 1)
        self.unit[len(rows):] = False
        self.unit_input = weights.argmax(1)
        # A promoted coordinate is always mandatory. A diffuse candidate
        # uses the membership floor until an exponent reaches one.
        required = torch.cat((fixed > 0, dense >= 1))
        self.dst, self.src = required.nonzero(as_tuple=True)

    def forward(self, field, stated):
        from Layers import membership_log
        x = field.movedim(-1, 0).float()
        # Established powers use exact positive inputs even below the
        # candidate floor. Batch both charts as RHS columns of one SpMM.
        logs = membership_log(x)
        if len(self.rows):
            exact = torch.where(x > 0, x, 1.).log()
            logs = torch.stack((exact, logs), 1) if self.candidates else exact
        y = (_LogRead.apply(logs, self.op) if self.inverse_local else self.op.apply(logs))
        if len(self.rows) and self.candidates:
            y = torch.cat((y[:len(self.rows), 0], y[len(self.rows):, 1]))
        y = y.exp()
        dims = (-1,) + (1,) * (y.ndim - 1)
        if len(self.src):
            required = x.index_select(0, self.src)
            missing = y.new_zeros(y.shape).index_add(0, self.dst, (required <= 0).float())
            y = y.masked_fill(missing > 0, 0.)
        y = torch.where(self.unit.view(dims), x.index_select(0, self.unit_input), y)
        y = torch.where(self.nonempty.view(dims) & x.any(0), y, 0.).to(stated)
        permanent, candidate = y.split((len(self.rows), len(y) - len(self.rows)))
        return stated.index_copy(0, self.rows, permanent), candidate if self.candidates else None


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
                    if not layer.n_candidates and not (layer.coordinates[:, 0] >= 0).any():
                        continue
                    layer._graph_matrix = Pi(layer)
                installed.append(layer)
        yield
    finally:
        for layer in installed:
            del layer._graph_matrix
