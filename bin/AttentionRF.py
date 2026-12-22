"""Attention receptive fields. Only the nursery spans the source inventory."""
from types import SimpleNamespace
import torch
from torch import nn

from SparseGraph import K, narrow_pool


class Ports(nn.Module):
    """A candidate occupies an output address until two stable observations.
    On publication its K strongest edges stay there and the nursery advances.
    """
    def __init__(self, inputs, indices, weights, count=4):
        super().__init__()
        self.inputs = inputs
        self.rf_weights = weights
        self.register_buffer('rf_indices', indices)
        rows = indices.size(0)
        count = min(count, max(1, rows // 2))
        cuts = torch.arange(count + 1, device=indices.device) * rows // count
        self.register_buffer('start', cuts[:-1].clone(), persistent=False)
        self.register_buffer('stop', cuts[1:].clone(), persistent=False)
        seats = self.start.clone()
        self.register_buffer('seats', seats)
        self.register_buffer('rf_previous', indices.new_full((count, K), -1))
        self.register_buffer('rf_stability', torch.zeros_like(seats))
        self.candidate_weight = nn.Parameter(self.seed(seats, indices, weights), requires_grad=False)

    def seed(self, seats, ids, w):
        wide = w.new_full((len(seats), self.inputs), 1. / (256 * self.inputs))
        src = ids.index_select(0, seats)
        return wide.scatter_add(1, src.clamp_min(0), w.reshape(-1, K)[seats].masked_fill(src < 0, 0))

    @property
    def raw(self):
        return self.rf_weights

    @property
    def weight(self):
        return self.rf_weights

    def gather(self, x):
        return x.index_select(-1, self.rf_indices.flatten().clamp_min(0)).unflatten(-1, (-1, K))

    def project(self, x, absolute=False):
        w = self.rf_weights.reshape(-1, K).masked_fill(self.rf_indices < 0, 0.)
        c = self.candidate_weight
        if absolute:
            w, c = w.abs(), c.abs()
        y = (self.gather(x) * w).sum(-1)
        return y.index_copy(-1, self.seats, x @ c.T)

    def products(self, logs):
        a, b = logs.unbind(-2)
        mass = self.project(a + b, True)
        net = self.project(a - b)
        live = ((self.rf_indices >= 0) & self.rf_weights.reshape(-1, K).ne(0)).any(-1)
        live = live.index_copy(0, self.seats, self.candidate_weight.ne(0).any(-1))
        return tuple(((mass + sign * net) * .5).clamp_max(0).exp() * live for sign in (1, -1))

    def matrix(self, start, width):
        # Materialize only the small control subspace, never SharedEncoding.
        ix = self.rf_indices - start
        w = self.rf_weights.reshape(-1, K).masked_fill((ix < 0) | (ix >= width), 0.)
        dense = w.new_zeros(len(w), width).scatter_add(1, ix.clamp(0, width-1), w)
        return dense.index_copy(0, self.seats, self.candidate_weight[:, start:start+width])

    def learn(self, source, direction, submit):
        """Normalized local correlation. Wide work is proportional to seats."""
        active = direction.index_select(1, self.seats)
        gain = source.square().sum(-1, keepdim=True).clamp_min(1.e-6)
        submit(self.candidate_weight, active.T @ (source / gain) / len(source))
        x = self.gather(source).masked_fill(self.rf_indices < 0, 0.)
        local = direction.index_fill(1, self.seats, 0.)
        step = local / x.square().sum(-1).clamp_min(1.e-6)
        submit(self.rf_weights, (step[..., None] * x).mean(0).view_as(self.rf_weights))

    def adopt(self, updates, shrink):
        if self.candidate_weight not in updates:
            return
        proposed = updates[self.candidate_weight]
        live = (proposed != self.candidate_weight).any(-1)
        state = SimpleNamespace(rf_previous=self.rf_previous.clone(),
                                rf_stability=self.rf_stability.clone())
        shrunk, ids, vals, ready = narrow_pool(state, proposed, live, shrink)
        def install(old, new):
            return old.index_copy(0, self.seats, torch.where(ready[:, None], new, old[self.seats]))
        indices = install(self.rf_indices, ids)
        weights = install(updates.get(self.rf_weights, self.rf_weights).reshape(-1, K), vals)
        # Disjoint rings, including when the number of outputs is odd.
        following = torch.where(self.seats + 1 < self.stop, self.seats + 1, self.start)
        seats = torch.where(ready, following, self.seats)
        fresh = self.seed(seats, indices, weights)
        updates[self.rf_weights] = weights.view_as(self.rf_weights)
        updates[self.rf_indices] = indices
        updates[self.seats] = seats
        updates[self.rf_stability] = state.rf_stability.masked_fill(ready, 0)
        updates[self.rf_previous] = state.rf_previous
        updates[self.candidate_weight] = torch.where(ready[:, None], fresh,
            torch.where(live[:, None], shrunk, proposed))


def ports(inputs, rows):
    ids = torch.arange(rows * K).view(rows, K) % inputs
    weights = nn.Parameter(torch.empty(rows, K).uniform_(-1/K, 1/K), requires_grad=False)
    return Ports(inputs, ids, weights)


class Stage(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.pi = ports(inputs, 32)
        self.sigma = ports(32, outputs)
        # A fresh Attention reads all addresses without writing emphasis.
        self.sigma.rf_weights.zero_()
        self.sigma.candidate_weight.zero_()

    def hidden(self, x):
        a, b = self.pi.products(x.float().clamp_min(1.e-12).log())
        return a - b


class Downward(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.stages = nn.ModuleList([Stage(inputs, outputs)])

    def forward(self, x):
        stage = self.stages[0]
        with torch.autocast(x.device.type, enabled=False):
            return stage.sigma.project(stage.hidden(x))

    def prepare(self, control):
        from SigmaPiOperator import cost_pi_inverse
        stage = self.stages[0]
        w = stage.sigma.matrix(0, 32)
        return cost_pi_inverse(w.T[None])[0].T @ control

    def teach(self, source, dx, moved, submit):
        from SigmaPi4 import smooth_lanes
        stage = self.stages[0]
        with torch.autocast(source.device.type, enabled=False):
            h = stage.hidden(smooth_lanes(source.float()))
            stage.sigma.learn(h, dx.float(), submit)
            stage.pi.learn(source.float(), moved.float() * h.abs(), submit)
