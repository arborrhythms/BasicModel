"""Attention receptive fields. Only the nursery spans the source inventory."""
import math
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
        floor = 0. if self.inputs <= K else 1. / (256 * self.inputs)
        wide = w.new_full((len(seats), self.inputs), floor)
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

    def project(self, x, absolute=False, *, gathered=None):
        w = self.rf_weights.reshape(-1, K).masked_fill(self.rf_indices < 0, 0.)
        c = self.candidate_weight
        if absolute:
            w, c = w.abs(), c.abs()
        slots = self.gather(x) if gathered is None else gathered
        y = (slots * w).sum(-1)
        y = y.index_copy(-1, self.seats, (x @ c.T).to(y.dtype))
        return y + self.bias if hasattr(self, 'bias') else y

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

    def learn(self, source, direction, submit, *, floor=1.e-6, gathered=None):
        """Normalized local correlation. Wide work is proportional to seats."""
        active = direction.index_select(1, self.seats)
        gain = source.square().sum(-1, keepdim=True).clamp_min(floor)
        submit(self.candidate_weight, (active.T @ (source / gain) / len(source)).to(self.candidate_weight.dtype))
        slots = self.gather(source) if gathered is None else gathered
        x = slots.masked_fill(self.rf_indices < 0, 0.)
        local = direction.index_fill(1, self.seats, 0.)
        step = local / x.square().sum(-1).clamp_min(floor)
        submit(self.rf_weights, (step[..., None] * x).mean(0).view_as(self.rf_weights))

    def settle(self, source, target, submit, lr):
        """Fit local affine responses on a stationary replay of the graph.

        A common target component needs only a threshold. Fit the contrast
        around that mean on each neuron's own inputs. The candidate seats
        alone have access to all columns.
        """
        driven = source.ne(0).any(0)
        center = source.mean(0)
        x = source - center
        y = target - target.mean(0)
        def fit(features, response):
            # Ridge on the patch energy. Newton-Schulz is device local
            # and leaves unsupported directions at zero.
            transpose = features.transpose(1, 2)
            gram = transpose @ features
            scale = features.square().sum((1, 2), keepdim=True).clamp_min(.01)
            eye = torch.eye(features.size(-1), device=x.device)
            remainder = (.99 * eye - gram / scale)
            fit = (transpose @ response) / scale
            for _ in range(10):
                fit = fit + remainder @ fit
                remainder = remainder @ remainder
            return fit
        slots = self.gather(x).masked_fill(self.rf_indices < 0, 0.)
        weights = fit(slots.transpose(0, 1), y.T.unsqueeze(-1)).squeeze(-1)
        # Preserve credit on unobserved connections and dormant seats.
        live = driven[self.rf_indices.clamp_min(0)] & (self.rf_indices >= 0)
        weights = torch.where(live.index_fill(0, self.seats, False), weights, self.rf_weights)
        wide = fit(x[None], y[:, self.seats][None]).squeeze(0).T
        wide = torch.where(driven, wide, self.candidate_weight)
        offset = (self.gather(center).masked_fill(self.rf_indices < 0, 0.) * weights).sum(1).index_copy(0, self.seats, wide @ center)
        bias = target.mean(0) - offset
        for parameter, desired in ((self.rf_weights, weights), (self.candidate_weight, wide), (self.bias, bias)):
            submit(parameter, (desired - parameter) / lr)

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
        updates[self.rf_previous] = state.rf_previous.masked_fill(ready[:, None], -1)
        updates[self.candidate_weight] = torch.where(ready[:, None], fresh,
            torch.where(live[:, None], shrunk, proposed))


def ports(inputs, rows):
    ids = torch.arange(rows * K).view(rows, K) % inputs
    weights = nn.Parameter(torch.empty(rows, K).uniform_(-1/K, 1/K), requires_grad=False)
    return Ports(inputs, ids, weights)


def strided_ports(inputs, rows, stride=23, *, even_slot=False):
    r = torch.arange(rows)[:, None]
    if even_slot:
        D = inputs // 2
        while math.gcd(stride, D) != 1:
            stride += 1
        k = torch.arange(K - 1)[None, :]
        odd = (r * 7 + k * stride) % D
        even = D + (r % D)
        ids = torch.cat((odd, even), 1)
    else:
        while math.gcd(stride, inputs) != 1:
            stride += 1
        k = torch.arange(K)[None, :]
        ids = (r * 7 + k * stride) % inputs
    weights = nn.Parameter(torch.empty(rows, K).uniform_(-1/K, 1/K), requires_grad=False)
    return Ports(inputs, ids, weights)


class Stage(nn.Module):
    def __init__(self, inputs, outputs, *, orthogonal=False, zero_sigma=True, stride=23):
        super().__init__()
        self.orthogonal = bool(orthogonal)
        self.even_scale = 0.25
        sigma_in = 2 * inputs if self.orthogonal else inputs
        if self.orthogonal:
            self.pi = strided_ports(inputs, inputs, stride=stride)
            self.sigma = strided_ports(sigma_in, outputs, stride=stride + 6, even_slot=True)
        else:
            self.pi = ports(inputs, inputs)
            self.sigma = ports(inputs, outputs)
        if zero_sigma:
            # A fresh Attention reads all addresses without writing emphasis.
            self.sigma.rf_weights.zero_()
            self.sigma.candidate_weight.zero_()

    def hidden(self, x):
        a, b = self.pi.products(x.float().clamp_min(1.e-12).log())
        if self.orthogonal:
            return torch.cat((a - b, (a + b) * self.even_scale), -1)
        return a - b


class Downward(nn.Module):
    def __init__(self, inputs, outputs, *, depth=1, orthogonal=False, input_scale=1.0):
        super().__init__()
        self.input_scale = float(input_scale)
        stages = [
            Stage(inputs, inputs, orthogonal=orthogonal, zero_sigma=False, stride=23 + 8 * i)
            for i in range(depth - 1)
        ]
        stages.append(Stage(inputs, outputs, orthogonal=orthogonal, zero_sigma=True, stride=23 + 8 * (depth - 1)))
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            if len(self.stages) == 1:
                stage = self.stages[0]
                response = stage.hidden(x)
                if getattr(self, 'rehearsal', None) is not None:
                    self.rehearsal.append(response.detach())
                return stage.sigma.project(response)
            from SigmaPi4 import smooth_lanes
            if x.ndim == 2:
                base = x.float()
                lanes = smooth_lanes(base)
            else:
                lanes = x.float()
                base = torch.logit(lanes[:, 0].clamp(1.e-6, 1. - 1.e-6))
            h = self.stages[0].hidden(lanes)
            z = base + self.stages[0].sigma.project(h)
            for stage in self.stages[1:-1]:
                z = z + stage.sigma.project(stage.hidden(smooth_lanes(z * 2.)))
            response = self.stages[-1].hidden(smooth_lanes(z * 2.))
            if getattr(self, 'rehearsal', None) is not None:
                self.rehearsal.append(response.detach())
            return self.stages[-1].sigma.project(response)

    def prepare(self, control):
        from SigmaPiOperator import cost_pi_inverse
        stage = self.stages[-1]
        w = stage.sigma.matrix(0, stage.sigma.inputs)
        # Invert the change in response: (W(h+dh)+b) - (Wh+b) = W dh.
        # Invert the augmented map [W; I]. Its ridge bounds inverse
        # gain by 1/2 even just after the zero-initialized map wakes up.
        unit = torch.eye(w.size(1), device=w.device, dtype=w.dtype)
        augmented = torch.cat((w, unit))
        return cost_pi_inverse(augmented.T[None])[0, :len(w)].T @ control

    def teach(self, source, dx, moved, submit):
        from SigmaPi4 import smooth_lanes
        with torch.autocast(source.device.type, enabled=False):
            if len(self.stages) == 1:
                stage = self.stages[0]
                h = stage.hidden(smooth_lanes(source.float()))
                # Opponent products cancel at neutrality. Bound the normalized
                # update by the unit-energy response instead of amplifying
                # rounding in a barely active difference by up to 1000x.
                stage.sigma.learn(h, dx.float(), submit, floor=1.)
                stage.pi.learn(source.float(), moved.float() * h.abs(), submit)
                return
            x = source.float() * self.input_scale
            h0 = self.stages[0].hidden(smooth_lanes(x))
            z = x + self.stages[0].sigma.project(h0)
            for stage in self.stages[1:-1]:
                z = z + stage.sigma.project(stage.hidden(smooth_lanes(z * 2.)))
            z_in = z * 2.
            stage = self.stages[-1]
            h_last = stage.hidden(smooth_lanes(z_in))
            stage.sigma.learn(h_last, dx.float(), submit, floor=1.)
            if stage.orthogonal:
                d_in = z.size(1)
                h_odd = h_last[:, :d_in]
                m_pi = moved.float()[:, :d_in] if moved.size(1) == h_last.size(1) else moved.float()
                stage.pi.learn(z_in, m_pi * h_odd.abs(), submit, floor=1.)
            else:
                stage.pi.learn(z_in, moved.float() * h_last.abs(), submit, floor=1.)


class Cortex(nn.Module):
    """Summit input in physical graph order. No raw sensory or control wires."""
    regions = 16
    width = 2 * regions * 4 + 32 + 32 + 8

    # The frontier carries occupancy only. Point content enters through the graph.
    learned = slice(128, 160)
    frontier = slice(160, 176)

    def __init__(self, encoding):
        super().__init__()
        self.node_width = getattr(encoding, 'node_width', 0)
        self.stack = getattr(encoding, 'stack', (0, 0))
        self.rows = encoding.rows
        import os
        self.order_caps = tuple(encoding.order_caps)
        self.mtm_tree = os.environ.get('BASICMODEL_MTM_TREE', '1') == '1'
        self.incremental = os.environ.get('BASICMODEL_INCREMENTAL_AC') == '1'
        self.canopy = encoding.order_caps[-1]
        self.read = ports(2 * self.rows, 32)
        # Cover leading rows of each order (candidates and promoted seats of
        # order zero densely) rather than striding blindly into empty tails.
        ids = self.read.rf_indices
        total = ids.numel()
        cap0 = max(1, int(self.order_caps[0]))
        if len(self.order_caps) <= 1:
            flat = torch.arange(total, device=ids.device) % (2 * cap0)
        else:
            for_n = min(160, total)
            against_n = min(32, total - for_n)
            higher_n = total - for_n - against_n
            parts = [2 * (torch.arange(for_n, device=ids.device) % cap0)]
            if against_n:
                span0 = min(cap0, for_n)
                parts.append(2 * ((torch.arange(against_n, device=ids.device) * span0 // against_n) % cap0) + 1)
            if higher_n:
                higher = [int(c) for c in self.order_caps[1:] if int(c) > 0]
                if higher:
                    start = cap0
                    base, rem = divmod(higher_n, len(higher))
                    for i, c in enumerate(higher):
                        share = base + (1 if i < rem else 0)
                        if share:
                            parts.append(2 * (start + (torch.arange(share, device=ids.device) % c)))
                        start += c
                else:
                    parts.append(2 * (torch.arange(higher_n, device=ids.device) % cap0) + 1)
            flat = torch.cat(parts)
        ids.copy_(flat.view_as(ids).clamp_max(2 * self.rows - 1))
        self.read.candidate_weight.copy_(self.read.seed(self.read.seats, ids, self.read.rf_weights))

    def select(self, field, score, start):
        # One winner per contiguous patch gives full coverage in linear time.
        n = score.size(1)
        patch = (n + self.regions - 1) // self.regions
        padded = torch.nn.functional.pad(score, (0, patch*self.regions - n), value=-1.)
        strength, at = padded.unflatten(1, (self.regions, patch)).max(-1)
        at = at + patch * torch.arange(self.regions, device=field.device)
        ix = (start + at).clamp_max(self.rows - 1)
        poles = field.gather(1, ix[..., None].expand(-1, -1, 2))
        address = (ix + 1).to(field) / self.rows
        record = torch.cat((poles, address[..., None], strength[..., None]), -1)
        return torch.where(strength[..., None] > 0, record, 0.).flatten(1)

    def prepare_routes(self):
        """Resolve the frozen port layout before any order needs its values.

        Keep this plan local to one pump loop. Port adoption can change
        physical addresses at publication, even when shapes stay the same.
        """
        addresses = self.read.rf_indices.flatten()
        start = 0
        routes = []
        for width in self.order_caps:
            if width:
                local = addresses - 2 * start
                routes.append((width, local.clamp(0, 2 * width - 1),
                               (local >= 0) & (local < 2 * width)))
                start += width
        return routes

    def ascend(self, current, prior, *, beta=0.1, alpha=0.0, routes=None):
        """Fold settled orders in physical address order, retaining a split patch."""
        from SensoryField import combine_top_down, world_weight
        patch = (self.rows + self.regions - 1) // self.regions
        fields, winners = [], []
        slots = None
        start = 0
        for width, local, belongs in (self.prepare_routes() if routes is None else routes):
            stop = start + width
            world = current[:, start:stop].detach().float()
            mind = prior[:, start:stop].detach().float()
            field = combine_top_down(world, mind, b=world_weight(beta), alpha=alpha)
            fields.append(field)
            # A newly published edge can point into any order. Fill its
            # original port in place in the logical K-wide layout, keeping
            # duplicates, both poles and the final summation order.
            part = field.flatten(1).index_select(1, local)
            slots = torch.where(belongs, part, 0. if slots is None else slots)
            mass = field.sum(-1)
            score = (world - mind).abs().sum(-1) + field.amin(-1) + (mass - 1.).relu()
            offset = start % patch
            count = (offset + width + patch - 1) // patch
            padded = torch.nn.functional.pad(score, (offset, count*patch-offset-width), value=-1.)
            strength, at = padded.unflatten(1, (count, patch)).max(-1)
            local = at + patch * torch.arange(count, device=current.device) - offset
            poles = field.gather(1, local[..., None].expand(-1, -1, 2))
            address = (local + start + 1).to(field) / self.rows
            records = torch.cat((poles, address[..., None], strength[..., None]), -1)
            if offset:
                previous = winners.pop()
                first = records[:, :1]
                winners.append(torch.where(first[..., 3:] > previous[..., 3:], first, previous))
                records = records[:, 1:]
            if records.size(1):
                if records.size(1) > 1:
                    winners.append(records[:, :-1])
                winners.append(records[:, -1:])
            start = stop
        records = torch.cat(winners, 1)
        records = torch.where(records[..., 3:] > 0, records, 0.)
        surprise = torch.nn.functional.pad(records.flatten(1), (0, 4*(self.regions-records.size(1))))
        # The upper slice has its own patch boundaries. Wide candidate
        # products retain the original single reduction in finish().
        full = torch.cat(fields, 1)
        canopy = self.select(full, full.sum(-1)[:, -self.canopy:], self.rows - self.canopy)
        gathered = slots.unflatten(1, (-1, K))
        learned = self.read.project(full.flatten(1), gathered=gathered)
        return full, canopy, surprise, learned, gathered

    def forward(self, current, prior, encoded, submit=None, active=None, *, beta=0.1, alpha=0.0):
        from SensoryField import combine_top_down, world_weight
        world = current.detach().float()
        mind = prior.detach().float()
        # Attention Cortex is the dual of Sensory Cortex: modulate the conceptual
        # field by the world input using the same (alpha_world, alpha_mind) blend.
        field = combine_top_down(world, mind, b=world_weight(beta), alpha=alpha)
        mass = field.sum(-1)
        mismatch = (world - mind).abs().sum(-1)
        score = mismatch + field.amin(-1) + (mass - 1.).relu()
        canopy = self.select(field, mass[:, -self.canopy:], self.rows - self.canopy)
        surprise = self.select(field, score, 0)
        return self.finish((field, canopy, surprise, self.read.project(field.flatten(1)), None), encoded, submit, active)

    def finish(self, prepared, encoded, submit=None, active=None):
        field, canopy, surprise, learned, gathered = prepared
        # Cortex.read learns strictly from cost (Bellman TD and answer/motor
        # error via :meth:`teach`), never from raw surprise/expectation error.
        # Only frontier occupancy crosses this port. Content ascends via the graph.
        stm = encoded.stm
        if stm is None or stm.size(1) == 0:
            roots = field.new_zeros(len(field), 32)
        elif stm.size(1) == 32:
            roots = stm.float()
        else:
            width = self.regions
            padding = field.new_zeros(len(field), width)
            count, dim = self.stack
            if self.node_width and count:
                records = stm[:, :(count + 1)*self.node_width].unflatten(1, (count + 1, self.node_width))
                live = records[..., dim].float()
                occupied = torch.cat((live[:, -1:], live[:, :min(count, width - 1)]), 1)
                occupied = torch.nn.functional.pad(occupied, (0, width - occupied.size(1)))
            else:
                occupied = padding
            roots = torch.cat((occupied, padding), -1)
        # Divisive gain control on the learned population. Small physical
        # responses would otherwise disappear next to unit occupancy bits.
        learned = learned / learned.abs().amax(1, keepdim=True).clamp_min(.001)
        return torch.cat((canopy, surprise, learned, roots, encoded.tail.detach().float()), 1)

    def teach(self, source, direction, submit, *, active=None, gathered=None):
        """Train Cortex.read strictly from cost direction on the learned slice."""
        if active is not None:
            direction = direction * active[:, None]
        self.read.learn(source, direction.clamp(-1., 1.), submit, gathered=gathered)


class SummitHeads(Downward):
    """One signed idea and one continuous order per head, in physical code space."""

    def __init__(self, inputs, dim, orders, heads):
        if min(dim, orders, heads) < 1:
            raise ValueError('Summit requires positive attentionHeads, dimension and orders')
        super().__init__(inputs, heads * (dim + 1), depth=2, orthogonal=True, input_scale=4.0)
        self.heads, self.dim, self.orders = heads, dim, orders
        sigma = self.stages[-1].sigma
        sigma.bias = nn.Parameter(sigma.rf_weights.new_zeros(heads * (dim + 1)), requires_grad=False)
        self.rehearsal = None
        self.exploring = False
        self.register_buffer("exploration_points", None, persistent=False)
        self.register_buffer("exploration_count", None, persistent=False)

    def stage_exploration(self, points, capacity):
        """Keep vocabulary growth out of the scan key and padding out of the draw."""
        self.exploration_points = torch.nn.functional.pad(points, (0, 0, 0, capacity - len(points)))
        self.exploration_count = points.new_full((), len(points), dtype=torch.float32)

    def enable_exploration(self):
        self.exploring = True

    def activate_point(self, raw):
        return raw.clamp(-1., 1.)

    def point_target(self, goal):
        return goal.clamp(-1., 1.)

    def answer_target(self, raw, goal, speak):
        """Credit the closest whole head, leaving simultaneous requests intact."""
        idea, order = raw.split((self.dim, 1), -1)
        best = (self.activate_point(idea) - goal[:, None]).square().sum(-1).argmin(1)
        chosen = speak[:, None] & (torch.arange(self.heads, device=raw.device) == best[:, None])
        desired = torch.where(speak[:, None, None], idea, 0.)
        desired = torch.where(chosen[..., None], self.point_target(goal)[:, None], desired)
        if self.orders > 1:
            order = torch.where(chosen[..., None], -6., order)
        return torch.cat((desired, order), -1)

    def explore(self, ideas):
        """Sample complete, already located perceptual targets."""
        bank = self.exploration_points
        if bank is None or not len(bank):
            return ideas
        draw = torch.rand((*ideas.shape[:-1], 2), device=ideas.device)
        count = self.exploration_count
        sample = bank[(draw[..., 0] * count).long()]
        return torch.where((draw[..., 1:] < .5) & (count > 0), sample.to(ideas), ideas)

    @torch.no_grad()
    def teach_points(self, hidden, target, active, submit, lr, *, cortex=None, source=None,
                     gathered=None, reward=None):
        """Local normalized delta on the same Sigma and Pi used by TD(0)."""
        from SigmaPi4 import smooth_lanes
        s0_stage = self.stages[0]
        s1_stage = self.stages[-1]
        x = hidden.float() * self.input_scale
        with torch.autocast(x.device.type, enabled=False):
            s0 = smooth_lanes(x)
            h0 = s0_stage.hidden(s0)
            z = x + s0_stage.sigma.project(h0)
            z_in = z * 2.
            h1 = s1_stage.hidden(smooth_lanes(z_in))
            raw = s1_stage.sigma.project(h1)
            residual = (target.reshape_as(raw) - raw).clamp(-2., 2.)
            if reward is not None:
                residual = residual * reward[:, None]
            error = residual * active[:, None]
            # Normalize over actual examples, including silent attempts.
            scale = len(x) / active.float().sum().clamp_min(1.)
            gain = min(200., 0.20 / max(float(lr), 1.e-6))
            s1_stage.sigma.learn(h1, error * (gain * scale), submit, floor=0.25)
            # Local inverse through the two sparse stages. The first Sigma
            # update wakes a silent map, subsequent residuals reach Pi/AC.
            fb1 = (error @ s1_stage.sigma.matrix(0, h1.size(1))) / error.size(1)
            d_in = z.size(1)
            fb1_pi = (fb1[:, :d_in] + fb1[:, d_in:] * s1_stage.even_scale) * scale
            s1_stage.pi.learn(z_in, fb1_pi * h1[:, :d_in].abs(), submit, floor=0.25)
            dz = fb1_pi @ s1_stage.pi.matrix(0, d_in)
            s0_stage.sigma.learn(h0, dz * (0.5 * gain), submit, floor=0.25)
            fb0 = (dz @ s0_stage.sigma.matrix(0, h0.size(1))) / d_in
            fb0_pi = fb0[:, :d_in] + fb0[:, d_in:] * s0_stage.even_scale
            s0_stage.pi.learn(x, fb0_pi * h0[:, :d_in].abs(), submit, floor=0.25)
            dx_full = dz + fb0_pi @ s0_stage.pi.matrix(0, d_in)
            if cortex is not None and source is not None:
                span = cortex.learned
                cortex.teach(source, dx_full[:, span], submit, active=active, gathered=gathered)

    def emit(self, hidden):
        raw = self(hidden.float() * self.input_scale).float().view(len(hidden), self.heads, -1)
        ideas = self.activate_point(raw[..., :-1])
        if self.exploring and self.training:
            ideas = self.explore(ideas)
        return ideas, raw[..., -1].sigmoid() * (self.orders - 1)

    def project_heads(self, idea, order, basis):
        """Keep B and H separate through the interaction with perception."""
        levels = torch.arange(self.orders, device=order.device)
        mix = (1 - (order[..., None] - levels).abs()).relu()
        bank = torch.cat(basis, 0)
        scale = torch.cat([m.expand(*order.shape, len(codes))
                           for m, codes in zip(mix.split(1, -1), basis, strict=True)], -1)
        scores = (idea @ bank.T) * scale
        return torch.stack((scores.relu(), (-scores).relu()), -1).clamp_max(1.)

    def project(self, idea, order, basis):
        """One physical request, retaining both poles of all heads."""
        return self.project_heads(idea, order, basis).amax(1)

    def perceive(self, current, previous, basis, *, beta=.1, alpha=0.):
        """Per-head state (experience, mental error) at the returning encounter."""
        from SensoryField import blend_errors, world_weight
        prior = previous.float().reshape(len(current), self.heads, self.dim + 1)
        idea = prior[..., :-1] * 2. - 1.
        order = prior[..., -1] * max(1, self.orders - 1)
        request = self.project_heads(idea, order, basis)
        # A cleared seat has no previous command. An untaught head can
        # also issue a zero idea. Neither narrows the opening perception.
        live = prior.ne(0).any(-1) & request.ne(0).any((-1, -2))
        world = current.float()[:, None]
        z, mental, _ = blend_errors(world, request, b=world_weight(beta), alpha=alpha)
        return (torch.where(live[..., None, None], z, world),
                torch.where(live[..., None, None], mental, 0.))

    def encode(self, idea, order):
        return torch.cat(((idea + 1.) * .5, order[..., None] / max(1, self.orders-1)), -1).flatten(1)

    def read(self, hidden, current, basis, *, previous=None, beta=.1, alpha=0., separate=False):
        with torch.autocast(hidden.device.type, enabled=False):
            idea, order = self.emit(hidden)
            focus = self.project_heads(idea, order, basis)
            if not separate:
                focus = focus.amax(1)
            if previous is not None:
                # Contact is local to a head. The next request cannot
                # condition its own evidence or another head's read.
                z, _ = self.perceive(current, previous, basis, beta=beta, alpha=alpha)
                signed = z[..., 0] - z[..., 1]
                pieces = signed.split([len(b) for b in basis], -1)
                mass = torch.stack([x.abs().sum(-1) for x in pieces], -1)
                centres = torch.stack([x @ b for x, b in zip(pieces, basis, strict=True)], 2)
                centres = centres / mass.clamp_min(1.)[..., None]
                levels = torch.arange(self.orders, device=order.device)
                # The idea and order are coordinates of one lagged point.
                prior = previous.float().reshape(len(current), self.heads, self.dim + 1)
                returning = prior[..., -1:] * (self.orders - 1)
                mix = (1 - (returning - levels).abs()).relu()
                observed = mix * mass
                level = (observed * levels).sum(-1) / observed.sum(-1).clamp_min(1.e-12)
                contact = self.encode((mix[..., None] * centres).sum(2), level)
                return contact, focus, self.encode(idea, order)
            # Observe the actual signed CS at each order, not a copy of the
            # command. Project once per order, without a B x V x D expansion.
            signed = current.float()[..., 0] - current.float()[..., 1]
            pieces = signed.split([len(b) for b in basis], 1)
            centres = torch.stack([(x @ b) / x.abs().sum(1, keepdim=True).clamp_min(1.)
                                   for x, b in zip(pieces, basis, strict=True)], 1)
            mass = torch.stack([x.abs().sum(1) for x in pieces], 1)
            levels = torch.arange(self.orders, device=order.device)
            mix = (1 - (order[..., None] - levels).abs()).relu()
            observed = mix * mass[:, None, :]
            level = (observed * levels).sum(-1) / observed.sum(-1).clamp_min(1.e-12)
            contact = self.encode(mix @ centres, level)
            return contact, focus, self.encode(idea, order)
