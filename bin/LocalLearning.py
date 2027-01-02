"""Device-local learning rules. A positive residual means target minus prediction."""
from typing import NamedTuple

import torch


def order_charge(stm, node, pressure):
    """Price successful Sk compositions. R's table index has no semantic cost."""
    from Memory import ParseFrontier as C
    orders, kinds = C.types(stm)
    at = node.clamp_min(0)
    level = C.gather(orders, at)
    idea = (node >= 0) & (C.gather(kinds, at) == 1)
    return torch.where(idea, level.clamp_min(0), 0).float() * pressure


def enable_local_learning(architecture, *, critic=True):
    """Select local learning in a private training or assessment recipe."""
    from xml.etree import ElementTree as ET
    training = architecture.find('training')
    if training is None:
        training = ET.SubElement(architecture, 'training')
    flag = training.find('noBackprop')
    if flag is not None and (flag.text or '').strip().lower() in ('false', '0'):
        raise ValueError('noBackprop=false is retired. Remove the setting to use local learning.')
    cost = training.find('sigmaPiCostCritic')
    if not critic or (cost is not None and (cost.text or '').strip().lower() in ('false', '0')):
        raise ValueError('sigmaPiCostCritic=false is retired. Remove the setting to use the Sigma/Pi cost critic.')


def delta(x, error, eps=1.e-6):
    """Normalized per-example correction, averaged over active examples."""
    with torch.autocast(x.device.type, enabled=False):
        x, error = x.float().reshape(-1, x.size(-1)), error.float().reshape(-1, error.size(-1))
        active = x.ne(0).any(-1) & error.ne(0).any(-1)
        scale = active.float() / (eps + x.square().sum(-1))
        return (error * scale[:, None]).T @ x / active.sum().clamp_min(1)


def shared_change(change, value):
    """The part of ``change`` that can be made to ``value`` ``[..., 2, out]``
    whose total is held to one (``SigmaPiOperator.partition``). Where the
    unit is full, what one takes the others give up, each in proportion to
    its share: a change asked of all alike moves nothing."""
    full = value.sum((-1, -2), keepdim=True) > 1. - 1e-3
    return change - torch.where(full, (value * change).sum((-1, -2), keepdim=True), 0.)


@torch.no_grad()
def stage_target(stage, x, error, submit, *, input_credit=True):
    """One local stage. Recompute from the frozen version, without a tape."""
    from Layers import membership_log
    from InverseLearning import dense_change
    from SigmaPi4 import magnitude_step
    with torch.autocast(x.device.type, enabled=False):
        pi, sigma = stage.pi, stage.sigma
        h = pi(x)
        y = sigma(h)
        if stage.reduce_output:
            error = torch.stack((error, -error), -2) * .5
        # An input that says nothing teaches no edge. It does teach the offset,
        # which is the answer to it.
        stated = error.float()
        if sigma.normalized:
            stated = shared_change(stated, y.float())
        live = x.ne(0).any((-1, -2), keepdim=True)
        error = torch.where(live, stated, 0.)
        gain = h.float().square().sum(-1, keepdim=True).clamp_min(1.e-4)
        change = dense_change(h.float(), error.transpose(-1, -2).flatten(-2) / gain)
        change *= torch.where(sigma.weight >= 0, 1., -1.)
        submit(sigma.weight, change)
        if sigma.bias is not None:
            change = stated.transpose(-1, -2).reshape(-1, sigma.bias.numel()).mean(0)
            submit(sigma.bias, magnitude_step(sigma.bias, change) if sigma.normalized else change)
        moved = sigma.reverse(y + error) - sigma.reverse(y)
        if pi.capped:
            moved = shared_change(moved.unsqueeze(-2), h.unsqueeze(-2)).squeeze(-2)
        # In logs, a product's change counts by its own size. The log of a
        # target would not: one that takes a small product below zero has the
        # floor for its log, and outweighs every product asked to rise.
        logs = pi.literals(membership_log(x.float()))
        diff = h * moved / gain
        # One constant coordinate for the unsigned product offset.
        held = 0. if pi.biasWeight is None else 1.
        denom = (logs.square().sum(-1, keepdim=True) + held).clamp_min(1.e-6)
        proposal = dense_change(logs, diff / denom)
        if pi.biasWeight is not None:
            raised = (diff / denom).reshape(-1, pi.nOutput).mean(0)
            submit(pi.biasWeight, magnitude_step(pi.biasWeight, -raised))
        submit(pi.raw, proposal.T[None])
        if not input_credit:
            return None
        # The same change in the logs of what the Pi read.
        back = pi.restore(pi.operator().inverse(diff.movedim(-1, 0)).movedim(0, -1))
        return x * back.clamp(-1., 1.)


@torch.no_grad()
def teach(stack, x, error, submit, *, input_credit=True):
    """Transport explicit corrections across local boundaries, including the entry."""
    # Empty routed groups supply no witnesses, including for the bias mean.
    if x.numel() == 0:
        return torch.zeros_like(x)
    stages = getattr(stack, 'stages', (stack,))
    for i in reversed(range(len(stages))):
        source = x
        for j in range(i):
            source = stages[j]._direct(source)
        error = stage_target(stages[i], source, error, submit,
                             input_credit=input_credit or i != 0)
    return error


def real_target(stack, source, error, submit, *, input_credit=True):
    """Read a signed feature through the same membership chart as sigma_pi_read."""
    from SigmaPi4 import smooth_lanes
    correction = teach(stack, smooth_lanes(source.float()), error.float(), submit,
                       input_credit=input_credit)
    if not input_credit:
        return None
    return correction[..., 0, :] - correction[..., 1, :]


def affine_target(layer, x, error, submit):
    """Same witnessed delta for signed maps and the transposed LinearLayer layout."""
    correction = delta(x, error)
    if hasattr(layer, 'weight'):
        w, bias = layer.weight, layer.bias
        submit(w, correction)
    else:
        w = layer.W.T
        bias = getattr(layer, 'biasWeight', None)
        submit(layer.W, correction.T)
    if bias is not None:
        submit(bias, error.reshape(-1, w.size(0)).mean(0).reshape_as(bias))
    with torch.autocast(error.device.type, enabled=False):
        return error.float() @ w.float()


def lane_target(kernel, head, other, target, submit):
    """Fit a witnessed composition in the two independent cube charts."""
    from Layers import cube_chart
    x = cube_chart(head.unflatten(-1, (2, -1))).flatten(0, -2)
    observed = kernel(head, other)
    def chart(v):
        return cube_chart(v.unflatten(-1, (2, -1))).reshape_as(x)
    error = chart(target) - chart(observed)
    submit(kernel.bias, error.mean(0))
    submit(kernel.log_scale, (x*error).sum(0) / x.square().sum(0).clamp_min(1.e-6))
    if other is not None:
        submit(kernel.context, delta(chart(other), error))


def row_target(table, rows, observed, decoded, submit):
    """Pool repeated addresses and leave every unwitnessed coordinate unchanged."""
    ids = rows.flatten()
    valid = (ids >= 0) & (ids < len(table))
    at = ids.clamp(0, len(table)-1)
    error = (observed-decoded).reshape(len(ids), -1)
    mask = valid & observed.reshape_as(error).ne(0).any(-1)
    count = table.new_zeros(len(table)).index_add(0, at, mask.to(table))
    shift = torch.zeros_like(table).index_add(0, at, (error * mask[:, None]).to(table))
    submit(table, shift / count.clamp_min(1)[:, None])


def choice_target(chooser, source, rows, errors, submit, *, generation=False):
    """Teach witnessed tool or generation choices using their own local features."""
    from LookNetwork import sigma_pi_read
    import torch.nn.functional as F
    source = source.reshape(-1, source.size(-1))
    read = F.pad(source, (0, max(0, chooser.d_model-source.size(-1))))[:, :chooser.d_model]
    pos = chooser._pos_emb(1, read.device, read.dtype).expand(len(read), -1)
    table = chooser.table()
    tools = table.index_select(0, rows)
    zeros = read.new_zeros(len(read), chooser.embed_dim)
    if generation:
        x = torch.cat((read, read, zeros, pos), -1)
        h = F.relu(sigma_pi_read(chooser.sp_trunk, x))
        op = sigma_pi_read(chooser.tool_to_hidden, tools) + chooser.menu_head[rows]
        direction = delta(h, errors)
        change = real_target(chooser.tool_to_hidden, tools, direction, submit)
        submit(chooser.menu_head, torch.zeros_like(chooser.menu_head).index_add(0, rows, direction))
        with torch.autocast(errors.device.type, enabled=False):
            real_target(chooser.sp_trunk, x, errors.float() @ op.float(), submit, input_credit=False)
    else:
        x = torch.cat((read, read, tools, pos), -1)
        h = F.relu(sigma_pi_read(chooser.sp_trunk, x))
        dh = real_target(chooser.sp_head, h, errors[:, None] / chooser.SIGMA_PI_LOGIT_SCALE, submit)
        dx = real_target(chooser.sp_trunk, x, dh, submit)
        change = dx[:, 2*chooser.d_model:2*chooser.d_model+chooser.embed_dim]
    correction = torch.zeros_like(table).index_add(0, rows, change.to(table))
    start = 0
    for p in (chooser.tool_embedding, chooser.menu_embedding):
        if len(p):
            submit(p, correction[start:start+len(p)])
        start += len(p)


def fixation_target(look, encoded, desired, submit):
    """A witnessed two-lane target in the look head's own intension space."""
    parts = [encoded.fields, encoded.tail, encoded.proprio, encoded.percepts]
    if look.has_stm:
        parts.append(encoded.stm)
    x = torch.cat(parts, -1)
    h = look.units(encoded)
    error = desired - look.intension(h)
    dh = torch.zeros_like(h)
    for k, (head, bias) in enumerate(((look.ask, look.ask_bias),
                                     (look.ask_against, look.ask_against_bias))):
        dh += real_target(head, h, error[..., k], submit)
        submit(bias, error[..., k].mean().expand_as(bias))
    return real_target(look.encoder, x, dh, submit)


@torch.no_grad()
def _stroke_sum(values):
    """Fix the lane reduction tree independently of the journal stride."""
    while values.size(0) > 1:
        n = values.size(0) // 2
        sums = values[:n] + values[n:2*n]
        values = torch.cat((sums, values[-1:])) if values.size(0) % 2 else sums
    return values[0]


def _stroke_mean(values):
    return _stroke_sum(values) / values.size(0)


@torch.no_grad()
def stroke_residual(motor, code, feedback, query, place):
    import torch.nn.functional as F
    accepted = feedback[:, -1:] > 0
    target = F.pad(code.float(), (0, max(0, query.size(1)-code.size(1))))[:, :query.size(1)]
    # Use the same explicit reduction tree for both journal layouts.
    norm = _stroke_sum(target.square().T)
    err = (target / norm.sqrt().clamp_min(1.e-12)[:, None] - query) * accepted
    residual = (feedback[:, :-2] - place * motor.where_scale - motor.where_bias) * accepted
    return torch.cat((err, residual), 1)


def stroke_target(motor, encoded, code, feedback, submit, *, prediction=None):
    """Bind the committed stroke to its STM address. Silence has no target."""
    import torch.nn.functional as F
    query, place = motor._query(encoded) if prediction is None else prediction
    # A saved receipt may come from a wide or compact journal. Give the
    # reductions identical strides and offsets in either case.
    query, place = query.contiguous(), place.contiguous()
    code, feedback = code.contiguous(), feedback.contiguous()
    accepted = feedback[:, -1:] > 0
    error = stroke_residual(motor, code, feedback, query, place)
    residual = error[:, query.size(1):]
    submit(motor.where_bias, _stroke_mean(residual))
    submit(motor.where_scale, _stroke_mean(residual * place))
    submit(motor.select_bias, ((1-feedback[:, -1:])*accepted).mean().expand_as(motor.select_bias))
    sparse = getattr(motor, 'sparse', None)
    if sparse is not None:
        fields = sparse.field_input(encoded.fields).contiguous()
        x = fields.to(sparse.pi).sigmoid()[:, sparse.field]
        p = encoded.proprio.contiguous().to(sparse.pi).clamp(0, 1)[:, sparse.seat]
        lack = 1 - torch.stack((x, p), -1)
        a, b = (1 - sparse.pi.sigmoid() * lack).unbind(-1)
        product = a * b
        # SparseMotor has four products per pole. Match the same pair
        # ordering even when the journal begins at a different offset.
        q0, q1, q2, q3 = product.square().unbind(-1)
        energy = ((q0 + q1) + (q2 + q3))[..., None]
        corr = _stroke_mean(error[..., None] * product / (1.e-6 + energy))
        submit(sparse.sigma, torch.stack((corr, -corr), -1) * .5)
        signed = sparse.sigma[..., 0] - sparse.sigma[..., 1]
        submit(sparse.pi, -_stroke_mean(error[..., None, None] * signed[..., None] * lack))
        submit(sparse.tonic, _stroke_mean(error))
    else:
        scales = (motor.tail_scale, motor.proprio_scale, motor.stm_scale)
        readings = (encoded.tail, encoded.proprio, encoded.stm)
        z = torch.cat([encoded.fields, *(x*w for x, w in zip(readings, scales))], -1)
        lanes = torch.stack((z, -z), -2).sigmoid()
        for i in reversed(range(len(motor.stages))):
            source = lanes
            for previous in motor.stages[:i]:
                source = previous(source).clamp(0, 1)
            error = stage_target(motor.stages[i], source, error, submit)
        dx = (error[:, 0] - error[:, 1])[:, encoded.fields.size(1):]
        for x, w, e in zip(readings, scales, dx.split([len(w) for w in scales], 1)):
            submit(w, (x * e).mean(0))


def local(module):
    """Callers attach a non-module session when they own an active learning pass."""
    if torch.compiler.is_compiling():
        return None
    session = getattr(module, '_local_session', None)
    return session if session is not None and session.active and session.only is None and module.training else None


def cost_proposals(critic, tape, targets, destinations, *, chunk_rows=2048, bind_price=None):
    """Fit private critic weights to G and return only cost-reducing control dx.

    Eager bricks scatter directly into private Q buffers (chunked over complete decision groups so
    wide field slices stay bounded). During graph export MLX lacks indexed
    writes, so use the equivalent unchunked routing matrix.
    """
    rows, active, goals = tape.witnesses(targets)
    if bind_price is not None:
        if torch.is_tensor(bind_price) and bind_price.ndim:
            bind_price = bind_price[..., None]
        goals = torch.where(rows == critic.names.index('bind'), bind_price, goals)
    # Concurrent witnesses fan out to two log coordinates, signed updates
    # and inverse buffers. Bound the number of expanded hidden-by-input
    # matrices even if one time slab already exceeds the requested limit.
    if tape.concurrent is not None and not torch.compiler.is_compiling():
        chunk_rows = min(chunk_rows, 1024)
    if not torch.compiler.is_compiling() and rows.numel() > chunk_rows:
        T, B, K = rows.shape
        # Keep a complete set of K choices together for the dx reduction.
        chunk = max(1, chunk_rows // K)
        if B * K <= chunk_rows:
            chunk = chunk // B * B
        states = tape.state.flatten(0, 1)
        goals = goals.flatten()
        choices_all = rows.flatten()
        take_all = active.flatten()
        at_all = choices_all.clamp_min(0)
        with torch.autocast(tape.state.device.type, enabled=False):
            coverage = torch.zeros_like(critic.coverage).index_add_(0, at_all, take_all.float())
            inv_count = coverage.clamp_min(1.).reciprocal()
            # Coverage is already reduced. Avoid an [operators,T*B*K]
            # comparison for concurrent WFF choices.
            op_inverse = critic.seen_inverses(torch.arange(len(coverage), device=coverage.device), coverage > 0)
            dx_out = torch.empty((T, B, critic.inputs), device=tape.state.device, dtype=torch.float32)
            for start in range(0, T * B, chunk):
                stop = min(T * B, start + chunk)
                take = slice(start*K, stop*K)
                ch_c = choices_all[take]
                tk_c = take_all[take]
                at_c = at_all[take]
                feat_c = states[start:stop, None].expand(-1, K, -1).reshape(-1, critic.inputs)
                dw, ds, db, dx_c = critic.corrections(feat_c, ch_c, goals[take], tk_c,
                                                      op_inverse=op_inverse, input_role='control')
                scale_c = inv_count.index_select(0, at_c)
                for buffer, change in zip(destinations, (dw, ds, db)):
                    buffer.index_add_(0, at_c, change * scale_c.reshape(-1, *([1] * (change.ndim - 1))))
                dx_out.view(-1, critic.inputs)[start:stop] = dx_c.reshape(stop-start, K, -1).sum(1)
                # Release the [T*B*K,H,D] update before the next gather.
                del dw, ds, db, change, dx_c, feat_c
        return coverage, dx_out
    choices = rows.flatten()
    take = active.flatten()
    at = choices.clamp_min(0)
    features = tape.state.unsqueeze(2).expand(-1, -1, rows.size(-1), -1).reshape(-1, critic.inputs)
    goals = goals.flatten()
    dw, ds, db, dx = critic.corrections(features, choices, goals, take, input_role='control')
    with torch.autocast(features.device.type, enabled=False):
        if torch.compiler.is_compiling():
            ids = torch.arange(len(critic.names), device=features.device)
            route = ((ids[:, None] == at) & take).float()
            coverage = route.sum(1)
            route = route / coverage.clamp_min(1.)[:, None]
            for buffer, change in zip(destinations, (dw, ds, db)):
                buffer.add_((route @ change.flatten(1)).view_as(buffer))
        else:
            coverage = torch.zeros_like(critic.coverage).index_add_(0, at, take.float())
            count = coverage.clamp_min(1.).index_select(0, at)
            for buffer, change in zip(destinations, (dw, ds, db)):
                scale = count.reshape(-1, *([1] * (change.ndim - 1)))
                buffer.index_add_(0, at, change / scale)
    return coverage, dx.reshape(*rows.shape, -1).sum(2)


def _protect_reservation(proposal, correction):
    """Remove only the part of a partial-forest update opposing closure.

    Both messages address the same operator and frozen weights. Project
    before publication, as for conflicting reconstruction and cost proposals.
    A missing reservation has zero correction and leaves the proposal intact.
    """
    conflict = (proposal * correction).sum().clamp_max(0.)
    return proposal - correction * (conflict / correction.square().sum().clamp_min(1.e-20))


class OnlineUpdates(NamedTuple):
    control: torch.Tensor
    coverage: torch.Tensor
    deltas: tuple
    downward: dict
    links: torch.Tensor
    base: float
    penalty: float
    reservations: tuple | None
    transfer: torch.Tensor | None
    edit_menu: torch.Tensor | None
    bind_menu: torch.Tensor | None
    cortex_control: torch.Tensor | None = None
    cortex_source: dict | None = None


class LocalTrainingStep:
    """Accumulate independent objective proposals against one frozen parameter version."""

    def __init__(self, lr):
        self.lr = lr
        self.clear()

    def clear(self):
        self._td = None
        self.changes = {}
        self.stats = {}
        self.progress_widths = {}
        self.composers = set()
        self.simplex = {}  # ordered, and a dict of tensors traces where a set does not
        self.active = True

    def propose(self, parameter, change, objective):
        if parameter.shape != change.shape:
            raise ValueError(f'local target shape {change.shape} does not match {parameter.shape}')
        self.accumulator(parameter, objective).add_(change.detach())

    def accumulator(self, parameter, objective):
        """One fp32 destination per parameter and objective, private until publication."""
        group = self.changes.setdefault(parameter, {})
        if objective not in group:
            group[objective] = torch.zeros_like(parameter, dtype=torch.float32)
        return group[objective]

    def q(self, parameter, change):
        self.propose(parameter, change, 'Q')

    def answer(self, parameter, change):
        self.propose(parameter, change, 'A')

    def expectation(self, parameter, change):
        self.propose(parameter, change, 'E')

    def reconstruct(self, parameter, change):
        self.propose(parameter, change, 'R')

    @torch.no_grad()
    def begin_online(self, network, pages=0):
        """One frozen operator bank per brick. Retain just the control columns of its inverse."""
        from SigmaPiOperator import cost_pi_inverse
        from Language import round_cost, illegal_operator_cost
        from util import TheXMLConfig
        critic = network.critic
        width = network.field_width
        with torch.autocast(critic.cost_pi.device.type, enabled=False):
            if hasattr(critic, 'control'):
                control = critic.control(width)
                transfer = network.downward.prepare(control) if (width and network.downward is not None) else None
            else:
                control = cost_pi_inverse(critic.cost_pi.float())[:, -width-3:-3]
                transfer = None
        reservations = None
        if critic.forest and TheXMLConfig.get('architecture.bindTargetCritic', default=False):
            reservations = (critic.cost_pi.new_zeros(pages, critic.inputs),
                            critic.coverage.new_zeros(pages, dtype=torch.bool),
                            critic.coverage.new_zeros(pages, dtype=torch.bool))
        cortex_control = None
        if getattr(network, 'cortex', None) is not None and hasattr(critic, 'cortex_control'):
            with torch.autocast(critic.cost_pi.device.type, enabled=False):
                cortex_control = critic.cortex_control(network.cortex.learned)
        self._td = OnlineUpdates(control, torch.zeros_like(critic.coverage),
            tuple(torch.zeros_like(p) for p in (critic.cost_pi, critic.cost_sigma, critic.bias)),
            {}, critic.coverage.new_zeros(()), round_cost(), illegal_operator_cost(),
            reservations, transfer,
            self._menu(network, False) if critic.forest and hasattr(network, 'operation_layer') else None,
            self._menu(network, True) if reservations is not None else None,
            cortex_control, {})

    def finish_online(self, network, answer=None):
        """Average by actual witnesses once, independently for each operator."""
        td, self._td = self._td, None
        critic = network.critic
        if td.reservations is not None:
            rows, seen, closed = td.reservations
            self._teach_reservations(critic, rows, seen, td.base, td.penalty, answer, closed)
        if critic.normalized:
            self.simplex[critic.cost_sigma] = True
        for p, change in zip((critic.cost_pi, critic.cost_sigma, critic.bias), td.deltas):
            divisor = td.coverage.clamp_min(1).view(-1, *([1] * (p.ndim-1)))
            change.div_(divisor)
            group = self.changes.setdefault(p, {})
            if 'Q' in group:
                if td.reservations is not None:
                    row = critic.names.index('bind')
                    change[row].copy_(_protect_reservation(change[row], group['Q'][row]))
                group['Q'].add_(change)
            else:
                group['Q'] = change
        for p, change in td.downward.items():
            proposal = change / td.links.clamp_min(1)
            if td.reservations is not None and p in self.changes and 'Q' in self.changes[p]:
                proposal = _protect_reservation(proposal, self.changes[p]['Q'])
            self.q(p, proposal)
        if td.reservations is not None and critic.normalized and self.lr > 0:
            # A signed Sigma selects the complementary Pi pole on crossing
            # zero. A cost reduction must stop at zero instead of increasing
            # the opposite bid. Handle established and nursery seats alike.
            row = critic.names.index('bind')
            self._bound_refund(critic.cost_sigma, td.bind_menu)
            if hasattr(critic, 'sigma'):
                p = critic.sigma.candidate_weight
                if 'Q' in self.changes.get(p, {}):
                    self._bound_refund(p, critic.sigma.seats == row)
        self.stats.setdefault(critic.coverage, torch.zeros_like(td.coverage)).add_(td.coverage)

    def _bound_refund(self, parameter, mask):
        delta = self.changes[parameter]['Q']
        price = parameter.float()
        crossing = (price >= 0.) != (price + self.lr * delta >= 0.)
        active = mask.view(-1, *([1] * (price.ndim - 1)))
        delta.copy_(torch.where(active & crossing, -price / self.lr, delta))

    def _online_credit(self, network, decision, goals, terminal=None):
        """Use each decision exactly once, with a legal successor or a terminal label."""
        from HostReads import free
        td = self._td
        critic = network.critic
        if critic.forest and decision.concurrent is None:
            goals = goals + self.forest_charge(network, decision, td.base, td.penalty, td.edit_menu)
            if td.reservations is not None:
                charge = self.binding_charge(network, decision, td.base, td.penalty, td.bind_menu)
                # A reservation has two distinct questions. A partial bind
                # delays the join. A closed bind publishes a mention, priced
                # once at close, never with the following action's return.
                rows, seen, closed = td.reservations
                lanes = len(charge)
                at = (decision.episode.clamp_min(0) % (len(rows) // lanes)) * lanes
                at = at + torch.arange(lanes, device=charge.device)
                taken = seen.index_select(0, at)
                complete = charge < 0
                previous = closed.index_select(0, at)
                keep = (~taken & charge.ne(0)) | (~previous & complete)
                rows.index_copy_(0, at, torch.where(keep[:, None], decision.state, rows.index_select(0, at)))
                seen.index_copy_(0, at, taken | keep)
                closed.index_copy_(0, at, previous | complete)
        actions, take = decision.witnesses()
        if td.reservations is not None and decision.concurrent is not None:
            # A parallel page can contain several bind edits but only one
            # shared operator state. Settle its witness once per episode.
            delegates = take & td.bind_menu[actions.clamp_min(0)]
            rows, seen, closed = td.reservations
            lanes = len(actions)
            address = (decision.episode.clamp_min(0) % (len(rows) // lanes)) * lanes
            address = address + torch.arange(lanes, device=actions.device)
            issued = delegates.any(1)
            rows.index_copy_(0, address, torch.where(issued[:, None], decision.state, rows.index_select(0, address)))
            seen.index_copy_(0, address, issued | seen.index_select(0, address))
            closed.index_copy_(0, address, issued | closed.index_select(0, address))
            take = take & ~delegates
        if td.reservations is not None and decision.concurrent is None:
            # Only the grammar witness owns this price. Concurrent motor
            # targets retain their ordinary temporal return.
            take = torch.stack((take[:, 0] & ~complete, take[:, 1]), 1)
            local_bind = decision.active & td.bind_menu[decision.action.clamp_min(0)]
            price = torch.where(local_bind, self.binding_price(charge, td.base, td.penalty), goals)
        width = network.field_width
        features = decision.state
        dx = features.new_zeros(len(features), width)
        lane = torch.arange(len(actions), device=actions.device)[:, None].expand_as(actions).flatten()
        if decision.options is not None or terminal is not None:
            targets = decision.prices(actions, goals, td.base, terminal=terminal)
            if td.reservations is not None and decision.concurrent is None:
                targets = torch.stack((torch.where(local_bind, price, targets[:, 0]), targets[:, 1]), 1)
            targets = targets.flatten()
        else:
            targets = (torch.stack((price, goals), 1).flatten()
                       if td.reservations is not None and decision.concurrent is None else goals.index_select(0, lane))
        actions, take = actions.flatten(), take.flatten()
        if free(take):
            # Eager CPU can avoid all work on unused parallel WFF slots.
            at = take.nonzero().flatten()
            lane, actions, take, targets = lane[at], actions[at], take[at], targets[at]
            if not len(at):
                return
        # Bound hidden x input intermediates even on a wide WFF frontier.
        def submit(p, delta_):
            if p not in td.downward:
                td.downward[p] = torch.zeros_like(p)
            td.downward[p].add_(delta_)
        choice = actions.clamp_min(0)
        cached = {}
        sparse = hasattr(critic, 'control')
        if decision.logs is not None:
            if sparse:
                cached['lanes'] = lane
            cached['receipt'] = (decision.logs if sparse else decision.logs.index_select(0, lane),
                                 decision.positive[lane, choice], decision.negative[lane, choice],
                                 decision.logits[lane, choice])
        if sparse:
            cached.update(with_direction=(td.transfer is not None or td.cortex_control is not None), submit=submit)
        dw, ds, db, change = critic.corrections(
            features if 'lanes' in cached else features.index_select(0, lane),
            actions, targets, take,
            op_inverse=td.control, input_role='control', **cached)
        td.coverage.index_add_(0, choice, take.float())
        for dest, delta_ in zip(td.deltas, (dw, ds, db)):
            dest.index_add_(0, choice, delta_)
        if td.transfer is not None or td.cortex_control is not None:
            change, direction = change
        else:
            direction = None
        dx.index_add_(0, lane, change)
        if td.cortex_control is not None and direction is not None and td.cortex_source:
            src = td.cortex_source.get('latest')
            if src is not None and len(src) == len(features):
                with torch.autocast(direction.device.type, enabled=False):
                    moved_c = td.cortex_control.index_select(0, choice) @ direction.float().unsqueeze(-1)
                dcortex = moved_c.new_zeros(len(features), moved_c.size(1)).index_add_(0, lane, moved_c.squeeze(-1))
                network.cortex.teach(src, dcortex, submit, active=decision.active)
        if network.downward is not None:
            linked = decision.active & decision.linked
            correction = torch.where(linked[:, None], dx, 0.).clamp(-1., 1.)
            td.links.add_(linked.any().float())
            if td.transfer is None:
                real_target(network.downward, decision.issuer, correction, submit)
            else:
                delta = direction * linked.index_select(0, lane)[:, None]
                # Functional page replay runs with AMP disabled. Keep this
                # small composed inverse in the same chart as its factors.
                with torch.autocast(delta.device.type, enabled=False):
                    moved = td.transfer.index_select(0, choice) @ delta.float().unsqueeze(-1)
                lifted = moved.new_zeros(len(features), moved.size(1)).index_add_(0, lane, moved.squeeze(-1))
                network.downward.teach(decision.issuer, correction, lifted, submit)

    @torch.no_grad()
    def cost_credit(self, network, tape, targets, *, bind_price=None, terminal=None):
        """Teach the realized grammar and simultaneous motor decisions separately."""
        from ViterbiCredit import Decision
        if isinstance(tape, Decision):
            return self._online_credit(network, tape, targets, terminal)
        critic = network.critic
        if critic.normalized:
            self.simplex[critic.cost_sigma] = True
        params = critic.cost_pi, critic.cost_sigma, critic.bias
        destinations = tuple(self.accumulator(p, 'Q') for p in params)
        coverage, dx = cost_proposals(critic, tape, targets, destinations, bind_price=bind_price)
        self.stats.setdefault(critic.coverage, torch.zeros_like(coverage)).add_(coverage)
        # The current field correction belongs to the previous emphasis.
        # Never send credit to the encoder or through a rollover.
        if getattr(network, 'downward', None) is not None:
            # The critic's paired field coordinates immediately precede phase.
            linked = tape.active[1:] & tape.active[:-1] & (tape.episode[1:] == tape.episode[:-1])
            width = network.field_width
            end = dx.shape[-1] - critic.phase_width
            change = dx[1:, :, end-width:end]
            correction = torch.where(linked[..., None], change, 0.).clamp(-1., 1.)
            source = tape.state[:-1, :, :network.width].flatten(0, 1)
            if hasattr(network.downward, 'prepare'):
                lift = network.downward.prepare(torch.eye(width, device=dx.device))
                network.downward.teach(source, correction.flatten(0, 1),
                                       correction.flatten(0, 1) @ lift.T, self.q)
            else:
                real_target(network.downward, source, correction.flatten(0, 1), self.q)

    @torch.no_grad()
    def composition(self, layer, ports, code, pair, target, live):
        """Normalized local delta with a tied row inverse on the active basis.

        Match the composed intension to the lexical head carried by the
        grammar. The inverse residual measures how well that target
        reconstructs each observed role and conjunction. No chooser tape.
        """
        with torch.autocast(ports.device.type, enabled=False):
            left, right = ports.float().unbind(1)
            x = torch.stack((left, right, left * right, left), 1)
            mode = torch.arange(4, device=x.device) < 3
            mask = (mode == pair[:, None]) & live[:, None]
            x = x * mask[..., None, None]
            key = code.float().clamp(0, 1)
            basis = torch.stack((1 - key, key), 1)
            w = (basis[:, :, None] * layer.weight.float()).sum(1) * mask[..., None]
            y = target.float()
            pred = (w[..., None]*x).sum(1)
            fwd = (x * (y-pred)[:, None]).sum(-1) / x.square().sum((1,3))[:, None].clamp_min(1.e-6)
            inverse = w / w.square().sum(1, keepdim=True).clamp_min(1.e-6)
            remainder = x - inverse[..., None] * y[:, None]
            rev = (remainder * y[:, None]).sum(-1) / y.square().sum(-1)[:, None].clamp_min(1.e-6)
            # Invert the row pseudoinverse locally (a scaled reflection).
            rev = w.square().sum(1, keepdim=True)*rev - 2*w*(w*rev).sum(1,keepdim=True)
            update = (basis[:, :, None] * (fwd + rev).clamp(-1,1)[:, None]).sum(0)
            self.composers.add(layer.weight)
            self.reconstruct(layer.weight, update / live.sum().clamp_min(1))

    @staticmethod
    def _menu(network, bind):
        """Project fixed grammar flags once for the whole online page."""
        chooser = network.operation_layer
        flags = chooser._bind_rules if bind else chooser._pair_rewrite_rules
        flags = torch.nn.functional.pad(flags, (0, chooser.r_apply), value=not bind)
        return flags.new_zeros(len(network.critic.names)).scatter(0, chooser._rule_menu_columns, flags)

    @staticmethod
    def forest_charge(network, state, base, penalty, lookup=None):
        """Price edits at the learning boundary without changing raw execution failures.

        A unary edit or swap spends a turn without joining roots or publishing
        a mention. A bind gets that exemption only if it actually succeeded.
        Rejected operations already paid their charge in the pump.
        """
        charge = (state.cost - base).clamp_min(0.)
        if lookup is None:
            lookup = LocalTrainingStep._menu(network, False)
        spent = state.active & lookup[state.action.clamp_min(0)]
        return torch.where(spent, charge.clamp_min(penalty), charge)

    @staticmethod
    def binding_charge(network, state, base, penalty, lookup=None):
        """Price a successful reservation in the phase that issued it.

        Only a completed single root publishes the whole description.
        A partial reservation spends a turn like another unary edit.
        Failed reservations already paid, and lag-one mental error
        (at most one base cost) is not itself a failure.
        """
        if lookup is None:
            lookup = LocalTrainingStep._menu(network, True)
        kept = state.active & lookup[state.action.clamp_min(0)] & (state.cost < base + penalty)
        if getattr(network, 'cortex', None) is not None:
            frontier = state.state[..., network.cortex.frontier]
            closed = (frontier[..., 1] > 0) & (frontier.sum(-1) == 1)
        else:
            root, pending, pair = state.state[..., -3:].bool().unbind(-1)
            closed = root & ~pending & ~pair
        return kept.float() * (1 - 2 * closed.float()) * penalty

    @staticmethod
    def binding_price(charge, base, penalty):
        """A successful partial reservation spends a round, not a failure.

        Complete reservations are excluded from immediate credit and settle
        with the answer. Zero charge denotes no successful reservation.
        """
        return torch.where(charge.ne(0), base, base + penalty)

    def reservation_credit(self, critic, state, charge, base, penalty=None, answer=None):
        """Teach the local cost of a bind on its single operand.

        Most successful reservations occur inside a larger forest. The
        rollout return includes the remaining work of that forest, which
        is not a cost of the reservation itself. Also fit the same critic
        on the isolated operand (one root, no siblings or pending intake).
        Keep one actual successful witness per lane and no failed examples.
        """
        kept = charge.ne(0)
        at = (kept.long() + (charge < 0).long()).argmax(0)
        lane = torch.arange(len(at), device=at.device)
        self._teach_reservations(critic, state.state[at, lane], kept.any(0), base,
                                 penalty, answer, (charge < 0).any(0))

    def _teach_reservations(self, critic, example, kept, base, penalty=None, answer=None, closed=None):
        from IdentityCredit import settle_bind
        if getattr(critic, 'phase_width', 3):
            root = torch.ones_like(example[:, -3:-2])
            isolated = torch.cat((example[:, :-3], root, torch.zeros_like(example[:, -2:])), 1)
        else:
            from AttentionRF import Cortex
            isolated = example.clone()
            isolated[:, Cortex.frontier] = 0.
            isolated[:, Cortex.frontier.start + 1] = 1.
        if closed is not None:
            isolated = torch.where(closed[:, None], example, isolated)
        mtm = getattr(getattr(getattr(self, 'model', None), 'attention', None), 'mtm', None)
        error = example.new_zeros(len(kept)) if answer is None else answer
        if error.numel() != len(kept):
            error = error.view(len(kept), -1)[:, -1]
        settle_bind(self, critic, isolated, kept, error, cost=base,
                    rebate=penalty if penalty is not None else 2 * base + .001,
                    links=getattr(mtm, 'bind_links', None) if answer is not None else None)

    @torch.no_grad()
    def teach_summit(self, network, book, labels):
        """One labeled close per lane. Earlier packed turns only suppress action."""
        heads = network.downward
        bank = book.motor_sum
        width = network.width
        hidden = bank[:, :width]
        target, known, speak = labels
        batch = len(target)
        lanes = torch.arange(len(bank), device=bank.device) % batch
        last = book.pending.terminal(torch.ones(batch, device=bank.device)).bool()
        active = (bank[:, -1] > 0) & (~last | known[lanes])
        positive = last & speak[lanes]
        with torch.autocast(hidden.device.type, enabled=False):
            from LookNetwork import sigma_pi_read
            raw = sigma_pi_read(heads, hidden).view(len(hidden), heads.heads, -1)
            goal = heads.answer_target(raw, target[lanes].float(), positive)
            read = network.cortex.read
            n_rf = read.rf_indices.numel()
            gathered = bank[:, width:width + n_rf].reshape(len(bank), *read.rf_indices.shape)
            # Exact narrow receptive fields and the strongest observed
            # physical poles for the wide candidate, without a [B,T,V] tape.
            tail = bank[:, width + n_rf:-1]
            k = tail.size(1) // 2
            source = bank.new_zeros(len(bank), read.inputs).scatter(
                1, tail[:, :k].long(), tail[:, k:])
            heads.teach_points(hidden, goal, active,
                               self.answer, self.lr, cortex=network.cortex,
                               source=source, gathered=gathered)

    def attention(self, network, state, parts, *, answer=None, motor_labels=None, answer_active=None):
        if not getattr(network, 'sigma_pi_critic', False):
            raise ValueError('sigmaPiCostCritic=false is retired. Remove the setting to use the Sigma/Pi cost critic.')
        from Language import round_cost, illegal_operator_cost
        from util import TheXMLConfig
        from ViterbiCredit import OnlineCredit
        output_loss = answer
        if answer is not None:
            # This boundary receives unbounded path loss. Inner settlements
            # and discrete disputes already use normalized labels.
            from IdentityCredit import reservation_error
            answer = reservation_error(answer)
        if isinstance(state, OnlineCredit):
            if getattr(network, 'cortex', None) is not None:
                if state.motor_sum is not None and motor_labels is not None:
                    self.teach_summit(network, state, motor_labels)
                # Answer and operator proposals meet only in resolve().
                parts = parts[..., :2]
            weight = float(TheXMLConfig.get('architecture.inverseChainWeight', default=0.))
            ledger = getattr(getattr(self, 'model', None), 'valuation', None)
            if ledger is not None and ledger.active and ledger.inputs:
                if state.chain is not None:
                    state.chain.loss(self, weight)
                self._td = None
                return ledger.teach(self, network.critic)
            terminal = parts.float().sum(-1)
            # A supervised decision ends at the emitted answer. Reconstruction
            # still trains sensory connections locally, and supplies the
            # fallback terminal for observations with no requested answer.
            if getattr(network, 'cortex', None) is not None and output_loss is not None:
                loss = output_loss.detach().float()
                terminal = loss if answer_active is None else torch.where(answer_active, loss, terminal)
            if self._td is not None and self._td.reservations is not None:
                return state.close(self, network, terminal, weight, answer=answer)
            return state.close(self, network, terminal, weight)
        horizon = max(1, int(TheXMLConfig.get('architecture.attentionBudget', default=64)))
        max_step = min(1., max(0., round_cost() + illegal_operator_cost()))
        weight = float(TheXMLConfig.get('architecture.inverseChainWeight', default=0.))
        if state.concurrent is not None:
            max_step += (state.concurrent.size(-1) + 2) * round_cost()
        returns = state.returns(parts.float().sum(-1), horizon, max_step, inverse_weight=weight, learning=self)
        if network.critic.forest and state.concurrent is None:
            # Keep the executed action's charge local as well as in
            # the suffix return. No inference from future phase bits.
            returns = returns + self.forest_charge(network, state, round_cost(), illegal_operator_cost())
            if TheXMLConfig.get('architecture.bindTargetCritic', default=False):
                charge = self.binding_charge(network, state, round_cost(), illegal_operator_cost())
                self.reservation_credit(network.critic, state, charge, round_cost(), illegal_operator_cost(), answer)
                state = state._replace(action=state.action.masked_fill(charge < 0, -1))
                return self.cost_credit(network, state, returns,
                    bind_price=self.binding_price(charge, round_cost(), illegal_operator_cost()))
        return self.cost_credit(network, state, returns)

    @torch.no_grad()
    def publish_offline(self, session=None):
        updates = self.resolve()
        if isinstance(session, LocalLearningSession):
            session.stage_frames(updates)
        if updates and not torch.stack([v.isfinite().all() for v in updates.values()]).all():
            raise FloatingPointError('non-finite offline learning proposal')
        for p, value in updates.items():
            p.copy_(value)
        self.clear()

    def progress(self, network, changes):
        """Accumulate logit changes. The legacy progress parameters use nonlinear charts."""
        width = network.progress_menu.size(1)
        self.progress_widths[network.progress_menu] = (width, False)
        self.progress_widths[network.progress_idle] = (width, True)
        self.q(network.progress_menu, changes[:-1, :3].T)
        self.q(network.progress_idle, torch.nn.functional.pad(changes[-1, 3:, None], (1, 1)))

    def resolve(self):
        # Orthogonalize opposing components per output row, protecting
        # reconstruction first. Each parameter is published exactly once.
        updates = {}
        for p, proposals in self.changes.items():
            combined = None
            for objective in ('R', 'A', 'E', 'Q'):
                change = proposals.get(objective)
                if change is None:
                    continue
                if combined is None:
                    combined = change
                else:
                    a, b = (v.reshape(v.size(0) if v.ndim > 1 else 1, -1)
                            for v in (combined, change))
                    scale = (a*b).sum(1, keepdim=True).clamp_max(0) / a.square().sum(1, keepdim=True).clamp_min(1.e-20)
                    combined = (a + b - scale*a).reshape_as(p)
            step = self.lr * combined
            if p in self.composers:
                weights = (p.float() + step).clamp(0, 1)
                binary = weights[:, :3]
                binary = binary / binary.sum(1, keepdim=True).clamp_min(1.)
                updates[p] = torch.cat((binary, weights[:, 3:]), 1).to(p)
            elif p in self.simplex:
                from SigmaPiOperator import column_simplex
                weights = (p.float() + step).reshape(-1, p.shape[-1])
                updates[p] = column_simplex(weights)[0].view_as(p).to(p)
            elif p in self.progress_widths:
                from AttentionNetwork import advance_progress
                updates[p] = advance_progress(p, step, *self.progress_widths[p])
            else:
                updates[p] = (p + step).to(p)
        for p, change in self.stats.items():
            updates[p] = p + change
        return updates


def _nonnegative(t):
    return t.clamp_min(0)


def _unit_interval(t):
    return t.clamp(0., 1.)


def pi_updates(field, chart, required, logs, seat):
    """One captured candidate reduction, including the mandatory factor mask."""
    count = len(required)
    live = (seat >= 0) & (seat < count)
    err = field.new_zeros(count, logs.flatten(1).size(1)).index_add(
        0, seat.clamp(0, count-1), (logs.flatten(1)*live[:, None]).to(field))
    missing = (field.flatten(0, -2) <= 0).float()
    with torch.autocast(missing.device.type, enabled=False):
        complete = required @ missing.T == 0
    # Dynamic Dynamo lifts delta.__defaults__[0] as a float64 input.
    # Inline its fp32 arithmetic literal at the compiled call boundary.
    return delta(chart, (err * complete).T, eps=1.e-6)


def sigma_updates(inputs, valid, error, live, seat, count, paired):
    """Pure local reduction. Publication remains behind the packet barrier."""
    x = inputs.float().flatten(1, -2) * valid[:, None, None]
    y = error.float().flatten(1) * live[:, None]
    # Reversing polarity permutes the example axis. Share the source
    # norms but count nonzero target/source intersections independently.
    samples = x.flatten(1)
    seen = samples.ne(0).any(0)
    energy = 1.e-6 + samples.square().sum(0)
    changes = []
    for against in range(2 if paired else 1):
        target = y if not against else y.unflatten(1, (-1, 2)).flip(-1).flatten(1)
        active = seen & target.ne(0).any(0)
        scaled = target * (active.float() / energy)
        # Accumulate on the small example axis before expanding to columns.
        block = scaled.new_zeros(count, scaled.size(1))
        block.index_add_(0, seat.clamp(0, count-1), scaled)
        with torch.autocast(block.device.type, enabled=False):
            change = (block @ samples.T).float() / active.sum().clamp_min(1)
        changes.append(change)
    return tuple(changes)


class SummitRehearsal:
    """Local answer credit from a stationary replay. No labels enter the pump."""

    def __init__(self, model, episodes):
        from itertools import accumulate
        self.model = model
        self.heads = model.attention.network.downward
        self.offsets = list(accumulate(map(len, episodes), initial=0))
        self.samples = []

    def begin(self):
        self.observations = []
        self.heads.rehearsal = self.observations

    def end(self):
        self.heads.rehearsal = None

    def observe(self, batch, turn):
        from What import What
        chosen = [(i, self.offsets[j] + turn) for i, (j, turns) in enumerate(batch)
                  if 'target' in turns[turn]]
        if not chosen or not self.observations:
            return
        goal, known, speak = self.model._summit_labels([What.supervised(row) for _, row in chosen])
        features = torch.stack(self.observations)[:, [i for i, _ in chosen]]
        hidden = features.flatten(0, 1).float()
        self.samples.append((hidden, goal.repeat(len(features), 1),
                             known.repeat(len(features)), speak.repeat(len(features))))

    def publish(self):
        if not self.samples:
            return 0.0
        hidden, goal, known, speak = (torch.cat(xs) for xs in zip(*self.samples))
        heads = self.heads
        sigma = heads.stages[0].sigma
        raw = sigma.project(hidden).view(len(hidden), heads.heads, -1)
        desired = heads.answer_target(raw, goal, speak).flatten(1)
        if not known.any():
            return 0.0
        step = LocalTrainingStep(self.model._inverse_session.lr)
        sigma.settle(hidden[known], desired[known], step.answer, step.lr)
        # Only the pass-level stopping decision needs a host scalar.
        changes = []
        for parameter, value in step.resolve().items():
            changes.append((value - parameter).abs().amax())
            parameter.copy_(value)
        return torch.stack(changes).amax().item() if changes else 0.0


class ConditioningTrace:
    """Discounted eligibility of the unified head, local to each lane."""

    def __init__(self, heads, batch, gamma):
        if not .5 <= gamma <= .85:
            raise ValueError('conditioning discount must be in [0.5, 0.85]')
        self.gamma = gamma
        stage = heads.stages[0]
        like = stage.pi.candidate_weight
        self.z = like.new_zeros(batch, stage.pi.inputs)
        self.direction = like.new_zeros(batch, heads.heads, heads.dim + 1)
        self.mass = like.new_zeros(batch)

    @torch.no_grad()
    def reset(self, ended):
        mask = torch.as_tensor(ended, device=self.z.device, dtype=torch.bool)
        self.z.masked_fill_(mask[:, None], 0.)
        self.direction.masked_fill_(mask[:, None, None], 0.)
        self.mass.masked_fill_(mask, 0.)

    @torch.no_grad()
    def observe(self, heads, source, code, head, pressure, writing):
        amount = pressure * writing
        self.mass.mul_(self.gamma).add_(amount)
        self.z.mul_(self.gamma).add_(source * amount[:, None])
        target = heads.point_target(code.float())
        target = torch.cat((target, torch.zeros_like(amount[:, None])), 1)
        self.direction.mul_(self.gamma).scatter_add_(
            1, head[:, None, None].expand(-1, 1, target.size(1)), (amount[:, None] * target)[:, None])


class DelayEligibilityTrace:
    """Discounted local eligibility trace through ``perceptDelay``.

    Maintains a static-shape trace buffer ``z_t = gamma * z_{t-1} + local_grad``
    matching delayed weights (MLX-safe, zero dynamic allocation) and produces
    purely local updates ``lr * error_t * z_t`` without BPTT.
    """

    def __init__(self, weight_shape, batch, gamma=0.7, *, device=None, dtype=torch.float32):
        gamma = float(gamma)
        if not 0.5 <= gamma <= 0.85:
            raise ValueError('delay eligibility discount must be in [0.5, 0.85]')
        self.gamma = gamma
        self.z = torch.zeros((batch, *tuple(weight_shape)), device=device, dtype=dtype)

    @torch.no_grad()
    def reset(self, ended):
        mask = torch.as_tensor(ended, device=self.z.device, dtype=torch.bool)
        if mask.any():
            view = mask.view(-1, *([1] * (self.z.ndim - 1)))
            self.z.masked_fill_(view, 0.)

    @torch.no_grad()
    def observe(self, local_grad, mask=None):
        grad = local_grad.detach().to(device=self.z.device, dtype=self.z.dtype)
        if mask is not None:
            active = torch.as_tensor(mask, device=self.z.device, dtype=self.z.dtype)
            view = active.view(-1, *([1] * (grad.ndim - 1)))
            grad = grad * view
        self.z.mul_(self.gamma).add_(grad)
        return self.z

    @torch.no_grad()
    def delta(self, error, lr=1.0, *, reduce='mean'):
        err = torch.as_tensor(error, device=self.z.device, dtype=self.z.dtype).detach()
        if err.ndim == 0:
            err = err.expand(self.z.size(0))
        view = err.view(-1, *([1] * (self.z.ndim - 1)))
        update = float(lr) * view * self.z
        if reduce == 'none':
            return update
        if reduce == 'sum':
            return update.sum(0)
        return update.mean(0)


@torch.no_grad()
def associate_ucs(owner, valence, updates, packed=None, judged=None):
    """Predict the bodily observation on the existing order-zero inputs.

    The unit delay supplies the preceding cue. Its winning sensory reader
    learns the two UCS columns from this encounter, including their absence.
    Never rewrite a percept column or a truth pole to fit a reward.
    """
    from Proprioception import ucs, ucs_seats
    sigma = owner.order_zero
    current = owner._percept_delay_current
    previous = owner._percept_delay_previous
    param = getattr(sigma, 'candidate_weight', None)
    if current is None or previous is None or param is None or not param.numel():
        return
    if packed is None:
        frames, priors = (page.transpose(0, 1)[:, None] for page in (current, previous))
        completed = None
    else:
        frames, priors, completed = packed
    if valence.shape != frames.shape[:2]:
        raise ValueError("UCS observations must match the per-turn delay frames")
    weights = updates.get(param, param).detach()
    start = owner.proprioceptive_input(ucs_seats().start)
    links = weights[:, start:start + 2]
    sensory = weights[:, :len(current)]
    frozen = owner._frozen_rows()
    free = torch.tensor([sigma.candidate_start + i not in frozen for i in range(len(weights))],
                        device=weights.device)
    def response(percepts):
        drive = percepts[..., 0].to(weights) @ sensory.T
        peak, at = drive.masked_fill(~free, 0.).max(-1)
        rows = torch.arange(len(weights), device=weights.device)
        return (rows == at[..., None]).to(weights) * (peak > 0)[..., None]

    now, prior = response(frames), response(priors)
    poles = ucs(valence.to(weights))
    # Only the two UCS columns change. Read the sensory winners once, then
    # let each completed turn see the links learned on earlier turns.
    for slot in range(frames.size(1)):
        delayed = prior[:, slot].any(1, keepdim=True)
        selected = torch.where(delayed, prior[:, slot], now[:, slot])
        if completed is not None:
            selected = selected * (completed > slot)[:, None]
        target = torch.maximum(poles[:, slot], .8 * (now[:, slot] @ links))
        observed = torch.where(delayed, target, poles[:, slot])
        if judged is not None:
            # A conditioned stimulus can still transfer predicted affect.
            selected = selected * (judged[:, slot, None] | (delayed & target.any(1, keepdim=True)))
        count = selected.sum(0)[:, None]
        desired = (selected.T @ observed.to(weights)) / count.clamp_min(1.)
        links = torch.where(count > 0, links.lerp(desired, .25), links)
    proposal = weights.clone()
    proposal[:, start:start + 2] = links
    updates[param] = proposal


class LocalLearningSession(LocalTrainingStep):
    """Optimizer-free owner of the proposals for a training brick."""
    cut_upstream = True
    recording = False

    def __init__(self, model, lr):
        self.param_groups = [dict(params=[], lr=lr)]
        self.state = {}
        super().__init__(lr)
        self.model = model
        self.only = None
        self.active = False
        model.requires_grad_(False)
        self.predictors, self.pools = {}, {}
        self._o0_active_cols = None
        self.bind(model)

    def begin_conditioning(self, gamma, batch=1, *, explore=True):
        network = self.model.attention.network
        if not self.model.no_backprop or not network.sigma_pi_critic:
            raise ValueError('conditioning requires local learning and the Sigma/Pi cost critic')
        self.conditioning = ConditioningTrace(network.downward, batch, gamma)
        network.downward.exploring = bool(explore)

    @torch.no_grad()
    def reinforce_outcome(self, poles, expected, judged):
        """Settle the issued stroke even when the animal resets before another cue."""
        from ViterbiCredit import OnlineCredit
        cost = OnlineCredit.bodily_cost(poles)
        self.reinforce((-cost - expected) * judged)

    @torch.no_grad()
    def reinforce(self, error):
        """Reward the emitted point through its ordinary Sigma/Pi synapses."""
        heads = self.model.attention.network.downward
        trace = self.conditioning
        error = torch.as_tensor(error, device=trace.z.device, dtype=trace.z.dtype).expand(len(trace.z))
        self.clear()
        mass = trace.mass.clamp_min(1.e-6)
        heads.teach_points(trace.z / mass[:, None], trace.direction / mass[:, None, None],
                           trace.mass > 0, self.q, self.lr, reward=error * trace.mass.clamp_max(1.))
        self.commit()

    def bind(self, model):
        """Include late-built readers when the batch's answer heads are materialized."""
        critic = getattr(getattr(getattr(model, 'attention', None), 'network', None), 'critic', None)
        store = getattr(model, 'ltm', None)
        if store is None:
            store = getattr(getattr(model, 'symbolSpace', None), 'ltm_store', None)
        if critic is not None and store is not None:
            from IdentityCredit import configure
            configure(store, critic, self)
        self.predictor_columns = {}
        for module in model.modules():
            if type(module).__name__ == "Sigma4" and module.normalized:
                self.predictor_columns[module.weight] = True
            if type(module).__name__ in {
                'MLPTransformChooser', 'ReferenceClose', 'Composer',
                'FieldReadout', 'ActivationPredictor', 'MotorNetwork', 'LookNetwork', 'OutputSpace'
            }:
                object.__setattr__(module, '_local_session', self)
            if type(module).__name__ in {'SparseSigma4', 'SparsePi4', 'OrderFieldPi'}:
                module._inverse_local = True
                module._factor_learning = True
        self._bind_frames(model)

    @torch.no_grad()
    def _bind_frames(self, model):
        from SigmaPi4 import Sigma4, Pi4
        from SigmaPiOperator import initialize_frame
        from SparseGraph import initialize_pool
        for layer in model.modules():
            if isinstance(layer, Sigma4) or (isinstance(layer, Pi4) and layer.free):
                layer._factor_learning = True
                p = layer.weight if isinstance(layer, Sigma4) else layer.raw
                if p not in self.predictors:
                    source = layer.coefficients() if p in self.predictor_columns else (p if p.ndim == 2 else p[0].T)
                    initialize_frame(layer, source)
                    self.predictors[p] = layer
            elif (getattr(layer, '_factor_learning', False) and
                  getattr(layer, 'n_candidates', 0) and hasattr(layer, 'full_start')):
                if layer.candidate_weight not in self.pools:
                    initialize_pool(layer)
                    self.pools[layer.candidate_weight] = layer

    @torch.no_grad()
    def stage_frames(self, updates):
        from SigmaPiOperator import advance_frame, frame_of, stage_frame, materialize
        from SparseGraph import stage_pool
        for p, layer in self.predictors.items():
            if p not in updates:
                continue
            delta = updates[p].float() - p.float()
            triple = advance_frame(frame_of(layer), delta if p.ndim == 2 else delta[0].T)
            w = materialize(triple)
            if p in self.predictor_columns:
                scale = w.abs().sum(0).amax().clamp_min(1.)
                triple = triple[0], triple[1] / scale, triple[2]
                w = materialize(triple)
            stage_frame(layer, triple, updates)
            updates[p] = (w if p.ndim == 2 else w.T[None]).to(p)
        for p, layer in self.pools.items():
            if layer._local_s not in updates and (p in updates or
                    getattr(layer, 'candidate_against', None) in updates):
                stage_pool(layer, updates)

    def clear(self):
        super().clear()
        self.packed_ucs = None
        self.numeric = None
        self.lr = self.param_groups[0]['lr']
        self.constraints = {}
        self.required = {}
        self.strokes = None
        self.stroke_count = 0
        self.placement = None
        self._o0_active_cols = None

    def add_param_group(self, group):
        self.bind(self.model)
        for p in group['params']:
            p.requires_grad_(False)

    def zero_grad(self, **kwargs):
        # Compatibility with calibration and Teacher. Clearing observations
        # here would discard the first sentence in a packed training brick.
        pass

    def state_dict(self):
        return {'local_learning': 1, 'lr': self.lr}

    def load_state_dict(self, state):
        if state.get('local_learning') == 1:
            self.param_groups[0]['lr'] = self.lr = state['lr']
        else:
            from util import TheMessage
            TheMessage('noBackprop: ignoring legacy optimizer state, retaining model weights')

    @property
    def receipts(self):
        return self if self.only is None else None

    @torch.no_grad()
    def closed_targets(self, recovered, scale):
        """One final graph inversion for all closed pages, with no live delay.

        Use the same Sigma and log-Pi receipts as ordinary local reconstruction.
        Neither the opening input nor the next sentence is a decoder input.
        """
        import Salience
        owner = self.model._concept_owner()
        field = recovered.transpose(0, 1).unsqueeze(2)
        class Targets:
            def append(_, receipt):
                space, order, (rows, error, ids, inputs, cols, logs, saved, pools) = receipt
                gain = scale[None, :, None, None]
                self.append((space, order, (rows, error * gain, ids, inputs, cols,
                                            logs * gain, saved, pools)))
        Salience.descend_orders(owner, field, charted=True, percept_field=None,
                       previous=torch.zeros_like(field[:, :, 0]),
                       learning=Targets(), compact_learning=True)

    def _positive(self, p, change):
        self.reconstruct(p, change)
        self.constraints[p] = _nonnegative

    @torch.no_grad()
    def append(self, receipt):
        """Reduce a matched descent immediately. Retain no per-pump tensors."""
        from Layers import signed_lanes, membership_log
        owner, order, args = receipt
        store = owner._concept_allocator.layer(0)
        if order == 0:
            ids, obs, decoded, held, down = args
            sigma = owner.order_zero
            if not len(decoded) or not hasattr(sigma, 'full_start'):
                return
            valid = ids >= 0
            if decoded is not ids:
                index = decoded.argsort()
                loc = index[torch.searchsorted(decoded[index], ids.contiguous()).clamp_max(len(index)-1)]
                valid = valid & (decoded[loc] == ids)
                held = held[loc]
            diff = signed_lanes(held) - obs
            inputs = torch.where(valid[:, None, None, None] & obs.ne(0).any(-1, keepdim=True), diff, 0.)
            rows = sigma.candidate_indices() + sigma.full_start
            error = down.index_select(0, rows)
            seen = obs[..., 0]
            param = getattr(sigma, 'candidate_weight', None)
            if param is not None and param.numel():
                n_cols = param.shape[1]
                mask = self._o0_active_cols
                if mask is None or mask.shape[0] != n_cols or mask.device != param.device:
                    mask = torch.zeros(n_cols, dtype=torch.float32, device=param.device)
                    self._o0_active_cols = mask
                seen_any = (seen > 0).flatten(1).any(1).to(mask.device)
                in_bounds = ((ids >= 0) & (ids < n_cols)).to(mask.device)
                active_ids = ids.clamp(0, n_cols - 1).to(mask.device)
                mask.index_put_((active_ids,), (seen_any & in_bounds).to(mask.dtype), accumulate=True)
            corr = (membership_log(seen) * inputs[..., 0] * (seen > 0)).flatten(1).mean(1)
            for name in ('pi', 'value_pi'):
                bank = getattr(owner.basic_percepts, name, None)
                if bank is None:
                    continue
                w = bank.raw_values
                at = ids.clamp(0, len(w)-1)
                change = (w[at] * bank.mask[at]) * (corr * (ids < len(w)))[:, None]
                self.accumulator(w, 'R').index_add_(0, at, change.float())
                self.constraints[w] = _nonnegative
        else:
            rows, error, ids, inputs, cols, logs, _, pools = args
            sigma = store.orders[store._order_of_sigma.index(order)]
            if isinstance(inputs, tuple):
                main, delay = inputs
                inputs = torch.cat((main, delay.expand(-1, -1, main.size(2), -1)))
            offset = 0
            for pi, field in zip((layer for layer in store.field_pi if layer.nOutput), pools):
                if field is not None and pi.n_candidates:
                    w = pi.candidate_weight
                    seat = cols - offset - pi.full_start
                    if isinstance(field, tuple):
                        field, chart = field
                    else:
                        chart = membership_log(field)
                    if pi not in self.required:
                        self.required[pi] = (pi.receptive_weights() >= 1).float()
                    kernel = (getattr(self.model, '_compiled_sentence_regions', None) or {}).get(
                        'pi_updates', pi_updates)
                    self._positive(w, kernel(field.to(w), chart, self.required[pi], logs, seat))
                offset += pi.nOutput
        if not getattr(sigma, 'n_candidates', 0):
            return
        seat = rows - sigma.full_start
        live = (seat >= 0) & (seat < sigma.n_candidates)
        valid = (ids >= 0) & (ids < sigma.nInput)
        if hasattr(sigma, 'source_range'):
            lo, hi = sigma.source_range
            valid &= ((ids >= lo) & (ids < hi)) | (ids >= sigma._bias_column)
        kernel = (getattr(self.model, '_compiled_sentence_regions', None) or {}).get(
            'sigma_updates', sigma_updates)
        changes = kernel(inputs, valid, error, live, seat, sigma.n_candidates,
                         sigma.candidate_against is not None)
        at = ids.clamp(0, sigma.nInput-1)
        for w, change in zip((sigma.candidate_weight, sigma.candidate_against), changes):
            self.accumulator(w, 'R').index_add_(1, at, change)
            self.constraints[w] = _nonnegative

    def coordinates(self, basic, bank, field, residual, active):
        """Match locations to the very same attended events that supplied the content."""
        from BasicPercepts import where_of, when_of, state_of, has_state
        if field.index is None or field.events is None:
            return
        index = field.index.clamp_min(0)
        table = getattr(field, 'selected_table', None)
        if table is None:
            table = bank.table.gather(1, index[..., None].expand(-1, -1, bank.table.size(-1)))
        ids = bank.row_ids.clamp(0, len(basic.where_entries)-1)
        live = active[:, None] & (field.index >= 0)
        observed = field.events[..., 0] * live
        weight = observed * residual[..., None].clamp(-1, 1)
        counts = observed.flatten(1).sum(1, keepdim=True).clamp_min(1)
        located = (basic.place_mask[ids] & (bank.row_ids >= 0))[:, None]
        scale = located / counts
        weight = weight.flatten(1).float()
        for name, read in (('where', where_of), ('when', when_of), ('state', state_of)):
            p = getattr(basic, name+'_entries', None)
            if p is None or (name == 'state' and not has_state(table, bank.width)):
                continue
            values = read(table, bank.width).transpose(-1, -2).flatten(-2)
            with torch.autocast(weight.device.type, enabled=False):
                change = weight @ values.flatten(0, 1).float()
            self.accumulator(p, 'R').index_add_(0, ids, change.float() * scale.float())
            self.constraints[p] = _unit_interval

    def record_stroke(self, motor, encoded, code, feedback, query, displacement):
        """Bound temporary space to 16 rounds and use the actual forward read."""
        if self.only is not None:
            return
        # The scan journal belongs to the motor learner, not to cognition.
        # Only record field addresses that its fixed fan-in can ever read.
        # Preserve the grouped reduction and the exact query from this tick.
        sparse = getattr(motor, 'sparse', None)
        fields = encoded.fields if sparse is None else sparse.field_input(encoded.fields)
        code = code[:, :query.size(1)] if code.size(1) > query.size(1) else code
        columns = (fields, encoded.proprio, code, feedback, query, displacement)
        widths = tuple(t.size(1) for t in columns)
        layout = (motor, len(query), widths)
        if self.strokes is None or self.stroke_layout != layout:
            self.flush_strokes()
            self.stroke_layout = layout
            self.strokes = query.new_empty(16, len(query), sum(widths), dtype=torch.float32)
        if torch.is_tensor(self.stroke_count):
            self.strokes.index_copy_(0, self.stroke_count, torch.cat(columns, dim=1)[None].float())
            self.stroke_count.add_(1)
            return
        torch.cat(columns, dim=1, out=self.strokes[self.stroke_count])
        self.stroke_count += 1
        if self.stroke_count == len(self.strokes):
            self.flush_strokes()

    def flush_strokes(self):
        from types import SimpleNamespace
        rounds = self.stroke_count
        if not rounds:
            return
        motor, _, widths = self.stroke_layout
        packed = self.strokes[:rounds].flatten(0, 1)
        fields, proprio, code, feedback, query, displacement = packed.split(widths, dim=1)
        encoded = SimpleNamespace(fields=fields, proprio=proprio)
        # stroke_target reduces the batch by mean. Restore the original
        # sum of per-round means, including silent lanes in each divisor.
        stroke_target(motor, encoded, code, feedback,
                      lambda p, d: self.answer(p, d * rounds),
                      prediction=(query, displacement))
        self.stroke_count = 0

    @torch.no_grad()
    def _presentation(self, x, err):
        """``[outputs, inputs]`` correction of a linear map for one batch."""
        # Sequential normalized delta within a small presentation. The
        # correction remains private until commit. This avoids cancellation
        # between similar exposures when the row weights are large.
        proposal = torch.zeros(err.size(-1), x.size(-1), device=x.device)
        # Balance the feature chart so that low-amplitude witnesses
        # receive as much credit as frequently occupied columns.
        scale = x.abs().amax(0).float().clamp_min(1.e-5)
        chart = x.float() / scale
        for i in range(len(x)):
            with torch.autocast(proposal.device.type, enabled=False):
                residual = err[i].float() - self.lr * (proposal @ x[i].float())
            proposal = proposal + residual[:, None] * chart[i] / (chart[i].square().sum() + 1.e-12) / scale
        return proposal

    @torch.no_grad()
    def _linear_target(self, layer, x, y, target, mask):
        """The same correction for an output head that is a plain linear map
        of its whole input (``OutputSpace.forwardLinear``)."""
        err = target.reshape_as(y).to(y) - y
        if mask is not None:
            err = err * mask.reshape(-1, 1)
        self.answer(layer.W, self._presentation(x, err).T)

    @torch.no_grad()
    def numeric_target(self, target, mask=None, *, input_credit=True):
        if self.numeric is None:
            return
        layer, x, y = self.numeric
        if not hasattr(layer, 'anonymous'):
            return self._linear_target(layer, x, y, target, mask)
        err = target.reshape_as(y).to(y) - y
        if mask is not None:
            err = err * mask.reshape(-1, 1)
        linear = layer.linear
        tail = x.size(1) > (layer.capacity if linear else layer.in_features)
        weight = layer.weights(tail)
        with torch.autocast(err.device.type, enabled=False):
            dx = err.float() @ weight.float()
        owner = self.model._concept_owner()
        # A linear readout shares the answer's error with the orders above
        # zero (:meth:`numeric_orders`). Each of the two would correct all of
        # it, and both together twice: each takes half.
        shared = (linear and input_credit and getattr(self.model, '_numeric_field', None) is not None
                  and len(owner._concept_allocator.layer(0).orders) > 0)
        proposal = self._presentation(x, err)
        if linear:
            # One weight for each concept, kept on its first lane.
            proposal = torch.stack((proposal, torch.zeros_like(proposal)), -1).flatten(1)
        self.answer(layer.weight, proposal[:, :layer.in_features])
        if proposal.size(1) > layer.in_features:
            self.answer(layer.anonymous, proposal[:, layer.in_features:])
        # The intercept learns the null reading separately. On active
        # features a shared offset would move every absent coordinate.
        absent = ~x.ne(0).any(1)
        self.answer(layer.bias, (err * absent[:, None]).sum(0) / absent.sum().clamp_min(1))
        if not input_credit:
            return dx
        field = getattr(owner, '_percept_field', None)
        sigma = getattr(owner, 'order_zero', None)
        if field is not None and hasattr(sigma, 'full_start'):
            # A field read with an image names its rows by its keys alone.
            ids = field.row_tensor
            if ids is None:
                ids = torch.tensor([key[1] for key in field.keys], dtype=torch.long, device=field.values.device)
            source = field.values[..., 0].amax(2).T.float()
            a = sigma.full_start
            n = sigma.n_candidates
            scale = weight.square().sum().clamp_min(1)
            if linear:
                signed = dx[:, a:a+n] / scale
            else:
                # The native field decodes a signed row into two exclusive
                # lanes. Pull the local residual through its witnessed pole.
                read = x.reshape(len(x), -1, 2)[:, a:a+n]
                mismatch = dx.reshape(len(x), -1, 2)[:, a:a+n] / scale
                signed = (mismatch * read.gt(0)).diff(dim=-1).squeeze(-1).neg()
            raw = delta(source, signed) * .01
            for w, direction in ((sigma.candidate_weight, 1), (sigma.candidate_against, -1)):
                if w is not None:
                    self.answer(w, torch.zeros_like(w).index_add(1, ids, raw.to(w) * direction))
                    self.constraints[w] = lambda t: t.clamp_min(0)
        if shared:
            self.numeric_orders(owner, x, dx / weight.square().sum().clamp_min(1))
        return dx

    @torch.no_grad()
    def numeric_orders(self, owner, x, wanted):
        """Pull the answer's residual through each order above zero.

        A linear readout cannot make a product of its concepts. Each full
        seat of a higher order learns, as an order-zero seat does, from the
        columns it read (the products of the order below) at the reading the
        output pooled: for where its value should rise, against where fall.
        """
        store = owner._concept_allocator.layer(0)
        for sigma, cols, values in owner.__dict__.get('_numeric_reads', ()):
            if not getattr(sigma, 'n_candidates', 0) or not hasattr(sigma, 'full_start'):
                continue
            first = store.order_start(sigma.candidate_order) + sigma.full_start
            if first + sigma.n_candidates > wanted.size(1):
                continue
            signed = wanted[:, first:first + sigma.n_candidates]
            source = (values[..., 0] - values[..., 1]).amax(2).T.float()
            raw = delta(source, signed) * .01
            at = cols.clamp(0, sigma.nInput - 1)
            for w, direction in ((sigma.candidate_weight, 1), (sigma.candidate_against, -1)):
                if w is not None:
                    self.answer(w, torch.zeros_like(w).index_add(1, at, raw.to(w) * direction))
                    self.constraints[w] = _nonnegative

    def _separate_lexical_reads(self, owner, updates):
        """Contrast a nominated whole with the nominated runs it contains.

        The first Pi deliberately lights both rows. The candidate-bank
        inverse has no error on either established edge, so it never
        adjusts their relative gains. Rehearse the admitted part/whole
        comparisons locally at commit, preserving the random start and
        leaving unrelated edges (including unit delay) alone.
        """
        basic = getattr(owner, 'basic_percepts', None)
        sigma = getattr(owner, 'order_zero', None)
        if basic is None or not getattr(basic, 'words', None) or sigma is None:
            return
        identity = basic._identity()
        if identity is None:
            return
        brought = owner._concept_allocator.brought
        revision = (id(basic), basic.revision, identity.revision, len(brought), len(basic.words))
        if getattr(self, '_lexical_revision', None) != revision:
            names = {basic.form_of(r): r for r in basic.words.values() if r in brought}
            pairs = [(brought[r], r, brought[names[part]], names[part])
                     for text, r in names.items() if isinstance(text, bytes)
                     for part in identity.inside.get(text, ()) if part in names and part != text]
            self._lexical_pairs = (torch.tensor(pairs, device=sigma.value.device).T if pairs else None)
            self._lexical_revision = revision
        if self._lexical_pairs is None:
            return
        whole, w, part, p = self._lexical_pairs
        table = sigma.owner_table()
        # An input can be retired or its place reused between commits.
        present = (table[whole, 0] == w) & (table[part, 0] == p)
        # Four-route Sigma reads its own paired table. Keep its two
        # like-pole routes aligned with the scalar representation.
        routes = getattr(sigma, 'four_routes', None)
        value = updates.get(sigma.value, sigma.value)
        own = value.view(sigma.nOutput, sigma.K)[:, 0]
        if routes is not None:
            matrix = updates.get(routes, routes)
            own = matrix[::sigma.K, 0, 0] - matrix[::sigma.K, 0, 1]
        rivals = torch.zeros_like(own).scatter_reduce(
            0, whole, torch.where(present, own[part], 0.), 'amax')
        # A violated comparison borrows its competitor's drive. Stop as
        # soon as the whole wins. No target gain or sign is stipulated.
        correction = torch.where((own > 0) & (own <= rivals), rivals, 0.)
        result = value.clone()
        result.view(sigma.nOutput, sigma.K)[:, 0].add_(correction)
        updates[sigma.value] = result
        if routes is not None:
            matched = matrix.clone()
            matched[::sigma.K].diagonal(dim1=-2, dim2=-1).add_(correction[:, None])
            updates[routes] = matched

    @torch.no_grad()
    def _skew_order_zero_candidates(self, owner, updates, eps: float = 1.0):
        """Column-only power-skew + linear unity row cap on observed order-0 Sigma columns.

        Symmetry breaking applies to Sigma (equivalence classes, columns only)
        and never to Pi (conjunctions / many-to-many part-whole). Lifts active
        column mass toward 1.0 while amplifying the leading row on each column
        without forcing Sigma rows to collapse to 1-hot or introducing host
        synchronization.
        """
        mask = self._o0_active_cols
        self._o0_active_cols = None
        sigma = getattr(owner, 'order_zero', None)
        param = None if sigma is None else getattr(sigma, 'candidate_weight', None)
        if mask is None or param is None or not param.numel():
            return
        w = updates.get(param, param).detach().float().clamp_min(0.)
        active = mask[:w.shape[1]] > 0
        col_sum = w.sum(dim=0, keepdim=True)
        share = w / col_sum.clamp_min(1e-12)
        skewed = share.pow(1.0 + eps)
        skewed = skewed / skewed.sum(dim=0, keepdim=True).clamp_min(1e-12)
        target_mass = col_sum + eps * (1.0 - col_sum).clamp_min(0.)
        updated = torch.where(active[None, :], skewed * target_mass, w)
        updated = updated / updated.sum(dim=1, keepdim=True).clamp_min(1.0)
        updates[param] = updated.to(param.dtype)

    @torch.no_grad()
    def _pair_order_zero_candidates(self, owner, updates):
        """What one reading held of a word and of a thing together
        (``IntuitionField.associate_opening``, the joint reading) teaches
        the order-zero candidates in this step's proposal, after the
        columns' own competition. A batch with no such reading (any batch
        of text alone) holds no pair and does nothing here."""
        pairs = getattr(self.model, '_paired_openings', None)
        if not pairs or getattr(owner, '_online_learning_frozen', False):
            return
        from IntuitionField import learn_pairs
        learn_pairs(owner, pairs, updates)
        self.model._paired_openings = []

    @torch.no_grad()
    def commit(self, packet=None, loss=None):
        self.flush_strokes()
        self.strokes = None
        self.required.clear()
        self.simplex.update(self.predictor_columns)
        updates = self.resolve()
        for parameter, constrain in self.constraints.items():
            if parameter in updates:
                updates[parameter] = constrain(updates[parameter])
        # A session over a lone stack has no conceptual graph to adopt.
        graph = hasattr(self.model, '_concept_owner')
        owner = self.model._concept_owner() if graph else None
        if self.only is not None:
            updates = {p: v for p, v in updates.items() if p is self.only}
        elif graph:
            self._separate_lexical_reads(owner, updates)
            self._skew_order_zero_candidates(owner, updates)
            self._pair_order_zero_candidates(owner, updates)
            valence = getattr(self.model, '_turn_valence', None)
            if (valence is not None and owner.percept_delay and owner.proprioceptive_rows
                    and not getattr(owner, '_online_learning_frozen', False)):
                ledger = getattr(self.model, 'valuation', None)
                if ledger is not None and ledger.active and ledger.inputs:
                    judged = valence.new_tensor([
                        [row is not None and row[1] is not None for row in lane]
                        + [False]*(valence.size(1)-len(lane)) for lane in ledger.inputs], dtype=torch.bool)
                    associate_ucs(owner, valence, updates, self.packed_ucs, judged)
                else:
                    associate_ucs(owner, valence, updates, self.packed_ucs)
                self.packed_ucs = None
            if self.placement is not None:
                self.placement.stage(updates)
                self.placement = None
            from SparseGraph import adopt
            store = owner._concept_allocator.layer(0)
            for sigma in (owner.order_zero, *store.orders):
                if not hasattr(sigma, 'rf_live') or not hasattr(sigma, '_graph_matrix'):
                    continue
                banks = [sigma._graph_matrix]
                pi = store.field_pi[sigma.candidate_order]
                if hasattr(pi, 'rf_live'):
                    banks.append(pi._graph_matrix)
                adopt(banks, self.model.candidate_shrink, updates=updates)
        # The existing packet certifies empty promoted banks for the
        # next weight version. Never read a device predicate in a round.
        empty_banks = []
        if packet is not None and packet.device is not None and self.only is None and graph:
            for layer in store.field_pi:
                weights = getattr(layer, 'rf_weights', None)
                if weights in updates:
                    packet.report_bit((updates[weights] == 0).all(),
                                      lambda empty, layer=layer: empty_banks.append(layer) if empty else None)
        network = getattr(getattr(self.model, 'attention', None), 'network', None)
        if network is not None and self.only is None:
            from AttentionRF import Ports
            for layer in network.modules():
                if isinstance(layer, Ports):
                    layer.adopt(updates, self.model.candidate_shrink)
        self.stage_frames(updates)
        native = (getattr(packet, 'mlx_scan', None) is not None
                  and getattr(packet, 'mlx_page', None) is None and packet.device is not None)
        if native:
            import BrickBreak
            BrickBreak.stage(self.model, packet)
        checks = [value for value in updates.values() if value.is_floating_point()]
        if loss is not None:
            checks.append(loss)
        if checks:
            valid = BrickBreak.finite(checks) if native else torch.stack([x.isfinite().all() for x in checks]).all()
            if packet is not None and packet.device is not None:
                packet.require(valid, 'non-finite local proposal', FloatingPointError)
            elif not bool(valid):
                raise FloatingPointError('non-finite local proposal')
        if packet is not None:
            if native and getattr(self.model, 'answer_synthesis', False):
                packet.before_step(wait_for_answer=True)
            else:
                packet.before_step()
            if packet.device is not None:
                sound = packet.sound().all()
                updates = {p: torch.where(sound, value, p) for p, value in updates.items()}
        if packet is not None and getattr(packet, 'mlx_page', None) is not None:
            packet.mlx_page.flush(packet, updates)
        if packet is not None and getattr(packet, 'capture', None) is not None:
            # Everything after the queued publication is host inspection.
            # The export model returns the proposal without publishing.
            delivery, packet._delivery = packet._delivery, None
            packet.capture.barrier(delivery, updates)
        @torch.no_grad()
        def publish():
            # Publication follows packet validation. Keep the proposal and
            # destination on the same device, even for queued publication.
            if any(p.device != value.device for p, value in updates.items()):
                raise RuntimeError("local proposal crossed devices before publication")
            import DebugTrace
            if DebugTrace.timing is not None:
                routes = {}
                for p, value in updates.items():
                    route = f'{value.device}->{p.device}'
                    routes[route] = routes.get(route, 0) + value.numel() * value.element_size()
                DebugTrace.timing.mark('publish_begin', proposal_bytes=routes, tensors=len(updates))
            if native:
                BrickBreak.publish(list(updates), list(updates.values()))
            else:
                for parameter, value in updates.items():
                    parameter.copy_(value)
            if graph and getattr(self.model, 'normalize_candidates', False):
                # The step keeps each candidate's input budget, as the
                # construction and a legacy load do.
                import CandidateBudget
                CandidateBudget.project(owner, updated={id(p) for p in updates})
            from SparseGraph import mark_empty
            for layer in empty_banks:
                mark_empty(layer)
            if DebugTrace.timing is not None:
                DebugTrace.timing.mark('publish_end')
        if packet is None:
            publish()
        else:
            packet.after_checks(publish)
        self.active = False
        self.changes.clear()
        self.stats.clear()
        self.numeric = None
