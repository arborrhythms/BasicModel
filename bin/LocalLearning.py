"""Device-local learning rules. A positive residual means target minus prediction."""
import torch


def delta(x, error, eps=1.e-6):
    """Normalized per-example correction, averaged over active examples."""
    x, error = x.float().flatten(0, -2), error.float().flatten(0, -2)
    active = x.ne(0).any(-1) & error.ne(0).any(-1)
    scale = active.float() / (eps + x.square().sum(-1))
    return (error * scale[:, None]).T @ x / active.sum().clamp_min(1)


@torch.no_grad()
def stage_target(stage, x, error, submit):
    """One local stage. Recompute from the frozen version, without a tape."""
    from Layers import membership_log
    from InverseLearning import _paired_change
    pi, sigma = stage.pi, stage.sigma
    h = pi(x)
    y = sigma(h)
    if stage.reduce_output:
        error = torch.stack((error, -error), -2) * .5
    live = x.ne(0).any((-1, -2), keepdim=True)
    error = torch.where(live, error, 0.).float()
    gain = h.float().square().sum((-1, -2), keepdim=True).clamp_min(1.e-6)
    w = sigma.operator().weight
    change = _paired_change(w, h.float(), error / gain)
    if sigma.nonneg:
        change *= torch.where(sigma.weight >= 0, 1., -1.)
    submit(sigma.weight, change)
    if sigma.bias is not None:
        submit(sigma.bias, error.transpose(-1, -2).reshape(-1, sigma.bias.numel()).mean(0))
    moved = sigma.reverse(y + error) - sigma.reverse(y)
    target = (h + moved).clamp(0., 1.)
    logs = membership_log(x.float())
    diff = membership_log(target) - membership_log(h.float())
    denom = logs.square().sum((-1, -2), keepdim=True).clamp_min(1.e-6)
    proposal = _paired_change(pi.operator().weight, logs, diff / denom)
    submit(pi.raw, proposal.T[None])
    return pi.reverse(target) - pi.reverse(h)


@torch.no_grad()
def teach(stack, x, error, submit):
    """Transport explicit corrections across local boundaries, including the entry."""
    stages = getattr(stack, 'stages', (stack,))
    for i in reversed(range(len(stages))):
        source = x
        for j in range(i):
            source = stages[j]._direct(source)
        error = stage_target(stages[i], source, error, submit)
    return error


def real_target(stack, source, error, submit):
    """Read a signed feature through the same membership chart as sigma_pi_read."""
    from SigmaPi4 import smooth_lanes
    correction = teach(stack, smooth_lanes(source.float()), error.float(), submit)
    return correction[..., 0, :] - correction[..., 1, :]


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
        real_target(chooser.sp_trunk, x, errors @ op, submit)
    else:
        x = torch.cat((read, read, tools, pos), -1)
        h = F.relu(sigma_pi_read(chooser.sp_trunk, x))
        dh = real_target(chooser.sp_head, h, errors[:, None] / chooser.SIGMA_PI_LOGIT_SCALE, submit)
        dx = real_target(chooser.sp_trunk, x, dh, submit)
        change = dx[:, 2*chooser.d_model:2*chooser.d_model+chooser.embed_dim]
    correction = torch.zeros_like(table).index_add(0, rows, change.to(table))
    start = 0
    for p in (chooser.tool_embedding, chooser.menu_embedding, chooser.generate_embedding):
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


def local(module):
    """Callers attach a non-module session when they own an active learning pass."""
    if torch.compiler.is_compiling():
        return None
    session = getattr(module, '_local_session', None)
    return session if session is not None and session.active and module.training else None


class LocalTrainingStep:
    """Accumulate independent objective proposals against one frozen parameter version."""

    def __init__(self, lr):
        self.lr = lr
        self.clear()

    def clear(self):
        self.changes = {}
        self.stats = {}
        self.active = True

    def propose(self, parameter, change, objective):
        if parameter.shape != change.shape:
            raise ValueError(f'local target shape {change.shape} does not match {parameter.shape}')
        group = self.changes.setdefault(parameter, {})
        if objective not in group:
            group[objective] = torch.zeros_like(parameter, dtype=torch.float32)
        group[objective].add_(change.detach().float())

    def q(self, parameter, change):
        self.propose(parameter, change, 'Q')

    def answer(self, parameter, change):
        self.propose(parameter, change, 'A')

    def expectation(self, parameter, change):
        self.propose(parameter, change, 'E')

    def reconstruct(self, parameter, change):
        self.propose(parameter, change, 'R')

    def attention(self, network, state, parts):
        # Multi-sentence cost is available only at close. Never repeat
        # the answer on earlier segments when a path has one final score.
        terminal = parts.float().sum(-1)
        if terminal.ndim == 1:
            last = state.drain(state.pending.action >= 0).final.episode.amax(1)
            terminal = terminal[:, None] * (last[:, None] == torch.arange(
                state.final.action.size(1), device=last.device))
        result = state.finish(terminal)
        counts = result.coverage.clamp_min(1)
        self.q(network.local_cost, result.change / counts[:, None])
        self.stats.setdefault(network.action_coverage, torch.zeros_like(counts)).add_(result.coverage)
        # Grammar/idle rows are disjoint. A lower cost is a higher logit.
        features = result.witnesses[:, :-1] / counts[:, None]
        error = -result.errors / counts
        self.q(network.idle_head, torch.stack((features[-1]*0, error[-1]*features[-1], features[-1]*0)))
        self.q(network.idle_bias, error[-1] * error.new_tensor([0., 1., 0.]))
        h = features[:-1]
        signal = torch.diag(error[:-1] / network.SIGMA_PI_LOGIT_SCALE)
        real_target(network.op_head, h, signal, self.q)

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
            updates[p] = (p + self.lr * combined).to(p)
        for p, change in self.stats.items():
            updates[p] = p + change
        return updates
