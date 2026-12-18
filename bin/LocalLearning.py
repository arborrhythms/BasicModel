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
