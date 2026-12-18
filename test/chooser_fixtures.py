"""The transform chooser in either predictor mode (``architecture.sigmaPiPredictors``)."""
import torch


def neutral_head(chooser):
    """Silence the chooser's own scoring head, so that a menu's scores are
    the operators' directions alone: the linear chooser's last layer, or the
    last stage of the Sigma/Pi ``sp_head`` (a zero-start SVD whose singular
    values are its raw values). Either way the base, feature and extra terms
    are zero."""
    with torch.no_grad():
        if chooser.use_sigma_pi:
            chooser.sp_head.stages[-1].sigma.svd.raw_sigma.zero_()
        else:
            chooser.mlp[-1].weight.zero_()
            chooser.mlp[-1].bias.zero_()


def head_weight(chooser):
    """The chooser's own scoring head's weight: the linear last layer's, or
    the singular values of the Sigma/Pi ``sp_head``'s last stage. Zero in a
    head that has not been taught."""
    if chooser.use_sigma_pi:
        return chooser.sp_head.stages[-1].sigma.svd.raw_sigma
    return chooser.mlp[-1].weight


def trunk_weight(chooser):
    """The first weight every score reads: the linear chooser's first layer,
    or the singular values of the Sigma/Pi trunk's first stage."""
    if chooser.use_sigma_pi:
        return chooser.sp_trunk.stages[0].sigma.svd.raw_sigma
    return chooser.mlp[0].weight


def module_weights(module):
    """A head's weights: a linear layer's weight, or a Sigma/Pi stack's
    parameters."""
    return [module.weight] if isinstance(module, torch.nn.Linear) else list(module.parameters())


def chooser_reached(chooser):
    """The weights a cost on a fresh chooser's scores reaches. The linear
    chooser: its tool table and first layer. The Sigma/Pi chooser's head
    starts at exactly zero, so at the start a cost reaches that head's top
    alone (:func:`head_weight`); the layers below it are reached once it
    has moved."""
    if chooser.use_sigma_pi:
        return (head_weight(chooser),)
    return (chooser.tool_embedding, chooser.mlp[0].weight)


def step_reached(module):
    """One plain descent step on every parameter of ``module`` that the last
    cost reached; the zero-start tops of its Sigma/Pi stacks move off zero."""
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.grad is not None:
                parameter.sub_(parameter.grad)
    module.zero_grad(set_to_none=True)


def randomize_head(head, std=1.):
    """Give a zero-start head a random, nonzero map: a linear layer's
    weight, or the singular values of a Sigma/Pi stack's zero-start last
    stage (its orthogonal factors are already live); normal, ``std``."""
    with torch.no_grad():
        if isinstance(head, torch.nn.Linear):
            head.weight.normal_(std=std)
        else:
            head.stages[-1].sigma.svd.raw_sigma.normal_(std=std)


def learned_credit(module, cost):
    """``{name: credit}``: how much of ``cost`` reaches each learner in
    ``module``. An optimizer's parameter takes the gradient's norm. Under
    ``training.inverseSigmaPi`` a Sigma/Pi stage is no optimizer's and
    learns locally (``InverseLearning``): what reaches it is the output
    error its inverse receipt takes, which ``InverseSession.commit``
    applies. A module with no learner on the path gets zero."""
    from SigmaPi4 import SigmaPi4Layer
    named = {name: p for name, p in module.named_parameters() if p.requires_grad}
    stages = {name: stage for name, stage in module.named_modules()
              if isinstance(stage, SigmaPi4Layer) and hasattr(stage, '_inverse_receipt')}
    leaves = (*named.values(), *(stage._inverse_receipt for stage in stages.values()))
    grads = (torch.autograd.grad(cost, leaves, allow_unused=True, retain_graph=True)
             if leaves else ())
    credit = {}
    for name, g in zip(named, grads[:len(named)]):
        credit[name] = 0. if g is None else float(g.norm())
    for (name, stage), g in zip(stages.items(), grads[len(named):]):
        # The receipt holds the input, the output error and a count.
        credit[name + '._inverse_receipt'] = 0. if g is None else float(g[2 * stage.pi.nInput:-1].norm())
    return credit
