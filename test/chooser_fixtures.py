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
