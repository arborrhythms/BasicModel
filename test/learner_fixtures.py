"""Which learner trains a parameter: the optimizer, or a local learner."""


def optimizer_ids(optimizer):
    return {id(p) for group in optimizer.param_groups for p in group['params']}


def local_ids(module):
    """The parameters of ``module``'s Sigma/Pi stages that learn locally:
    under ``training.inverseSigmaPi`` ``getOptimizer`` starts an
    ``InverseSession``, which gives each stage an inverse receipt and takes
    its parameters out of autograd (``InverseSession.commit`` moves them)."""
    from SigmaPi4 import SigmaPi4Layer
    return {id(p) for stage in module.modules()
            if isinstance(stage, SigmaPi4Layer) and hasattr(stage, '_inverse_receipt')
            for p in stage.parameters() if not p.requires_grad}


def one_learner_each(module, optimizer):
    """Every parameter of ``module`` has exactly one learner."""
    held, local = optimizer_ids(optimizer), local_ids(module)
    ids = {id(p) for p in module.parameters()}
    return not (held & local) and ids <= held | local
