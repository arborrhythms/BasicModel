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
