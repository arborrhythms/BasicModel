"""Loss-side credit for the choices of a sentence's reading, and the
record of its path's costs."""

import torch


def components(registry, expectation, like, *, answer=None):
    """Only a supplied answer contributes A; bind menus carry no price."""
    def value(v):
        return torch.zeros_like(like) if v is None else v.detach().expand_as(like)
    return torch.stack((value(registry.total(objective='reconstruction')),
        value(expectation), value(answer)), -1)


def path_costs(parts):
    """The record of the path's costs: ``components`` ``[B, 3]`` its
    reconstruction, expectation and answer parts, and ``costs`` ``[B]`` the
    reconstruction and the answer together."""
    return dict(costs=(parts[:, 0] + parts[:, 2]).detach(), components=parts.detach())


def segment_score_function(probabilities, scale, mask, difference, *, max_ratio=2.0):
    """The ``p(a) ΔC`` surrogate with a cost difference for every round:
    credit by clause pairs, where the WFF before a clause is the path kept
    and the WFF after it is what they led to. ``probabilities`` ``[B, R]`` the
    chance each round gave what it took, ``scale`` its proposal correction,
    ``mask`` the rounds credited and ``difference`` ``[B, R]`` their ``ΔC``.
    ``max_ratio`` bounds the effective off-policy importance weight ``p * scale``.
    A round with no difference registers nothing."""
    difference = difference.detach().to(probabilities)
    scale = scale.detach().to(probabilities)
    if max_ratio is not None:
        p_det = probabilities.detach().clamp_min(torch.finfo(probabilities.dtype).tiny)
        scale = torch.minimum(scale, torch.full_like(scale, float(max_ratio)) / p_det)
    trained = mask & difference.ne(0) & torch.isfinite(scale) & (scale > 0)
    probability = torch.where(trained, probabilities, 0.)
    correction = torch.where(trained, scale, 0.)
    result = (probability * correction * torch.where(trained, difference, 0.)).sum(-1)
    return result, dict(difference=difference, mask=trained.detach(),
                        probabilities=probabilities.detach(), scale=scale)


def chooser_entropy(logits, mask):
    """NaN-safe Shannon entropy over legal compose actions for active rounds."""
    logits_f = logits.float()
    legal = torch.isfinite(logits_f)
    max_l = logits_f.masked_fill(~legal, -1e30).amax(-1, keepdim=True)
    shifted = torch.where(legal, logits_f - max_l, 0.)
    exp = torch.where(legal, shifted.exp(), 0.)
    z = exp.sum(-1, keepdim=True).clamp_min(1e-30)
    p = exp / z
    log_p = torch.where(legal, shifted - z.log(), 0.)
    entropy = -(p * log_p).sum(-1)
    used = mask & (legal.sum(-1) > 1)
    return torch.where(used, entropy, 0.).sum(-1) / used.sum(-1).clamp_min(1)


def reading_pressure(heads, unread, pending, active, push, act):
    """Credit the next missing read and defer motor emission until a receipt.

    The motor sees the incoming state, even on the tick of a successful
    push. Its idle target is independent of whether a past stroke was blind.
    The closing choice can cancel a head, leaving just its idle column.
    """
    percept, concept, motor = heads.float().unbind(2)
    live = active & unread

    def pressure(logits, index, mask):
        usable = mask & logits[..., index].isfinite()
        loss = -logits.log_softmax(-1)[..., index]
        return torch.where(usable, loss, 0.).sum(1) / usable.sum(1).clamp_min(1)

    if pending is None:
        # The ascent is already present. Credit a direct STM push and
        # motor restraint without training a request or a wait.
        return (pressure(concept, push, live)
                + pressure(motor, -1, live & motor[..., act].isfinite()))
    return (pressure(percept, 0, live & ~pending)
            + pressure(concept, -1, live & ~pending)
            + pressure(concept, push, live & pending)
            + pressure(motor, -1, live & motor[..., act].isfinite()))
