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


def segment_score_function(probabilities, scale, mask, difference):
    """The ``p(a) ΔC`` surrogate with a cost difference for every round:
    credit by clause pairs, where the WFF before a clause is the path kept
    and the WFF after it is what they led to. ``probabilities`` ``[B, R]`` the
    chance each round gave what it took, ``scale`` its proposal correction,
    ``mask`` the rounds credited and ``difference`` ``[B, R]`` their ``ΔC``.
    A round with no difference registers nothing."""
    difference = difference.detach().to(probabilities)
    scale = scale.detach().to(probabilities)
    trained = mask & difference.ne(0) & torch.isfinite(scale) & (scale > 0)
    probability = torch.where(trained, probabilities, 0.)
    correction = torch.where(trained, scale, 0.)
    result = (probability * correction * torch.where(trained, difference, 0.)).sum(-1)
    return result, dict(difference=difference, mask=trained.detach(),
                        probabilities=probabilities.detach(), scale=scale)


