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


def motor_presence(choices, lengths):
    """Train speech and silence from the number of requested output units.

    At each sampled decision the canvas prefix is fixed. An unfilled answer
    needs another stroke eventually, while excess strokes incur a cost.
    Average the pending choices. Once covered, a single further stroke
    anywhere on the trajectory can spoil the answer.
    """
    logits, action, proposal, column = choices
    painted = (action == column).long()
    prior = painted.cumsum(0) - painted
    live = (proposal > 0) & (action >= 0) & (lengths >= 0)[None] & logits[..., column].isfinite()
    pending = prior < lengths[None]
    scores = logits.float()
    others = torch.cat((scores[..., :column], scores[..., column+1:]), -1)
    competitor = others.amax(-1)
    live = live & competitor.isfinite()
    margin = torch.where(live, scores[..., column] - competitor, 0.)
    # Compare against the best competing score, as in greedy evaluation.
    # The menu remains intact, including inapplicable operators.
    def average(value, mask):
        return torch.where(mask, value, 0.).sum(0) / mask.sum(0).clamp_min(1)
    need = average(torch.nn.functional.softplus(-margin), live & pending)
    # In greedy operation every remaining decision must stay below the
    # competing action. An average can hide an isolated positive margin.
    # With no requested strokes even a single false positive changes
    # the response from silence to speech. Learn a unit margin from the
    # nearest competing action on these negative examples.
    clearance = (lengths == 0).to(margin)[None]
    excess = torch.where(live & ~pending, torch.nn.functional.softplus(margin + clearance), 0.)
    extra = torch.cat((excess, margin.new_zeros(1, margin.shape[1])), 0).amax(0)
    return need + extra
