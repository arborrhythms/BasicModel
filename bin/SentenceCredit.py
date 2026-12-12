"""Loss-side credit for the choices of a sentence's reading, and the
record of its path's costs."""

import torch


def components(registry, expectation, like, *, answer=None):
    """Only a supplied answer contributes A; bind menus carry no price."""
    def value(v):
        return torch.zeros_like(like) if v is None else v.detach().expand_as(like)
    return torch.stack((value(registry.total(objective='reconstruction')),
        value(expectation), value(answer)), -1)


def costs_and_winner(parts, active):
    """Select a complete path per stream. The exploit wins a tie."""
    costs = (parts[..., 0] + parts[..., 2]).detach()
    return costs, torch.where(active, costs.argmin(-1), 0)


def path_comparison(parts, active):
    """Retain the numerical comparison used by the sentence and its report."""
    costs, winner = costs_and_winner(parts, active)
    delta = parts[:, 1:] - parts[:, :1]
    advantage = costs[:, 1:] - costs[:, :1]
    direction = advantage.sign()
    pair = costs.shape[1] == 2
    return dict(costs=costs, keep_costs=costs, components=parts.detach(), winner=winner,
        wins=winner.ne(0), delta=delta[:, 0].detach() if pair else delta.detach(),
        advantage=advantage[:, 0] if pair else advantage,
        advantage_sign=direction[:, 0] if pair else direction,
        policy_against_keep=torch.zeros_like(active), answer_against_keep=torch.zeros_like(active))


def describe_comparison(audit):
    """Materialize human-readable reasons only when the audit is inspected."""
    if 'deciding' not in audit:
        direction = audit['advantage_sign'].reshape(-1)
        supports = audit['delta'].reshape(-1, 3) * direction[:, None] > 0
        supports[:, 1] = False
        names = ('reconstruction', 'expectation', 'answer')
        audit['deciding'] = [('+'.join(name for name, yes in zip(names, row) if yes)
                             if sign else 'tie:greedy') for row, sign in
                             zip(supports.tolist(), direction.tolist(), strict=True)]
        audit['keep_decision'] = ['greedy' if i == 0 else 'explore' for i in audit['winner'].tolist()]
    return audit


def comparison(parts, active):
    return describe_comparison(path_comparison(parts, active))


def segment_score_function(probabilities, scale, mask, difference):
    """The ``p(a) ΔC`` surrogate with a cost difference for every round:
    credit by clause pairs, where the WFF before a clause is the path kept
    and the WFF after it is the departure. ``probabilities`` ``[B, R]`` the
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


def reader_weights(parts, active, draw, *, winner=None):
    """One answer exposure: the trial kept in each stream."""
    if draw is None:
        raise ValueError('answer exposure requires the whole-path departure draw')
    draws = (draw,) if isinstance(draw, dict) else tuple(draw)
    if len(draws) != parts.shape[1] - 1:
        raise ValueError('one departure draw is required for every explore path')
    if winner is None:
        _, winner = costs_and_winner(parts, active)
    exposure = torch.nn.functional.one_hot(winner, parts.shape[1]).bool()
    exposure &= active[:, None]
    return exposure.to(parts) / exposure.sum(-1, keepdim=True).clamp_min(1)


