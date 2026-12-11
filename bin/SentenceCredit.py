"""Loss-side credit for the choices of a sentence: its reading by clause
pairs, and one departure in thought or output for each further trial."""

import torch


WALKS = ('thought', 'output')


def departure(*, active, thought=None, output=None, used=()):
    """Draw a distinct walk/round, uniformly at each level of the remaining
    menu. The row is read once, so a trial departs in thought or in output."""
    from WalkTrials import departure_at
    empty = active[:, None][:, :0]
    menus = [empty if menu is None else menu.clone().bool() for menu in (thought, output)]
    for prior in used:
        for name, menu in zip(WALKS, menus):
            if menu.shape[1]:
                at = prior[name + '_round']
                menu &= torch.arange(menu.shape[1], device=menu.device)[None] != at[:, None]
    counts = torch.stack([menu.sum(-1) for menu in menus], -1) * active[:, None]
    walk = departure_at(counts > 0)
    result = dict(walk=walk, rounds=counts.sum(-1), walk_count=(counts > 0).sum(-1),
        walk_rounds=torch.where(walk >= 0, counts.gather(1, walk.clamp_min(0)[:, None]).squeeze(1), 0))
    for i, (name, menu) in enumerate(zip(WALKS, menus)):
        at = departure_at(menu) if menu.shape[1] else torch.full_like(walk, -1)
        result[name + '_round'] = torch.where(walk == i, at, -1)
    return result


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


def credit_schedule(draws):
    """Whether each trial departed in output, plus its host thought record per stream."""
    if not draws:
        return ()
    if torch.compiler.is_compiling():
        return [dict(output=True, thoughts=[-1] * len(draw['thought_round'])) for draw in draws]
    outputs = torch.stack([(draw['output_round'] >= 0).any() for draw in draws]).tolist()
    thoughts = torch.stack([draw['thought_round'] for draw in draws]).tolist()
    return [dict(output=output, thoughts=choices) for output, choices in zip(outputs, thoughts, strict=True)]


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


def score_function(probabilities, scale, mask, costs):
    """The proposal-corrected p(a) ΔC surrogate and exact-tie disconnection."""
    advantage = (costs[:, 1]-costs[:, 0]).detach()
    scale = scale.detach().to(probabilities)
    trained = mask & advantage.ne(0)[:, None]
    torch._assert_async((~trained | (torch.isfinite(scale) & (scale > 0))).all(),
                        'credited departures require a positive finite proposal correction')
    torch._assert_async((~trained | torch.isfinite(advantage[:, None])).all(),
                        'credited departures require a finite paired advantage')
    # An unused proposal can have zero probability and an infinite inverse
    # correction. Mask its factors before multiplication: masking the product
    # afterwards still differentiates 0 * inf and poisons the scorer's gradient.
    probability = torch.where(trained, probabilities, 0.)
    correction = torch.where(trained, scale, 0.)
    difference = torch.where(trained, advantage[:, None], 0.)
    result = ((probability * correction * difference).sum(-1)
              if torch.compiler.is_compiling() or bool(trained.any())
              else probabilities.new_zeros(len(costs)))
    return result, dict(costs=costs.detach(), advantage=advantage, mask=mask.detach(),
                        probabilities=probabilities.detach(), scale=scale)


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


def reader_costs(registries, weights):
    """Combine the existing output-owned losses without changing their owners."""
    from ObjectiveOwnership import registry_costs
    result = {}
    for registry, rows in zip(registries, weights.unbind(-1), strict=True):
        for name, value in registry_costs(registry, reader_rows=rows).items():
            if name in ('output', 'penalty.output'):
                result[name] = result.get(name, 0) + value
    return result


def expectation_costs(registries, weights):
    """One predictor update against only the reconstruction-kept trial rows."""
    from ObjectiveOwnership import registry_costs
    result = {}
    for registry, rows in zip(registries, weights.unbind(-1), strict=True):
        for name, value in registry_costs(registry, expectation_rows=rows).items():
            if name in ('expectation', 'penalty.expectation'):
                result[name] = result.get(name, 0) + value
    return result
