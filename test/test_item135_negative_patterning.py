"""Item 1.35: what a mind of two unsigned poles can and cannot do without Not().

A toy of the design under discussion (plan §9.17.5.18, "two contraries, and
Not() as a limitation on them"); it builds no model. A concept has two
contrary poles, each an unsigned sum of present percepts squashed to 0..1.
Not() is the projection (1 + (x1 - x2)) / 2 and (1 + (x2 - x1)) / 2.

The case is negative patterning: A alone is followed by the outcome, B alone
is, A and B together are not. The percepts are A, B and their conjunction.
"""
import torch

A, B, AB, NONE = (torch.tensor(p) for p in ([1., 0., 0.], [0., 1., 0.], [1., 1., 1.], [0., 0., 0.]))


def poles(weights, percepts):
    """The two poles ``[2]`` of one concept: unsigned weights ``[2, 3]``."""
    return torch.tanh(weights.clamp(min=0.) @ percepts)


def not_projection(pair):
    difference = pair[0] - pair[1]
    return torch.stack(((1. + difference) / 2., (1. - difference) / 2.))


def learn(loss, steps=2048):
    weights = (torch.rand(2, 3) * 2. ** -4).requires_grad_()
    step = torch.optim.Adam([weights], lr=2. ** -5)
    for _ in range(steps):
        step.zero_grad()
        loss(weights).backward()
        step.step()
        with torch.no_grad():
            weights.clamp_(min=0.)
    return weights.detach()


def test_without_not_the_positive_pole_cannot_fall_when_a_second_cue_is_added():
    """Taught to answer on its positive pole alone, the concept cannot learn
    the case: with weights at or above zero the pole on A and B together is
    never below the pole on A alone or on B alone."""
    wanted = ((A, 1.), (B, 1.), (AB, 0.))
    weights = learn(lambda w: sum((poles(w, p)[0] - t) ** 2 for p, t in wanted))
    together, alone = poles(weights, AB)[0], torch.stack((poles(weights, A)[0], poles(weights, B)[0]))
    assert bool((together >= alone).all())
    # The error it is left with: it cannot both answer on each cue and stay silent on the two.
    assert float(sum((poles(weights, p)[0] - t) ** 2 for p, t in wanted)) > 2. ** -2


def test_without_not_the_two_poles_hold_the_case_as_both():
    """The same mind does hold what happened: on A and B together both poles
    are lit, the positive from each cue and the contrary from the conjunction;
    on one cue the positive pole alone; with nothing present, neither."""
    wanted = ((A, (1., 0.)), (B, (1., 0.)), (AB, (1., 1.)))
    weights = learn(lambda w: sum(((poles(w, p) - torch.tensor(t)) ** 2).sum() for p, t in wanted))
    assert bool((poles(weights, AB) > 2. ** -1).all())
    for cue in (A, B):
        assert float(poles(weights, cue)[0]) > 2. ** -1 > float(poles(weights, cue)[1])
    assert float(poles(weights, NONE).abs().sum()) == 0.


def test_with_not_applied_where_it_answers_the_two_together_fall_by_a_half_at_most():
    """Not() applied once, where the answer is read, does not learn the case
    either. The positive pole on the two cues together is not below the
    positive pole on one, and the contrary pole is one at most, so the answer
    on the two together is below the answer on either alone by a half at
    most: it cannot answer one on each cue and nothing on the two. Whatever
    the start, the squared error over the three trials stays above an eighth
    (its least is a sixth). With nothing present it answers the half that
    Not() gives to neither."""
    wanted = ((A, 1.), (B, 1.), (AB, 0.))
    error = lambda w: sum((not_projection(poles(w, p))[0] - t) ** 2 for p, t in wanted)
    weights = learn(error)
    answer = lambda percepts: float(not_projection(poles(weights, percepts))[0])
    assert answer(AB) >= max(answer(A), answer(B)) - 2. ** -1 - 2. ** -20
    assert float(error(weights)) > 2. ** -3
    assert answer(NONE) == 2. ** -1
