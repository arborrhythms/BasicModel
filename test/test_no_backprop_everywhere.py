"""Learning in a forward-only brick."""
import torch
from LocalLearning import delta, teach


def test_normalized_delta_contracts_and_ignores_absence():
    x, y = torch.randn(1, 5), torch.randn(1, 2)
    w = torch.randn(2, 5)
    e = y - x @ w.T
    updated = w + .4 * delta(x, e)
    norm = x.square().sum()
    torch.testing.assert_close(y - x @ updated.T, e * (1 - .4 * norm / (1.e-6 + norm)))
    assert not delta(torch.zeros_like(x), e).any()


def test_paired_log_inverse_caches_both_maps_and_retracts_nulls():
    from SigmaPi4 import Pi4
    pi = Pi4(3, 2, free=True)
    with torch.no_grad():
        pi.raw.copy_(torch.tensor([[[.6, -.1], [-.2, .5], [0., 0.]]]))
        x = torch.tensor([[[.6, .3, .2], [.6, .8, .4]]])
        z = pi.reverse(pi(x))
        torch.testing.assert_close(z[..., :2], x[..., :2])
        assert not z[..., 2].any()
        cached = pi.operator()._absolute_inverse
        pi.reverse(pi(x))
        assert pi.operator()._absolute_inverse is cached
        pi.raw.zero_()
        assert not pi.reverse(pi(x)).any()
        assert pi.operator()._absolute_inverse is not cached


def test_stage_target_is_local_and_silent_on_absence():
    from SigmaPi4 import SigmaPi4Layer
    stage = SigmaPi4Layer(3, 3, 3, ergodic=False)
    with torch.no_grad():
        x = torch.rand(2, 2, 3) * .5 + .2
        writes = {}
        def submit(p, d):
            writes[p] = d
        dx = teach(stage, x, torch.full_like(x, .03), submit)
        assert dx.abs().sum() > 0
        assert writes[stage.pi.raw].abs().sum() > 0
        assert writes[stage.sigma.weight].abs().sum() > 0
        teach(stage, x * 0, torch.ones_like(x), submit)
        assert all(not w.any() for w in writes.values())


def test_recording_operator_is_pure_inside_cond():
    from SigmaPiOperator import Operator
    op = Operator(torch.eye(2), record=True)
    x = torch.rand(2, 2)
    with torch.no_grad():
        y = torch.cond(x.sum() > 0, lambda a: op.forward(a), lambda a: a.clone(), (x,))
    torch.testing.assert_close(x, y)
    assert not op.samples


def test_one_step_chain_needs_four_encounters():
    from ViterbiCredit import Bellman
    q = torch.zeros(4, 1)
    lane = torch.zeros(1, dtype=torch.long)
    for encounter in range(4):
        state = Bellman.empty(q, 1, 1, 4, 1)
        for i in range(4):
            legal = torch.arange(4)[None] == i
            state = state.observe(q.T, legal, lane + i, lane, legal.any(1), lane.float(), torch.ones(1, 1))
        result = state.finish(torch.ones(1, 1))
        q += result.change
        assert torch.isfinite(q).all()
        torch.testing.assert_close(q[:, 0], (torch.arange(4) >= 3 - encounter).float())


def test_cost_learning_masks_illegal_and_drains_each_segment_once():
    from ViterbiCredit import Bellman
    q = torch.tensor([[4., 3., -100.], [1., 2., -100.]])
    active = torch.ones(2, dtype=torch.bool)
    x = torch.ones(2, 1)
    first = torch.zeros(2, dtype=torch.long)
    legal = q >= 0
    state = Bellman.empty(q, 2, 2, 3, 1)
    state = state.observe(q, legal, first, first, active, x[:, 0], x)
    state = state.observe(q, legal, first + 1, torch.tensor([0, 1]), active, x[:, 0], x)
    state = state.observe(q, ~torch.ones_like(legal), first, first, ~active, x[:, 0], x)
    result = state.finish(torch.tensor([[4., 0.], [2., 5.]]))
    torch.testing.assert_close(result.coverage, torch.tensor([2., 2., 0.]))
    torch.testing.assert_close(result.errors, torch.tensor([2., 6., 0.]))
    assert result.change.isfinite().all()


def test_shared_parameter_protects_only_conflicting_rows():
    from LocalLearning import LocalTrainingStep
    step = LocalTrainingStep(1.)
    w = torch.zeros(2, 2)
    step.reconstruct(w, torch.eye(2))
    step.answer(w, torch.tensor([[-1., 2.], [1., 1.]]))
    torch.testing.assert_close(step.resolve()[w], torch.tensor([[1., 2.], [1., 2.]]))
    assert not w.any()
