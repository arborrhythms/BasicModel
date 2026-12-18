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
