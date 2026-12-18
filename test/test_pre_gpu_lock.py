"""Local invariants at the pump and admission boundaries."""
from types import SimpleNamespace

import torch

from AttentionNetwork import OperatorCritic
from LocalLearning import LocalTrainingStep
from ViterbiCredit import CostTape


def test_column_budget_and_candidate_overflow():
    from SigmaPiOperator import column_simplex
    w = torch.tensor([[.5, -.25, 0.], [-.25, 0., 0.], [.8, .25, 0.]])
    projected, unknown = column_simplex(w, candidates=1)
    torch.testing.assert_close(projected[:2], w[:2])
    torch.testing.assert_close(unknown, torch.tensor([0., .5, 1.]))
    torch.testing.assert_close(projected.abs().sum(0) + unknown, torch.ones(3))


def test_linear_plus_minus(monkeypatch):
    import torch.nn.functional as F
    from SigmaPi4 import Pi4, Sigma4, smooth_lanes
    import SigmaPi4
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *a, **kw:
                        True if key == 'architecture.columnNormalizedSigmaPi' else get(key, *a, **kw))
    pi = Pi4(4, 8, free=True)
    sigma = Sigma4(8, 2, lane_dim=-2)
    critic = OperatorCritic(('plus', 'minus'), 4)
    def forbidden(*a, **kw):
        raise AssertionError('nonlinear Sigma chart')
    monkeypatch.setattr(torch, 'tanh', forbidden)
    monkeypatch.setattr(torch.Tensor, 'tanh', forbidden)
    monkeypatch.setattr(SigmaPi4, 'bounded_atanh', forbidden)
    monkeypatch.setattr(F, 'softplus', forbidden)
    x = torch.tensor([[.4, 1., 0., 0.]]).expand(2, -1)
    h = pi(smooth_lanes(x))
    assert (h.sum((-1, -2)) <= 1.).all()
    y = sigma(h)
    assert (y >= 0).all() and (y <= 1).all()
    assert sigma.reverse(y).isfinite().all()
    teach_pair(critic, x, torch.tensor([0., .6]))
    assert critic.columns()[1][1].min() < 1
    q = critic(x)
    assert (q >= 0).all() and (q <= 1).all()
    assert (q[:, 0] < q[:, 1]).all()


def teach_pair(critic, x, costs):
    actions = torch.arange(2)
    tape = CostTape.empty(x, 2, 2, x.size(-1))
    tape = tape.record(actions * 0, x, actions, costs, actions * 0,
                       actions >= 0, torch.full_like(actions, -1))
    learner = LocalTrainingStep(.1)
    learner.cost_credit(SimpleNamespace(critic=critic, write=None), tape, tape.cost)
    learner.publish_offline()


def test_closed_root_inverse_rewards_only_reachable_correct_operations():
    from ViterbiCredit import ClosedChain
    opening = torch.tensor([[[1., 0.], [.5, 0.]]]).expand(2, -1, -1)
    # Both roots match their own executed operator. A preserving edge
    # recovers the two positive leaves. An inverting one asks for the
    # opposite polarity. The last (lossy) action has no inverse edge.
    edges = torch.tensor([[[2, 4, 0, 1, 0], [2, 5, 0, 1, 1]], [[-1]*5]*2])
    chain = ClosedChain(opening, edges, torch.tensor([2, 2]),
                        torch.tensor([[0, 1, -1]]*2),
                        torch.tensor([[[1., 0.], [.5, 0.], [1., 0.]]]*2),
                        torch.tensor([[-1, -1, 4], [-1, -1, 5]]))
    assert torch.equal(chain.loss(), torch.tensor([0., 1.]))
    silent = chain.truth.clone()
    silent[:, 2].zero_()
    assert torch.equal(chain._replace(truth=silent).loss(), torch.ones(2))
    assert torch.equal(chain._replace(root=torch.tensor([-1, -1])).loss(), torch.ones(2))
    assert torch.equal(chain._replace(edges=edges[:1]).loss(), chain.loss())
    state = torch.tensor([[.4, 1., 0., 0.]]*2)
    action = torch.arange(2)
    tape = CostTape.empty(state, 2, 2, 4).record(
        action*0, state, action, torch.zeros(2), action*0, action >= 0, action-2)
    targets = tape._replace(chain=chain).returns(torch.zeros(2), 1, .25, inverse_weight=1.)
    critic = OperatorCritic(('plus', 'minus'), 4, normalized=True)
    teach_pair(critic, state, targets[0])
    q = critic(state)
    assert (q[:, 0] < q[:, 1]).all()


@torch.no_grad()
def test_cached_pi_refresh_matches_full_products_across_zeros():
    from Layers import OrderFieldPi
    from SparseGraph import Pi
    layer = OrderFieldPi(5, 6, 2)
    layer.seat_candidates(0, 4)
    layer.full_start = 4
    layer.coordinates[1, :2] = torch.tensor([1, 3])
    layer.exponents[1, :2] = torch.tensor([.3, 1.])
    layer.candidate_weight[0] = torch.tensor([0., .3, 0., 1., 0.])
    layer.candidate_weight[1].zero_()
    bank = Pi(layer)
    old, new = torch.rand(2, 3, 1, 2, 5)
    old[0, :, :, 3] = 0.
    new[1, :, :, 1] = 0.
    new[2] = old[2]
    _, product = bank.evaluate(torch.cat((new, old), 1), old, aggregate=True)
    held = SimpleNamespace(pooled=old, product=product)
    torch.testing.assert_close(bank.adjust(held, new), bank.evaluate(new, new))
