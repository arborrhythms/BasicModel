"""Local invariants at the pump and admission boundaries."""
from types import SimpleNamespace

import torch

from AttentionNetwork import OperatorCritic
from LocalLearning import LocalTrainingStep
from credit_reference import Trajectory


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
    # Each product is bounded by its own exponent budget; their sum is not capped.
    assert (h >= 0).all() and (h <= 1.).all()
    y = sigma(h)
    assert (y >= 0).all() and (y <= 1).all()
    assert sigma.reverse(y).isfinite().all()
    teach_pair(critic, x, torch.tensor([0., .6]))
    assert critic.columns()[1].min() < 1
    q = critic(x)
    assert (q >= 0).all() and (q <= 1).all()
    assert (q[:, 0] < q[:, 1]).all()


def teach_pair(critic, x, costs):
    actions = torch.arange(2)
    tape = Trajectory.empty(x, 2, 2, x.size(-1))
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
    tape = Trajectory.empty(state, 2, 2, 4).record(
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


def test_worked_example_bellman_and_column_transfer():
    from ViterbiCredit import ClosedChain
    # For add, the two cue products are .6 and .4, both sub products vanish.
    a, b = torch.tensor([.6, .2])
    h = torch.outer(torch.tensor([1., 0.]), torch.stack((a, 1-a))).flatten()
    critic = OperatorCritic(('plus', 'minus'), 4, normalized=True)
    critic.cost_sigma[:2, 0, :2] = torch.tensor([.2, .3])
    assert h.sum() == 1.
    positive = torch.nn.functional.pad(h, (0, 4))
    q = critic.read_columns(positive, torch.zeros_like(positive))
    torch.testing.assert_close(q[:2], torch.tensor([.24, .24]))
    torch.testing.assert_close(critic.columns()[1][:2], torch.tensor([.6, .4]))

    opening = torch.stack((torch.stack((a, b)), torch.zeros(2)), -1).expand(3, -1, -1)
    edges = torch.tensor([[[2, 4, 0, 1, 2], [2, 5, 0, 1, 3], [-1]*5]])
    truth = torch.zeros(3, 3, 2)
    truth[:, 2, 0] = torch.stack((a+b, a-b, a*0))
    chain = ClosedChain(opening, edges, torch.tensor([2, 2, -1]),
                        torch.tensor([[0, 1, -1]]*3), truth,
                        torch.tensor([[-1, -1, 4], [-1, -1, 5], [-1]*3]))
    torch.testing.assert_close(chain.loss(), torch.tensor([.5, .75, 1.]))
    # The local critic sees no answer or label in this trial.
    x = torch.tensor([[.6, .2, 1., 0.]]*2)
    learner = OperatorCritic(('plus', 'minus'), 4, normalized=True)
    # Compare the two updates on the same untrained random basis.
    learner.cost_pi[1].copy_(learner.cost_pi[0])
    teach_pair(learner, x, chain.loss()[:2])
    assert learner(x)[0, 0] < learner(x)[0, 1]

    # Check the analytic, bounded readout update separately from Pi credit.
    update = LocalTrainingStep(.5)
    change = (torch.tensor([.1, .8, 1.]) - q)[:, None] * positive
    update.simplex[critic.cost_sigma] = True
    update.q(critic.cost_sigma, change[:, None])
    update.publish_offline()
    weight, unknown = critic.columns()
    torch.testing.assert_close(weight[:2, 0, 0], torch.tensor([.158, .368]))
    assert unknown[0] < .6
    torch.testing.assert_close(weight.abs().sum((0, 1)) + unknown, torch.ones(8))
    assert critic.read_columns(positive, torch.zeros_like(positive)).argmin() == 0


def test_bernstein_xor_and_bump_stay_in_the_unit_interval():
    from SigmaPiOperator import column_simplex, paired, partition
    grid = torch.linspace(0., 1., 17)
    x, y = torch.meshgrid(grid, grid, indexing='ij')
    h = torch.stack(((1-x)*(1-y), (1-x)*y, x*(1-y), x*y))
    poles = partition(torch.stack((h, torch.zeros_like(h)), -1), (0, -1))
    w, _ = column_simplex(torch.tensor([[0., 1., 1., 0.]]))
    xor = paired(w, poles)[0, ..., 0]
    assert xor.min() == 0 and xor.max() == 1
    torch.testing.assert_close(xor, x*(1-y) + y*(1-x))
    bump = torch.stack((16*x*(1-x)*y*(1-y), torch.zeros_like(x)), -1)[None]
    assert (partition(bump, (0, -1)).sum((0, -1)) <= 1.).all()


def test_remember_enabled_keeps_training_on_tensor_close(monkeypatch, tmp_path):
    from Models import BaseModel
    from data import Data
    from HostReads import accelerator_rules
    from test_item10_sentence_bricks import _install_space_cut
    from test_no_backprop_everywhere import config
    data = Data()
    data.load('math_chain')
    data.refresh_math_chain(answer_line=False)
    model, _ = BaseModel.from_config(config(tmp_path, 'BasicModel_dev4096.xml', critic=True), data=data)
    try:
        model._batch_size_calibrated = True
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        model.attention.control.make_available('remember')
        assert 'remember' in model.attention.control.enabled_tree_operators()
        original = model._commit_sentence
        observed = []
        def close(state, sid, active, observation):
            observed.append(observation.get('_tensor_only'))
            return original(state, sid, active, observation)
        monkeypatch.setattr(model, '_commit_sentence', close)
        with accelerator_rules(), torch.no_grad():
            model.runEpoch(optimizer=model.getOptimizer(), batchSize=2, max_batches=1)
        assert observed and all(observed)
    finally:
        model.End()
