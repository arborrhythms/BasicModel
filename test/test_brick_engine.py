"""Export and eager parity for the staged local Attention page."""
import torch
from AttentionNetwork import OperatorCritic
from BrickEngine import Engine, example, lower


def test_export_decisions_and_credit(tmp_path):
    critic = OperatorCritic(('plus', 'minus'), 8, normalized=False)
    with torch.no_grad():
        critic.cost_sigma.uniform_(-.2, .2)
    engine = Engine(critic, .01)
    args = example(critic, 2, 4)
    ring, features, legal, cost, terminal = args
    features.uniform_(-1., 1.)
    cost.uniform_()
    terminal.uniform_()
    legal[::2, 1] = False
    ring.boundary[0, 1] = 1
    path = tmp_path / 'ring.pte'
    ep = lower(engine, args, path)
    assert path.stat().st_size
    assert not any('aten.gather' in str(n.target) for n in ep.graph.nodes)
    actual = ep.module()(*args)
    expected = engine(*args)
    torch.testing.assert_close(actual, expected)
    assert actual.read.tolist() == [2, 4]
    assert actual.output[0, 0, 2:].tolist() == [-1, -1]
    assert actual.state.weights[-1].sum() == 6
    assert not torch.equal(actual.state.weights[1], ring.state.weights[1])
    legal[0].zero_()
    rejected = ep.module()(*args)
    assert rejected.fault.tolist() == [1, 0]
    torch.testing.assert_close(rejected.state, ring.state, rtol=0, atol=0)
    assert torch.equal(rejected.read, ring.read)


def test_two_pages_follow_the_same_versions_as_eager_calls():
    """Each publication feeds the next call. The paused lane contributes nothing."""
    from ContinuousBrick import receive
    critic = OperatorCritic(('turn', 'write'), 8, normalized=False)
    critic.cost_sigma.uniform_(-.2, .2)
    engine = Engine(critic, .01)
    ring, x, legal, c, terminal = example(critic, 2, 5)
    x.uniform_(-1, 1)
    c.uniform_()
    terminal.uniform_()
    # Lane zero closes after two rounds and again after three. Lane
    # one has no second sentence and must leave its cursor unchanged.
    ring.boundary[0, 1] = 1
    expected = ring
    exported = torch.export.export(engine, (ring, x, legal, c, terminal)).module()
    actual = ring
    for counts in ([2,5], [5,5]):
        expected = engine(expected, x, legal, c, terminal)
        actual = exported(actual, x, legal, c, terminal)
        torch.testing.assert_close(actual, expected)
        assert actual.read.tolist() == counts
        ready = torch.ones(2, dtype=torch.bool)
        expected, output, mask = receive(expected, ready)
        actual, result, observed = receive(actual, ready)
        assert torch.equal(mask, observed)
        assert torch.equal(result, output)
    assert actual.commits.item() == 2
    assert actual.state.weights[-1].sum().item() == 10
    assert observed.tolist() == [True, False]


def test_published_critic_matches_training_step():
    from types import SimpleNamespace
    from LocalLearning import LocalTrainingStep
    from credit_reference import Trajectory
    for normalized in (False, True):
        critic = OperatorCritic(('move', 'read'), 8, normalized=normalized)
        critic.cost_sigma.uniform_(-.2, .2)
        args = example(critic, 2, 3)
        ring, x, menus, c, terminal = args
        x.uniform_(-1, 1)
        menus[1::2, 0] = False
        c.uniform_()
        terminal.uniform_()
        states = x[ring.data.T]
        scores = critic(states.flatten(0, 1)).view(3, 2, -1)
        actions = scores.masked_fill(~menus[ring.data.T], torch.inf).argmin(-1)
        tape = Trajectory(states, actions, c[ring.data.T], torch.zeros_like(actions),
                        torch.ones_like(actions, dtype=torch.bool), torch.full_like(actions, -1))
        train = LocalTrainingStep(.01)
        train.cost_credit(SimpleNamespace(critic=critic, write=None), tape, tape.returns(terminal, 3, 1.))
        updates = train.resolve()
        page = Engine(critic, .01)
        result = torch.export.export(page, args).module()(*args)
        assert torch.equal(result.output[:, 0], actions.T)
        for value, p in zip(result.state.weights,
                            (critic.cost_pi, critic.cost_sigma, critic.bias, critic.coverage), strict=True):
            torch.testing.assert_close(value, updates[p])
