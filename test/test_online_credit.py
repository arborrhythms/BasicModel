"""One pending command, its issuer, and one terminal settlement per episode."""
from types import SimpleNamespace as NS

import torch

from AttentionNetwork import OperatorCritic
from LocalLearning import LocalTrainingStep
from ViterbiCredit import OnlineCredit


def test_pending_cost_has_no_time_axis_and_uses_only_legal_successors():
    x = torch.rand(2, 17)
    book = OnlineCredit.empty(x, 4, 17, 12)
    zero = torch.zeros(2, dtype=torch.long)
    live = zero == 0
    book = book.record(zero, x, zero, x[:, 0], zero, live, zero - 1)
    seen = []
    session = NS(cost_credit=lambda net, event, target: seen.append((event, target)))
    q = torch.tensor([[.5, .25, -1.], [0., .25, .5]])
    legal = torch.tensor([[True, True, False], [False, True, True]])
    episode = torch.tensor([0, 1])
    book.bootstrap(session, None, zero + 1, episode, live, q, legal)
    prev, target = seen.pop()
    assert prev.active.tolist() == [True, False]
    assert target[0] == x[0, 0] + .25
    book = book.record(zero + 1, x + 1, zero, x[:, 1], episode, live, zero - 1)
    assert book.pending.state.shape == (4, 17)
    assert book.pending.linked.tolist() == [True, False, False, False]
    assert torch.equal(book.pending.issuer[0], x[0, :12])
    assert torch.equal(book.pending.state[1], x[1])
    assert torch.equal(book.pending.state[3], x[1] + 1)
    labels = torch.tensor([[.5, .25], [.125, .75]])
    session.finish_online = lambda net: None
    book.close(session, None, labels, 0.)
    final, targets = seen.pop()
    assert final.active.tolist() == [True, True, False, True]
    # Check the exact episode-to-lane mapping after terminal compression.
    expected = torch.stack((x[0, 1], x[1, 0], x[1, 1]))
    losses = torch.tensor([.5, .125, .75])
    assert torch.equal(targets[final.active], expected + .5 * losses / (1. + losses))


def test_online_td_updates_all_executed_commands_once_and_keeps_others_intact():
    critic = OperatorCritic(('read', 'act', 'bind', 'unused'), 12, normalized=False)
    network = NS(critic=critic, field_width=0, downward=None)
    x = torch.rand(2, 12)
    book = OnlineCredit.empty(x, 2, 12, 0).parallel(1)
    zero = torch.zeros(2, dtype=torch.long)
    live = zero == 0
    step = LocalTrainingStep(.01)
    step.begin_online(network)
    init = critic.bias.clone()
    for turn in range(3):
        clock = zero + turn
        q = critic(x)
        book.bootstrap(step, network, clock, zero, live, q, q.isfinite())
        book = book.record(clock, x, zero, x[:, 0], zero, live, zero + 1,
                           torch.tensor([[2, -1, -1], [-1, -1, -1]]))
    book.close(step, network, torch.rand(2), 0.)
    assert torch.equal(critic.bias, init)
    step.publish_offline()
    assert critic.coverage.tolist() == [6, 6, 3, 0, 0]
    assert torch.equal(critic.bias[3:], init[3:])
    assert (critic.bias[:3] != init[:3]).all()


def test_online_control_credits_only_the_previous_issuer(monkeypatch):
    import LocalLearning
    critic = OperatorCritic(('read',), 12, normalized=True)
    network = NS(critic=critic, field_width=4, downward=object())
    step = LocalTrainingStep(.01)
    step.begin_online(network)
    sent = []
    monkeypatch.setattr(LocalLearning, 'real_target',
                        lambda _, x, y, submit: sent.append((x, y)))
    def correction(state, action, goal, active, *, op_inverse, input_role):
        assert input_role == 'control'
        return (state.new_zeros(len(state), 8, 12), state.new_zeros(len(state), 1, 8),
                state.new_zeros(len(state), 2), active[:, None] * state.new_ones(len(state), 4))
    monkeypatch.setattr(critic, 'corrections', correction)
    x = torch.rand(2, 12)
    zero = torch.zeros(2, dtype=torch.long)
    live = zero == 0
    book = OnlineCredit.empty(x, 4, 12, 5)
    book = book.record(zero, x, zero, x[:, 0], zero, live, zero - 1)
    episode = torch.tensor([1, 0])
    book.bootstrap(step, network, zero + 1, episode, live, critic(x), torch.ones(2, 2, dtype=torch.bool))
    book = book.record(zero + 1, x + 1, zero, x[:, 0], episode, live, zero - 1)
    book.close(step, network, torch.rand(2), 0.)
    assert not sent[0][1].any()
    source, dx = sent[-1]
    assert torch.equal(source[1], x[1, :5])
    assert dx[1].eq(1).all()
    assert not dx[[0, 2, 3]].any()


def test_gap_settles_immediate_cost_without_borrowing_a_later_successor():
    x = torch.rand(2, 7)
    zero = torch.zeros(2, dtype=torch.long)
    live = zero == 0
    book = OnlineCredit.empty(x, 2, 7, 3)
    book = book.record(zero, x, zero, x[:, 0], zero, live, zero - 1)
    calls = []
    session = NS(cost_credit=lambda _, event, target: calls.append((event, target)))
    book.bootstrap(session, None, zero + 2, zero, live, x, x.isfinite())
    decision, target = calls.pop()
    assert decision.active.all()
    assert torch.equal(target, x[:, 0])
    book = book.record(zero + 2, x, zero, x[:, 1], zero, live, zero - 1)
    assert not book.pending.linked.any()


def test_packed_pages_cache_logs_only_for_the_current_lane_and_preserve_credit():
    critic = OperatorCritic(('read', 'write'), 64)
    net = NS(critic=critic)
    x = torch.randn(4, 64)
    z = torch.zeros(4, dtype=torch.long)
    full = OnlineCredit.empty(x, 8, 64, 32, critic=critic)
    compact = OnlineCredit.empty(x, 8, 64, 32, critic=critic, batch=4)
    seen = []
    session = NS(cost_credit=lambda net, event, target: seen.append((event, target)),
                 finish_online=lambda net: None)

    def compare():
        (a, y), (b, z) = seen
        assert torch.equal(y, z) and torch.equal(a.active, b.active)
        for left, right in zip(a, b, strict=True):
            if left is not None:
                torch.testing.assert_close(left[a.active], right[b.active], rtol=0, atol=0)
        seen.clear()

    episode = torch.tensor([0, 1, 0, 1])
    for tick, ep in enumerate((z, z, episode, episode)):
        state = x + tick
        q, *receipt = critic.evaluate(state)
        active = (z == 0) if tick != 1 else episode.bool()
        for book in (full, compact):
            book.bootstrap(session, net, z + tick, ep, active, q, q.isfinite())
        compare()
        args = (z + tick, state, z, state[:, 0], ep, active, z - 1)
        full = full.record(*args, receipt=receipt)
        bank = compact.pending.state
        compact = compact.record(*args, write_if=True, receipt=receipt)
        assert compact.pending.state is bank
    for book in (full, compact):
        book.close(session, net, x[:, :2], 0.)
    compare()


def test_deployment_pending_logs_do_not_scale_with_drain_pages():
    like = torch.empty(0)
    critic = NS(cost_pi=torch.empty(61, 8, 8))
    book = OnlineCredit.empty(like, 48 * 8, 34730, 34667, critic=critic, batch=48)
    assert book.pending.logs is None
    assert book.live_logs.shape == (48, 2, 34730)
    assert sum(x.nbytes for x in (*book.pending, book.live_logs) if x is not None) < 120 * 2**20
