"""Invariants for local credit and the staggered pump."""
from types import SimpleNamespace as NS

import torch


def test_terminal_range_survives_a_full_horizon_and_preserves_relative_steps():
    from ViterbiCredit import CostTape
    tape = CostTape.empty(torch.empty(0), 64, 2, 4)
    tape.active.fill_(True)
    tape.cost[0] = .25
    tape.cost[1] = .5
    cost = tape.returns(torch.tensor([0., 1.]), 64, 1.)
    torch.testing.assert_close(cost[:, 1] - cost[:, 0], torch.full((64,), .4))
    torch.testing.assert_close(cost[1, 0], 2 * (cost[0, 0] - cost[1, 0]))
    tape.cost.fill_(1.)
    torch.testing.assert_close(tape.returns(torch.ones(2), 64, 1.)[0], torch.full((2,), .8))


def test_control_reduces_positive_cost_even_when_critic_underestimates_it():
    from AttentionNetwork import OperatorCritic
    from LocalLearning import cost_proposals
    from ViterbiCredit import CostTape
    for normalized in (True, False):
        critic = OperatorCritic(('read',), 8, normalized=normalized)
        critic.cost_pi[0].copy_(torch.eye(8))
        critic.cost_sigma[0].fill_(.1)
        state = torch.full((2, 8), .25)
        action = torch.zeros(2, dtype=torch.long)
        live = torch.tensor([True, False])
        goal = torch.full((2,), .7)
        assert 0 < critic(state)[0, 0] < goal[0]
        fit = critic.corrections(state, action, goal, live, input_role='fit')
        control = critic.corrections(state, action, goal, live, input_role='control')
        for a, b in zip(fit[:3], control[:3]):
            assert torch.equal(a, b)
        assert (fit[-1][0] > 0).all() and (control[-1][0] < 0).all()
        assert not control[-1][1].any()
        assert critic(state + control[-1])[0, 0] < critic(state)[0, 0]
        tape = CostTape.empty(state, 1, 2, 8)._replace(
            state=state[None], action=action[None], active=live[None])
        dest = [torch.zeros_like(p) for p in (critic.cost_pi, critic.cost_sigma, critic.bias)]
        _, dx = cost_proposals(critic, tape, goal[None], dest)
        torch.testing.assert_close(dx[0], control[-1])


def test_stm_is_not_an_ascent_input_or_an_implicit_descent_seed(monkeypatch, tmp_path):
    import GraphPump as pump
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from Memory import STMChunks as C
    model = lesson(tmp_path, monkeypatch, 'look enqueue imagine act done')
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        stm = model.conceptualSpace.stm
        old = pump.cognize
        checked = []
        from SigmaPiOperator import divider, DivisiveState
        gains = []
        divide = divider.forward
        def observe(*args, **kwargs):
            values, receipt = divide(*args, **kwargs)
            gains.append(receipt.scale() if isinstance(receipt, DivisiveState) else receipt)
            return values, receipt
        monkeypatch.setattr(divider, 'forward', observe)
        def probe(owner, tick):
            original = stm.state
            saved = tuple(v.clone() for v in original)
            gains.clear()
            result = old(owner, tick)
            baseline = tuple(gains)
            gains.clear()
            assert all(torch.equal(a, b) for a,b in zip(saved, stm.state, strict=True))
            try:
                original[C.BUFFER].fill_(1.)
                original[C.READ].fill_(1.)
                repeated = old(owner, tick)
                assert baseline
                for a, b in zip(baseline, gains, strict=True):
                    assert torch.equal(a, b)
                assert torch.equal(result[0].evidence, repeated[0].evidence)
                checked.append(len(gains))
            finally:
                original[C.BUFFER].copy_(saved[C.BUFFER])
                original[C.READ].copy_(saved[C.READ])
            return result
        monkeypatch.setattr(pump, 'cognize', probe)
        with torch.no_grad():
            model.understand(model.inputSpace.prepInput(['alpha']))
        assert checked
        current = torch.rand(1, 4, 2)
        inputs = NS(current=current)
        reader = NS(model=model, _walk_state=NS(owner=model._concept_owner()))
        command = pump.Descent(reader, inputs, inputs, stm.state, None, torch.ones(1, dtype=torch.bool),
                               torch.tensor([-1]), (), None)
        assert torch.equal(pump.intent(command).source, current.transpose(0, 1).unsqueeze(2))
    finally:
        model.End()
