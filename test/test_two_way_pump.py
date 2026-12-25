"""Invariants for local credit and the lag-one pump."""
from types import SimpleNamespace as NS

import torch


def test_terminal_range_survives_a_full_horizon_and_preserves_relative_steps():
    from credit_reference import Trajectory
    tape = Trajectory.empty(torch.empty(0), 64, 2, 4)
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
    from credit_reference import Trajectory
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
        tape = Trajectory.empty(state, 1, 2, 8)._replace(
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


def test_direct_return_resets_only_departing_lanes():
    from GraphPump import Pump
    issued = Pump(torch.rand(3, 2, 2), torch.rand(8, 2, 2), torch.rand(2, 4),
                  region=torch.randint(10, (2, 2)), request=torch.rand(2, 8, 2))
    opening = issued._replace(expected=torch.ones_like(issued.expected),
                              focus=torch.ones_like(issued.focus))
    reset = issued.reset(torch.tensor([True, False]), opening)
    for key in ('expected', 'focus'):
        assert torch.equal(getattr(reset, key)[:, 0], getattr(opening, key)[:, 0])
        assert torch.equal(getattr(reset, key)[:, 1], getattr(issued, key)[:, 1])
    for key in ('region', 'feedback', 'request'):
        assert not getattr(reset, key)[0].any()
        assert torch.equal(getattr(reset, key)[1], getattr(issued, key)[1])


def test_dyadic_contraction_and_opening_choice():
    from GraphPump import opening_signals
    from SensoryField import combine_top_down, blend_errors
    x = torch.linspace(0., 1., 257)
    z, mental, world = blend_errors(x, x, b=9.)
    assert (z[1:-1] < x[1:-1]).all()
    assert z[-1] == 1 and mental[-1] == world[-1] == 0
    assert not combine_top_down(torch.zeros_like(x), x, b=9., alpha=0.).any()
    for on in (False, True):
        for flag in (False, True):
            signals = opening_signals(NS(opening_everything=flag, two_way_pump=on),
                NS(bank=NS(row_ids=torch.arange(3))), NS(current=torch.rand(2, 3, 2)), None)
            assert all(torch.all(v == float(flag)) for v in signals)


def test_will_cannot_create_observations_or_update_world_weights():
    from SensoryField import combine_top_down
    from GraphPump import WorldReceipts
    from LocalLearning import sigma_updates
    absent = torch.zeros(2)
    goal = torch.tensor([1., 0.])
    assert torch.equal(combine_top_down(absent, goal), absent)
    assert torch.equal(goal - absent, goal)
    assert torch.equal(combine_top_down(torch.ones(2), goal, alpha=.5, mode="multiplicative"), goal)
    assert torch.equal(combine_top_down(torch.ones(2), torch.ones(2)), torch.ones(2))
    sink = []
    error = goal.view(1, 1, 1, 2)
    # Even a nonzero delay/bias input must receive no weight change.
    WorldReceipts(sink, torch.tensor([False])).append(
        (None, 1, (None, error, None, torch.ones_like(error), None, error, None, ())))
    _, masked, _, inputs, _, logs, _, _ = sink[0][2]
    assert not logs.any()
    valid = torch.ones(1, dtype=torch.bool)
    for update in sigma_updates(inputs, valid, masked, valid, torch.tensor([0]), 1, True):
        assert not update.any()


def test_two_way_real_ascent_uses_the_matching_held_orders(monkeypatch, tmp_path):
    import GraphPump
    from pathlib import Path
    from Models import BaseModel
    from data import Data, SentenceStreamDataset
    from Assessment import begin_echo_lesson
    from test_item10_sentence_bricks import _install_space_cut
    config = tmp_path / 'stagger.xml'
    base = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    config.write_text(base.read_text().replace('<architecture>',
        '<architecture><twoWayPump>true</twoWayPump>').replace('<training>',
        '<training><noBackprop>true</noBackprop><sigmaPiCostCritic>true</sigmaPiCostCritic>'))
    model, _ = BaseModel.from_config(str(config), data=Data())
    try:
        assert model.two_way_pump
        begin_echo_lesson(model, include_act=True)
        model.environment.teacher = None
        model.train()
        model.ergodic = False
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        data = model.inputSpace.data
        data.train_input = ['alpha beta', 'gamma']
        ds = SentenceStreamDataset(data.train_input, 1)
        monkeypatch.setattr(data, 'has_supervised_outputs', False)
        monkeypatch.setattr(data, 'data_loader', lambda *a, **kw: NS(dataset=ds))
        ascent, descent = model.forward, model.reverse
        issued, received, gates, resets = [], [], [], {}
        from SentenceAttends import Attends
        clocks = []
        pump_up = Attends._pump_up
        def observe(reader, state, rounds, inputs, carry, tree, live, sent_idx, active, *args):
            clocks.append(active.clone())
            return pump_up(reader, state, rounds, inputs, carry, tree, live, sent_idx, active, *args)
        monkeypatch.setattr(Attends, '_pump_up', observe)
        reset = GraphPump.Pump.reset
        def rollover(pump, mask, opening):
            resets[len(received)] = (mask.detach().clone(), opening.expected.clone())
            return reset(pump, mask, opening)
        monkeypatch.setattr(GraphPump.Pump, 'reset', rollover)
        def up(cmd, *a, **kw):
            result = ascent(cmd, *a, **kw)
            if isinstance(cmd, GraphPump.Ascent):
                gates.append(cmd.expectation.clone())
                issued.append(result[-1])
            return result
        def down(cmd, *a, **kw):
            result = descent(cmd, *a, **kw)
            if isinstance(cmd, GraphPump.Descent):
                received.append((cmd.held, result[2].clone()))
            return result
        monkeypatch.setattr(model, 'forward', up)
        monkeypatch.setattr(model, 'reverse', down)
        # The eager CPU shortcut can retire a two-action sentence before
        # its first delayed gate is read. Exercise the device schedule.
        from HostReads import accelerator_rules
        with accelerator_rules():
            model.runEpoch(optimizer=model.getOptimizer(), batchSize=1, split='train', max_batches=1)
        assert len(issued) == len(received) >= 3
        for sent, (held, _) in zip(issued, received, strict=True):
            assert held and all(x is y for x, y in zip(held, sent, strict=True))
        for index, gate in enumerate(gates[1:], 1):
            expected = received[index - 1][1]
            # A rollover invalidates the outgoing episode.
            for turn in (index,):
                if turn in resets:
                    mask, opening = resets[turn]
                    expected = torch.where(mask[None, :, None], opening, expected)
            # The fixed schedule still evaluates padding after the lane
            # closes, but choose_each must freeze the carry there.
            expected = torch.where(clocks[index - 1][None, :, None], expected, gates[index - 1])
            assert torch.equal(gate, expected.clamp(0, 1)), index
    finally:
        model.End()


def test_concurrent_cost_chunks_split_a_wide_time_slab_without_splitting_actions():
    from credit_reference import Trajectory
    from AttentionNetwork import OperatorCritic
    from LocalLearning import cost_proposals
    net = OperatorCritic(('a', 'b', 'c'), 12, hidden=8, normalized=True)
    tape = Trajectory.empty(torch.empty(0), 2, 9, 12).parallel(8)
    tape.state.normal_()
    tape.action.random_(0, 3)
    tape.concurrent.random_(-1, 3)
    tape.active.fill_(True)
    targets = torch.rand_like(tape.cost)
    def evaluate(limit):
        buffers = [torch.zeros_like(p) for p in (net.cost_pi, net.cost_sigma, net.bias)]
        return (*cost_proposals(net, tape, targets, buffers, chunk_rows=limit), *buffers)
    torch.testing.assert_close(evaluate(24), evaluate(1024))


def test_binding_interaction_needs_four_matched_prefixes():
    from learning_factorial import binding_interaction, contrasts
    def pair(count, loss):
        return [dict(lane_counts=[n], words=4, input_reconstruction=loss) for n in (1, count)]
    cells = {'1000': pair(1, .5), '1001': pair(1, .625),
             '1010': pair(2, .25), '1011': pair(2, .5)}
    assert binding_interaction(contrasts(cells)) == {'10': [.125, None]}
    del cells['1001']
    assert binding_interaction(contrasts(cells)) == {}


def test_one_clock_field_credit_requires_a_live_unbroken_episode(monkeypatch):
    import LocalLearning as learning
    from AttentionNetwork import OperatorCritic
    from credit_reference import Trajectory
    critic = OperatorCritic(('read',), 12, normalized=True)
    network = NS(critic=critic, downward=object(), write=None, width=4, field_width=4, field_delay=1)
    state = torch.rand(3, 3, 12)
    tape = Trajectory.empty(state, 3, 3, 12)._replace(
        state=state, active=torch.tensor([[True]*3, [True, True, False], [True]*3]),
        episode=torch.tensor([[0, 0, 0], [0, 0, 0], [0, 1, 0]]))
    dx = torch.zeros_like(state)
    dx[2, :, -7:-3] = .5
    monkeypatch.setattr(learning, 'cost_proposals', lambda *a, **kw: (torch.zeros_like(critic.coverage), dx))
    signals = []
    monkeypatch.setattr(learning, 'real_target', lambda _, x, change, submit: signals.append((x, change)))
    learning.LocalTrainingStep(.01).cost_credit(network, tape, tape.cost)
    (issued, correction), = signals
    assert torch.equal(issued, state[:-1, :, :4].flatten(0, 1))
    assert not correction[:3].any()
    assert torch.equal(correction[3:], torch.tensor([[.5]*4, [0.]*4, [0.]*4]))


def test_rational_corners_and_mirror_errors():
    from SensoryField import blend_errors, combine_top_down
    states = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    i, o = states[:, None], states[None]
    for b, alpha in ((1., 0.), (0., 0.), (2., 1.), (0., 3.)):
        z, mind, world = blend_errors(i, o, b=b, alpha=alpha)
        assert ((0 <= z) & (z <= 1)).all()
        assert torch.equal(z, combine_top_down(o, i, b=alpha, alpha=b))
        assert torch.equal(mind, (b*(i-o) + o*(i-1))/(b+1+alpha))
        assert torch.equal(world, (alpha*(o-i) + i*(o-1))/(b+1+alpha))
    z, mind, world = blend_errors(i, o)
    assert not z[0].any() and torch.equal(mind[0], -states)
    assert torch.equal(z[:, 0], states / 2)
    assert torch.equal(z[:, -1], states) and not world[:, -1].any()
    assert torch.equal(combine_top_down(i, o, alpha=.5, mode='linear'), (i+o)/2)
    assert torch.equal(combine_top_down(i, o, alpha=.5, mode='quadratic'), (i+o+2*i*o)/4)


def test_open_awareness_is_identity_at_both_interfaces():
    from types import SimpleNamespace
    from GraphPump import opening_signals
    from SensoryField import blend_errors
    x = torch.linspace(0, 1, 34).view(1, 17, 2)
    sensory, conceptual = opening_signals(SimpleNamespace(two_way_pump=True),
        SimpleNamespace(bank=SimpleNamespace(row_ids=torch.arange(17))),
        SimpleNamespace(current=x), None)
    for o in (sensory, conceptual):
        z, _, world = blend_errors(x.transpose(0, 1), o)
        assert torch.equal(z, x.transpose(0, 1)) and not world.any()


def test_pyramid_preserves_small_coarse_matches_in_single_precision():
    from PyramidMatch import match
    # A unit match at every level, plus two separate signals of one ULP.
    # The displacement by 1 matches at cell sizes >= 2, by 4 at sizes >= 8.
    # They contribute (1/2 + 1/8) ULP, which rounds up when combined.
    eps = torch.finfo(torch.float32).eps
    put = torch.zeros(1, 16, 3)
    put[0, 0] = torch.tensor([1., eps, eps])
    wanted = torch.zeros_like(put)
    wanted[0, 0, 0] = 1
    wanted[0, 1, 1] = wanted[0, 4, 2] = eps
    score, _ = match(put, wanted, [1])
    assert torch.equal(score, put.new_tensor([1 + eps]))


def test_returned_request_measures_only_its_own_ascent_and_clears_on_rollover():
    from GraphPump import Pump
    x = torch.zeros(2, 3, 2)
    opening = Pump(x.transpose(0, 1), x.transpose(0, 1), torch.zeros(2, 4),
                   region=torch.zeros(2, 2), request=x)
    live = torch.tensor([True, True, False])
    assert not opening.mental_error(x, live).any()
    returned = opening._replace(request=x + .75)
    seen = x + .5
    seen[:, 2] = 0
    assert torch.equal(returned.mental_error(seen, live), torch.full((2,), .25))
    reset = returned.reset(torch.tensor([True, False]), opening)
    assert torch.equal(reset.mental_error(seen, live), torch.tensor([0., .25]))
    assert torch.equal(reset.mental_error(x, live), torch.tensor([0., .75]))


def test_beta_preserves_the_world_and_quiet_requests_stay_quiet():
    from dataclasses import make_dataclass
    from GraphPump import focus_idea, gate
    from BasicPercepts import occurrence_gate
    from SensoryField import world_weight
    assert world_weight(0.) == float('inf') and world_weight(.1) == 9.
    values = torch.ones(3, 2, 1, 2)
    field = make_dataclass('Field', ['values'])(values)
    quiet = values[:, :, 0] * 0.
    for beta in (0., .1):
        passed = values * (1-beta)
        assert torch.equal(gate(field, quiet, beta, two_way=True).values, passed)
        assert torch.equal(occurrence_gate(values, quiet, None, beta, two_way=True), passed)
    geometry = NS(live=torch.ones(3, dtype=torch.bool), order_widths=(3,))
    emphasis = quiet.transpose(0, 1) + 1.e-7
    assert torch.equal(focus_idea(emphasis, geometry), emphasis)


def test_world_receipts_mask_only_the_changed_physical_rows():
    from GraphPump import WorldReceipts, altered_rows
    field = torch.ones(2, 6, 2)
    source = field.transpose(0, 1).unsqueeze(2).clone()
    source[4, 0] = 0
    tick = NS(inputs=NS(current=field), highlighted=(source, torch.tensor([True, False])))
    space = NS(_concept_allocator=NS(layer=lambda _: NS(order_start=lambda _: 3)))
    sink = []
    error = torch.ones(2, 2, 1, 2)
    WorldReceipts(sink, torch.tensor([True, True]), altered_rows(tick)).append(
        (space, 1, (torch.tensor([1, 0]), error, None, None, None, error, None, ())))
    expected = error.clone()
    expected[0, 0] = 0
    assert torch.equal(sink[0][2][1], expected)


def test_world_switch_never_changes_the_matched_inverse(monkeypatch):
    import Salience
    from GraphPump import Descent, WorldReceipts
    from Language import OperatorControl
    from Spaces import ConceptualSpace
    assert {'nothing', 'everything'} <= set(OperatorControl.TREE_OPERATORS)
    source = torch.rand(4, 2, 1, 2)
    before = NS(observed=None, current=source.squeeze(2).transpose(0, 1))
    session = NS(active=True, receipts=[])
    model = NS(training=True, no_backprop=True, _inverse_session=session)
    held = (torch.rand_like(source),)
    def imagine(owner, requests, **kw):
        assert isinstance(kw['learning'], WorldReceipts)
        assert kw['held'] is held
        return (requests[0] - held[0],)
    monkeypatch.setattr(Salience, 'imagine', imagine)
    for feedback in (False, True):
        model.two_way_pump = feedback
        tick = Descent(NS(model=model), before, before, None, None,
                       torch.ones(2, dtype=torch.bool), None, (), None,
                       source=source, held=held)
        result = ConceptualSpace.descend(NS(), tick)
        assert torch.equal(result.down, source - held[0])
