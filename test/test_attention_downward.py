"""Compact emphasis, sensory contact and temporal ownership."""
from dataclasses import dataclass
from types import SimpleNamespace as NS

import torch

import GraphPump as pump
from ConceptGeometry import Geometry
from HostReads import HostReads, accelerator_rules


def test_highlight_steers_next_encounter_and_keeps_the_observation():
    from SensoryCortex import select
    from Salience import visualize
    from test_cs_sparse_weights import _cs, _mint_row
    from test_open_attend import _order_zero
    from symbol_fixtures import readable

    owner = _cs(nS=128, order=3)
    seats = [_mint_row(owner, 0, owner.new_concept()) for _ in range(2)]
    readable(owner, *seats)
    _order_zero(owner, (seats[0], 0, 1.), (seats[1], 1, 1.))
    geometry = Geometry(torch.tensor(seats), torch.ones(2, dtype=torch.bool), None, (2,))
    reader = NS(_walk_state=NS(owner=owner), model=NS(languageSpace=NS(TREE_OPERATORS=[])))
    current = torch.zeros(2, owner.nVectors, 2)
    inputs = NS(current=current)
    live = torch.tensor([True, False])
    tick = pump.Descent(reader, inputs, inputs, None, None, live, None, (), None)
    from AttentionNetwork import AttentionNetwork
    from LookNetwork import sigma_pi_stack
    head = sigma_pi_stack(4, 4, 4)
    with torch.no_grad():
        head.stages[0].pi.raw.fill_(.25)
        head.stages[-1].sigma.weight[1].fill_(1.)
    net = NS(encoding=NS(concept_dim=2, order_caps=(2,)), downward=head,
             write_start=torch.tensor(-6.), SIGMA_PI_LOGIT_SCALE=AttentionNetwork.SIGMA_PI_LOGIT_SCALE,
             _directions=lambda like: (torch.eye(2),))
    emphasis = AttentionNetwork.emphasis(net, torch.ones(2, 4))
    assert (emphasis.sum((1, 2)) <= 1.).all()
    command = pump.intent(pump.highlight(tick, emphasis, geometry, live))
    assert not current.any() and not command.source[:, 1].any()
    expected = visualize(owner, command.source, [0, 1]).squeeze(2)
    drive = torch.zeros(2, 2, 65)
    drive[0, :, :-1] = 1
    drive[1, :, -1] = 1
    bank = NS(indexed=NS(factors=(drive,)))
    own = torch.ones(2, 65)
    index = torch.arange(65).expand(2, -1)
    chosen, _ = select(bank, own, expected, None, None, index, own.bool(), 64)
    assert chosen[:, -1].tolist() == [64, 63]

    @dataclass
    class Percepts:
        values: torch.Tensor

    raw = Percepts(torch.stack((drive, torch.zeros_like(drive)), -1))
    contact = pump.gate(raw, expected, 1.)
    assert contact.values[1, 0, -1, 0] > 0
    assert not contact.values[0].any()

    # A clean peer still contributes an order-zero sample. The transient
    # request supplies expectation but never becomes its own observation.
    from SentenceAttends import LookInputs
    inputs = LookInputs.of(None, current.clone(), None, current, None, None, None, None)
    reader._walk_state.bank = NS(row_ids=torch.arange(2))
    reader._walk_state.attention_network = NS(viterbi_credit=True)
    receipts = []
    tick = tick._replace(inputs=inputs, before=inputs, active=torch.ones_like(live),
                         observed=raw, learning=receipts)
    edited = pump.intent(pump.highlight(tick, emphasis, geometry, live))
    _, _, expected, _ = pump.manifest(edited._replace(down=edited.source))
    assert expected[1, 0, 0] > 0
    assert len(receipts) == 1
    _, observations, _, decoded, down = receipts[0][2]
    assert observations[:, 1].any()
    assert not any(x[:, 0].any() for x in (observations, decoded, down))
    assert not tick.before.current.any()


def test_single_descent_silent_start_and_live_seat_limit(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from Assessment import begin_echo_lesson
    model = lesson(tmp_path, monkeypatch, 'look enqueue imagine act done',
                   architecture_overrides={'attentionDownward': 'true'})
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        net = model.attention_network
        assert net.field_width <= 64
        events = []
        def trace(name):
            original = getattr(pump, name)
            def call(*args, **kwargs):
                events.append(name)
                if name == 'highlight':
                    command, emphasis, geo, issuing = args
                    assert emphasis.shape == (len(issuing), len(geo.rows), 2)
                    assert not emphasis.any()
                    highlighted = original(*args, **kwargs)
                    assert torch.equal(highlighted.highlighted[0].squeeze(2).transpose(0, 1),
                                       command.inputs.current)
                    return highlighted
                return original(*args, **kwargs)
            monkeypatch.setattr(pump, name, call)
        for name in ('cognize', 'highlight', 'imagine'):
            trace(name)
        model.understand(model.inputSpace.prepInput(['alpha']))
        basis = net._directions(net.write_start)
        assert net._directions(net.write_start) is basis
        assert all(w.shape[1] == net.field_rank for w in basis)
        fields = torch.randn(2, net.encoding.fields_width)
        h = torch.randn(2, net.width)
        compiled = torch.compile(net.downward_read, backend='eager', fullgraph=True)
        with torch.no_grad():
            expected = net.downward_read(h, fields, basis)
            observed = compiled(h, fields, basis)
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        assert events and events == ['cognize', 'highlight', 'imagine'] * (len(events)//3)
    finally:
        model.End()


def test_field_credit_stops_at_rollover(monkeypatch):
    import LocalLearning as learning
    from AttentionNetwork import OperatorCritic
    from LookNetwork import sigma_pi_stack
    from ViterbiCredit import CostTape
    critic = OperatorCritic(('a',), 12, normalized=True)
    network = NS(critic=critic, downward=sigma_pi_stack(4, 4, 4), write=None, width=4, field_width=4)
    state = torch.rand(3, 2, 12)
    tape = CostTape.empty(state, 3, 2, 12)._replace(
        state=state, active=torch.tensor([[True, True], [True, True], [False, True]]),
        episode=torch.tensor([[0, 0], [0, 1], [0, 1]]))
    dx = torch.zeros_like(state)
    dx[:, :, -7:-3] = .5
    monkeypatch.setattr(learning, 'cost_proposals', lambda *a: (torch.zeros_like(critic.coverage), dx))
    corrections = []
    original = learning.real_target
    def capture(stack, x, delta, submit):
        corrections.append(delta.clone())
        return original(stack, x, delta, submit)
    monkeypatch.setattr(learning, 'real_target', capture)
    update = learning.LocalTrainingStep(.1)
    with accelerator_rules(), HostReads() as reads:
        update.cost_credit(network, tape, tape.cost)
    reads.assert_boundary()
    assert corrections[0][:, 0].tolist() == [.5, 0., 0., .5]
    update.publish_offline()
    assert network.downward.stages[-1].sigma.weight.abs().sum() > 0


def test_chunked_cost_proposals_matches_full():
    import LocalLearning as learning
    from AttentionNetwork import OperatorCritic
    from ViterbiCredit import CostTape
    gen = torch.Generator().manual_seed(7)
    critic = OperatorCritic(('a', 'b', 'c'), 12, hidden=8, normalized=True)
    T, B = 6, 3
    state = torch.randn(T, B, 12, generator=gen)
    action = torch.randint(0, 3, (T, B), generator=gen)
    active = torch.rand(T, B, generator=gen) > 0.25
    cost = torch.randn(T, B, generator=gen) * 0.2
    episode = torch.zeros(T, B, dtype=torch.long)
    episode[3:, 1] = 1
    tape = CostTape.empty(state, T, B, 12)._replace(
        state=state, action=action, active=active, episode=episode, cost=cost)
    targets = cost * 0.5
    full_bufs = [torch.zeros_like(p) for p in (critic.cost_pi, critic.cost_sigma, critic.bias)]
    chunk_bufs = [torch.zeros_like(p) for p in (critic.cost_pi, critic.cost_sigma, critic.bias)]
    cov_full, dx_full = learning.cost_proposals(critic, tape, targets, full_bufs, chunk_rows=10**9)
    cov_chunk, dx_chunk = learning.cost_proposals(critic, tape, targets, chunk_bufs, chunk_rows=4)
    torch.testing.assert_close(cov_chunk, cov_full, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dx_chunk, dx_full, atol=1e-5, rtol=1e-5)
    for got, ref in zip(chunk_bufs, full_bufs, strict=True):
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_downward_field_projection_has_paired_orthogonal_ports():
    from AttentionNetwork import AttentionNetwork
    net = NS(field_rank=8)
    basis = AttentionNetwork._project(net, torch.eye(156))
    torch.testing.assert_close(basis.T @ basis, torch.eye(8))
    fields = torch.randn(2, 4, 2, 156)
    torch.testing.assert_close(AttentionNetwork._project(net, fields), fields @ basis)


def test_scan_follows_learned_cut_without_inventing_motor_evidence():
    from SensoryCortex import fixation_gain

    # Two letter addresses, an intact bracket without a motor row and a
    # second intact bracket. Backward adjacency reverses the preference.
    span = torch.tensor([[[0, 1], [1, 2], [0, 2], [2, 4]]])
    parent = torch.tensor([[0, 0, 0, 1]])
    brackets = span[:, 2:]
    native = torch.tensor([[True, True, False, False]])
    support = torch.ones_like(parent, dtype=torch.float)
    live = torch.ones(1, 2, dtype=torch.bool)
    cursor = torch.zeros(1, 2, dtype=torch.long)
    for drive, target in ((0., 0), (2., 2), (-2., 3)):
        mask, gain = fixation_gain(native, support, parent, live, span, torch.tensor(drive),
                                   brackets, cursor)
        assert (mask * gain).argmax() == target
    live[:, 0] = False
    mask, gain = fixation_gain(native & live[:, :1], support, parent, live, span,
                               torch.tensor(2.), brackets, brackets[:, 0])
    assert (mask * gain).argmax() == 3
    assert not native[:, 2:].any()


def test_scan_evidence_is_private_until_successful_delivery():
    from AttentionNetwork import AttentionNetwork
    from BreakPacket import BreakPacket
    import pytest

    net = NS(scan_counts=torch.zeros(2))
    spans = torch.tensor([[[0, 3], [3, 4], [4, 6]]])
    live = torch.ones(1, 3, dtype=torch.bool)
    packet = BreakPacket()
    with pytest.raises(ValueError, match='invalid scan'):
        with packet.training_brick(1, 'cpu', queued=True):
            AttentionNetwork.observe_adjacency(net, spans, live)
            packet.require(torch.tensor(False), 'invalid scan')
    assert not net.scan_counts.any()
    with packet.training_brick(1, 'cpu', queued=True):
        AttentionNetwork.observe_adjacency(net, spans, live)
        assert not net.scan_counts.any()
    assert torch.equal(net.scan_counts, torch.tensor([2., 0.]))


def test_chunked_critic_power_gather_has_bounded_workspace():
    from torch.utils._python_dispatch import TorchDispatchMode
    from AttentionNetwork import OperatorCritic
    from LocalLearning import cost_proposals
    from ViterbiCredit import CostTape

    # The projected coordinates stay bounded even when the vocabulary grows.
    # Two witness ports share each lane and the chunk boundary is a whole tick.
    width = 64 + 64 + 24 + 64 + 3
    critic = OperatorCritic(('read', 'combine'), width, normalized=True)
    state = torch.randn(24, 48, width)
    tape = CostTape.empty(state, 24, 48, width)
    tape.state.copy_(state)
    tape.action.zero_()
    tape.active.fill_(True)
    sizes = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.index_select.default and args[0] is critic.cost_pi:
                sizes.append(out.nbytes)
            return out

    buffers = [torch.zeros_like(p) for p in (critic.cost_pi, critic.cost_sigma, critic.bias)]
    with Observe():
        cost_proposals(critic, tape, torch.rand(24, 48), buffers, chunk_rows=2048)
    assert max(sizes) == 21 * 48 * 2 * 8 * width * 4
