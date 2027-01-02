"""Narrow Attention topology, local publication and pump isolation."""
from types import SimpleNamespace as NS

import torch

from AttentionNetwork import SparseCritic
from AttentionRF import Downward, ports
from LocalLearning import LocalTrainingStep
from ViterbiCredit import OnlineCredit


def test_nursery_discovers_an_unwired_literal_and_publishes_only_at_break():
    assert Downward(200, 32).stages[0].pi.rf_weights.shape == (200, 8)
    bank = ports(4096, 32)
    assert bank.rf_weights.shape == (32, 8)
    x = torch.zeros(2, 4096)
    x[:, -1] = 1
    assert not (bank.rf_indices == 4095).any()
    assert bank.project(x)[:, bank.seats].gt(0).all()
    original = bank.seats.clone()
    for _ in range(2):
        updates = {}
        bank.learn(x, torch.ones(2, 32), lambda p, change: updates.update({p: p + change}))
        bank.adopt(updates, .25)
        assert not (bank.rf_indices == 4095).any()
        for p, value in updates.items():
            p.copy_(value)
    assert (bank.rf_indices[original] == 4095).any(-1).all()
    assert not torch.isin(original, bank.seats).any()
    assert bank.project(x)[:, original].gt(0).all()
    bank.rf_indices[original] = -1
    for y in bank.products(torch.rand(2, 2, 4096).log()):
        assert not y[:, original].any()


def test_decision_uses_frozen_maps_and_existing_products(monkeypatch):
    import SigmaPiOperator
    critic = SparseCritic(('read', 'write'), 1035, 8, field_width=8, forest=False)
    critic.cost_sigma.fill_(.25)
    net = NS(critic=critic, downward=Downward(1024, 8), field_width=8)
    for layer in (critic.pi, critic.sigma, net.downward.stages[0].pi, net.downward.stages[0].sigma):
        assert layer.rf_indices.size(-1) == 8
        assert layer.candidate_weight.size(-1) == layer.inputs
    step = LocalTrainingStep(.01)
    step.begin_online(net)
    def forbidden(*args, **kwargs):
        raise AssertionError('inverse or replay in a pump')
    monkeypatch.setattr(SigmaPiOperator, 'cost_pi_inverse', forbidden)
    monkeypatch.setattr(SigmaPiOperator.Operator, 'inverse', forbidden)
    x = torch.randn(16, critic.inputs)
    book = OnlineCredit.empty(x, len(x), critic.inputs, 1024, critic=critic)
    zero = torch.zeros(len(x), dtype=torch.long)
    active = zero == 0
    q, *receipt = critic.evaluate(x)
    monkeypatch.setattr(critic, 'memberships', forbidden)
    for turn in range(3):
        clock = zero + turn
        book.bootstrap(step, net, clock, zero, active, q, q.isfinite())
        book = book.record(clock, x, zero, x[:, 0], zero, active, zero + 1, receipt=receipt)
    book.close(step, net, torch.rand(len(x)), 0.)
    assert not critic.coverage.any()
    step.publish_offline()
    assert critic.coverage.tolist() == [48, 48, 0]
    assert net.downward.stages[0].sigma.weight.ne(0).any()


def test_disabled_world_inversion_keeps_live_clock(tmp_path, monkeypatch):
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate
    import GraphPump
    model = lesson(tmp_path, monkeypatch, 'look act done',
                   architecture_overrides={'worldModelInversion': 'false', 'twoWayPump': 'true'})
    try:
        assert not model.world_model_inversion
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        calls = []
        advance = GraphPump.advance
        def observe(*args):
            calls.append(1)
            return advance(*args)
        def forbidden(*args, **kwargs):
            raise AssertionError('unexpected descent')
        monkeypatch.setattr(GraphPump, 'advance', observe)
        monkeypatch.setattr(model.symbolSpace, 'reverse', forbidden)
        model.understand(model.inputSpace.prepInput(['alpha']))
        assert calls
    finally:
        model.End()


def test_tiled_pyramid_preserves_lane_reduction():
    from PyramidMatch import match
    x = torch.rand(5, 1024, 1024)
    y = torch.rand_like(x)
    result = match(x, y, [1, 2])
    for i, expected in enumerate(zip(*(match(a[None], b[None], [1, 2])
                                       for a, b in zip(x, y)))):
        assert torch.equal(result[i], torch.cat(expected))


def test_sparse_checkpoint_preserves_topology_and_products():
    critic = SparseCritic(('first', 'second'), 83, 8, field_width=16, forest=True)
    state = torch.randn(3, 83)
    replica = SparseCritic(('first', 'second'), 83, 8, field_width=16, forest=True)
    replica.load_state_dict(critic.state_dict())
    torch.testing.assert_close(replica(state), critic(state), rtol=0, atol=0)
    compiled = torch.compile(replica.evaluate, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(compiled(state), critic.evaluate(state), rtol=0, atol=0)


def test_native_bank_clocks_survive_repeat_without_mutating_opening():
    from SigmaPiOperator import Operator, counted_scan
    banks = [Operator(torch.eye(3), lazy=True, record=True) for _ in range(2)]
    x = torch.rand(3, 2)
    for op in banks:
        op.bounded_samples = True
        op.sample_live = op.sample_mass = None
    banks[1].record_sample(x, x)

    def tick(state):
        t, = state
        for op in banks:
            op.sample_live = t < 3
            op.record_sample(x, x)
        return (t + 1,)

    def repeat(step, state, count, session, *, standalone):
        opening = state[-1]
        for _ in range(count):
            state = step(state)
        assert opening.tolist() == [1, 2]
        return state

    first = tick((torch.zeros((), dtype=torch.long),))
    end, = counted_scan(NS(repeat=repeat), banks, tick, first, 6, None, standalone=False)
    assert int(end) == 7
    assert [int(op.sample_mass) for op in banks] == [3, 4]


def test_prior_issuer_map_matches_fp32_under_cpu_autocast():
    critic = SparseCritic(('read', 'write'), 267, 8, field_width=8, forest=False)
    critic.normalized = True
    head = Downward(256, 8)
    for p in (critic.cost_sigma, critic.sigma.candidate_weight, head.stages[0].sigma.weight):
        p.uniform_(.01, .1)
    network = NS(critic=critic, downward=head, field_width=8)
    x = torch.rand(4, critic.inputs)
    zero = torch.zeros(len(x), dtype=torch.long)
    active = zero == 0
    q, *receipt = critic.evaluate(x)
    book = OnlineCredit.empty(x, 4, critic.inputs, 256, critic=critic)
    for clock in (zero, zero + 1):
        book = book.record(clock, x, zero, x[:, 0], zero, active, zero + 1, receipt=receipt)

    def update(amp):
        step = LocalTrainingStep(.01)
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
            step.begin_online(network)
            book.close(step, network, x[:, 1], 0.)
        return step.changes[head.stages[0].pi.weight]['Q']
    plain = update(False)
    assert plain.ne(0).any()
    torch.testing.assert_close(plain, update(True), rtol=0, atol=0)


def test_downward_neutral_products_do_not_amplify_roundoff():
    net = Downward(16, 8)
    sigma = net.stages[0].sigma
    with torch.no_grad():
        sigma.rf_weights.fill_(2.**-14)
        sigma.candidate_weight.fill_(2.**-14)
    w = sigma.matrix(0, sigma.inputs)
    inv = net.prepare(torch.eye(8))
    expected = torch.linalg.solve(torch.eye(sigma.inputs) + w.T @ w, w.T)
    torch.testing.assert_close(inv, expected)
    assert 0 < inv.norm() <= w.norm()
    updates = {}
    sigma.learn(torch.full((2, sigma.inputs), 2.**-15), torch.ones(2, 8),
                updates.__setitem__, floor=1.)
    for update in updates.values():
        assert update.abs().max() == 2.**-15


def test_summit_ports_confirm_learned_edges_above_a_dense_tail():
    from SparseGraph import K
    layer = ports(200, 16)
    seats = layer.seats.clone()
    support = torch.arange(200 - K, 200)
    for observation in (1, 2):
        proposed = torch.full_like(layer.candidate_weight, .001)
        proposed[:, support] = torch.linspace(.1, .2, K) * observation
        changes = {layer.candidate_weight: proposed}
        layer.adopt(changes, .01)
        assert torch.equal(layer.seats, seats)
        for buffer, new in changes.items():
            buffer.copy_(new)
        if observation == 1:
            assert torch.equal(layer.seats, seats) and layer.rf_stability.eq(1).all()
            assert layer.candidate_weight.count_nonzero(dim=1).eq(K).all()
    assert torch.equal(layer.rf_indices[seats].sort(1).values, support.expand(len(seats), -1))
    assert torch.equal(layer.seats, seats + 1)


def test_motor_credit_keeps_pre_feedback_observation_per_lane_and_sentence():
    hidden = torch.tensor([[1., 0.], [0., 1.]])
    witness = torch.tensor([[.2], [.7]])
    episode = torch.zeros(2, dtype=torch.long)
    active = torch.ones(2, dtype=torch.bool)
    book = OnlineCredit.empty(hidden, 4, 2, 2)
    book = book._replace(motor_sum=hidden.new_zeros(4, 4))
    book = book.accumulate_motor(episode, hidden, witness, active)
    feedback = torch.ones_like(hidden)
    book = book.accumulate_motor(torch.tensor([0, 1]), feedback, 1 - witness, active)
    torch.testing.assert_close(book.motor_sum[:2, :-1], torch.cat((hidden, witness), 1))
    torch.testing.assert_close(book.motor_sum[3, :-1], torch.cat((feedback[1], 1 - witness[1])))
    assert book.motor_sum[:, -1].tolist() == [2, 1, 0, 1]


def test_sparse_answer_correction_separates_weak_contrasts_under_shared_drive():
    from AttentionRF import SummitHeads
    bank = SummitHeads(8, 15, 1, 1).stages[-1].sigma
    # Common drive dwarfs the cue and the output contrasts. Test both
    # the wide nursery and established rows without changing connectivity.
    x = torch.eye(8)[:3] * .1
    x[:, -1] = 1.
    target = torch.ones(3, 16) * .6
    target[:, :3] += .2 * torch.eye(3)
    before = bank.rf_indices.clone()
    step = LocalTrainingStep(.001)
    bank.settle(x, target, step.answer, step.lr)
    for parameter, update in step.resolve().items():
        parameter.copy_(update)
    output = bank.project(x)
    assert torch.cdist(output, target).argmin(1).tolist() == [0, 1, 2]
    torch.testing.assert_close(output[:, 3:], target[:, 3:])
    assert torch.equal(bank.rf_indices, before)
    assert bank.rf_weights.norm(dim=1).max() < 10


def test_supervised_backup_uses_emission_error_even_for_a_perfect_answer():
    class Receipt(OnlineCredit):
        def close(self, session, network, terminal, inverse_weight):
            return terminal

    net = NS(cortex=object(), sigma_pi_critic=True)
    parts = torch.tensor([[3., 2., 0.], [1., 4., 7.], [.5, .25, 0.]])
    state = Receipt(*OnlineCredit.empty(parts, 3, 3, 3))
    step = LocalTrainingStep(.001)
    charge = step.attention(net, state, parts, answer=torch.tensor([0., .3, 0.]),
                            answer_active=torch.tensor([True, True, False]))
    torch.testing.assert_close(charge, torch.tensor([0., .3, .75]))


def test_affine_summit_backup_inverts_changes_independently_of_offset():
    from AttentionRF import SummitHeads
    heads = SummitHeads(8, 7, 1, 1)
    sigma = heads.stages[-1].sigma
    sigma.rf_weights.uniform_(.01, .1)
    control = torch.rand(8, 4)
    before = heads.prepare(control)
    sigma.bias.fill_(.4)
    assert before.abs().max() > 0
    torch.testing.assert_close(heads.prepare(control), before)


def test_rehearse_answers_publishes_once_per_stationary_pass(tmp_path, monkeypatch):
    from xml.etree import ElementTree as ET
    import LocalLearning
    from Models import BasicModel

    xml = tmp_path / 'train.xml'
    root = ET.Element('WikiOracle')
    for turns in (('a', 'b'), ('c', 'd', 'e')):
        ep = ET.SubElement(root, 'conversation')
        for text in turns:
            turn = ET.SubElement(ep, 'turn', trust='1.0')
            ET.SubElement(turn, 'text').text = text
            ET.SubElement(turn, 'target').text = text
    ET.ElementTree(root).write(xml)

    events = []
    published = []

    class FakeRehearsal:
        def __init__(self, model, episodes):
            self.samples = []
            self.pass_id = 0
            self.deltas = [10.0, 1.0, 0.05, 0.0]

        def begin(self):
            pass

        def end(self):
            pass

        def observe(self, batch, turn_index):
            self.samples.append((self.pass_id, len(batch[0][1]), turn_index))

        def publish(self):
            events.append('publish')
            published.append(list(self.samples))
            delta = self.deltas[self.pass_id]
            self.pass_id += 1
            return delta

    monkeypatch.setattr(LocalLearning, 'SummitRehearsal', FakeRehearsal)

    class StubModel:
        training = True
        valuation = NS(enabled=False)
        attention = NS(network=NS(cortex=object()))
        _inverse_session = NS(lr=0.001)
        inputSpace = NS(prepInput=lambda values: values)
        symbolSpace = object()
        perceptualSpace = NS(form_links=NS(sweep=lambda: events.append('sweep')))
        _rehearsed_after_sleep = False

        def sleep(self):
            events.append('sleep')

        _run_save_maintenance = BasicModel._run_save_maintenance

        def eval(self):
            pass

        def train(self, mode):
            self.training = mode

        def dispatch_per_row_reset(self, flags):
            pass

        def begin_presentation(self):
            pass

        def understand(self, values, incoming_trust=1.):
            events.append(('read', len(values)))
            return values

        def resolveAnswer(self, reading, questions):
            return reading

        def reverseOutput(self, reading, resolved):
            return NS(texts=[''] * len(reading))

        def End(self):
            pass

        def flush_word_buffers(self):
            pass

        def dispatch_sentence_soft_reset(self, flags):
            pass

        def dispatch_soft_reset(self):
            pass

        def post_tick_compact(self):
            pass

        def _flush_partspace_promotions(self):
            pass

        _present_episodes = BasicModel._present_episodes

    stub = StubModel()
    assert BasicModel.rehearse_answers(stub, xml, batch_size=4) == 3
    # Maintenance (sleep + sweep) runs BEFORE the first stationary pass.
    assert events[:2] == ['sleep', 'sweep']
    # 2 turns + 3 turns = 5 reads per pass, publish once at the end of each pass,
    # and stop early once delta < 0.25 (after pass 3).
    assert events.count('publish') == 3
    assert events[7] == 'publish' and events[13] == 'publish' and events[-1] == 'publish'
    for pid in range(3):
        assert len(published[pid]) == 5 and all(p == pid for p, _, _ in published[pid])
    assert stub._rehearsed_after_sleep is True
    assert stub.training is True
