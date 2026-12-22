"""Failed checks wait on the device and are read once, at the brick's break."""
from pathlib import Path

import pytest
import torch

from BreakPacket import BreakPacket, current
from HostReads import HostReads
from Meaning import require_sentence_tensor
from Optimizer import SGD, NonFiniteGradients, preflight_finite_gradients


def _accelerator(value):
    """A tensor the census treats as the accelerator's."""
    return torch.nn.Parameter(torch.as_tensor(value, dtype=torch.float32)).detach()


def test_a_brick_reads_its_checks_once_and_names_the_streams():
    packet, value = BreakPacket(), _accelerator([1., float('nan'), 2., float('inf')])
    with pytest.raises(FloatingPointError, match=r'bad value \(streams \[1, 3\]\)'):
        with HostReads() as reads, packet.brick(4, 'cpu'):
            require_sentence_tensor(torch.isfinite(value), 'bad value', FloatingPointError, streams=True)
            for _ in range(80):
                require_sentence_tensor((value[0] == 1).all(), 'always true')
            assert not reads.count()
            assert current() is packet
            sound = packet.sound()
            assert not reads.count()
    assert sound.tolist() == [True, False, True, False]
    assert reads.count() == 1 and packet.reads == 1
    assert current() is None


def test_more_checks_than_one_word_of_bits():
    packet = BreakPacket()
    with pytest.raises(KeyError, match='check 69'):
        with packet.brick(2, 'cpu'):
            for at in range(70):
                require_sentence_tensor(torch.tensor(at != 69), f'check {at}', KeyError)
    with packet.brick(2, 'cpu'):
        require_sentence_tensor(torch.tensor(True), 'check 69', KeyError)


def test_eager_and_unbricked_checks_raise_in_place():
    packet = BreakPacket(eager=True)
    with packet.brick(2, 'cpu'):
        with pytest.raises(ValueError, match='at once'):
            require_sentence_tensor(torch.tensor(False), 'at once')
    with pytest.raises(ValueError, match='at once'):
        require_sentence_tensor(torch.tensor([True, False]), 'at once')


def test_a_recorded_failure_explains_a_later_exception():
    with pytest.raises(ValueError, match='the cause') as caught:
        with BreakPacket().brick(1, 'cpu'):
            require_sentence_tensor(torch.tensor(False), 'the cause')
            raise RuntimeError('a consequence')
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_gradient_flags_share_the_packet_and_stop_the_step():
    weight = torch.nn.Parameter(torch.rand(3))
    before = weight.detach().clone()
    optimizer, packet = SGD([weight], lr=1.), BreakPacket()
    weight.grad = torch.tensor([0., float('nan'), 1.])
    with pytest.raises(NonFiniteGradients):
        with packet.brick(2, 'cpu'):
            require_sentence_tensor(torch.tensor(True), 'fine')
            preflight_finite_gradients(optimizer, [('weight', weight)], packet=packet)
            optimizer.step()
    assert packet.reads == 1
    assert torch.equal(weight.detach(), before)


def test_checks_after_the_break_wait_for_the_next_one():
    packet = BreakPacket()
    with packet.brick(2, 'cpu'):
        packet.flag(torch.tensor(0.), lambda: None)
        packet.read()
        require_sentence_tensor(torch.tensor([True, False]), 'late', streams=True)
    assert packet.reads == 1
    with pytest.raises(ValueError, match='late'):
        packet.settle()
    with packet.brick(2, 'cpu'):
        packet.read()
        require_sentence_tensor(torch.tensor(False), 'later')
    with pytest.raises(ValueError, match='later'):
        with packet.brick(2, 'cpu'):
            pass


def test_a_failed_stream_is_not_committed_and_the_parameters_do_not_move(monkeypatch, tmp_path):
    from Assessment import begin_echo_lesson
    from data import SentenceStreamDataset
    from test_item10_sentence_bricks import _install_space_cut
    from data import Data
    from Models import BaseModel
    root = Path(__file__).resolve().parents[1]
    config = tmp_path / 'two_streams.xml'
    config.write_text((root / 'data/MM_early.xml').read_text().replace(
        '<batchSize>1</batchSize>', '<batchSize>2</batchSize>'))
    texts, (model, _) = ['a', 'b'], BaseModel.from_config(str(config), data=Data())
    model._tensor_peer_while_eager = True
    try:
        begin_echo_lesson(model, include_act=True)
        model.environment.teacher = None
        model.train()
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        data, optimizer = model.inputSpace.data, model.getOptimizer()
        data.train_input = list(texts)
        stream = SentenceStreamDataset(texts, 2)
        monkeypatch.setattr(data, 'has_supervised_outputs', False)
        monkeypatch.setattr(data, 'data_loader', lambda *a, **kw: type('L', (), {'dataset': stream})())
        commit, observe, offered = model._commit_sentence, model._sentence_observation, []

        def failing(state, sid, active, observation):
            require_sentence_tensor(torch.tensor([True, False]), 'injected', streams=True)
            return commit(state, sid, active, observation)

        def observed(state, sid, active, **kwargs):
            if kwargs.get('admit'):
                offered.append(active.tolist())
            return observe(state, sid, active, **kwargs)

        monkeypatch.setattr(model, '_commit_sentence', failing)
        monkeypatch.setattr(model, '_sentence_observation', observed)
        # The local session publishes its proposals after the packet's
        # checks; a brick that fails them publishes nothing.
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        with pytest.raises(ValueError, match=r'injected \(streams \[1\]\)'):
            model.runEpoch(optimizer=optimizer, batchSize=2, split='train', max_batches=1)
        assert offered == [[True, False]]
        moved = [name for name, p in model.named_parameters() if not torch.equal(p, before[name])]
        assert not moved, moved
        assert model.environment.packet.reads == 1
    finally:
        model.End()


def test_a_full_relation_table_flags_its_overflow_at_the_break():
    """Growth past the constructed capacity is held in the table's device
    flag inside a brick, leaves the brick unsound, and raises at its break."""
    from Memory import Relations
    rel = Relations(capacity=3)
    first, second = rel.add(10, 20, truth_plus=1.), rel.add(20, 30, truth_plus=1.)
    assert (first, second) == (1, 2) and not bool(rel.overflow)
    packet = BreakPacket()
    with pytest.raises(OverflowError, match='LTM1 capacity exhausted'):
        with packet.brick(2, 'cpu'):
            assert rel.add(30, 40, truth_plus=1.) is None
            assert bool(rel.overflow)
            assert packet.sound().tolist() == [False, False]
            assert len(rel) == 2 and rel.find(30, 40) is None
    assert packet.reads == 1
    with pytest.raises(OverflowError, match='LTM1 capacity exhausted'):
        rel.add(30, 40, truth_plus=1.)
    rel.remove(20, 30)
    assert rel.add(30, 40, truth_plus=1.) == 2


def test_training_break_exits_before_parameter_step_and_no_double_read():
    packet = BreakPacket()
    with packet.training_brick(2, 'cpu'):
        assert current() is packet
        packet.require(torch.ones(2, dtype=torch.bool), 'invalid stream', streams=True)
        packet.read()
        packet.before_step()
        assert current() is None
    assert packet.reads == 1


def test_omission_decision_and_counts_share_the_next_break():
    from Omission import Omission
    from HostReads import accelerator_rules
    policy = Omission(.5, .5, 1)
    valid = torch.ones(2, 3, 4, dtype=torch.bool)
    packet = BreakPacket()
    received = []
    with accelerator_rules(), HostReads() as census:
        with packet.brick(2, valid.device):
            drawn = policy.draw(valid, training=True)
            assert not drawn.drawn
            policy.observe(valid, valid, drawn)
            packet.report_counts(torch.tensor([1, 2]), received.extend)
            census.phase = 'packet'
        census.phase = 'after'
        assert policy.draw(valid, training=True).drawn
    census.assert_boundary()
    assert packet.reads == census.count('packet') == 1 and received == [1, 2]


def test_device_trial_work_only_charges_the_kept_attention_reads():
    from copy import copy
    from QueryWork import AttentionWork, QueryWorkBudget
    from HostReads import HostReads, accelerator_rules
    from BreakPacket import BreakPacket
    meters = tuple(QueryWorkBudget(limit) for limit in (2, 3, 1))
    packet = BreakPacket()
    present = torch.tensor([True, True, False])
    looks = torch.tensor([2, 1, 4])
    with accelerator_rules(), HostReads() as reads:
        with packet.brick(3, looks.device):
            trial = AttentionWork(meters, present, looks)
            ignored = copy(trial)
            ignored.charge_read(ignored.allowed())
            trial.charge_read(trial.allowed())
            trial.publish(packet)
            assert not any(m.spent for m in meters)
            reads.phase = 'packet'
    reads.assert_boundary()
    assert packet.reads == 1
    assert [dict(m.counts) for m in meters] == [{'look': 2}, {'look': 1, 'space-read': 1}, {}]


def test_checkpoint_worker_checks_rejoin_only_the_originating_brick():
    from contextvars import Context
    from HostReads import checkpoint_context

    packet = BreakPacket()
    def worker(expected):
        assert current() is None
        with replay:
            assert current() is expected
            if expected is not None:
                require_sentence_tensor(torch.tensor([True, False]), 'replay check', streams=True)
        assert current() is None

    with pytest.raises(ValueError, match=r'replay check \(streams \[1\]\)'):
        with packet.brick(2, 'cpu'):
            _, replay = checkpoint_context()
            Context().run(worker, packet)
            Context().run(worker, packet)
            assert not packet.reads
    assert packet.reads == 1
    with packet.brick(2, 'cpu'):
        Context().run(worker, None)


def test_device_queue_holds_a_snapshot_until_publication():
    from HostReads import accelerator_rules
    packet = BreakPacket()
    counts = _accelerator([2, 3]).long()
    reports = []
    with packet.training_brick(2, 'cpu', queued=True):
        packet.require(counts > 0, 'bad counts', streams=True)
        packet.report_counts(counts, reports.extend)
        with accelerator_rules(), HostReads() as reads:
            packet.before_step()
            packet.after_checks(lambda: reports.append('published'))
            counts.zero_()
        assert not reads.count() and not reports and current() is None
        assert packet.enqueued == 1 and packet.reads == 0
        packet.drain()
        assert reports == [2, 3, 'published']
    packet.settle()
    assert packet.reads == 1 and packet.enqueued == 1


def test_device_queue_failure_stops_publication_and_recovers():
    packet, published, normalized = BreakPacket(), [], []
    with pytest.raises(ValueError, match=r'invalid \(streams \[1\]\)'):
        with packet.training_brick(2, 'cpu', queued=True):
            packet.report_identity(torch.tensor(17), normalized.append)
            packet.report_bit(torch.tensor(True), published.append)
            packet.require(torch.tensor([True, False]), 'invalid', streams=True)
            packet.before_step()
            packet.after_checks(lambda: published.append('bad step'))
    assert normalized == [17] and not published
    with packet.training_brick(1, 'cpu', queued=True):
        packet.report_counts(torch.tensor([5]), published.extend)
        packet.before_step()
        packet.after_checks(lambda: published.append('good step'))
    assert published == [5, 'good step'] and packet.reads == 2


def test_device_queue_exception_discards_pending_step_and_preserves_first_failure():
    packet, writes = BreakPacket(), []
    with pytest.raises(KeyError, match='bad seat') as failure:
        with packet.training_brick(1, 'cpu', queued=True):
            packet.require(torch.tensor(False), 'bad seat', KeyError)
            packet.before_step()
            packet.after_checks(lambda: writes.append(1))
            raise RuntimeError('later')
    assert isinstance(failure.value.__cause__, RuntimeError)
    with pytest.raises(RuntimeError, match='abort'):
        with packet.training_brick(1, 'cpu', queued=True):
            packet.require(torch.tensor(True), 'ok')
            packet.before_step()
            packet.after_checks(lambda: writes.append(2))
            raise RuntimeError('abort')
    assert not writes and packet.reads == 2


def test_device_queue_barrier_keeps_checks_before_parameter_publication():
    from LocalLearning import LocalLearningSession
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.ones(2))
    learner = LocalLearningSession(model, .25)
    packet = BreakPacket()
    before = model.weight.detach().clone()
    with pytest.raises(FloatingPointError, match='non-finite local proposal'):
        with packet.training_brick(1, 'cpu', queued=True):
            learner.clear()
            learner.answer(model.weight, torch.tensor([1., float('inf')]))
            learner.commit(packet)
            assert torch.equal(model.weight, before)
            packet.settle()
    assert torch.equal(model.weight, before)
    with packet.training_brick(1, 'cpu', queued=True):
        learner.clear()
        learner.answer(model.weight, torch.ones_like(before))
        learner.commit(packet)
        assert torch.equal(model.weight, before)
        packet.settle()
        torch.testing.assert_close(model.weight, before + .25)
    assert packet.reads == packet.enqueued == 2


def test_many_repeated_lane_checks_reduce_in_bounded_blocks(monkeypatch):
    packet = BreakPacket()
    stack = torch.stack
    sizes = []
    def observed(rows, *args, **kwargs):
        if rows[0].dtype == torch.bool:
            sizes.append(len(rows))
        return stack(rows, *args, **kwargs)
    monkeypatch.setattr(torch, 'stack', observed)
    with pytest.raises(ValueError, match='multi-block'):
        with packet.brick(4, 'cpu'):
            for i in range(260):
                packet.require(torch.tensor([i != 0, True, i != 130, i != 259]),
                               'multi-block', streams=True)
            assert packet.sound().tolist() == [False, True, False, False]
    assert max(sizes) <= 64
