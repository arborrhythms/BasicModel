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


def test_a_failed_brick_commits_nothing_and_the_parameters_do_not_move(monkeypatch, tmp_path):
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
        publish, observe, offered = model._publish_sentence_close, model._sentence_observation, []

        def failing(state, sid, active, observation):
            require_sentence_tensor(torch.tensor([True, False]), 'injected', streams=True)
            return publish(state, sid, active, observation)

        def observed(state, sid, active, **kwargs):
            if kwargs.get('admit'):
                offered.append(active.tolist())
            return observe(state, sid, active, **kwargs)

        monkeypatch.setattr(model, '_publish_sentence_close', failing)
        monkeypatch.setattr(model, '_sentence_observation', observed)
        steps = []
        monkeypatch.setattr(optimizer, 'step', lambda *a, **kw: steps.append(1))
        with pytest.raises(ValueError, match=r'injected \(streams \[1\]\)'):
            model.runEpoch(optimizer=optimizer, batchSize=2, split='train', max_batches=1)
        # The break was read before the commit: no stream was written.
        assert offered == []
        assert not steps
        assert model.environment.packet.reads == 1
    finally:
        model.End()


def test_a_failed_stream_is_masked_out_of_a_commit_made_before_the_break():
    """A step that does not end the brick (accumulated gradients) commits
    before the packet is read: the failed stream is not among the written."""
    from types import SimpleNamespace
    from Environment import Environment
    from Models import BasicModel
    environment, written = Environment(), []
    model = SimpleNamespace(environment=environment,
                            _commit_sentence=lambda state, sid, active, seen: written.append(active.tolist()))
    with pytest.raises(ValueError, match='injected'):
        with environment.packet.brick(2, torch.device('cpu')):
            require_sentence_tensor(torch.tensor([True, False]), 'injected', streams=True)
            BasicModel._commit_sound(model, None, 0, torch.tensor([True, True]), None)
            assert written == [[True, False]]
            environment.packet.read()
