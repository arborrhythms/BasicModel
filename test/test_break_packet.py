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
        steps = []
        monkeypatch.setattr(optimizer, 'step', lambda *a, **kw: steps.append(1))
        with pytest.raises(ValueError, match=r'injected \(streams \[1\]\)'):
            model.runEpoch(optimizer=optimizer, batchSize=2, split='train', max_batches=1)
        assert offered == [[True, False]]
        assert not steps
        assert model.environment.packet.reads == 1
    finally:
        model.End()


def test_growth_waits_for_successful_outer_brick():
    from Spaces import ConceptualSpace
    from types import SimpleNamespace
    packet, calls = BreakPacket(), []
    owner = SimpleNamespace(wholeSpace_ref=object(),
                            _autobind_property_concepts=lambda ids, *args: calls.append(ids.tolist()))
    ids = torch.tensor([[3]])
    with packet.brick(1, ids.device):
        for _ in range(2):
            with packet.brick(1, ids.device):
                ConceptualSpace._maybe_autobind_words(owner, ids, ids)
                ids.add_(1)
        assert not calls
    assert calls == [[[3]], [[4]]]
    with pytest.raises(ValueError, match='bad brick'):
        with packet.brick(1, ids.device):
            ConceptualSpace._maybe_autobind_words(owner, ids, ids)
            packet.require(ids < 0, 'bad brick')
    assert len(calls) == 2


def test_journal_overflow_survives_rollover_until_one_packet_read():
    from ChunkJournal import advance_cursor, check_cursor, reset_cursor

    def round_trip(cursor, need, identity):
        cursor = advance_cursor(cursor, need, identity, True)
        cursor = reset_cursor(cursor, torch.ones_like(need))
        return advance_cursor(cursor, need, torch.ones_like(identity), True)

    args = (torch.zeros(3, dtype=torch.long), torch.tensor([True, True, False]),
            torch.tensor([7, -1, -1]))
    compiled = torch.compile(round_trip, backend='aot_eager', fullgraph=True)
    assert torch.equal(compiled(*args), round_trip(*args))
    packet = BreakPacket()
    with pytest.raises(OverflowError, match=r'streams \[1\]'):
        with HostReads() as reads, packet.brick(3, args[0].device):
            check_cursor(round_trip(*args))
            sound = packet.sound()
            assert not reads.count()
    assert sound.tolist() == [True, False, True]
    assert packet.reads == 1


def test_fallback_ticks_share_one_packet_through_last_reset():
    from types import SimpleNamespace
    from Models import BasicModel
    packet, seen = BreakPacket(), []
    model = SimpleNamespace(environment=SimpleNamespace(packet=packet))
    with BasicModel._tick_brick(model, 2, 2) as finish:
        for index in range(2):
            with packet.brick(2, packet.device):
                packet.require(torch.ones(2, dtype=torch.bool), 'bad tick', streams=True)
            assert current() is packet
            packet.at_break(lambda tick=index: seen.append(tick))
            assert not seen and not packet.reads
        finish()
        assert current() is None
        assert seen == [0, 1] and packet.reads == 1
    assert not model._brick_grad_accum


def test_failed_brick_cannot_publish_a_percept_on_next_flush():
    from test_cs_sparse_weights import _cs
    basic = _cs(nS=64, order=2).basic_percepts
    good, bad = basic.reserve((1,), ()), basic.reserve((2,), ())
    packet = BreakPacket()
    basic.observe(good)
    with pytest.raises(ValueError, match='discard'):
        with packet.brick(1, basic.promoted.device):
            basic.observe(bad)
            basic.observe(bad)
            basic.flush_observations()
            assert bad in basic.sensory_rows() and bad not in basic.promoted_rows
            packet.require(basic.promoted.new_zeros(1), 'discard')
    with packet.brick(1, basic.promoted.device):
        basic.flush_observations()
        assert good not in basic.promoted_rows
    assert good in basic.promoted_rows and bad not in basic.sensory_rows()


def test_radix_counts_do_not_leak_across_failed_bricks():
    from Layers import RadixLayer
    radix = RadixLayer(4, initial_cap=16, promotion_threshold=2)
    radix.spell_out(b'ab')
    packet = BreakPacket()
    units = torch.tensor([[97, 98]])
    for index in range(3):
        def present():
            with packet.brick(1, units.device):
                radix.observe_chunk(b'ab')
                radix.observe_forms(torch.tensor([2]), units)
                assert radix.flush_pending_promotions()['inserted'] == 0
                assert radix.get_id(b'ab') is None
                packet.require(units.new_tensor(index != 1, dtype=torch.bool), 'bad count')
        if index == 1:
            with pytest.raises(ValueError, match='bad count'):
                present()
        else:
            present()
        assert radix.form_hits == {b'ab': 1 + int(index == 2)}
    assert radix.get_id(b'ab') is not None
