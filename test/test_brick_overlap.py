"""CPU checks for the owner/worker boundary of the native brick pipeline."""
from threading import current_thread
import pytest
import torch

from BrickOverlap import Ahead, layout
from BreakPacket import BreakPacket, current, pack_values
from ContinuousBrick import SentenceReplay, State, open_ring
from InputWorkers import InputWorkers, SentenceProducer
from StreamBrick import build_lane_stream_plan
from data import SentenceStreamDataset


def encode(s):
    return torch.tensor(list(s.encode().ljust(8, b"\0")), dtype=torch.uint8)


def test_private_admission_rebinds_after_commit_and_replays_packet():
    data = SentenceStreamDataset(['a', 'bb', 'c', 'dd', 'ee', 'ff'], 2)
    workers = InputWorkers(encode, 2)
    producer = SentenceProducer(data, 2, workers, encode, word_counter=len, attention_budget=32)
    producer.deferred = True
    owner = current_thread()
    threads = []

    def cut(raw):
        threads.append(current_thread())
        assert current() is None
        return [(i, i+1) for i in range(len(raw))]

    options = dict(unit_span_fn=cut, ring=True, attention_budget=32)
    ahead = Ahead(producer, options)
    replay = SentenceReplay()
    ring = open_ring(State((), (), ()), torch.zeros(2, 2), torch.zeros(2, 1, dtype=torch.long))
    ring = ring._replace(data=torch.zeros(2, 2, 8, dtype=torch.uint8))
    flags = (torch.tensor([[3], [5]]), torch.tensor(True), torch.tensor(4), torch.tensor([5, 6]))
    groups = (1, 1, 1)
    rng = torch.get_rng_state()
    before = data.cursor_state()
    try:
        with BreakPacket().brick(2, 'cpu'):
            ahead.submit(ring, (groups, layout(flags)))
            with pytest.raises(RuntimeError, match='outstanding'):
                ahead.submit(ring, None)
            pending = ahead.take()
        assert threads and owner not in threads
        assert data.cursor_state() == before
        assert torch.equal(rng, torch.get_rng_state())
        brick, _, page, _ = producer.take('cpu')
        assert pending.brick is brick
        assert torch.equal(pending.plan.ends, build_lane_stream_plan(brick, **options).ends)
        # Publication rotates the ring AFTER recording. A stale binding writes
        # lane zero to the wrong physical slot.
        committed = ring._replace(read=torch.tensor([1, 2]), written=torch.tensor([1, 2]))
        serial = SentenceReplay()
        serial.committed = replay.committed = committed
        expected = serial.stage(page, brick)
        assert torch.equal(pending.stage(replay, page), expected)
        for field in ('data', 'boundary', 'read', 'written'):
            assert torch.equal(getattr(serial.pending[0], field), getattr(replay.pending[0], field))
        assert torch.equal(serial.pending[1], replay.pending[1])
        changed = (flags[0] + 1, ~flags[1], flags[2] + 2, flags[3] - 1)
        assert torch.equal(pending.packet[1](*changed), pack_values(groups, 'cpu', *changed))
    finally:
        ahead.close()
        workers.close()


def test_worker_exception_does_not_publish_or_advance_dataset():
    data = SentenceStreamDataset(['a', 'b'], 1)
    workers = InputWorkers(encode, 1)
    producer = SentenceProducer(data, 2, workers, encode, word_counter=len, attention_budget=32)
    before = data.cursor_state()

    def fail(_):
        raise ValueError('bad next input')

    ahead = Ahead(producer, dict(unit_span_fn=fail, ring=True, attention_budget=32))
    try:
        ring = open_ring(State((), (), ()), torch.zeros(1, 2), torch.zeros(1, 1))
        ahead.submit(ring, None)
        with pytest.raises(ValueError, match='bad next input'):
            ahead.take()
        assert data.cursor_state() == before
    finally:
        ahead.close()
        workers.close()


@pytest.mark.parametrize("interval", [0, 2, 16])
def test_timing_does_not_add_submissions(monkeypatch, interval):
    from NativeScan import _run_steps
    from types import SimpleNamespace

    calls = []
    monkeypatch.setenv('BASICMODEL_MLX_EVAL_EVERY', str(interval))
    mx = SimpleNamespace(async_eval=lambda state, valid: calls.append(('gpu', state[0])))
    state, valid = _run_steps(mx, lambda x: (x + 1, True), (0,), (), 5, True,
                              SimpleNamespace(sample=lambda i: calls.append(('sample', i))))
    assert state == (5,) and valid
    assert calls == ([('sample', 2), ('gpu', 2), ('sample', 4), ('gpu', 4)] if interval == 2 else [])


def test_timing_buffer_writes_chronologically_only_on_close(tmp_path):
    from brick_timing import Timing
    from DebugTrace import read

    # Exercise the portable writer without requiring an Apple GPU.
    trace = Timing.__new__(Timing)
    trace.path = tmp_path / 'debug.jsonl'
    trace.brick, trace.events, trace.buffers = 3, [], []
    trace.mark('next_prep_begin', target=4)
    trace.mark('next_prep_end', target=4)
    assert not trace.path.exists()
    trace.events.reverse()
    trace.close()
    assert [row['event'] for row in read(trace.path)] == ['next_prep_begin', 'next_prep_end']


def test_host_slabs_alternate_and_erase_previous_suffixes():
    from data import Data
    from InputWorkers import SentenceSlabs
    from types import SimpleNamespace

    data = SimpleNamespace(inputLength=8)
    slabs = SentenceSlabs(data.inputLength)
    first = slabs.encode(["123456789", "abcdefg"])
    other = slabs.encode(["held", "other"])
    before = other.clone()
    assert first.data_ptr() != other.data_ptr()
    rows = ["é", ""]
    reused = slabs.encode(rows)
    assert first.data_ptr() == reused.data_ptr()
    assert torch.equal(other, before)
    assert torch.equal(reused, torch.stack([Data.stringTensor(data, s) for s in rows])[:, None])
    assert slabs.encode(["changed size"]).shape == (1, 1, 8)


def test_timing_summary_separates_submission_and_hardware_overlap():
    from brick_timing import summarize
    events = [
        dict(event='scan_begin', time_ns=0),
        dict(event='mlx_submit', time_ns=100, tick=2),
        dict(event='next_prep_begin', time_ns=120),
        dict(event='metal_sample', time_ns=150, end_ns=170),
        dict(event='next_prep_end', time_ns=160),
        dict(event='mlx_submit', time_ns=200, tick=3),
        dict(event='eval_end', time_ns=280),
        dict(event='brick_end', time_ns=300),
    ]
    row, = summarize(dict(brick=0, **event) for event in events)
    assert row['worker_ms'] == 40 / 1e6
    assert row['sampled_overlap_ms'] == 10 / 1e6
    assert row['submission_ms_per_round'] == {'1-2': 50 / 1e6, '3-3': 80 / 1e6}
