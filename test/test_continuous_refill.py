"""Refill across admission boundaries without spilling open learning traces."""
from collections import Counter
import re
import pytest
import torch
from BreakPacket import BreakPacket
from ContinuousBrick import SentenceReplay
from InputWorkers import InputWorkers, RefillProducer
from StreamBrick import build_lane_stream_plan, step_stream_state
from data import SentenceStreamDataset


def encode(text):
    return torch.tensor(list(text.encode().ljust(32, b'\0')), dtype=torch.int8)


def producer(ds, workers=None, **options):
    return RefillProducer(ds, 2, workers, encode, **options, max_words=16, max_bytes=32,
                          word_counter=lambda s: len(s.split()), attention_budget=32)


def inspect(q, delivery):
    brick, host, arrivals, _ = delivery
    page = q.stage(arrivals, brick)
    assert torch.equal(page, host[:, :, :page.size(-1)])
    plan = q.bind(build_lane_stream_plan(brick, ring=True, attention_budget=32,
                                         unit_span_fn=lambda s: [m.span() for m in re.finditer(rb'[^ ]+', s)]))
    assert plan.count.tolist() == brick.counts
    assert plan.refill_until == 0
    for b, seq in enumerate(brick.lane_texts):
        assert plan.document_end[b, :len(seq)].tolist() == brick.lane_hard_eos[b]
        assert not page[b, len(seq):].any()
        for j, text in enumerate(seq):
            assert torch.equal(page[b, j], encode(text)[:page.size(-1)])
    return plan


def confirm(p, q, delivery, counts=None):
    brick, _, _, cursor = delivery
    packet = BreakPacket()
    with packet.training_brick(len(brick.counts), 'cpu', queued=True):
        q.propose(torch.tensor(brick.counts if counts is None else counts), packet,
                  lambda _: p.publish(cursor, brick))
        packet.before_step()


def test_refill_unread_slots_cross_commits_once_and_recover_after_rejection():
    texts = [f'a{i}' for i in range(11)] + [f'b{i} c d e f g' for i in range(11)]
    ds = SentenceStreamDataset(texts, 2)
    tally = Counter()
    def counted(text):
        tally[text] += 1
        return encode(text)
    workers = InputWorkers(counted, 2)
    try:
        p = producer(ds, workers)
        q = SentenceReplay()
        first = p.take('cpu')
        assert first[0].counts == [3,1]
        plan = inspect(q, first)
        live = torch.ones(2, dtype=torch.bool)
        zero = torch.zeros(2, dtype=torch.long)
        idx, done, stopped, _, advance, _ = step_stream_state(
            live, torch.tensor([True,False]), plan, zero, zero, ~live, torch.tensor(False))
        assert advance.tolist() == [True,False] and not stopped.any()
        assert idx.tolist() == done.tolist() == [1,0]
        assert ds.cursor_state() is None
        with pytest.raises(ValueError, match='incomplete sentence'):
            confirm(p, q, first, [2,1])
        q.abort()
        assert q.committed is None and ds.cursor_state() is None
        assert p.take('cpu') is first
        inspect(q, first)
        confirm(p, q, first)
        assert (q.committed.written-q.committed.read).tolist() == [1,3]
        assert ds.cursor_state()['steps'] == [3,1]
        restored = SentenceStreamDataset(texts, 2)
        restored.restore_cursor(ds.cursor_state())
        again = producer(restored).take('cpu')
        seen = [list(lane) for lane in first[0].all_sources]
        second = True
        while (delivery := p.take('cpu')) is not None:
            if second:
                assert delivery[0].all_sources == again[0].all_sources
                assert torch.equal(delivery[1], again[1])
                second = False
            inspect(q, delivery)
            for a,b in zip(seen, delivery[0].all_sources, strict=True):
                a.extend(b)
            confirm(p, q, delivery)
        assert ds.all_done() and seen == [list(range(11)), list(range(11,22))]
        assert q.committed.read.tolist() == q.committed.written.tolist() == [11,11]
        assert tally == Counter(texts)
    finally:
        workers.close()


def test_refill_does_not_cross_curriculum_or_split_sentences():
    from Corpus import CurriculumStreamDataset
    rows = [f'x{i}' for i in range(15)]
    stages = [0]*9 + [1]*6
    ds = CurriculumStreamDataset(rows, 2, stages=stages, document_ids=list(range(15)))
    p, q = producer(ds), SentenceReplay()
    walked = []
    while (delivery := p.take('cpu')) is not None:
        plan = inspect(q, delivery)
        positions = [i for lane in delivery[0].all_sources for i in lane]
        assert len({stages[i] for i in positions}) == 1
        walked.extend(positions)
        assert plan.round_bound == max(delivery[0].counts)*12
        confirm(p, q, delivery)
    assert sorted(walked) == list(range(15))
    assert ds.all_done()


def test_two_pages_per_lane_share_one_transaction_and_prefetch_next_group():
    rows = [f'w{i}' for i in range(16)]
    ds = SentenceStreamDataset(rows, 2)
    workers = InputWorkers(encode, 2)
    try:
        p = RefillProducer(ds, 2, workers, encode, commit_every=2, max_words=16,
                           max_bytes=32, word_counter=lambda _: 1, attention_budget=32)
        q = SentenceReplay()
        packet = BreakPacket()
        for start in (0, 4):
            delivery = p.take('cpu')
            brick, _, _, cursor = delivery
            assert brick.all_sources == [list(range(i, i+4)) for i in (start, start+8)]
            assert (p.pending is not None) == (start == 0)
            plan = inspect(q, delivery)
            live = torch.ones(2, dtype=torch.bool)
            idx = done = torch.zeros(2, dtype=torch.long)
            stopped = ~live
            with packet.training_brick(2, 'cpu', queued=True):
                for tick in range(5):
                    closed = torch.tensor([tick < 4, tick > 0])
                    idx, done, stopped, _, advance, _ = step_stream_state(
                        ~stopped, closed, plan, idx, done, stopped, torch.tensor(False))
                    if tick == 1:
                        assert advance.all() and idx.tolist() == [2, 1]
                assert done.tolist() == [4, 4]
                q.propose(done, packet, lambda _: p.publish(cursor, brick))
                packet.before_step()
                assert packet.reads == start // 4
            assert packet.enqueued == packet.reads == 1 + start // 4
            assert q.committed.read.tolist() == [start+4]*2
        assert p.take('cpu') is None and ds.all_done()
    finally:
        workers.close()


def test_capacity_shortens_a_group_before_the_next_page():
    rows = ['a b c'] * 8
    ds = SentenceStreamDataset(rows, 2)
    p = RefillProducer(ds, 2, None, encode, commit_every=2, max_words=9,
                       max_bytes=32, word_counter=lambda s: len(s.split()), attention_budget=32)
    q = SentenceReplay()
    for start in (0, 2):
        delivery = p.take('cpu')
        assert delivery[0].counts == [2, 2]
        inspect(q, delivery)
        confirm(p, q, delivery)
        assert ds.cursor_state()['steps'] == [start+2]*2
    assert ds.all_done()


def test_independent_pointers_continue_past_an_exhausted_lane():
    ds = SentenceStreamDataset([f'x{i}' for i in range(8)], 2)
    p = producer(ds, commit_every=1)
    plan = inspect(SentenceReplay(), p.take('cpu'))
    live = torch.ones(2, dtype=torch.bool)
    idx = done = torch.zeros(2, dtype=torch.long)
    stopped, drain = ~live, torch.tensor(False)
    for tick in range(4):
        idx, done, stopped, drain, advance, _ = step_stream_state(
            live, torch.tensor([tick < 2, tick >= 2]), plan, idx, done, stopped, drain)
        assert not drain
        if tick == 1:
            assert stopped.tolist() == [True, False] and idx.tolist() == [1, 0]
        if tick == 2:
            assert advance.tolist() == [False, True] and idx.tolist() == [1, 1]
    assert done.tolist() == [2, 2]


def test_first_finisher_keeps_unstarted_rows_in_order_through_wrap_and_restart():
    rows = [f'x{i}' for i in range(24)]
    def make(ds):
        return RefillProducer(ds, 2, None, encode, commit_every=2, drain_on_first=True,
                              max_words=16, max_bytes=32, word_counter=lambda _: 1, attention_budget=32)
    ds = SentenceStreamDataset(rows, 2)
    p, q = make(ds), SentenceReplay()
    seen = [[], []]
    while (delivery := p.take('cpu')) is not None:
        brick, _, _, cursor = delivery
        plan = inspect(q, delivery)
        if not seen[0]:
            with pytest.raises(ValueError, match='incomplete sentence'):
                confirm(p, q, delivery, [1,1])
            q.abort()
            plan = inspect(q, delivery)
        live = plan.count > 0
        idx = done = torch.zeros(2, dtype=torch.long)
        stopped, drain = ~live, torch.tensor(False)
        for tick in range(12):
            idx, done, stopped, drain, advance, _ = step_stream_state(
                live, torch.tensor([True, tick % 3 == 2]), plan, idx, done, stopped, drain)
            if stopped.all():
                break
        assert drain and stopped.all()
        if not seen[0]:
            assert done.tolist() == [4, 2]
        packet = BreakPacket()
        with packet.training_brick(2, 'cpu', queued=True):
            q.propose(done, packet, lambda n: p.publish(cursor, brick, n))
            packet.before_step()
        for lane, ids in zip(seen, ds.last_source_indices, strict=True):
            lane.extend(ids)
        assert ds.cursor_state()['steps'] == list(map(len, seen))
        assert q.committed.read.tolist() == list(map(len, seen))
        if not ds.all_done():
            restored = SentenceStreamDataset(rows, 2)
            restored.restore_cursor(ds.cursor_state())
            assert make(restored).take('cpu')[0].all_sources == p.take('cpu')[0].all_sources
    assert seen == [list(range(12)), list(range(12, 24))]


def test_device_batch_admits_exact_fit_and_defers_one_round_too_late():
    rows = [f'x{i}' for i in range(16)]
    ds = SentenceStreamDataset(rows, 2)
    p = producer(ds, batch_rounds=24)
    q = SentenceReplay()
    delivery = p.take('cpu')
    plan = inspect(q, delivery)
    assert plan.round_bound == 24 and plan.max_packed == 4
    assert plan.latest_start.tolist() == [[12]*4]*2
    live = torch.ones(2, dtype=torch.bool)
    idx = done = torch.zeros(2, dtype=torch.long)
    stopped, stopping = ~live, torch.tensor(False)
    step = torch.compile(step_stream_state, fullgraph=True, backend='eager')
    for turn in range(1, 25):
        close = torch.tensor([turn in (4, 8, 12, 24), turn in (7, 13)])
        idx, done, stopped, stopping, advance, _ = step(
            live, close, plan, idx, done, stopped, stopping, turn=torch.tensor(turn))
        if turn == 12:
            assert advance.tolist() == [True, False]
        if turn == 13:
            assert stopped.tolist() == [False, True]
        assert not stopping
    assert done.tolist() == [4, 2] and stopped.all()
    packet = BreakPacket()
    with packet.training_brick(2, 'cpu', queued=True):
        q.propose(done, packet, lambda n: p.publish(delivery[3], delivery[0], n))
        packet.before_step()
    assert packet.reads == 1 and ds.cursor_state()['steps'] == [4, 2]
    second = p.take('cpu')
    assert second[0].all_sources == [[4, 5, 6, 7], [10, 11, 12, 13]]
    inspect(q, second)


def test_dynamic_batch_no_lane_must_exhaust_its_queue_and_restart_keeps_fifo():
    rows = ['a b c d e'] + [f'w{i}' for i in range(19)]
    ds = SentenceStreamDataset(rows, 2)
    p = producer(ds, batch_rounds=20)
    q = SentenceReplay()
    seen = [[], []]
    while (delivery := p.take('cpu')) is not None:
        brick, _, _, cursor = delivery
        plan = inspect(q, delivery)
        if not seen[0]:
            assert plan.round_bound == 28
        live = plan.count > 0
        idx = done = torch.zeros(2, dtype=torch.long)
        stopped, drain = ~live, torch.tensor(False)
        from StreamBrick import stream_sentence_limit
        age = torch.zeros_like(done)
        for tick in range(1, plan.round_bound + 1):
            age = age + (~stopped).long()
            close = age >= torch.tensor([14, 9])
            idx, done, stopped, drain, advance, _ = step_stream_state(
                live, close, plan, idx, done, stopped, drain, age,
                stream_sentence_limit(32, plan, idx), turn=torch.tensor(tick))
            age = torch.where(advance, 0, age)
            if stopped.all():
                break
        assert stopped.all()
        if not seen[0]:
            assert (done < plan.count).all()
            with pytest.raises(ValueError, match='incomplete sentence'):
                confirm(p, q, delivery, [0, 2])
            q.abort()
            assert p.take('cpu') is delivery
            inspect(q, delivery)
        packet = BreakPacket()
        with packet.training_brick(2, 'cpu', queued=True):
            q.propose(done, packet, lambda n: p.publish(cursor, brick, n))
            packet.before_step()
        for target, ids in zip(seen, ds.last_source_indices, strict=True):
            target.extend(ids)
        if not ds.all_done():
            restored = SentenceStreamDataset(rows, 2)
            restored.restore_cursor(ds.cursor_state())
            assert producer(restored, batch_rounds=20).take('cpu')[0].all_sources == p.take('cpu')[0].all_sources
    assert seen == [list(range(10)), list(range(10, 20))]


def test_device_schedule_matches_individual_streams_through_every_turn():
    """The same close times must give the same trace at each physical width."""
    from StreamBrick import stream_sentence_limit
    rows = [' '.join(['word'] * (1 + (b+j) % 4)) for b in range(16) for j in range(4)]
    ds = SentenceStreamDataset(rows, 16)
    plan = inspect(SentenceReplay(), producer(ds, batch_rounds=48).take('cpu'))
    assert plan.round_bound == 48
    # Independent B=1 oracle. Include natural closes, timeouts and exact fits.
    ticks = []
    for b in range(16):
        elapsed, trace = 0, []
        for j in range(4):
            limit = 4 * len(rows[4*b+j].split()) + 8
            if elapsed + limit > plan.round_bound:
                break
            duration = min(limit, 1 + (7*b+3*j) % 29)
            trace.extend([j]*duration)
            elapsed += duration
        ticks.append(trace + [-1]*(plan.round_bound-elapsed))
    expected = torch.tensor(ticks)
    for width in (1, 2, 4, 8, 16):
        for start in range(0, 16, width):
            span = slice(start, start + width)
            part = plan._replace(**{k: v[span] for k,v in plan._asdict().items()
                                   if torch.is_tensor(v)})
            lane = torch.arange(start, start + width)
            live = torch.ones(width, dtype=torch.bool)
            idx = age = done = torch.zeros_like(lane)
            stopped, stopping = ~live, torch.tensor(False)
            history = []
            for t in range(1, part.round_bound + 1):
                history.append(torch.where(stopped, -1, idx))
                age = age + (~stopped).long()
                closed = age >= 1 + (7*lane+3*idx) % 29
                idx, done, stopped, stopping, advance, _ = step_stream_state(
                    live, closed, part, idx, done, stopped, stopping, age,
                    stream_sentence_limit(32, part, idx), turn=torch.tensor(t))
                age = torch.where(advance, 0, age)
            assert stopped.all() and not stopping
            assert torch.equal(torch.stack(history, 1), expected[span])
            assert torch.equal(done, expected[span].amax(1) + 1)
