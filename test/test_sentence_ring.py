"""Transactional FIFO, lane turnover and exact restart checks."""
import pytest
import torch
from BreakPacket import BreakPacket
from ContinuousBrick import SentenceReplay, State, offer_sentences, open_ring
from InputWorkers import InputWorkers, SentenceProducer, sentence_view
from SentenceAttends import document_reset, reset_document_links
from StreamBrick import build_lane_stream_plan, step_stream_state
from data import SentenceStreamDataset


def encode(row):
    return torch.tensor(list(row.encode().ljust(32, b'\0')), dtype=torch.int8)


def producer(ds, workers):
    return SentenceProducer(ds, 3, workers, encode, word_counter=lambda row: len(row.split()),
                            attention_budget=32, max_bytes=32, max_words=16)


def test_prefetch_commit_fault_and_restart():
    rows = ['a', 'bc', 'd', 'ef', 'g', 'h', 'i', 'j', 'k', 'lm', 'n', 'o']
    ds = SentenceStreamDataset(rows, 2)
    workers = InputWorkers(encode, 2)
    try:
        producer0 = producer(ds, workers)
        q = SentenceReplay()
        first, host, page, after = producer0.take('cpu')
        assert producer0.pending is not None
        assert not ds.all_done()
        view = q.stage(page, first)
        mirror, value = sentence_view(host, view, first).receive()
        assert torch.equal(value, mirror)
        assert torch.equal(value[:, 0], torch.stack([encode(t) for t in first.joined_texts]))
        before = ds.cursor_state()
        packet = BreakPacket()
        def publish(counts):
            assert counts == first.counts
            producer0.publish(after, first)
        with pytest.raises(ValueError, match='incomplete sentence'):
            with packet.training_brick(2, 'cpu', queued=True):
                q.propose(torch.tensor([1, 3]), packet, publish)
                packet.before_step()
        assert ds.cursor_state() == before and q.committed is None
        q.abort()
        q.stage(page, first)
        with packet.training_brick(2, 'cpu', queued=True):
            q.propose(torch.tensor(first.counts), packet, publish)
            packet.before_step()
        saved = ds.cursor_state()
        other = SentenceStreamDataset(rows, 2)
        other.restore_cursor(saved)
        resumed = producer(other, workers).take('cpu')
        following = producer0.take('cpu')
        assert following[0].lane_sources == resumed[0].lane_sources == [[3,4,5],[9,10,11]]
        assert torch.equal(following[2], resumed[2])
        q.stage(following[2], following[0])
        with packet.training_brick(2, 'cpu', queued=True):
            q.propose(torch.tensor(following[0].counts), packet,
                      lambda _: producer0.publish(following[-1], following[0]))
            packet.before_step()
        assert ds.all_done()
        assert q.committed.read.tolist() == q.committed.written.tolist() == [6,6]
    finally:
        workers.close()


def test_sentence_slot_wrap_starvation_and_backpressure():
    page = torch.tensor([[[1,2],[3,4]],[[0,0],[0,0]]])
    r = open_ring(State((),(),()), page[:,:,0], torch.zeros(2,1))
    r = r._replace(data=torch.zeros_like(page))
    sizes = torch.tensor([[2,2],[0,0]])
    flags = sizes.to(torch.int8)
    full, ok = offer_sentences(r, page, sizes, flags, r.written)
    assert ok.all() and full.written.tolist() == [2,0]
    rejected, ok = offer_sentences(full, -page, sizes, flags, full.written)
    assert ok.tolist() == [False,True]
    assert torch.equal(rejected.data, full.data)
    partial = full._replace(read=torch.tensor([1,0]))
    sizes[:,1] = 0
    wrapped, ok = offer_sentences(partial, -page, sizes, sizes.to(torch.int8), partial.written)
    assert ok.all() and wrapped.written.tolist() == [3,0]
    assert wrapped.data[0].tolist() == [[-1,-2],[3,4]]


def test_document_isolation_and_no_refill():
    ds = SentenceStreamDataset(['a','b','c','d','e','f'], 2)
    brick, *_ = producer(ds, None).take('cpu')
    plan = build_lane_stream_plan(brick, attention_budget=32, ring=True)
    assert plan.max_words == 1
    flags = torch.tensor([[True,False],[False,True]])
    advanced = torch.tensor([True,True])
    hard = document_reset(flags, torch.ones(2,dtype=torch.long), advanced)
    pool = (torch.ones(2,4,2),None,None,None,None,torch.ones(2,4,dtype=torch.bool))
    reset = reset_document_links(pool, hard)
    assert not reset[0][0].any() and reset[0][1].all()
    assert not reset[5][0].any() and reset[5][1].all()
    zeros = torch.zeros(2,dtype=torch.long)
    def tick(closed, idx, completed, stopped, draining):
        return step_stream_state(advanced, torch.tensor(closed), plan, idx, completed,
                                 stopped, torch.tensor(draining))
    first = tick([True,False], zeros, zeros, ~advanced, False)
    assert first[0].tolist() == [1,0]
    second = tick([False,True], *first[:3], True)
    assert second[2].tolist() == [False,True] and not second[4].any()
    last = tick([True,True], *second[:3], True)
    assert last[1].tolist() == [2,1] and last[2].all()


def test_ring_plan_reads_device_occupancy_and_document_boundaries():
    from StreamBrick import stream_active_live
    texts = ['ab', 'c', 'de', 'f', '', '']
    ds = SentenceStreamDataset(texts, 2)
    ds.document_ids = [0,0,1,2,2,2]
    brick, _, page, _ = producer(ds, None).take('cpu')
    queue = SentenceReplay()
    queue.stage(page, brick)
    import re
    def spans(raw):
        return [m.span() for m in re.finditer(rb'\S+| +', raw)]
    plan = queue.bind(build_lane_stream_plan(brick, unit_span_fn=spans,
                                             attention_budget=32, ring=True))
    assert plan.count.tolist() == [3,1]
    assert plan.document_end.tolist() == [[False,True,True],[True,False,False]]
    slots = torch.arange(5)[None]
    live = torch.ones(2,5,dtype=torch.bool)
    for index in range(3):
        active = stream_active_live(live, slots, plan, torch.tensor([index,0]))
        assert active.sum(1).tolist() == [1,1]
        assert active[0].nonzero().item() == 2*index


def test_local_compiler_limits_apply_per_graph(monkeypatch):
    import CompilerEffects
    import torch._inductor.compile_fx as backend
    from types import SimpleNamespace
    seen = []
    def capture(graph, inputs, **kwargs):
        seen.append(kwargs['config_patches'])
    monkeypatch.setattr(backend, 'compile_fx', capture)
    monkeypatch.setenv('BASICMODEL_MPS_REALIZE', '28')
    monkeypatch.setenv('BASICMODEL_MPS_IOBUF', '24')
    monkeypatch.setenv('BASICMODEL_MPS_FUSE', '128')
    monkeypatch.setenv('BASICMODEL_MPS_AGGRESSIVE', '1')
    local = SimpleNamespace(no_backprop=True)
    CompilerEffects.region_backend(local, 'inductor', 'mps')(None, ())
    assert seen[0]['realize_reads_threshold'] == 4
    assert seen[0]['realize_acc_reads_threshold'] == 28
    assert 'realize_acc_reads_size_threshold' not in seen[0]
    assert seen[0]['aggressive_fusion'] and seen[0]['max_fusion_size'] == 128
    CompilerEffects.compile_inductor(None, (), metal=(16,8))
    assert seen[1]['realize_acc_reads_size_threshold'] == 0
    assert seen[1]['realize_reads_threshold'] == 8
