"""The opening, intervening commands and done all use the same tick."""
from types import SimpleNamespace

import pytest
import torch

import PumpPrograms as programs
from BreakPacket import BreakPacket
from ContinuousBrick import SentenceReplay
from InputWorkers import RefillProducer
from StreamBrick import build_lane_stream_plan, step_stream_state
from data import SentenceStreamDataset


def session():
    store = SimpleNamespace(orders=[], field_pi=[])
    owner = SimpleNamespace(order_zero=None, _concept_allocator=SimpleNamespace(layer=lambda _: store))
    return SimpleNamespace(strokes=None, model=SimpleNamespace(_concept_owner=lambda: owner))


def transaction(fault_tick):
    ds = SentenceStreamDataset([str(i) for i in range(16)], 2)
    producer = RefillProducer(ds, 2, None, lambda s: torch.tensor([ord(s[0]), 0]),
                              max_words=8, word_counter=lambda _: 1, max_bytes=4,
                              attention_budget=12, rounds_per_commit=5)
    delivery = producer.take('cpu')
    brick, _, arrivals, cursor = delivery
    q = SentenceReplay()
    q.stage(arrivals, brick)
    plan = q.bind(build_lane_stream_plan(brick, ring=True, attention_budget=12,
                                         unit_span_fn=lambda s: [(0,len(s))]))
    assert plan.refill_until == 5 and plan.round_bound == 16
    packet = BreakPacket()
    present = plan.count > 0
    streams, pump = programs.start(present, plan.count, plan.round_bound, torch.ones(2, 3, 2), 3, 26)
    assert not pump[0].any() and not pump[1].any()
    # Lane A completes a one-turn sentence, then a three-turn one. Both
    # lanes admit before the cutoff and drain without a further admission.
    duration = torch.tensor([[1,3,4,1], [3,4,1,1]])
    credit = torch.zeros_like(duration)
    turn = torch.zeros((), dtype=torch.long)

    def command(state):
        tick, idx, done, stopped, stopping, history, segments, age = state
        tick = tick + 1
        active = ~stopped
        age = age + active.long()
        close = age == duration.gather(1, idx[:, None]).flatten()
        credit.scatter_add_(1, idx[:, None], active.long()[:, None])
        packet.require(tick != fault_tick, 'bad round')
        idx, done, stopped, stopping, advance, _ = step_stream_state(
            present, close, plan, idx, done, stopped, stopping | (tick >= plan.refill_until))
        history = history.index_copy(0, tick.view(1), (~stopped)[None])
        segments = segments.index_copy(0, tick.view(1), idx[None])
        return tick, idx, done, stopped, stopping, history, segments, torch.where(advance, 0, age)

    def execute():
        with packet.training_brick(2, 'cpu', queued=True):
            _, _, done, stopped, _, history, segments, _ = programs.run(
                command, (turn, *streams), plan.round_bound, session(), packet)
            used = q.end(stopped, done, history, segments, 5, packet,
                         lambda n: producer.publish(cursor, brick, n))
            packet.before_step()
            assert packet.reads == 0 and ds.cursor_state() is None
        return used

    if fault_tick:
        with pytest.raises(ValueError, match='bad round'):
            execute()
        q.abort()
        assert ds.cursor_state() is None and q.committed is None
        assert producer.take('cpu') is delivery
    else:
        used = execute()
        assert used.tolist() == [8,7]
        assert credit.tolist() == [[1,3,4,0], [3,4,0,0]]
        assert ds.cursor_state()['steps'] == [3,2]
        assert q.committed.read.tolist() == [3,2]
        assert q.committed.sent is not q.committed.received
        assert torch.equal(q.committed.sent, q.committed.received)
        assert producer.take('cpu')[0].all_sources == [[3,4,5,6], [10,11,12,13]]
    assert packet.reads == packet.enqueued == 1


def test_open_and_done_share_round_credit_and_drain_once():
    transaction(0)


def test_replayed_failure_rolls_back_the_entire_group():
    transaction(6)


def test_repeat_reads_live_parameters_and_preserves_boolean_masks():
    initial = torch.ones(3)
    weight = torch.randn(3)
    recorder = programs.Recorder((initial,))
    with recorder:
        mask = (initial > 0) & True
        result = torch.where(mask, initial + weight.abs(), initial)
    program = recorder.compile((result,))
    assert 'prim::Loop' in str(program.graph)
    assert 'aten::item' not in str(program.graph)
    weight.fill_(2.)
    with torch.jit.optimized_execution(False):
        actual, = program(5, initial, *recorder.inputs[1:])
    assert torch.equal(actual, torch.full_like(initial, 11.))


def test_native_loop_dispatches_compiled_region_with_current_tensor_ports():
    shift = torch.compile(lambda x, amount: x + amount, backend='eager', fullgraph=True)
    kernel = programs.region(shift)
    x = torch.randn(4)
    amount = torch.randn_like(x)
    recorded = programs.Recorder((x,))
    with recorded:
        result = kernel(x, amount=amount)
    program = recorded.compile((result,))
    assert 'basicmodel::pump_region' in str(program.graph)
    token = programs._calls.set(recorded.regions)
    try:
        amount.fill_(1.)
        with torch.jit.optimized_execution(False):
            shifted, = program(3, x, *recorded.inputs[1:])
        assert torch.equal(shifted, x + 1 + 1 + 1)
    finally:
        programs._calls.reset(token)


def test_inductor_ports_restore_individual_precision_scopes():
    kernel = programs.region(torch.compile(torch.mm, backend='eager', fullgraph=True))
    x = torch.randn(4, 4)
    y = torch.randn(4, 4)
    w = torch.eye(4)
    r = programs.Recorder((x, y))
    with r, torch.autocast('cpu', dtype=torch.bfloat16):
        lower = kernel(x, w)
        with torch.autocast('cpu', enabled=False):
            local = kernel(y, w)
    program = r.compile((lower, local))
    token = programs._calls.set(r.regions)
    try:
        with torch.jit.optimized_execution(False), torch.autocast('cpu', enabled=False):
            a, b = program(1, x, y, *r.inputs[2:])
        assert a.dtype == lower.dtype == torch.bfloat16
        assert b.dtype == local.dtype == torch.float32
        assert torch.equal(a, lower) and torch.equal(b, local)
    finally:
        programs._calls.reset(token)


def test_program_cache_rebinds_live_tensors_and_distinguishes_constants():
    def bind(x, weight, factor):
        r = programs.Recorder((x,))
        with r:
            value = x + factor * weight
        return r.compile((value,)), r.inputs

    x = torch.randn(6)
    first, _ = bind(x, torch.randn_like(x), 2.)
    w = torch.randn_like(x)
    second, ports = bind(x, w, 2.)
    third, _ = bind(x, w, 3.)
    assert first is second and second is not third
    with torch.jit.optimized_execution(False):
        y, = second(1, *ports)
    assert torch.equal(y, x + 2*w)


def test_drain_tiling_keeps_every_address_and_endpoint_exact():
    from FieldReverse import where_match
    grid = torch.randn(1371, 12)
    wires = torch.randn(5, 211, 24)
    axes = [(0, 4), (4, 8), (8, 12)]
    reference = where_match(wires, grid, axes, 1.)
    with torch.no_grad():
        actual = where_match(wires, grid, axes, 1., tiled=True)
    assert actual.shape == (5, 211, 1371)
    assert torch.equal(actual, reference)


def test_metal_prefetch_encodes_without_recording_an_event_on_a_worker(monkeypatch):
    from threading import get_ident
    from InputWorkers import InputWorkers
    workers = InputWorkers(lambda s: torch.tensor([ord(s)]), 2, 'mps', model_transfer=True)
    try:
        delivery = workers.submit(['a', 'b'])
        host, device, event = delivery.delivery.result()
        assert host.flatten().tolist() == [97, 98]
        assert device == torch.device('mps') and event is None
        calls = []
        original = torch.Tensor.to

        def transfer(tensor, *args, **kwargs):
            if tensor is host:
                calls.append((get_ident(), args, kwargs))
                return tensor
            return original(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, 'to', transfer)
        source, result = delivery.receive()
        assert source is result is host
        assert calls == [(get_ident(), (device,), {'non_blocking': True})]
    finally:
        workers.close()


def test_shape_lists_rebind_instead_of_specializing_native_round():
    def record(x):
        recorder = programs.Recorder((x,))
        with recorder:
            out = x.view(len(x), -1) + 1
        return recorder.compile((out,)), recorder.inputs
    small, _ = record(torch.ones(2, 3))
    large, ports = record(torch.ones(7, 3))
    assert small is large
    with torch.jit.optimized_execution(False):
        result, = large(2, *ports)
    assert torch.equal(result, torch.full((7, 3), 3.))


def test_drain_defers_only_the_successor_that_does_not_fit():
    from StreamBrick import StreamBrickBatch
    lanes = [['a'*9, 'a'*9, 'a'*9, 'a'*9], ['b'*9, 'b'*9, 'b'*9, 'b']]
    brick = StreamBrickBatch([], lanes, [], [[False]*4]*2, [], [], None, [False]*2, 4,
                             continuous=True, rounds_per_commit=120)
    plan = build_lane_stream_plan(brick, ring=True, attention_budget=52,
                                  unit_span_fn=lambda s: [(i, i+1) for i in range(len(s))])
    assert plan.round_bound == 152
    assert plan.latest_start[:, 3].tolist() == [108, 119]
    live = torch.ones(2, dtype=torch.bool)
    idx = torch.full((2,), 2)
    state = step_stream_state(live, live, plan, idx, idx, ~live, torch.tensor(False),
                              turn=torch.tensor(109))
    assert state[4].tolist() == [False, True]
    assert state[1].tolist() == [3, 3]


def test_integer_clamp_ceilings_rebind_without_changing_round():
    x = torch.tensor([-1, 914, 1250])
    first = None
    for ceiling in (913, 915, 991, 999, 1181, 1201):
        r = programs.Recorder((x,))
        with r:
            y = x.clamp(0, ceiling)
        program = r.compile((y,))
        if first is None:
            first = program
        assert program is first
        with torch.jit.optimized_execution(False):
            actual, = program(2, x, *r.inputs[1:])
        assert torch.equal(actual, x.clamp(0, ceiling))


def test_native_end_reads_wrapped_lane_without_portable_gather():
    from torch.fx.experimental.proxy_tensor import make_fx
    # Different cursors, including a lane with no delivery. A stale last
    # document marker on that lane cannot reset the next sentence.
    n = torch.tensor([2, 1, 0])
    read = torch.tensor([3, 1, 4])
    tags = torch.tensor([[2, 1, 1, 1], [1, 1, 2, 1], [1, 1, 1, 2]])
    history = torch.tensor([[True, True, False], [True, False, False], [False] * 3])
    args = (torch.ones_like(n, dtype=torch.bool), n, n, history,
            torch.tensor([[0, 0, 0], [1, 0, 0], [1, 0, 0]]), torch.tensor(2),
            read, tags, torch.zeros_like(n, dtype=torch.bool), n, n)
    end = make_fx(programs.end)(*args)
    assert all(node.target != torch.ops.aten.gather.default for node in end.graph.nodes)
    valid, used, cursor, reset, sent = end(*args)
    assert valid.all() and torch.equal(used, n)
    assert torch.equal(cursor, read + n)
    assert reset.tolist() == [True, False, False]
    assert torch.equal(sent, torch.tensor([3, 2, 0]))


def test_parallel_gate_uniform_draws_preserve_interleaved_scan_order():
    from MLXTraining import Page, ReferenceScan

    def advance(carry):
        x, = carry
        gate = torch.empty_like(x).uniform_(0.1, 0.9)
        jitter = torch.empty_like(x).exponential_(2.0)
        return (x + jitter * gate,)

    state = (torch.rand(4),)
    with torch.random.fork_rng(devices=[]):
        expected = state
        for _ in range(6):
            expected = advance(expected)
        expected_next = torch.rand(4)
    result = Page(ReferenceScan()).repeat(advance, state, 6, None, standalone=True)
    assert torch.equal(result[0], expected[0])
    assert torch.equal(torch.rand(4), expected_next)


def test_packed_history_slices_rebind_both_ends_without_a_round_miss():
    x = torch.arange(512)
    first = None
    for lo, hi in ((368, 459), (372, 464)):
        r = programs.Recorder((x,))
        with r:
            y = x[lo:hi]
        fn = r.compile((y,))
        if first is None:
            first = fn
        assert fn is first
        with torch.jit.optimized_execution(False):
            actual, = fn(1, x, *r.inputs[1:])
        assert torch.equal(actual, x[lo:hi])


def test_private_wff_journal_retains_storage_and_freezes_inactive_pages():
    from ViterbiCredit import CostTape
    x = torch.arange(10.).view(2, 5)
    tape = CostTape.empty(x, 4, 4, 5).parallel(2)
    ptr = tape.state.data_ptr()
    action = torch.tensor([1, 2])
    args = (torch.tensor([0, 1]), x, action, x[:, 0], torch.tensor([1, 0]),
            torch.tensor([True, False]), action, action[:, None].expand(-1, 4),
            action[:, None].expand(-1, 6))
    expected = tape.record(*args)
    actual = tape.record(*args, write_if=torch.tensor(True))
    assert actual.state.data_ptr() == ptr
    for a, b in zip(actual, expected, strict=True):
        assert a is b or torch.equal(a, b)
    frozen = actual.record(args[0], x+1, *args[2:], write_if=torch.tensor(False))
    assert torch.equal(frozen.state, expected.state)
