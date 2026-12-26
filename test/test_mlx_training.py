"""The MLX adapter must publish one checked transition per admitted page."""
import torch
import pytest

from BreakPacket import BreakPacket
from ContinuousBrick import State, Proposal, open_ring, offer, step
from MLXTraining import Page, lower


def transition(window, state):
    live = window.valid.any(1)
    total = window.data.float().sum(1)
    previous = torch.where(window.reset, 0., state.memory[0])
    predicted = previous * state.weights[0]
    error = total - predicted
    result = State((total,), (state.addresses[0] + window.valid.sum(1),),
                   (state.weights[0] + (error * previous).sum() / 128.,))
    return Proposal(result, predicted + total, live, torch.zeros_like(live, dtype=torch.long))


def test_live_training_pages_match_eager_and_lower(tmp_path):
    packet = BreakPacket()
    state = State((torch.rand(2),), (torch.zeros(2, dtype=torch.long),), (torch.rand(()),))
    original = open_ring(state, torch.zeros(2, 6, dtype=torch.uint8), torch.zeros(2, 2))
    expected = actual = original
    calls = []

    def execute(graph, inputs):
        path = tmp_path / 'training.pte'
        if not calls:
            lower(graph, inputs, path)
            assert path.stat().st_size
        calls.append(1)
        ep = torch.export.export(graph, inputs, strict=False).run_decompositions({})
        assert not ep.state_dict and not ep.constants
        return ep.module()(*inputs)

    for size in (4, 2):
        data = torch.randint(1, 20, (2, size), dtype=torch.uint8)
        ends = torch.zeros_like(data)
        ends[:, -1] = 1
        lengths = torch.full((2,), size)
        expected = step(offer(expected, data, ends, lengths, expected.written)[0], transition)
        actual, ok = offer(actual, data, ends, lengths, actual.written)
        with packet.training_brick(2, 'cpu', queued=True):
            with Page(execute) as page:
                packet.require(ok, 'ring overflow', streams=True)
                actual = step(actual, transition)
                packet.require(actual.fault == 0, 'invalid transition', streams=True)
                packet.before_step()
                page.flush(packet, {})
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(calls) == 2
    assert actual.read.tolist() == [6, 6]
    assert actual.state.addresses[0].tolist() == [6, 6]
    assert actual.sent.tolist() == [2, 2]
    assert not torch.equal(actual.state.weights[0], state.weights[0])


def test_bound_ring_needs_no_graph_for_new_bytes_or_cursor_wrap(monkeypatch):
    from MLXTraining import BoundRing
    from ContinuousBrick import exchange

    def tick(ring, *delivery):
        return exchange(ring, transition, *delivery)

    def unexpected(*args, **kwargs):
        raise AssertionError('a new graph was requested after binding')

    state = State((torch.zeros(2),), (torch.zeros(2, dtype=torch.long),), (torch.ones(()),))
    r = open_ring(state, torch.zeros(2, 4, dtype=torch.uint8), torch.zeros(2, 2))
    ready = torch.ones(2, dtype=torch.bool)
    ends = torch.tensor([[0, 1, 0], [1, 0, 0]], dtype=torch.int8)
    lens = torch.tensor([2, 1])
    slots = torch.zeros_like(ends, dtype=torch.uint8)
    runner = BoundRing(tick, r, (slots, ends, r.written, r.written, ready))
    monkeypatch.setattr(torch.export, 'export', unexpected)
    monkeypatch.setattr(runner.runtime, 'prepare', unexpected)
    for i in range(5):
        page = torch.randint(1, 6, slots.shape, dtype=slots.dtype)
        delivery = page, ends, lens, r.written, ready
        reported = runner.submit(*delivery)
        r, *expected = tick(r, *delivery)
        torch.testing.assert_close(reported, expected, rtol=0, atol=0)
        torch.testing.assert_close(runner.snapshot(), r, rtol=0, atol=0)
    assert r.read.tolist() == [8, 4]
    assert r.commits == 4
    assert r.state.weights[0] != 1


def test_two_critic_updates_use_one_bound_method():
    from AttentionNetwork import OperatorCritic
    from BrickEngine import Engine, example
    from ContinuousBrick import receive
    from MLXTraining import BoundRing

    engine = Engine(OperatorCritic(('move', 'write'), 8, normalized=False), .01)
    ring, states, menus, costs, terminal = example(engine.page.critic, 2, 4)
    states.uniform_(-1., 1.)
    costs.uniform_()
    ring.boundary[:, 1] = 1

    def tick(r, *args):
        return receive(engine(r, *args), torch.ones_like(r.read, dtype=torch.bool))

    args = states, menus, costs, terminal
    runner = BoundRing(tick, ring, args)
    for _ in range(2):
        actions, emitted = runner.submit(*args)
        ring, expected, valid = tick(ring, *args)
        assert torch.equal(actions, expected)
        assert torch.equal(emitted, valid)
        torch.testing.assert_close(runner.snapshot(), ring)
    assert runner.snapshot().state.weights[-1].sum() == 8


def test_runtime_reuses_method_with_fresh_weights():
    from MLXTraining import Runtime

    class Action(torch.nn.Module):
        def forward(self, source, weight):
            strokes = source * weight
            return strokes, weight + source

    graph = torch.fx.symbolic_trace(Action())
    execute = Runtime()
    x = torch.randint(1, 9, (4,)).float()
    w = torch.randint(1, 9, (4,)).float()
    strokes, version = execute(graph, (x, w))
    method = execute.method
    assert execute.last_call['rebuilt']
    assert torch.equal(strokes, x * w)
    second, updated = execute(graph, (x, version))
    assert execute.method is method
    assert not execute.last_call["rebuilt"]
    assert torch.equal(second, x * (x + w))
    assert torch.equal(updated, w + 2*x)


def test_runtime_integer_quotient_addresses():
    from MLXTraining import Runtime

    class Select(torch.nn.Module):
        def forward(self, x, positions):
            address = positions // 2
            return x.index_select(0, address), x[address]

    x = torch.arange(7)
    positions = torch.tensor([3, 4, 9, 10])
    graph = torch.fx.symbolic_trace(Select())
    actual = Runtime()(graph, (x, positions))
    expected = graph(x, positions)
    assert len(actual) == len(expected)
    for value, reference in zip(actual, expected, strict=True):
        assert torch.equal(value, reference)


def test_equal_rank_indices_read_whole_blocks():
    from MLXTraining import Runtime

    class Select(torch.nn.Module):
        def forward(self, table, positions):
            return table[positions], table[:, positions]

    table = torch.randn(6, 28)
    positions = torch.randint(-6, 6, (8, 9))
    graph = torch.fx.symbolic_trace(Select())
    actual = Runtime()(graph, (table, positions))
    for got, expected in zip(actual, graph(table, positions), strict=True):
        assert torch.equal(got, expected)


def test_lower_permuted_stm_slice(tmp_path):
    class Slice(torch.nn.Module):
        def forward(self, x):
            return x.permute(2, 0, 1, 3)[1:].clone().to(torch.float32)

    source = torch.randint(1, 5, (2, 3, 4, 5))
    path = tmp_path / 'slice.pte'
    lower(Slice(), (source,), path)
    assert path.stat().st_size


def test_position_phases_use_integer_remainders_and_float32_on_device():
    from Spaces import WhereEncoding

    position = torch.tensor([0, 1, -2, 2**31 + 1, 2**31 + 2])
    packet = BreakPacket()
    encoder = WhereEncoding(4768, 4, 0)

    def replay(graph, inputs):
        assert all(x.dtype != torch.float64 for x in inputs)
        assert sum(n.target == torch.ops.aten.remainder.Scalar for n in graph.graph.nodes) == 2
        return graph(*inputs)

    with packet.training_brick(5, 'cpu', queued=True):
        with Page(replay) as page:
            phase = encoder.encode_positions(position)
            packet.require(phase.isfinite().all(1), 'invalid phase', streams=True)
            packet.before_step()
            page.flush(packet, {})
    expected = encoder.encode(position.double())
    assert torch.equal(phase, expected)
    assert not torch.equal(phase[-1], phase[-2])


def test_zero_width_reservations_do_not_cross_runtime_boundary():
    packet = BreakPacket()
    reserved = torch.empty(24, 0, dtype=torch.long)
    current = torch.arange(24)[:, None]
    from MLXTraining import Runtime
    runtime = Runtime()

    def execute(graph, inputs):
        assert all(t.numel() for t in inputs)
        return runtime(graph, inputs)

    with packet.training_brick(1, 'cpu', queued=True):
        with Page(execute) as page:
            joined = torch.cat((reserved, current), 1)
            packet.require((joined >= 0).all(), 'invalid reservation')
            packet.before_step()
            page.flush(packet, {})
    assert torch.equal(joined, current)


def test_tiled_field_and_motor_workspace_writes(monkeypatch, tmp_path):
    import Symbols

    monkeypatch.setattr(Symbols, '_POOL_NOGRAD_VOLUME_LIMIT', 24)
    x = torch.rand(4, 3, 1)
    codes = torch.rand(4, 1, 7)
    expected = Symbols._pool_field_nograd(x, codes)
    packet = BreakPacket()

    def replay(graph, inputs):
        path = tmp_path / 'tiles.pte'
        lower(graph, inputs, path)
        assert path.stat().st_size
        return torch.export.export(graph, inputs, strict=False).run_decompositions({}).module()(*inputs)

    with packet.training_brick(1, 'cpu', queued=True):
        with Page(replay) as page:
            pooled = Symbols._pool_field_nograd(x, codes)
            journal = torch.zeros(2, 3, 7)
            torch.cat((pooled[:, :4], pooled[:, 4:]), dim=1, out=journal[1])
            packet.require(pooled.isfinite().all(), 'bad pool')
            packet.before_step()
            page.flush(packet, {})
    assert torch.equal(journal[1], expected)
    assert not journal[0].any()


def test_failed_page_does_not_publish_input_writes():
    packet = BreakPacket()
    version = torch.randn(6)
    snapshot = version.clone()
    with pytest.raises(ValueError, match='rejected'):
        with packet.training_brick(1, 'cpu', queued=True):
            with Page(lambda graph, inputs: graph(*inputs)) as page:
                version[:2].add_(1)
                packet.require(torch.zeros((), dtype=torch.bool), 'rejected')
                packet.before_step()
                page.flush(packet, {})
    assert torch.equal(version, snapshot)


def test_page_rebinds_real_critic_and_publishes_only_after_validation():
    from AttentionNetwork import OperatorCritic
    from BrickEngine import Engine, example
    from ContinuousBrick import receive
    from MLXWrites import rules
    from PumpExport import decompositions

    critic = OperatorCritic(('write', 'turn'), 8, normalized=False)
    critic.cost_sigma.uniform_(-.2, .2)
    engine = Engine(critic, .01)
    actual, features, menus, costs, terminal = example(critic, 2, 5)
    actual.boundary[0, 1] = 1
    features.uniform_(-1., 1.)
    costs.uniform_()
    terminal.uniform_()
    expected = actual
    packet = BreakPacket()
    calls = []

    def execute(module, inputs):
        calls.append(1)
        program = torch.export.export(module, inputs, strict=False).run_decompositions({})
        assert not program.state_dict and not program.constants
        program = program.run_decompositions({**decompositions(), **rules()})
        return program.module()(*inputs)

    for reads in ([2, 5], [5, 5]):
        args = features, menus, costs, terminal
        expected = engine(expected, *args)
        with packet.training_brick(2, 'cpu', queued=True):
            with Page(execute) as page:
                actual = engine(actual, *args)
                packet.require(actual.fault == 0, 'illegal choice', streams=True)
                packet.before_step()
                page.flush(packet, {})
        torch.testing.assert_close(actual, expected)
        assert actual.read.tolist() == reads
        ready = torch.ones(2, dtype=torch.bool)
        actual, strokes, emitted = receive(actual, ready)
        expected, ref, ref_emitted = receive(expected, ready)
        assert torch.equal(emitted, ref_emitted)
        assert torch.equal(strokes, ref)
    assert len(calls) == 2
    assert actual.state.weights[-1].sum() == 10
    assert not torch.equal(actual.state.weights[2], critic.bias)


@pytest.mark.parametrize("mode", ["off", "bf16"])
def test_mlx_precision_choice_preserves_local_fp32(monkeypatch, mode):
    import util
    from MLXTraining import Runtime

    monkeypatch.setenv("MODEL_COMPILE", "mlx")
    monkeypatch.setattr(util, "MODEL_AMP", mode)
    dtype = torch.bfloat16 if mode == "bf16" else torch.float32
    assert util.witness_dtype() == dtype
    packet = BreakPacket()
    x = torch.eye(8)
    with packet.training_brick(1, "cpu", queued=True):
        with Page(Runtime()) as page, util.amp_context(scaler=False)[0]:
            forward = x @ x
            with torch.autocast("cpu", enabled=False):
                local = forward.float() @ x
            packet.require(local.isfinite().all(), "invalid local update")
            packet.before_step()
            page.flush(packet, {})
    assert forward.dtype == dtype
    assert local.dtype == torch.float32
    assert torch.equal(forward.float(), x)
    assert torch.equal(local, x)


def test_runtime_switch_uses_cpu_staging_and_disables_dynamo(monkeypatch):
    import train
    import util
    args = train.parse_args(['--model', 'data/BasicModel_dev4096.xml', '--mlx-runtime'])
    env = {}
    train.apply_compile_target_env(args, env)
    assert env['MODEL_COMPILE'] == 'mlx'
    assert env['BASICMODEL_DEVICE'] == 'cpu'
    assert env['MODEL_AMP'] == 'off'
    mixed = {'MODEL_AMP': 'bf16'}
    train.apply_compile_target_env(args, mixed)
    assert mixed['MODEL_AMP'] == 'bf16'
    monkeypatch.setenv('MODEL_COMPILE', 'mlx')
    assert util.auto_compile_backend() == 'none'
    assert str(util.auto_device()) == 'cpu'


@pytest.mark.parametrize("budget", [1, 5])
def test_two_real_training_bricks_match_cpu_eager(tmp_path, budget):
    """Isolate the two models' global vocabulary, grammar and corpus cursors."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    xml = (root / 'data/BasicModel_dev4096.xml').read_text()
    xml = xml.replace('<architecture>', '<architecture><singlePump>true</singlePump>')
    xml = xml.replace('<training>', '<training><noBackprop>true</noBackprop><sigmaPiCostCritic>true</sigmaPiCostCritic>')
    (tmp_path / 'model.xml').write_text(xml)
    for backend in ('none', 'mlx', 'indexed'):
        env = dict(os.environ, BASICMODEL_DEVICE='cpu', MODEL_AMP='off', BASIC_AUTOLOAD='0',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONPATH=str(root / 'bin'),
                   MODEL_COMPILE='none' if backend == 'none' else 'mlx', ADMISSION=backend)
        subprocess.run([sys.executable, __file__, str(tmp_path), str(budget)], cwd=root, env=env, check=True)
    expected, actual = [torch.load(tmp_path / f'{key}.pt', weights_only=True) for key in ('none', 'mlx')]
    assert len(expected) == len(actual) == 2
    for before, after in zip(expected, actual, strict=True):
        for name in ('bytes', 'strokes', 'ring', 'parameters'):
            assert before[name] == after[name], name
    assert actual[0]['parameters'] != actual[1]['parameters']
    indexed = torch.load(tmp_path / 'indexed.pt', weights_only=True)
    assert expected == actual == indexed
    assert expected[0]['bytes'] != expected[1]['bytes']


def _training_probe(directory, budget):
    import hashlib
    import os

    # Clone the current random stream for comparison. Neither invocation
    # selects a particular initialization.
    backend = os.environ['MODEL_COMPILE']
    rng = directory / 'arrival.pt'
    if backend == 'none':
        torch.save(torch.get_rng_state(), rng)
    else:
        torch.set_rng_state(torch.load(rng, weights_only=True))

    from SentenceAttends import Attends
    from Models import BasicModel, BaseModel
    from util import init_config
    from data import TheData
    from HostReads import accelerator_rules

    def digest(x):
        data = x.detach().contiguous().reshape(-1).view(torch.uint8)
        return hashlib.sha256(data.numpy()).hexdigest()

    strokes, receipts, calls = [], [], []
    attend, run = Attends.run, BasicModel.runBatch

    def record(self, *args, **kwargs):
        result = attend(self, *args, **kwargs)
        strokes.append(self._painted)
        return result

    def checked(self, *args, **kwargs):
        page = kwargs['batch_override'][0]
        result = run(self, *args, **kwargs)
        r = self._packed_replay.committed
        loss = self.primary_costs()['input_reconstruction']
        receipts.append(dict(loss=float(loss), bytes=digest(page), strokes=list(map(digest, strokes.pop())),
                             ring=list(map(digest, (r.read, r.written, r.reset, r.commits))),
                             parameters={k: digest(v) for k, v in self.named_parameters()}))
        return result

    from MLXTraining import ScanCatalog
    mode = os.environ['ADMISSION']
    catalog = directory / 'plans.json'
    engine = ScanCatalog.load(catalog, reference=True) if mode == 'indexed' else ScanCatalog()

    def execute(graph, inputs):
        assert len(graph.graph.nodes) < len(graph.rounds_0.step.graph.nodes)
        calls.append(1)
        result = engine(graph, inputs)
        if mode == 'indexed':
            assert not engine.last_call['rebuilt']
        return result

    Attends.run, BasicModel.runBatch = record, checked
    xml = str(directory / 'model.xml')
    init_config(path=xml, defaults_path='data/model.xml')
    TheData.load('math_chain')
    TheData.refresh_math_chain(answer_line=False)
    model, _ = BaseModel.from_config(xml, data=TheData)
    try:
        model.train()
        model._batch_size_calibrated = True
        model.sentences_per_brick = 4
        model.attention_budget = budget
        model._optimizer = model.getOptimizer()
        model._mlx_runtime = execute
        with accelerator_rules():
            model.runEpoch(optimizer=model._optimizer, batchSize=1, split='train', max_batches=2)
        # Each brick admits two waves. A one-tick opener runs eagerly.
        scans = 2 if budget == 1 else 4
        assert len(calls) == (scans if backend == 'mlx' else 0)
        if mode == 'mlx':
            engine.save(catalog)
        if mode == 'indexed':
            assert engine.last_call['admission'] == 1
        torch.save(receipts, directory / f'{mode}.pt')
    finally:
        model.End()


if __name__ == '__main__':
    from pathlib import Path
    import sys
    _training_probe(Path(sys.argv[1]), int(sys.argv[2]))


def test_runtime_bitwise_operands_and_empty_padding():
    from MLXTraining import Runtime

    class Flags(torch.nn.Module):
        def forward(self, x, y):
            quotient = x // 3
            reserved = x.new_full((0,), 0)
            padded = torch.nn.functional.pad(reserved, (0, 4), value=7)
            return quotient & 255, quotient | (y // 2), padded + x

    graph = torch.fx.symbolic_trace(Flags())
    inputs = (torch.tensor([-23, 0, 255, 1024]), torch.arange(4))
    for actual, expected in zip(Runtime()(graph, inputs), graph(*inputs), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_serialized_writeback_is_a_result_without_portable_copy(tmp_path):
    from BrickEngine import audit_delegate
    from executorch.runtime import Runtime

    class Write(torch.nn.Module):
        def forward(self, state, delta):
            state.add_(delta)
            return state * 2

    x, delta = torch.arange(6), torch.arange(6) + 1
    path = tmp_path / "write.pte"
    lower(torch.fx.symbolic_trace(Write()), (x, delta), path)
    assert audit_delegate(path.read_bytes()) == ('forward', 'MLXBackend', 0)
    program = Runtime.get().load_program(path.read_bytes())
    result, updated = program.load_method('forward').execute([x, delta])
    assert torch.equal(x, torch.arange(6))
    assert torch.equal(updated, x + delta)
    assert torch.equal(result, updated * 2)


def test_serialized_audit_rejects_portable_kernel():
    from BrickEngine import audit_delegate
    from executorch import exir

    unlowered = torch.export.export(torch.nn.ReLU(), (torch.arange(4),))
    portable = exir.to_edge(unlowered).to_executorch().buffer
    with pytest.raises(RuntimeError, match='portable kernels'):
        audit_delegate(portable)


def test_scan_updates_both_loop_state_and_private_accumulator():
    from MLXTraining import Runtime

    x, y = torch.rand(4), torch.rand(4)
    expected = [x, y, torch.zeros_like(x)]
    total = torch.zeros_like(x)
    for _ in range(5):
        a, b, c = expected
        expected = [a + b, b + y, c + a]

    def step(pair):
        a, b = pair
        total.add_(a)
        return a + b, b + y

    packet = BreakPacket()
    with packet.training_brick(1, 'cpu', queued=True):
        with Page(Runtime()) as page:
            u, v = page.repeat(step, (x, y), 5, None)
            packet.require(u.isfinite().all(), 'invalid result')
            packet.before_step()
            page.flush(packet, {})
    torch.testing.assert_close([u, v, total], expected, rtol=0, atol=0)


def test_scan_preserves_draw_order_and_failure_before_last_round():
    from MLXTraining import Runtime

    packet = BreakPacket()
    state = torch.zeros(3)
    original = state.clone()
    with torch.random.fork_rng(devices=[]):
        expected = sum(torch.empty_like(state).exponential_() for _ in range(4))

    def advance(data):
        turn, values = data
        packet.require(turn != 2, 'middle round rejected')
        state.add_(torch.empty_like(values).exponential_())
        return turn + 1, values + 1

    def check(graph, inputs):
        results = Runtime()(graph, inputs)
        torch.testing.assert_close(results[0], expected, rtol=0, atol=0)
        return results

    with pytest.raises(ValueError, match="middle round rejected"):
        with packet.training_brick(1, 'cpu', queued=True):
            with Page(check) as page:
                packet.require(torch.tensor(True), 'middle round rejected')
                page.repeat(advance, (torch.tensor(0), torch.zeros(3)), 4, None)
                packet.before_step()
                page.flush(packet, {})
    assert torch.equal(state, original)


def test_only_live_input_aliases_enter_the_scan_write_set():
    # A temporary can be freed and its storage address reused by a draw.
    state = torch.rand(4)
    with Page(None) as body:
        scratch = torch.empty_like(state)
        scratch.zero_()
        assert not body.written
        state[1:].zero_()
        assert body.written == {state.untyped_storage()._cdata}


def test_empty_matrix_factories_run_in_delegate():
    from MLXTraining import Runtime

    class Empty(torch.nn.Module):
        def forward(self, x):
            a = x.new_zeros((0, 16))
            b = x.new_ones((16, 0))
            return torch.nn.functional.pad(a, (0, 0, 0, 1)) + x, torch.nn.functional.pad(b, (0, 1)) + x.T

    graph = torch.fx.symbolic_trace(Empty())
    x = torch.rand(1, 16)
    results = Runtime()(graph, (x,))
    torch.testing.assert_close(tuple(results), graph(x), rtol=0, atol=0)


def test_indexed_admission_lowers_two_different_programs_to_one_method():
    from MLXTraining import Admission
    from torch.fx.experimental.proxy_tensor import make_fx
    def first(x, w):
        return x * w, w + 1
    def second(x, w, index):
        return x.index_select(0, index) + w, w - 1
    a = (torch.rand(5), torch.rand(1))
    b = (torch.rand(8), a[1] + 1, torch.tensor([6, 1, 0]))
    examples = ((make_fx(first)(*a), a), (make_fx(second)(*b), b))
    admission = Admission()
    for graph, args in examples:
        admission(graph, args)
    admission.seal()
    for i, (graph, args) in enumerate(examples):
        result = admission(graph, args)
        assert all(torch.equal(x, y) for x, y in zip(result, graph(*args), strict=True))
        assert admission.last_call['rebuilt'] == (i == 0)


def test_admitted_scans_publish_carried_versions_in_order(tmp_path):
    from MLXTraining import Admission

    def run(engine, x, version, count):
        packet = BreakPacket()
        with packet.training_brick(1, 'cpu', queued=True):
            with Page(engine) as page:
                result, = page.repeat(lambda carry: (carry[0] + version,), (x,), count, None)
                version.add_(result.sum())
                packet.require(result.isfinite().all(), 'invalid admission')
                packet.before_step()
                page.flush(packet, {})
        return result

    x, y = torch.arange(5).float(), torch.arange(3).float()
    plan = Admission()
    for data, n in ((x, 2), (y, 3)):
        run(plan, data, torch.ones(()), n)
    path = tmp_path / 'admit.json'
    plan.save(path)
    engine = Admission.load(path)
    version = torch.ones(())
    first = run(engine, x, version, 2)
    assert torch.equal(first, x + 2)
    carried = 1 + first.sum()
    assert torch.equal(version, carried)
    second = run(engine, y, version, 3)
    assert torch.equal(second, y + 3 * carried)
    assert torch.equal(version, carried + second.sum())
    assert not engine.last_call['rebuilt']


def test_only_idempotent_admission_lists_repeat_a_live_index():
    from MLXTraining import Admission
    from torch.fx.experimental.proxy_tensor import make_fx
    def membership(seats, counts):
        x = torch.zeros(64).index_fill_(0, seats, 1.)
        return x, torch.zeros(64).index_add_(0, counts, torch.ones_like(counts).float())
    ports = torch.tensor([2, 8, 15]), torch.tensor([1, 4])
    graph = make_fx(membership)(*ports)
    padded = Admission.pad_indices(graph, ports)
    assert len(padded[0]) == 64 and padded[1] is ports[1]
    assert all(torch.equal(a, b) for a, b in zip(graph(*ports), graph(*padded), strict=True))
    assert not graph(*padded)[0][0]


def test_standalone_scan_lowers_only_recurrence_and_rebinds(tmp_path):
    from MLXTraining import ReferenceScan
    engine = ReferenceScan()
    path = tmp_path / 'cell.pte'

    def execute(module, inputs):
        assert len(module.graph.nodes) < 16
        if engine.key is None:
            lower(module, inputs, path)
        return engine(module, inputs)

    for brick in range(2):
        weights = torch.randn(4)
        state = torch.rand(4)
        total = torch.zeros_like(state)

        def advance(carry):
            value = carry[0] + weights
            total.add_(value)
            return (value,)

        actual, = Page(execute).repeat(advance, (state,), 5, None, standalone=True)
        expected = torch.zeros_like(state)
        for _ in range(5):
            state = state + weights
            expected.add_(state)
        assert torch.equal(actual, state) and torch.equal(total, expected)
        assert engine.last_call['rebuilt'] == (brick == 0)
    assert path.stat().st_size > 0


def test_lower_strided_scan_copy(tmp_path):
    class Clone(torch.nn.Module):
        def forward(self, x):
            y = torch.ops.prims.copy_strided.default(x, [1, 3])
            return (y * 2,)

    source = torch.rand(3, 4)
    path = tmp_path / 'copy.pte'
    lower(Clone(), (source,), path)
    assert path.stat().st_size
