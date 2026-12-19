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
    assert torch.equal(strokes, x * w)
    second, updated = execute(graph, (x, version))
    assert execute.method is method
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


def test_runtime_switch_uses_cpu_staging_and_disables_dynamo(monkeypatch):
    import train
    import util
    args = train.parse_args(['--model', 'data/BasicModel_dev4096.xml', '--mlx-runtime'])
    env = {}
    train.apply_compile_target_env(args, env)
    assert env['MODEL_COMPILE'] == 'mlx'
    assert env['BASICMODEL_DEVICE'] == 'cpu'
    monkeypatch.setenv('MODEL_COMPILE', 'mlx')
    assert util.auto_compile_backend() == 'none'
    assert str(util.auto_device()) == 'cpu'


def test_two_real_training_bricks_match_cpu_eager(tmp_path):
    """Isolate the two models' global vocabulary, grammar and corpus cursors."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    xml = (root / 'data/BasicModel_dev4096.xml').read_text()
    xml = xml.replace('<architecture>', '<architecture><singlePump>true</singlePump><sparseGraph>true</sparseGraph>')
    xml = xml.replace('<training>', '<training><noBackprop>true</noBackprop><sigmaPiCostCritic>true</sigmaPiCostCritic>')
    (tmp_path / 'model.xml').write_text(xml)
    for backend in ('none', 'mlx'):
        env = dict(os.environ, BASICMODEL_DEVICE='cpu', MODEL_AMP='off', BASIC_AUTOLOAD='0',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONPATH=str(root / 'bin'),
                   MODEL_COMPILE=backend)
        subprocess.run([sys.executable, __file__, str(tmp_path)], cwd=root, env=env, check=True)
    expected, actual = [torch.load(tmp_path / f'{key}.pt', weights_only=True) for key in ('none', 'mlx')]
    assert len(expected) == len(actual) == 2
    for before, after in zip(expected, actual, strict=True):
        for name in ('bytes', 'strokes', 'ring', 'parameters'):
            assert before[name] == after[name], name
    assert actual[0]['parameters'] != actual[1]['parameters']


def _training_probe(directory):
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
        receipts.append(dict(bytes=digest(page), strokes=list(map(digest, strokes.pop())),
                             ring=list(map(digest, (r.read, r.written, r.reset, r.commits))),
                             parameters={k: digest(v) for k, v in self.named_parameters()}))
        return result

    def execute(graph, inputs):
        calls.append(1)
        return graph(*inputs)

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
        model.attention_budget = 1
        model._optimizer = model.getOptimizer()
        model._mlx_runtime = execute
        with accelerator_rules():
            model.runEpoch(optimizer=model._optimizer, batchSize=1, split='train', max_batches=2)
        assert len(calls) == (2 if backend == 'mlx' else 0)
        torch.save(receipts, directory / f'{backend}.pt')
    finally:
        model.End()


if __name__ == '__main__':
    from pathlib import Path
    import sys
    _training_probe(Path(sys.argv[1]))
