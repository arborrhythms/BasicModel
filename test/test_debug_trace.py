"""Debug hooks: one file of what the model did, and nothing in a traced graph."""
import torch

import DebugTrace


def hooked(x):
    y = x + 1
    if DebugTrace.on():
        # Would break a graph, or bake a constant into one, if it were traced.
        DebugTrace.write('seen', total=y.sum(), values=y)
    return y * 2


def test_a_hook_writes_one_json_line_and_reports_only(tmp_path):
    path = tmp_path / 'debug.jsonl'
    DebugTrace.configure(path)
    try:
        x = torch.arange(3.)
        assert torch.equal(hooked(x), (x + 1) * 2)
        hooked(x + 1)
        assert DebugTrace.read(path) == [
            dict(event='seen', total=6., values=[1., 2., 3.]),
            dict(event='seen', total=9., values=[2., 3., 4.])]
        assert DebugTrace.read(path, 'other') == []
    finally:
        DebugTrace.close()
    assert not DebugTrace.on()
    hooked(torch.arange(3.))
    assert len(DebugTrace.read(path)) == 2


def test_hooks_are_off_with_no_file_named(tmp_path):
    DebugTrace.configure(None)
    assert not DebugTrace.on()
    DebugTrace.configure('  ')
    assert not DebugTrace.on()


def test_a_compiled_graph_holds_no_trace_of_a_hook(tmp_path):
    """``torch.compile``: no graph break, no captured operation, no guard on
    whether the hooks are on, and nothing written while the compiled code runs."""
    path = tmp_path / 'debug.jsonl'
    DebugTrace.configure(path)
    try:
        x = torch.arange(3.)
        report = torch._dynamo.explain(hooked)(x)
        assert report.graph_count == 1 and report.graph_break_count == 0
        assert report.op_count == 2                       # the add and the multiply
        # The graph names the hooks' module and ``on`` (identity checks, as for
        # any function it calls) and never the state that turns them on.
        names = [guard.name for guard in report.out_guards]
        assert not any('_sink' in name or '_path' in name for name in names), names
        compiled = torch.compile(hooked, fullgraph=True, backend='eager')
        assert torch.equal(compiled(x), (x + 1) * 2)
        assert DebugTrace.read(path) == []
        # Turning the hooks off afterwards finds the same graph: nothing guards on them.
        DebugTrace.close()
        with torch._dynamo.config.patch(error_on_recompile=True):
            assert torch.equal(compiled(x), (x + 1) * 2)
    finally:
        DebugTrace.close()
        torch._dynamo.reset()


def test_an_export_and_a_page_capture_hold_no_trace_of_a_hook(tmp_path):
    """``torch.export`` and the ``make_fx`` capture of an MLX page or scan."""
    from torch.fx.experimental.proxy_tensor import make_fx
    path = tmp_path / 'debug.jsonl'
    DebugTrace.configure(path)
    try:
        x = torch.arange(3.)
        captured = make_fx(hooked)(x)
        calls = [node.target.__name__ for node in captured.graph.nodes if node.op == 'call_function']
        assert len(calls) == 2 and 'add' in calls[0] and 'mul' in calls[1], calls

        class Module(torch.nn.Module):
            def forward(self, x):
                return hooked(x)
        program = torch.export.export(Module(), (x,), strict=False)
        calls = [node for node in program.graph.nodes if node.op == 'call_function']
        assert len(calls) == 2
        body = torch.while_loop(lambda i, y: i < 2, lambda i, y: (i + 1, hooked(y)), (torch.tensor(0), x))
        assert torch.equal(body[1], ((x + 1) * 2 + 1) * 2)
        assert DebugTrace.read(path) == []
    finally:
        DebugTrace.close()


def test_the_model_file_names_the_file_and_a_reading_is_recorded_in_it(tmp_path, monkeypatch):
    """``<architecture><debugTrace>`` turns the hooks on: a sentence read
    leaves each round's choice and the finished reading in the one file."""
    from test_item18_expect import lesson, read
    path = tmp_path / 'debug.jsonl'
    model = lesson(tmp_path, monkeypatch, architecture_overrides={'debugTrace': str(path)})
    try:
        assert DebugTrace.on()
        read(model, 'alpha gamma')
        events = DebugTrace.read(path)
        assert {line['event'] for line in events} >= {'choose', 'choice', 'reading'}
        reading = DebugTrace.read(path, 'reading')[-1]
        assert len(reading['actions']) == 1 and len(reading['looks']) == 1
        choice = DebugTrace.read(path, 'choice')[0]
        assert len(choice['action']) == len(choice['look']) == len(choice['push'])
    finally:
        model.End()
        DebugTrace.close()
