"""No-backprop compiler choices must not leak into legacy models."""
from types import SimpleNamespace

import torch



def test_mps_backend_after_xml(monkeypatch):
    import util
    monkeypatch.delenv("MODEL_COMPILE", raising=False)
    monkeypatch.setattr(util, 'resolve_device', lambda _: 'mps')
    monkeypatch.setattr(util, 'TheCompileBackend', 'eager')
    monkeypatch.setattr(util, '_backend_explicit', False)
    local = SimpleNamespace(no_backprop=True)
    assert util.model_backend(local) == 'inductor'
    assert util.model_backend(SimpleNamespace(no_backprop=False)) == 'eager'
    monkeypatch.setenv('MODEL_COMPILE', 'eager')
    assert util.model_backend(local) == 'eager'


def test_local_regions_no_retained_backward(monkeypatch):
    import util
    from Models import BasicModel
    import CompilerEffects
    import torch._functorch.config as aot
    import SentenceAttends, FieldReverse, ChunkJournal
    from IdentityCredit import bind_round
    from GraphPump import deposit

    def forbidden(*args):
        raise AssertionError('retaining an unused backward')

    regions = {}
    def capture(fn, *, backend, dynamic, fullgraph, **kw):
        assert fullgraph
        if fn in (bind_round, deposit):
            assert dynamic is False
        regions[fn] = backend
        return fn

    monkeypatch.setattr(util, 'compile', capture)
    monkeypatch.setattr(CompilerEffects, 'retained_backward_compiler', forbidden)
    monkeypatch.delenv('BASICMODEL_MPS_IOBUF', raising=False)
    monkeypatch.delenv('BASICMODEL_MPS_REALIZE', raising=False)
    with aot.patch(donated_buffer=True):
        BasicModel._enable_sentence_regions(SimpleNamespace(no_backprop=True), 'inductor', 'mps')
        assert aot.donated_buffer
    for fn in (SentenceAttends.narrow, FieldReverse._reverse_core,
               ChunkJournal.ChunkJournal._apply_core, bind_round, deposit):
        assert regions[fn].keywords['metal'] == (24, 28)


def test_inventory_growth_across_wire_tile_preserves_one_graph():
    from BasicPercepts import field_factor

    graphs = []
    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(field_factor, backend=capture, fullgraph=True)
    with torch.no_grad():
        lanes = torch.rand(16, 64, 2, 2)
        for count in (27, 314):
            entries = torch.rand(count, 2, 2)
            torch._dynamo.maybe_mark_dynamic(entries, 0)
            torch.testing.assert_close(compiled(lanes, entries), field_factor(lanes, entries),
                                       atol=0, rtol=0)
    assert len(graphs) == 1
