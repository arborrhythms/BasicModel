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
        if fn is bind_round:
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
    # Narrow, the field reverse and the journal's apply stay native on Metal.
    for fn in (SentenceAttends.narrow, FieldReverse._reverse_core, ChunkJournal.ChunkJournal._apply_core):
        assert fn not in regions
    for fn in (bind_round, deposit):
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


def test_dynamic_wff_order_reductions_share_first_specialization(monkeypatch):
    """Exercise the MPS region selection with CPU tensors and a counting backend."""
    import util
    from Models import BasicModel
    from LocalLearning import pi_updates, sigma_updates

    builds = []
    def capture(graph, inputs):
        builds.append(graph)
        return graph.forward

    def compile_region(fn, *, dynamic, fullgraph, **kwargs):
        if fn in (pi_updates, sigma_updates):
            assert dynamic is True
            return torch.compile(fn, backend=capture, fullgraph=fullgraph, dynamic=dynamic)
        return fn

    monkeypatch.setattr(util, 'compile', compile_region)
    model = SimpleNamespace(no_backprop=True,
                            parallel_wff=True, dynamic_batch_rounds=120)
    BasicModel._enable_sentence_regions(model, 'inductor', 'mps')
    kernels = model._compiled_sentence_regions
    with torch.no_grad():
        for n in (11, 17, 23):
            x = torch.rand(7, 3, 2)
            y = torch.rand(5, 3, 2)
            seats = torch.arange(5)
            args = x, torch.ones(7, dtype=torch.bool), y, seats >= 0, seats, n, True
            torch.testing.assert_close(kernels['sigma_updates'](*args), sigma_updates(*args), atol=0, rtol=0)
            field = torch.rand(6, 7)
            args = field, field.log(), torch.rand(n, 7), y, seats
            torch.testing.assert_close(kernels['pi_updates'](*args), pi_updates(*args), atol=0, rtol=0)
    assert len(builds) == 2
    # Also inspect lifted defaults, invisible in the public kernel arguments.
    for graph in builds:
        doubles = [node.name for node in graph.graph.nodes
                   if getattr(node.meta.get('example_value'), 'dtype', None) == torch.float64]
        assert not doubles


def test_packed_principal_and_products_share_inventory_specializations():
    from Layers import EPS_LOG
    from SparseGraph import activation_products, principal_window, product_support
    builds = []

    def capture(graph, inputs):
        builds.append(graph)
        return graph.forward

    principal = torch.compile(principal_window, fullgraph=True, dynamic=True, backend=capture)
    products = torch.compile(activation_products, fullgraph=True, dynamic=True, backend=capture)
    with torch.no_grad():
        for seats, inventory in ((5, 24), (7, 29), (10, 37)):
            values = torch.rand(seats, 4, 9, 2)
            ids = torch.arange(seats)[:, None].expand(seats, 4)
            rows = torch.arange(inventory)
            args = values, ids, rows, False, rows, 8
            assert torch.equal(principal(*args), principal_window(*args))
            weights = torch.rand(16, inventory)
            support, minimum = product_support(weights, 0)
            pair = torch.nn.functional.pad(torch.stack((weights.T, support.T), 1), (0, 0, 0, 0, 0, 1))
            floor = weights.new_full((), EPS_LOG).log()
            packed = support, minimum, False, pair, floor, weights.sum(1) * floor
            args = values, ids, weights, 0, True, packed
            for actual, expected in zip(products(*args), activation_products(*args), strict=True):
                assert torch.equal(actual, expected)
    assert len(builds) == 2
    assert not any(getattr(node.meta.get('example_value'), 'dtype', None) == torch.float64
                   for graph in builds for node in graph.graph.nodes)
