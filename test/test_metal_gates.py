"""CPU tests for the resident page and Metal algebra."""
import torch


def test_window_symbolic_width_uses_only_float32_arithmetic():
    from torch.fx.experimental.proxy_tensor import make_fx
    from SparseGraph import _window_core

    def project(x, y, weights, suffix, other, replace, slots, live):
        return _window_core(x, y, replace, None, weights, other, suffix, slots, live,
                            capture=True, normalized=True)
    for dtype in (torch.float32, torch.bfloat16):
        inputs = (torch.rand(5, 2, 7, 2, dtype=dtype), torch.rand(1, 2, 7, 2, dtype=dtype),
                  torch.rand(4, 5), torch.rand(2, 2, 7, 2), torch.rand(4, 2),
                  torch.tensor([2]), torch.tensor([[1, 2]]), torch.ones(1, 2, dtype=torch.bool))
        graph = make_fx(project, tracing_mode='symbolic')(*inputs)
        for node in graph.graph.nodes:
            for value in torch.utils._pytree.tree_leaves(node.meta.get('val')):
                assert not torch.is_tensor(value) or value.dtype != torch.float64, node
        divisions = [n for n in graph.graph.nodes if n.target == torch.ops.aten.div.Tensor]
        assert any(n.args[1].meta['val'].ndim == 0 and n.args[1].meta['val'].dtype == torch.float32
                   for n in divisions if hasattr(n.args[1], 'meta'))
        torch.testing.assert_close(graph(*inputs), project(*inputs))


def test_equal_support_is_layout_independent_but_one_ulp_is_a_real_lead():
    from Spaces import ConceptualSpace
    reduce = ConceptualSpace.occurrence_support
    x = torch.zeros(55, 2, 2, 2)
    x[:53, :, :, 0] = 1 / 54
    x[:, 1, 1] = x[:, 1, 0]
    expected = reduce(x)
    assert torch.equal(expected[:, 0], expected[:, 1])
    assert torch.equal(reduce(x.transpose(0, 2).contiguous().transpose(0, 2)), expected)
    x.zero_()
    x[0, :, 0, 0] = .9814814925193787
    x[0, :, 1, 0] = .9814815521240234
    votes = reduce(x)
    assert torch.equal(votes, x[0, :, :, 0])
    assert (votes[:, 1] > votes[:, 0]).all()


def test_repeat_describes_round_temporaries_without_allocating_their_storage():
    from MLXTraining import Page
    from torch._subclasses.fake_tensor import FakeTensor
    from types import SimpleNamespace
    observed = []
    def step(state):
        x, = state
        z = x.repeat(4, 1)
        observed.extend((x, z))
        noise = torch.empty_like(x).uniform_()
        return (torch.where(noise > .5, z[:len(x)] + 1, -1.),)
    x = torch.rand(8, 8)
    with Page(SimpleNamespace(backend='mlx-brick')) as page:
        result, = page.repeat(step, (x,), 2, None)
    assert result.device == x.device and result.shape == x.shape
    assert id(observed[0]) not in page.values
    assert all(not isinstance(inp, FakeTensor) for inp in page.inputs.values())
    assert "device(type='meta')" not in repr(page.graph.rounds[0].slots)
    assert all(isinstance(t, FakeTensor) and t.device == x.device for t in observed)
    assert all(t.untyped_storage().device.type == 'meta' for t in observed)


def test_publication_only_journal_chain_does_not_cross_the_scan():
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ResidentStages, _rounds
    def page(x):
        scratch = torch.slice_scatter(torch.zeros(128), x, 0, 0, len(x))
        scratch = torch.slice_scatter(scratch, x, 0, len(x), 2 * len(x))
        return _rounds([x + 1], 1)[0], scratch
    x = torch.rand(8)
    graph = make_fx(page, tracing_mode='fake')(x)
    marker, = (n for n in graph.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default)
    stages = ResidentStages(graph, marker, lambda m: lambda *a: (*m(*a), True), None, 1)
    assert not stages.saved_names
    carry, valid = stages.open(x)
    value, journal, passed = stages.commit((carry,), x)
    assert valid and passed and torch.equal(value, x+1)
    assert torch.equal(journal, torch.cat((x, x, torch.zeros(112))))


def test_static_catalog_inputs_are_real_and_reusable_during_page_recording():
    from MLXTraining import Page
    from RoundTensors import static_indices, _indices
    device = torch.device('cpu')
    _indices.cache_clear()
    with Page(None, resident=True) as page:
        index = static_indices([3, 2, 1], device)
        other = static_indices([3, 2, 1], device)
        page.node(index)
    assert index is other and index.tolist() == [3, 2, 1]
    assert tuple(page.inputs.values()) == (index,)
    assert static_indices([3, 1, 2], device).tolist() == [3, 1, 2]
