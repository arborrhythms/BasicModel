"""Deferred operator coefficients belong to their page, never a layer cache."""
import pytest
import torch
from HostReads import accelerator_rules, HostReads
from MLXTraining import Page
from SigmaPi4 import Pi4, Sigma4


@pytest.mark.parametrize('kind', ['pi', 'sigma'])
@pytest.mark.parametrize('resident', [False, True])
def test_recording_does_not_cache_deferred_coefficients(kind, resident):
    layer = Pi4(3, 2) if kind == 'pi' else Sigma4(3, 2)
    parameter = layer.d if kind == 'pi' else layer.weight
    with torch.no_grad():
        with accelerator_rules(), HostReads() as reads, Page(None, resident=resident) as page:
            weights = layer.operator().weight
            page.graph.output((page.node(weights),))
        reads.assert_boundary()
        assert layer.__dict__.get('_published') is None
        graph = page.graph.module() if resident else torch.fx.GraphModule(page.modules, page.graph)
        inputs = tuple(page.inputs.values())
        first, = graph(*inputs)
        torch.testing.assert_close(first, layer.coefficients(), rtol=0, atol=0)
        parameter.add_(.125)
        second, = graph(*inputs)
        torch.testing.assert_close(second, layer.coefficients(), rtol=0, atol=0)
        assert not torch.equal(first, second)
        # Outside capture, ordinary versioned publication remains available.
        published = layer.operator()
        assert layer.operator() is published
