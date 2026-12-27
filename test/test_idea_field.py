"""Grammar operations compare corresponding evidence without projecting STM."""
import pytest
import torch

from Intensions import Intension, collapse_edge, positive
from Language import (NotLayer, NonLayer, IsLayer, IsNotLayer, MeasureLayer,
                      MeasureRelationLayer, MeasureLPLayer, CollapseLayer, ConjunctionLayer)
from RootExecution import _apply_intension

UNARY = (NotLayer, NonLayer, IsLayer, IsNotLayer, MeasureLayer, MeasureRelationLayer,
         MeasureLPLayer, CollapseLayer)


@pytest.mark.parametrize("layer", (*UNARY, ConjunctionLayer))
def test_representation_names_are_closed(layer):
    for invalid in ("code", "poles", "unknown"):
        with pytest.raises(ValueError, match="representation"):
            layer(representation=invalid)


@pytest.mark.parametrize("layer", UNARY)
def test_idea_and_evidence_readouts(layer):
    p = torch.tensor([[.75, .25, .5, 0.]])
    n = torch.tensor([[.25, .75, .5, 0.]])
    idea = Intension(p, n)
    expected = {
        NotLayer: idea.swapped(), IsNotLayer: idea.swapped(), IsLayer: idea, NonLayer: idea,
        MeasureLayer: Intension((p-n).relu(), (n-p).relu()),
        MeasureLPLayer: Intension(1-(n-p).relu(), 1-(p-n).relu()),
        CollapseLayer: Intension((p>=n).float(), (n>p).float()),
    }
    result = expected[MeasureLayer if layer is MeasureRelationLayer else layer]
    op = layer(representation="idea")
    torch.testing.assert_close(op(idea), result, atol=0, rtol=0)
    torch.testing.assert_close(_apply_intension(op, idea.packed().flatten(-2)),
                               result.packed().flatten(-2), atol=0, rtol=0)
    if layer is not NonLayer:
        torch.testing.assert_close(op(p), op(positive(p)))
    pair = idea.packed()
    output = torch.zeros_like(pair) if layer is NonLayer else result.packed()
    torch.testing.assert_close(layer(representation="field")(pair), output)
    torch.testing.assert_close(layer(representation="truth")(pair[0, 0]), output[0, 0])
    with pytest.raises(ValueError):
        layer(representation="truth")(p)


def test_oriented_collapse_and_graph_boundary():
    x = Intension(torch.tensor([.25, .75]), torch.tensor([.25, .5]))
    torch.testing.assert_close(CollapseLayer(beta=-1)(x).packed(), torch.tensor([[0., 1.], [1., 0.]]))
    torch.testing.assert_close(CollapseLayer(representation="field", beta=-1)(x.packed()),
                               CollapseLayer(beta=-1)(x).packed())
    torch.testing.assert_close(collapse_edge(x), torch.tensor([0., .25]))
    assert MeasureLPLayer()(x).neg[0] == 1.
