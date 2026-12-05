"""The explicit measurement boundary on open evidence."""
import pytest
import torch

from ClauseRow import Clause
from Language import GRAMMAR_LAYER_CLASSES
from Meaning import ConceptualMeaning
from MeaningCodes import compose
from architecture import WHERE_WIRES, WHEN_WIRES


def test_measuring_scoped_poles_matches_meaning_and_thought():
    from ThoughtFaces import measure
    from FieldLogic import reduce
    layer = GRAMMAR_LAYER_CLASSES['measure'](representation='poles')
    pairs = torch.tensor([[.8, .5], [.5, .8], [1., 1.], [0., 0.], [0., 1.]],
                         requires_grad=True)
    target = torch.tensor([[.5, 0.], [0., .5], [0., 0.], [0., 0.], [0., 1.]])
    torch.testing.assert_close(layer(pairs), target)
    torch.testing.assert_close(reduce(pairs, operation='measure'), target)
    torch.testing.assert_close(compose('measure', pairs.T.flatten()), target.T.flatten())
    for poles, expected in zip(pairs.tolist(), target.tolist()):
        result = measure(None, {'argin1': tuple(poles)})
        assert [result['support_true'], result['support_false']] == pytest.approx(expected)
    layer(pairs).sum().backward()
    assert pairs.grad.isfinite().all()
    with pytest.raises(NotImplementedError):
        layer.reverse(target)


def test_durable_root_uses_one_measured_row_and_preserves_its_content():
    from part_fixtures import native_store
    width = WHERE_WIRES + WHEN_WIRES + 4
    store, _ = native_store(width=width, percept_width=width, capacity=1)
    point = torch.linspace(0., .8, width)
    clause = Clause(ConceptualMeaning.from_description(point), point=point, evidence=(.5, .8))
    row = store.write_clause(clause)
    assert len(store) == 1
    assert float(store.trust[row]) == pytest.approx(-.5)
    torch.testing.assert_close(store.slots[row, :4], point[:4])
    assert clause.evidence == (.5, .8)


def test_modal_diagnostics_partition_independent_graded_evidence():
    from ConceptEvidence import corners
    pair = torch.tensor([[.75, .4], [1., 1.], [0., 0.]])
    expected = torch.tensor([[.45, .1, .3, .15], [0., 0., 1., 0.], [0., 0., 0., 1.]])
    torch.testing.assert_close(corners(pair), expected)
    torch.testing.assert_close(corners(pair).sum(-1), torch.ones(len(pair)))
