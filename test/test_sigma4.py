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


def test_unsigned_static_routes_and_normalized_transpose():
    from Sigma4 import Sigma4
    sigma = Sigma4(1, 1)
    with torch.no_grad():
        sigma.weight.copy_(torch.eye(2).reshape_as(sigma.weight))
    x = torch.tensor([[.2], [.2]])
    torch.testing.assert_close(sigma.back_sums(sigma.sums(x)), x)
    with torch.no_grad():
        sigma.weight.copy_(torch.tensor([[1., .5], [.5, 1.]]).reshape_as(sigma.weight))
    torch.testing.assert_close(sigma.back_sums(sigma.sums(x)), torch.full_like(x, .36))
    torch.testing.assert_close(torch.linalg.pinv(sigma.routes().view(2, 2)) @ sigma.sums(x), x)
    # A cold observation can tell against hot; hearing 'not hot' need not
    # tell for cold. Grammatical negation still exchanges exactly one pair.
    pair = Sigma4(2, 2)
    with torch.no_grad():
        pair.weight.zero_()
        pair.weight[0, 0, 0, 0] = 1.
        pair.weight[1, 1, 0, 0] = 1.
        pair.weight[1, 1, 1, 1] = 1.
    cold = torch.tensor([[1., 0.], [0., 0.]])
    not_hot = torch.tensor([[0., 0.], [0., 1.]])
    torch.testing.assert_close(pair.sums(cold), torch.tensor([[1., 0.], [0., 1.]]))
    torch.testing.assert_close(pair.sums(not_hot), not_hot)


def test_unary_stm_result_keeps_its_operand_open():
    from FieldLogic import TRUTH_ACTION
    from Memory import STMChunks as Tree
    from OperatorStores import OperatorStores, UNARY
    for name, expected in (('measure', (.625, 0.)), ('not', (.2, .7333333333)), ('non', (0., 0.))):
        poles = torch.tensor([[.7333333333, .2]])
        tree = Tree.empty(1, 4, 3)
        rows = torch.ones(1, dtype=torch.bool)
        value = torch.zeros(1, 3)
        tree, leaf = Tree.deposit(tree, value, rows, truth=poles)
        stores = OperatorStores()
        stores.open(tree)
        stores.write(value, UNARY, present=rows, arity=1, truth_action=TRUTH_ACTION[name])
        tree = stores.close()
        torch.testing.assert_close(tree[Tree.TRUTH][0, leaf], poles)
        torch.testing.assert_close(tree[Tree.TRUTH][0, Tree.at(tree)], torch.tensor([expected]))
