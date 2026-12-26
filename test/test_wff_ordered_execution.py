"""An ordered application computes intension and a named graph extension together."""
import pytest
import torch

from Extension import ConceptSet, Context
from Intensions import Intension
from Language import NotLayer, SubtractLayer, PartLayer
from WffExecution import OrderedNode, execute_ordered


def leaf(name, pos, neg, evidence):
    return OrderedNode(intension=Intension(torch.tensor([pos]), torch.tensor([neg])),
                       extension=ConceptSet(torch.tensor([name]), torch.tensor([evidence])))


def test_inorder_visits_and_paired_applications_do_not_follow_storage_order():
    events = []

    class Recording:
        def __init__(self, address, operator):
            self.address, self.operator = address, operator
            self.rule_name = operator.rule_name

        def compose_intension(self, *args):
            events.append((self.address, 'intension'))
            return self.operator.compose_intension(*args)

        def compose_extend(self, *args, context):
            events.append((self.address, 'extension'))
            return self.operator.compose_extend(*args, context=context)

    a = leaf(101, [.8, .3], [.1, .2], [.9, .2])
    b = leaf(202, [.4, .6], [.2, .1], [.5, .4])
    nodes = (OrderedNode((4, 1), Recording(0, SubtractLayer())),
             OrderedNode((2,), Recording(1, NotLayer())), b,
             a, OrderedNode((3,), Recording(4, NotLayer())))
    run = execute_ordered(nodes, (0,))
    assert run.visits == (3, 4, 0, 2, 1)
    assert run.applications == (4, 1, 0)
    assert events == [(at, face) for at in (4, 1, 0) for face in ('intension', 'extension')]
    expected = SubtractLayer().compose_intension(a.intension.swapped(), b.intension.swapped())
    torch.testing.assert_close(run.roots[0].intension, expected, rtol=0, atol=0)
    assert run.roots[0].extension.ids.tolist() == [101]
    torch.testing.assert_close(run.roots[0].extension.values, a.extension.values.flip(-1), rtol=0, atol=0)
    graph = run.roots[0].graph
    assert graph.children == (run.values[4].graph, run.values[1].graph)
    assert graph.children[0].children[0] is run.values[3].graph


def test_shared_addresses_execute_once_but_equal_occurrences_are_distinct():
    from Language import AddLayer
    a = leaf(101, [.8, .3], [.1, .2], [.9, .2])
    nodes = (a, OrderedNode((0,), NotLayer()), OrderedNode((1, 1), AddLayer()),
             a, OrderedNode((3,), NotLayer()))
    run = execute_ordered(nodes, (2, 4))
    assert run.applications == (1, 2, 4)
    assert run.roots[0].graph.children[0] is run.roots[0].graph.children[1]
    assert run.values[0].graph is not run.values[3].graph


@pytest.mark.parametrize('children', [(0,), (8,)])
def test_invalid_structure_is_rejected_before_any_application(children):
    class Never:
        def compose_intension(self, *args):
            raise AssertionError('invalid structure executed an operator')
    with pytest.raises(ValueError, match='cyclic|defined node'):
        execute_ordered((OrderedNode(children, Never()),), (0,))


def test_graph_contract_is_required_instead_of_a_code_space_fallback():
    from Language import AddLayer
    a = leaf(101, [.8, .3], [.1, .2], [.9, .2])
    node = OrderedNode((0, 0), AddLayer(), context=Context(name='undefined_operation'))
    with pytest.raises(ValueError, match='no extension contract'):
        execute_ordered((a, node), (1,))


def test_graph_membership_changes_extension_without_changing_intension():
    from test_intension_process import _build_two_order_world
    outcomes = []
    for weight in (1., 0.):
        owner, _, basic, upper = _build_two_order_world(weight=weight)
        a = leaf(owner.concept_id_at_row(basic[0]), [.8, .3], [.1, .2], [1., 0.])
        b = leaf(owner.concept_id_at_row(upper[0]), [.4, .6], [.2, .1], [1., 0.])
        node = OrderedNode((0, 1), PartLayer(), context=Context(owner, name='part'))
        with torch.no_grad():
            outcomes.append(execute_ordered((a, b, node), (2,)).roots[0])
    torch.testing.assert_close(outcomes[0].intension, outcomes[1].intension, rtol=0, atol=0)
    assert outcomes[0].extension.values[0, 0] > outcomes[1].extension.values[0, 0]


def test_ordered_graph_negation_matches_independently_projected_intension():
    from test_intension_process import _build_two_order_world
    from IntensionProjection import project
    from IntensionProcess import extend
    owner, _, basic, _ = _build_two_order_world()
    width = owner.nVectors
    codes = torch.eye(width)
    pair = torch.zeros(1, width, 2)
    pair[0, basic[0]] = torch.tensor([1., .25])
    orders = torch.zeros(width, dtype=torch.long)
    occupied = torch.ones(width, dtype=torch.bool)
    order = torch.zeros(1, dtype=torch.long)
    names = torch.tensor([owner.concept_id_at_row(i) or -1 for i in range(width)])
    live = names >= 0
    with torch.no_grad():
        seed = project(pair, codes, orders, occupied, order, budget=width)
        grounded = extend(owner, seed.transpose(0, 1))[:, 0, 0]
        source = OrderedNode(intension=Intension.from_packed(pair),
                             extension=ConceptSet(names[live], grounded[live]))
        result = execute_ordered((source, OrderedNode((0,), NotLayer())), (1,)).roots[0]
        independently_projected = project(result.intension.packed(), codes, orders,
                                           occupied, order, budget=width)
        expected = extend(owner, independently_projected.transpose(0, 1))[:, 0, 0]
    torch.testing.assert_close(result.extension.values, expected[live], rtol=0, atol=0)
    assert result.extension.values[:, 1].sum() > 0


def test_actual_stm_tree_uses_same_ordered_pair_without_reconstructing_syntax():
    from test_wff_joint_execution import fixture
    from WffExecution import execute_stm_ordered, advance, start, root
    from Memory import STMChunks as C
    tree, codes, table = fixture()
    names = torch.tensor([101, 202])
    grounded = {at: ConceptSet(names, codes[at, :, None] * tree[C.TRUTH][0, at]) for at in (0, 1)}
    run = execute_stm_ordered(tree, table, grounded)
    updated, state = advance(tree, tree, start(tree), table, codes, torch.tensor([True]))
    intension, extension, ready = root(state, updated)
    assert ready.item()
    assert run.visits == (0, 2, 1, 3)
    assert run.applications == (2, 3)
    torch.testing.assert_close(run.roots[0].intension.packed(), intension, rtol=0, atol=0)
    torch.testing.assert_close(run.roots[0].extension.values, extension[0], rtol=0, atol=0)
    assert run.roots[0].extension.ids.tolist() == [101, 202]
    assert run.roots[0].graph.negated
    with pytest.raises(ValueError, match='independently grounded'):
        execute_stm_ordered(tree, table, {})


def test_stm_reference_cannot_read_a_live_native_page():
    from test_wff_joint_execution import fixture
    from WffExecution import execute_stm_ordered
    from MLXTraining import Page
    tree, _, table = fixture()
    with Page(None, resident=True), pytest.raises(RuntimeError, match='host inspection boundary'):
        execute_stm_ordered(tree, table, {})


def test_ordered_state_readout_preserves_independent_focused_attention():
    from Language import IsLayer
    from FieldLogic import align
    a = leaf(101, [.8, .3], [.1, .2], [.9, .2])._replace(attention=torch.tensor([.25, .75]))
    result = execute_ordered((a, OrderedNode((0,), IsLayer())), (1,)).roots[0]
    expected_state = torch.tensor([[.9, .2, .25, .75]])
    torch.testing.assert_close(result.graph.children[0].state, expected_state, rtol=0, atol=0)
    torch.testing.assert_close(result.extension.values, align(expected_state), rtol=0, atol=0)
    torch.testing.assert_close(result.intension, a.intension, rtol=0, atol=0)
