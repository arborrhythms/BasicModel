"""The paired evaluator works in graph seats even when code width differs."""
import torch
import pytest
from Memory import STMChunks as C
from WffExecution import start, advance, root
from IntensionProjection import Inventory
from Language import PartLayer, NotLayer, MeasureLPLayer, CollapseLayer, DisjunctionLayer
from OrderContract import rule_id
from test_intension_process import _build_two_order_world


def instruction(name, op, arity=1):
    return rule_id(name), arity, name, op


def world(weight):
    owner, _, basic, upper = _build_two_order_world(weight=weight)
    v = owner.nVectors
    rows = torch.arange(v)
    occupied = torch.ones(v, dtype=torch.bool)
    inventory = Inventory(torch.zeros(v, 2), (rows >= owner._order_caps()[0]).long(),
                          occupied, rows[None])
    tree = list(C.empty(1, 4, 2, nodes=8, order_caps=(v,)))
    tree[C.ROWS][0, :2] = torch.tensor([basic[0], upper[0]])
    tree[C.TRUTH][0, :2, 0] = 1.
    tree[C.STATE][0, :2, 2] = 1.
    tree[C.INTENSION][0, :2, :, 0] = torch.tensor([[.8, .3], [.4, .6]])
    return owner, inventory, tree


@torch.no_grad()
@pytest.mark.parametrize("scratch", [None, 4])
def test_graph_edge_reaches_root_without_code_projection(monkeypatch, scratch):
    from Layers import GrammarLayer
    def forbidden(*args, **kwargs):
        raise AssertionError('named subset path used')
    monkeypatch.setattr(GrammarLayer, 'compose_extend', forbidden)
    outcomes = []
    for weight in (1., 0.):
        owner, inventory, tree = world(weight)
        table = (instruction('part', PartLayer(), 2), instruction('not', NotLayer()),
                 instruction('disjunction', DisjunctionLayer(), 2))
        tree[C.CHILDREN][0, 2:6] = torch.tensor([[0, 1], [2, -1], [0, -1], [3, 4]])
        tree[C.RULE][0, 2:6] = torch.tensor([table[i][0] for i in (0, 1, 1, 2)])
        tree = C.with_roots(tuple(tree), torch.tensor([[5,-1,-1,-1]]))
        field = torch.zeros(1, owner.nVectors, 2)
        updated, state = advance(tree, tree, start(tree, field), table, inventory.codes,
                                 torch.tensor([True]), graph=(owner, inventory), application_slots=scratch)
        idea, result, live = root(state, updated, inventory)
        assert live.all() and result.shape == field.shape
        expected = torch.zeros_like(result)
        expected[0, tree[C.ROWS][0,0], 1] = weight
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        outcomes.append(idea)
    torch.testing.assert_close(*outcomes, rtol=0, atol=0)


@pytest.mark.parametrize('name,op', [('measure_lp', MeasureLPLayer), ('collapse', CollapseLayer)])
def test_unrelated_graph_locations_remain_zero(name, op):
    owner, inventory, tree = world(1.)
    table = (instruction(name, op()),)
    tree[C.CHILDREN][0, 2, 0] = 0
    tree[C.RULE][0, 2] = table[0][0]
    tree = C.with_roots(tuple(tree), torch.tensor([[2,-1,-1,-1]]))
    field = torch.zeros(1, owner.nVectors, 2)
    updated, state = advance(tree, tree, start(tree, field), table, inventory.codes,
                             torch.tensor([True]), graph=(owner, inventory))
    _, result, live = root(state, updated, inventory)
    assert live.all()
    field[0, tree[C.ROWS][0,0], 0] = 1.
    torch.testing.assert_close(result, field, rtol=0, atol=0)


@torch.no_grad()
def test_level_barrier_reuse_and_leaf_edit(monkeypatch):
    import WffGraph
    owner, inventory, tree = world(1.)
    table = (instruction('part', PartLayer(), 2), instruction('not', NotLayer()),
             instruction('disjunction', DisjunctionLayer(), 2))
    tree[C.CHILDREN][0, 2:6] = torch.tensor([[0, 1], [2, -1], [0, -1], [3, 4]])
    tree[C.RULE][0, 2:6] = torch.tensor([table[i][0] for i in (0, 1, 1, 2)])
    tree = C.with_roots(tuple(tree), torch.tensor([[5,-1,-1,-1]]))
    field = torch.zeros(1, owner.nVectors, 2)
    events = []
    apply = WffGraph.apply

    def record(owner, inventory, table, rule, left, right, state, codes):
        events.append((rule.item(), left.clone()))
        return apply(owner, inventory, table, rule, left, right, state, codes)

    monkeypatch.setattr(WffGraph, 'apply', record)

    def run(before, after, cache):
        return advance(before, after, cache, table, inventory.codes, torch.tensor([True]),
                       graph=(owner, inventory))

    # Give the independent branch a distinct operand so an early parent
    # at physical address 3 cannot masquerade as its sibling at address 4.
    tree[C.CHILDREN][0, 4, 0] = 1
    updated, cache = run(tree, tree, start(tree, field))
    assert [r for r, _ in events] == [table[i][0] for i in (0, 1, 1, 2)]
    assert events[1][1][0, tree[C.ROWS][0, 1], 0] == 1
    assert events[2][1][0, tree[C.ROWS][0, 0], 0] == 1
    assert cache.extension.shape == (1, 1, owner.nVectors, 2)
    events.clear()
    _, hit = run(updated, updated, cache)
    assert not events
    torch.testing.assert_close(hit, cache, rtol=0, atol=0)
    edited = list(updated)
    edited[C.TRUTH] = updated[C.TRUTH].clone()
    edited[C.TRUTH][0, 1] = torch.tensor([.3, .6])
    _, revised = run(updated, tuple(edited), hit)
    assert len(events) == 4
    _, fresh = run(tuple(edited), tuple(edited), start(edited, field))
    torch.testing.assert_close(revised, fresh, rtol=0, atol=0)
    assert not torch.equal(hit.extension, revised.extension)
