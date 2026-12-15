"""Concept parts compose in presence charts; one inventory, two COO passes."""
import math

import pytest
import torch
import Spaces
from symbol_fixtures import readable
from test_cs_sparse_weights import _cs, _mint_row, _evidence, _mint_field, _field_forward
from symbol_fixtures import only_stated, weigh


def test_union_holds_one_present_part_across_orders():
    cs = _cs(nS=128, order=4)
    a0 = torch.zeros(cs._order_caps()[0], 1, 1, 2)
    a0[0, :, :, 0] = 1.
    source = 0
    rows = []
    for order in range(1, 5):
        row = _mint_row(cs, order, 100 + order)
        start, end = cs.order_slice(order - 1)
        readable(cs, *range(start, end))
        weigh(cs, cs.add_concept_edge(row, source), 1.)
        # A concept states at most ``sigmaInputs`` columns.
        store = Spaces._concept_alloc_of(cs).layer()
        for missing in [m for m in range(start, end) if m != source][:store.K - 1]:
            weigh(cs, cs.add_concept_edge(row, missing), 1.)
        source = row
        rows.append(row)
    # Each reads only what it states (nearest symbols fill the rest of a
    # list at their random start).
    only_stated(Spaces._concept_alloc_of(cs).layer(), *rows)
    a = cs.cs_forward_content(a0)
    # The one present part carries its value up each order, through each
    # order's Sigma (tanh of the weight times the value); the absent parts
    # add nothing.
    expected, value = [], 1.
    for _ in rows:
        value = math.tanh(value)
        expected.append([value])
    torch.testing.assert_close(a[rows, :, 0, 0], torch.tensor(expected), atol=2e-6, rtol=0)




@pytest.mark.usefixtures('reduced_evidence')
def test_unwritten_alternative_receives_credit_from_present_witness():
    """A stated entry is given no weight by its statement: the first a
    concept states is its slot's diagonal and begins at one plus a small
    random value, as every new diagonal does, and the gradient reaches
    it."""
    cs = _cs()
    r = _mint_row(cs, 1, 101)
    readable(cs, 0)
    cs.add_concept_edge(r, 0)
    ly = Spaces._concept_alloc_of(cs).layer()
    link = ly._index[(r, ly.column_of_thing(cs.things_reading(r, 0)[0]))]
    assert abs(ly.values[link].item() - 1.) < .5
    a0 = _evidence(torch.full((32, 1), .25), torch.full((32, 1), .75))
    a = cs.cs_forward_content(a0)
    # Both lanes: the entry's start is not zero, so the value stands on one
    # lane or the other, by the start's sign.
    a[r].sum().backward()
    _, sigma, local = ly.sigma_of(r)
    entry = sigma.find(local, ly.column_of_thing(cs.things_reading(r, 0)[0]))
    assert torch.isfinite(sigma.value.grad).all()
    assert sigma.value.grad[entry].abs() > 0




def test_weak_members_are_summed():
    cs = _cs(nS=128, order=2)
    r = _mint_row(cs, 1, 101)
    # A full list: ``sigmaInputs`` members.
    members = Spaces._concept_alloc_of(cs).layer().K
    readable(cs, *range(members))
    for part in range(members):
        weigh(cs, cs.add_concept_edge(r, part), 1.)
    a0 = _evidence(torch.full((cs._order_caps()[0], 1), .001))
    a = cs.cs_forward_content(a0)
    presence = float(a[r, 0, 0, 0])
    # A kind is a list: its members' values are summed by its Sigma.
    assert presence == pytest.approx(math.tanh(members * .001), abs=2e-7)




def test_sparse_growth_preserves_adam_and_pending_credit():
    from Layers import SparseLayer
    layer = SparseLayer(4, 3, nonlinear=False)
    layer.add_edge(2, 0, .4)
    optimizer = torch.optim.Adam([layer.values], lr=.01)
    layer._optimizer = optimizer
    layer(torch.ones(4, 1)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    before = optimizer.state[layer.values]['exp_avg'].clone()
    pending = layer.forward_linear(torch.full((4, 1), .25)).sum()
    layer.add_edge(2, 1, .2)
    torch.testing.assert_close(optimizer.state[layer.values]['exp_avg'][:1], before)
    assert optimizer.state[layer.values]['exp_avg'][1] == 0
    pending.backward()
    assert layer.values.grad[0] != 0
    assert layer.values.grad[1] == 0
    optimizer.step()
    layer.remove_edges([(2, 0)])
    assert optimizer.param_groups[0]['params'][0] is layer.values
    assert optimizer.state[layer.values]['exp_avg'].shape == (1,)


def test_recycled_edge_cannot_receive_pending_gradient():
    from Layers import SparseLayer
    layer = SparseLayer(3, 2, nonlinear=False)
    layer.add_edge(1, 0, .5)
    loss = layer.forward_linear(torch.full((3, 1), .5)).sum()
    layer.remove_edges([(1, 0)])
    layer.add_edge(1, 0, .5)
    loss.backward()
    assert layer.values.grad is None







