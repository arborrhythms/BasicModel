"""Placement is local to a stream, an instant and an order."""
from types import SimpleNamespace

import torch
from torch.nn.functional import normalize

from ConceptPlacement import embed_opening, _motion
from Layers import OrderFieldPi


def opening():
    table = torch.tensor([[1., 0., 0.], [.8, .6, 0.], [0., 1., 0.]])
    pi = OrderFieldPi(2, 3, 3)
    pi.full_start = 0
    pi.candidate_weight.data.copy_(torch.tensor([[1., 0.], [1., 0.], [0., 1.]]))
    parent = SimpleNamespace(full_start=0, nnz=0, candidate_weight=torch.tensor([[1., 1., 0.]]))
    store = SimpleNamespace(_tensor_row_keys=range(3), field_pi=[pi], order_sigma=lambda _: parent)
    owner = SimpleNamespace(similarity_codebook=SimpleNamespace(W=table),
                            _concept_allocator=SimpleNamespace(layer=lambda _: store),
                            _order_caps=lambda: (3,), _frozen_rows=set)
    activity = torch.zeros(3, 2, 2, 2)
    activity[:2, 0, 0, 0] = 1.
    activity[2, 1] = 1.
    return owner, table, activity, pi, parent


def test_common_sigma_collects_only_coincident_positive_evidence():
    owner, table, activity, _, _ = opening()
    before = table.clone()
    rng = torch.get_rng_state()
    embed_opening(owner, activity, torch.tensor([True, False]))
    assert table[0] @ table[1] > before[0] @ before[1]
    assert torch.equal(table[2], before[2])
    torch.testing.assert_close(table.norm(dim=-1), torch.ones(3))
    assert torch.equal(rng, torch.get_rng_state())
    before = table.clone()
    activity[1, 0] = torch.eye(2).flip(0)
    embed_opening(owner, activity, torch.tensor([True, True]))
    assert torch.equal(table, before)


def test_distinct_products_disperse_without_moving_frozen_or_absent_heads():
    owner, table, activity, pi, parent = opening()
    owner._frozen_rows = lambda: {0}
    parent.candidate_weight.zero_()
    before = table.clone()
    embed_opening(owner, activity, torch.tensor([True, False]))
    assert torch.equal(table, before)
    pi.candidate_weight.data[1] = torch.tensor([0., 1.])
    embed_opening(owner, activity, torch.tensor([True, False]))
    assert table[0] @ table[1] < before[0] @ before[1]
    assert torch.equal(table[[0, 2]], before[[0, 2]])


def test_weak_membership_and_activation_do_not_get_normalized_away():
    heads = torch.eye(2)
    products = torch.ones(2, 1)
    def step(parent, activity):
        return _motion(heads, torch.tensor([activity]), normalize(torch.tensor([parent]), p=1), products)
    strong = step([1., 1.], [1., 1.])
    assert 0 < step([1., .1], [1., 1.])[0, 1] < strong[0, 1]
    torch.testing.assert_close(step([1., 1.], [.5, 1.]), strong / 2)


def test_factored_motion_matches_pairwise_for_indexed_and_full_inputs():
    from ConceptPlacement import _profiles
    parent = SimpleNamespace(nnz=4, nOutput=2, _host_view=lambda: (
        None, None, [(0, 3), (0, 4), (0, 7), (1, 5)]),
        w=lambda **kw: torch.tensor([1., 3., 9., 1.]))
    pi = SimpleNamespace(nnz=4, entry_row=torch.tensor([3, 4, 4, 5]),
                         entry_input=torch.tensor([3, 3, 4, 5]))
    symbols = SimpleNamespace(covered=True, pi=pi, weights=lambda: torch.ones(4))
    store = SimpleNamespace(order_sigma=lambda _: parent, symbol_table=symbols)
    q = torch.eye(3)
    a = torch.rand(11, 3)
    profiles = _profiles(store, 1, torch.arange(3, 6), 3, 3, q)
    membership = torch.tensor([[.25, .75, 0.], [0., 0., 1.]])
    products = normalize(torch.tensor([[1., 0., 0.], [1., 1., 0.], [0., 0., 1.]]))
    force = (membership.T @ membership - (1 - products @ products.T) / 3) * (a.T @ a) / len(a)
    expected = force @ q - force.sum(1, keepdim=True) * q
    torch.testing.assert_close(_motion(q, a, *profiles), expected)


def test_parallel_concept_loss_uses_no_random_draws():
    from embed import conceptual_sbow_loss_codes
    x = torch.rand(2, 4, 3, requires_grad=True)
    before = torch.get_rng_state()
    conceptual_sbow_loss_codes(x).backward()
    assert torch.equal(before, torch.get_rng_state())
    assert x.grad.isfinite().all() and x.grad.any()
