"""Contracts for the disposable Sigma and Pi weight-budget experiment."""
import torch
from probe_graded_membership import affinities, budget


def test_l1_budget_limits_the_share_of_a_diffuse_input():
    rows = torch.ones(2, 1000, dtype=torch.double)
    rows[1, 4:] = 0
    distribution = budget(rows)
    torch.testing.assert_close(distribution.sum(1), rows.new_ones(2))
    torch.testing.assert_close(distribution[:, :4].sum(1), rows.new_tensor([.004, 1.]))
    # A common field can still activate every row fully.
    torch.testing.assert_close(distribution @ rows[0], rows.new_ones(2))


def test_rescaling_preserves_signs_and_sparse_projection_can_zero_small_entries():
    w = torch.tensor([[1., -.5, .1], [-.5, 0., 0.], [0., 0., 0.]], dtype=torch.double)
    assert torch.equal(budget(w).sign(), w.sign())
    projected = budget(w, sparse=True)
    torch.testing.assert_close(projected, w.new_tensor([[.75, -.25, 0.], [-1., 0., 0.], [0., 0., 0.]]))
    torch.testing.assert_close(budget(projected, sparse=True), projected)


def test_common_input_and_parent_supply_graded_affinity_once_per_pair():
    head = torch.tensor([[.3, -.7], [.5, -.5], [0., 1.]])
    parent = torch.tensor([[.2, .4, .4]])
    torch.testing.assert_close(affinities(head, parent),
                               torch.tensor([[0., .23, .08], [.23, 0., .16], [.08, .16, 0.]]))
    assert not affinities(head).diagonal().any()


def test_joint_budget_uses_legal_sigma_columns_and_effective_pi_powers_only():
    from types import SimpleNamespace as NS
    from probe_graded_membership import constrain

    basic = NS(candidate_weight=torch.tensor([[1., -3.]]))
    upper = NS(nInput=6, source_range=(1, 3), _bias_column=4,
               candidate_weight=torch.tensor([[12., 1., -1., 12., 1., -1.]]))
    pi = NS(full_start=0, candidate_weight=torch.tensor([[1., 3., -4.], [-2., 0., 0.]]))
    store = NS(orders=[upper], field_pi=[pi, NS()])
    owner = NS(order_zero=basic, _concept_allocator=NS(layer=lambda _: store))
    original = pi.candidate_weight.clone()
    constrain(owner, False)
    assert torch.equal(original, pi.candidate_weight)
    torch.testing.assert_close(basic.candidate_weight, torch.tensor([[.25, -.75]]))
    torch.testing.assert_close(upper.candidate_weight, torch.tensor([[12., .25, -.25, 12., .25, -.25]]))
    constrain(owner, False, products='rescale')
    torch.testing.assert_close(pi.candidate_weight, torch.tensor([[.25, .75, -4.], [-2., 0., 0.]]))
    # A learned increase consumes share previously available to another input.
    pi.candidate_weight[0, 0] += 1
    constrain(owner, False, products='rescale')
    assert pi.candidate_weight[0, 1] < .75
    torch.testing.assert_close(pi.candidate_weight.relu().sum(1), torch.tensor([1., 0.]))


def test_pi_simplex_keeps_a_unit_budget_even_when_all_powers_are_nonpositive():
    from probe_graded_membership import simplex

    w = torch.tensor([[-1., -1., -2.], [0., 0., 0.], [.9, .4, -.2]], dtype=torch.double)
    projected = simplex(w)
    torch.testing.assert_close(projected, w.new_tensor([[.5, .5, 0.], [1/3]*3, [.75, .25, 0.]]))
    torch.testing.assert_close(projected.sum(1), w.new_ones(3))
    torch.testing.assert_close(simplex(projected), projected)
    torch.testing.assert_close(simplex(w + 2), projected)
