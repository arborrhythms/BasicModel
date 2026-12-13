"""Contracts for the disposable Sigma weight-budget experiment."""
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
