"""Checks for the offline placement and order experiments."""
import torch

from ConceptEvidence import coincidence, colocate
from Layers import OrderFieldPi, Pi4, Sigma4
from probe_concept_movement import interaction, move


def test_balanced_pull_keeps_relative_activation_and_ignores_constant_background():
    activity = torch.tensor([[1., .5, 0., 1.], [0., 0., 1., 1.]], dtype=torch.double)
    raw = interaction(activity)
    torch.testing.assert_close(raw[0], activity.new_tensor([0., .125, -.25, 0.]))
    both = interaction(activity, balanced=True)
    torch.testing.assert_close(both[0], activity.new_tensor([0., .125, -.125, 0.]))
    assert not both[3].any() and not both[:, 3].any()
    torch.testing.assert_close(both.sum(1), torch.zeros_like(both[:, 0]))
    torch.testing.assert_close(interaction(activity * .5, balanced=True), both * .25)
    assert not interaction(torch.ones_like(activity)).any()


def test_movement_uses_one_snapshot_and_keeps_radii():
    x = torch.eye(3, dtype=torch.double)
    a = x.new_tensor([[1., 1., 0.], [0., 0., 1.]])
    c = interaction(a, balanced=True)
    y = move(x, c, .1, 1)
    assert (y[0] @ y[1]) > 0 and (y[0] @ y[2]) < 0
    torch.testing.assert_close(y.norm(dim=1), x.norm(dim=1))
    p = torch.tensor([2, 0, 1])
    torch.testing.assert_close(move(x[p], c[p][:, p], .1, 1), y[p])


def test_positive_pi_and_sigma_preserve_coordinate_order_without_negation():
    x = torch.rand(32, 4, 2)
    y = x + torch.rand_like(x) * (1 - x)
    for layer in (Pi4(4, 4, lane_dim=-1), Sigma4(4, 4, nonneg=True)):
        # The claim is of the maps themselves. Column normalization divides
        # by what else is lit, so more evidence elsewhere can lower a read.
        layer.normalized = False
        assert torch.all(layer(x) <= layer(y))
    # Negation swaps support and counterevidence, reversing truth order.
    truth = torch.tensor([[.25, .75], [.75, .25]])
    torch.testing.assert_close(Sigma4.negate(truth), truth.flip(0))


def test_indexed_and_full_coordinate_products_monotone_with_fixed_support():
    layer = OrderFieldPi(3, 2, 1)
    layer.full_start = 1
    layer.seat_candidates(0, 1)
    with torch.no_grad():
        layer.coordinates[0, :3] = torch.arange(3)
        layer.exponents[0, :3] = layer.candidate_weight[0] = torch.tensor([.4, 1., 2.])
    low = torch.rand(24, 1, 2, 3)
    high = low + torch.rand_like(low) * (1 - low)
    stated = low.new_zeros(2, 24, 1, 2)
    assert torch.all(layer(low, stated)[0] <= layer(high, stated)[0])
    support = coincidence(torch.tensor([[[0, 1], [0, 1]]]))
    weak = torch.tensor([[[[.8, 0.], [.25, 0.]]]])
    strong = weak.clone()
    strong[0, 0, 1, 0] = .5
    assert torch.all(colocate(weak, support) <= colocate(strong, support))
