"""The pair law applies equally to opening and live pump placements."""
from types import SimpleNamespace

import pytest
import torch

from ConceptPlacement import _motion, _profiles


@pytest.mark.parametrize('n', [16, 256, 513])
@pytest.mark.parametrize('count,live', [(1, False), (9, False), (2, True)])
@torch.no_grad()
def test_pair_cosines_share_one_mean_field(n, count, live):
    q = torch.zeros(n, 1, dtype=torch.float64)
    q[1] = 1
    weights = q.new_zeros(count, n)
    weights[:, :2] = 1

    def profile(cosine):
        x = q.new_zeros(n, 2)
        x[0, 0] = 1
        x[1] = q.new_tensor([cosine, (1 - cosine**2)**.5])
        return x

    def move(s, p):
        return _motion(q, weights, profile(s).T, profile(p),
                       parent_activity=q.new_ones(count, 2) if live else None)

    for s, p in [(0., 0.), (.25, .75), (.75, .5), (.5, 0.), (1., 1.)]:
        expected = torch.zeros_like(q)
        expected[0], expected[1] = (s+p-1)/n, -(s+p-1)/n
        torch.testing.assert_close(move(s, p), expected, atol=1e-14, rtol=0)
        torch.testing.assert_close(move(s, p), move(p, s), atol=1e-14, rtol=0)


@pytest.mark.parametrize('n', [16, 256])
@torch.no_grad()
def test_collective_step_is_bounded_before_clipping(n):
    q = torch.arange(n).remainder(2).float()[:, None]
    bank = torch.ones_like(q)
    step = _motion(q, torch.ones(9, n), bank.T, bank)
    torch.testing.assert_close(step, .5 - q, atol=0, rtol=0)


def test_sparse_and_candidate_parents_share_one_positive_column_norm():
    parent = SimpleNamespace(full_start=2, candidate_weight=torch.tensor([[3., 9., -1.]]),
        nnz=3, nOutput=3, entry_addresses=lambda: torch.tensor([[0, 0], [0, 0], [1, 2]]),
        w=lambda **kwargs: torch.tensor([2., 2., -3.]))
    store = SimpleNamespace(order_sigma=lambda _: parent)
    parents, _, projections, _ = _profiles(store, 0, torch.arange(3), 0, 3, torch.eye(3))
    cosine = parents.T @ parents + projections[0](torch.eye(3))
    torch.testing.assert_close(cosine, torch.tensor([[1., .6, 0.], [.6, 1., 0.], [0., 0., 0.]]))


def test_compiled_strip_includes_sigma_scale():
    # Grad mode selects the captured strip loop even for a small bank.
    q = torch.eye(3)
    parents = torch.ones(1, 3)
    products = parents.T.clone()
    weights = torch.ones(2, 3)
    compiled = torch.compile(_motion, backend='eager', fullgraph=True)
    actual = compiled(q, weights, parents, products)
    torch.testing.assert_close(actual, q.mean(0) - q)
