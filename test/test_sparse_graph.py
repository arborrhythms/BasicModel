"""The pump uses a single physical map per order, including candidate seats."""
import torch
from HostReads import HostReads, accelerator_rules
from SparseGraph import Operator, Pi, Sigma


def test_rectangular_svd_handles_dependent_rows():
    w = torch.tensor([[2., 0., 1.], [4., 0., 2.]])
    op = Operator(w, torch.arange(2))
    y = torch.randn(2, 7)
    with accelerator_rules(), HostReads() as census:
        x = op.inverse(y)
        again = op.inverse(op.apply(x))
    census.assert_boundary()
    torch.testing.assert_close(x, torch.linalg.pinv(w) @ y)
    torch.testing.assert_close(again, x)


def test_sigma_pairs_share_one_sparse_multiply_and_prune_in_place(monkeypatch):
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(7, 5, 2, n_candidates=2)
    layer.negation.scale = 0.
    layer.enable_four_route(init_existing=False)
    layer.seat_candidates(1, 3)
    layer.full_start, layer.source_range, layer._bias_column = 3, (0, 4), 5
    k = layer.add_read(0, 2)
    with torch.no_grad():
        layer.four_routes[k].copy_(torch.tensor([[.4, .1], [.2, .6]]))
        layer.candidate_weight[0, 3] = 1.
    op = Sigma(layer)
    values = torch.rand(7, 2, 3, 2)
    ids = torch.arange(7)
    slots = torch.tensor([[0, 3], [1, 4], [4, -1]])
    expected = layer._sums(values, ids, slots, True, piles=True)
    calls = []
    mm = torch.sparse.mm
    def apply(w, x):
        calls.append(w)
        return mm(w, x)
    monkeypatch.setattr(torch.sparse, 'mm', apply)
    with accelerator_rules(), HostReads() as census:
        actual = op.forward(values, ids, slots, True)
    census.assert_boundary()
    assert len(calls) == 1 and calls[0] is op.op.weight
    torch.testing.assert_close(actual, expected)
    assert not actual[1, 0].any()
    with torch.no_grad():
        layer.candidate_weight[0, 3] = layer.candidate_against[0, 3] = 0.
    pruned = Sigma(layer)
    assert torch.equal(pruned.op.rows, op.op.rows)
    assert not pruned.op.weight.to_dense()[2:4, 6:8].any()


def test_pi_uses_one_sparse_chart_for_established_and_candidate_rows(monkeypatch):
    from Layers import OrderFieldPi
    layer = OrderFieldPi(5, 6, 2)
    layer.seat_candidates(0, 4)
    layer.full_start = 4
    with torch.no_grad():
        layer.coordinates[1, :2] = torch.tensor([1, 3])
        layer.exponents[1, :2] = torch.tensor([.3, 1.])
        layer.candidate_weight[0] = torch.tensor([0., .3, 0., 1., 0.])
        layer.candidate_weight[1].zero_()
    field = torch.rand(2, 4, 2, 5)
    field[0, 0, :, 3] = 0
    field[1, 2, :, 1] = 0
    stated = torch.rand(6, 2, 4, 2)
    expected = layer(field, stated)[0]
    layer._graph_matrix = Pi(layer)
    calls = []
    mm = torch.sparse.mm
    def apply(w, x):
        calls.append(w)
        return mm(w, x)
    monkeypatch.setattr(torch.sparse, 'mm', apply)
    with accelerator_rules(), HostReads() as census:
        actual = layer(field, stated)[0]
    census.assert_boundary()
    assert len(calls) == 1 and calls[0].is_sparse
    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual[0], stated[0])
    assert not actual[5].any()


def test_known_delay_is_subtracted_and_excluded_from_inverse():
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(4, 2, 2, n_candidates=2)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    with torch.no_grad():
        layer.candidate_weight.copy_(torch.tensor([[1., 0., .5, 0.], [0., 1., 0., .5]]))
        layer.candidate_against.zero_()
    matrix = Sigma(layer, delay=2)
    ids = torch.arange(4)
    rows = torch.arange(2)
    x = torch.rand(4, 3, 1, 2)
    with accelerator_rules(), HostReads() as reads:
        sums = matrix.forward(x, ids, rows, False)
        known = x[2:], ids[2:]
        restored = matrix.reverse(sums, rows, ids, known)
    reads.assert_boundary()
    torch.testing.assert_close(restored[:2], x[:2])
    assert not restored[2:].any()


def test_log_credit_uses_inverse_of_the_same_pi():
    from Layers import OrderFieldPi
    layer = OrderFieldPi(3, 2, 1)
    layer.seat_candidates(0, 1)
    layer.full_start = 1
    layer._inverse_local = True
    with torch.no_grad():
        layer.coordinates[0, 0] = 0
        layer.exponents[0, 0] = 2.
        layer.candidate_weight[0] = torch.tensor([0., .5, 0.])
    layer._graph_matrix = Pi(layer)
    field = torch.full((1, 1, 2, 3), .25, requires_grad=True)
    out, _ = layer(field, field.new_zeros(2, 1, 1, 2))
    out.log().sum().backward()
    torch.testing.assert_close(field.grad * field, torch.tensor([.5, 2., 0.]).expand_as(field))


def test_ordinary_backward_uses_already_coalesced_adjoint(monkeypatch):
    matrix = torch.tensor([[.3, 0., .7], [0., .1, .5]])
    op = Operator(matrix, torch.arange(2))
    values = torch.rand(3, 4, requires_grad=True)
    incoming = torch.rand(2, 4)
    calls = []
    mm = torch.sparse.mm
    def observe(w, x):
        assert w.is_coalesced()
        calls.append(w.shape)
        return mm(w, x)
    monkeypatch.setattr(torch.sparse, 'mm', observe)
    op.apply(values).backward(incoming)
    assert calls == [(2, 3), (3, 2)]
    torch.testing.assert_close(values.grad, matrix.T @ incoming)
