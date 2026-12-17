"""Two receptive fields, one signed map and a paired inverse per order."""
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


def test_sigma_pairs_share_one_signed_map_and_prune_in_place(monkeypatch):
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
    # Project asymmetric legacy lanes onto one signed coefficient.
    assert torch.isclose(op.op.weight[0, 2], torch.tensor(.35))
    pos, neg = layer._full_weights_lanes(ids)
    w = torch.zeros(5, 7)
    w[0, 2] = .35
    w[3:] = pos - neg
    dense = torch.einsum('rs,sbtl->rbtl', w.relu(), values) + torch.einsum(
        'rs,sbtl->rbtl', (-w).relu(), values.flip(-1))
    expected = dense[slots.clamp_min(0), torch.arange(2)[None]] * (slots >= 0)[..., None, None]
    monkeypatch.setattr(torch.sparse, 'mm', forbidden)
    with accelerator_rules(), HostReads() as census:
        actual = op.forward(values, ids, slots, True)
    census.assert_boundary()
    assert op.op.narrow == 1
    torch.testing.assert_close(actual, expected)
    assert not actual[1, 0].any()
    with torch.no_grad():
        layer.candidate_weight[0, 3] = layer.candidate_against[0, 3] = 0.
    pruned = Sigma(layer)
    assert torch.equal(pruned.op.rows, op.op.rows)
    assert pruned.op.weight[1, 3] == 0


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
    monkeypatch.setattr(torch.sparse, 'mm', forbidden)
    with accelerator_rules(), HostReads() as census:
        actual = layer(field, stated)[0]
    census.assert_boundary()
    assert layer._graph_matrix.op.narrow == 1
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


def test_ordinary_backward_uses_dense_adjoint_without_coo(monkeypatch):
    matrix = torch.tensor([[.3, 0., .7], [0., .1, .5]])
    op = Operator(matrix, torch.arange(2))
    values = torch.rand(3, 4, requires_grad=True)
    incoming = torch.rand(2, 4)
    monkeypatch.setattr(torch.sparse, 'mm', forbidden)
    op.apply(values).backward(incoming)
    torch.testing.assert_close(values.grad, matrix.T @ incoming)


def forbidden(*args, **kw):
    raise AssertionError("a host factorization or COO kernel was invoked")


def test_oja_and_newton_schulz_keep_both_thin_frames_orthonormal(monkeypatch):
    monkeypatch.setattr(torch.linalg, 'svd', forbidden)
    monkeypatch.setattr(torch.sparse, 'mm', forbidden)
    w = torch.randn(5, 11)
    x = torch.randn(11, 18)
    with accelerator_rules(), HostReads() as census:
        op = Operator(w, torch.arange(5))
        initial = op.weight.clone()
        for _ in range(12):
            op.oja(x, w @ x, .03)
    census.assert_boundary()
    assert not torch.equal(initial, op.weight)
    for q in (op.U, op.V):
        torch.testing.assert_close(q.T @ q, torch.eye(5))
    torch.testing.assert_close((op.U * op.sigma) @ op.V.T, op.weight)


def test_signed_poles_are_monotone_and_disputes_survive_both_maps():
    w = torch.tensor([[1., -1., 0.], [1., 1., -2.]])
    op = Operator(w, torch.arange(2), narrow=1)
    for read, width in ((op.forward, 3), (op.reverse, 2)):
        same = torch.rand(width, 7, 1) + .25
        dispute = read(same.expand(-1, -1, 2))
        assert (dispute > 0).all()
        torch.testing.assert_close(dispute[..., 0], dispute[..., 1])
        x = torch.rand(width, 7, 2)
        for pole in (0, 1):
            more = x.clone()
            more[..., pole] += torch.rand_like(more[..., pole])
            assert (read(more) >= read(x)).all()
    # W^+ W projects onto the input row space, including mixed signs.
    signed = w.T @ torch.randn(2, 7)
    both = torch.rand(3, 7, 1)
    inputs = torch.stack((signed.relu(), (-signed).relu()), -1) + both
    restored = op.reverse(op.forward(inputs))
    torch.testing.assert_close(restored[..., 0] - restored[..., 1], signed)


def test_exact_binary_net_roundtrip_and_rank_cutoff():
    w = torch.tensor([[0., -2.], [.5, 0.]])
    op = Operator(w, torch.arange(2))
    x = torch.tensor([[[1., .25]], [[.5, 1.]]])
    y = op.reverse(op.forward(x))
    assert torch.equal(y[..., 0] - y[..., 1], x[..., 0] - x[..., 1])
    small = Operator(torch.diag(torch.tensor([2., 2.**-16])), torch.arange(2))
    assert torch.equal(small.M, torch.diag(torch.tensor([.5, 0.])))


def test_l1_shrinks_stable_active_candidate_and_recycles_only_its_slot():
    from SigmaPi4 import SparseSigma4
    from SparseGraph import reserve, adopt, K
    layer = SparseSigma4(32, 4, 2, n_candidates=2)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    reserve(layer, 2, 2)
    with torch.no_grad():
        layer.candidate_weight.zero_()
        layer.candidate_against.zero_()
        layer.candidate_weight[0, :K] = 1.
        layer.candidate_weight[0, K:] = .15
    history = []
    for _ in range(3):
        bank = Sigma(layer)
        bank.op.forward(torch.ones(32, 1, 2))
        with accelerator_rules(), HostReads() as census:
            adopt([bank], .1)
        census.assert_boundary()
        history.append((layer.rf_live.clone(), layer.candidate_weight.clone()))
    assert not history[0][0].any() and not history[1][0].any()
    assert 0 < history[0][1][0, K] < .15 and history[1][1][0, K] == 0
    assert layer.rf_live.tolist() == [True, False]
    assert torch.equal(layer.rf_indices[0].sort().values, torch.arange(K))
    assert layer.rf_weights[0].gt(0).all()
    assert not torch.equal(history[1][1][0], history[2][1][0])
    assert not layer.candidate_weight[1].any()
    promoted = Sigma(layer)
    assert promoted.op.rows[0] == 2
    assert promoted.op.weights.size(1) == K
    assert promoted.op.forward(torch.ones(32, 1, 2))[0].gt(0).all()
