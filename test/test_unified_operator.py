"""Small reference problems for the shared paired operator."""
import pytest
import torch
from HostReads import HostReads, accelerator_rules
from SigmaPiOperator import Operator, paired


def test_dynamic_support_is_a_restriction_not_an_output_slice():
    w = torch.tensor([[1., -1., 1.], [1., 1., 2.]])
    x = torch.rand(3, 4, 2)
    keep = torch.tensor([True, True, False])
    target = paired(w, x)
    partial = target - paired(w[:, 2:], x[2:])
    with accelerator_rules(), HostReads() as census:
        op = Operator(w, held=slice(2, 3))
        conditional = op.reverse(target, known=(x[2:], torch.tensor([2])), conditional=True)
        restricted = op.reverse(partial, support=keep)
    census.assert_boundary()
    expected = paired(torch.linalg.pinv(w * keep), partial)
    torch.testing.assert_close(conditional, expected)
    torch.testing.assert_close(restricted, expected)
    assert not restricted[2].any()
    assert not torch.allclose(op.reverse(partial)[:2], restricted[:2])


def test_predictor_and_graph_share_paired_map():
    from SigmaPi4 import SigmaPi4Layer
    stage = SigmaPi4Layer(3, 4, 5)
    for layer in (stage.pi, stage.sigma):
        op = layer.operator()
        assert isinstance(op, Operator)
        assert op.weight.shape == (layer.nOutput, layer.nInput)
        assert op.U.dtype == op.V.dtype == op.sigma.dtype == torch.float32
        torch.testing.assert_close((op.U * op.sigma) @ op.V.T, op.weight)
        torch.testing.assert_close(op.M, torch.linalg.pinv(op.weight))
        for matrix, fn in ((op.weight, op.forward), (op.M, op.reverse)):
            a = torch.rand(matrix.size(1), 2, 1).expand(-1, -1, 2)
            b = fn(a)
            assert b.abs().sum() > 0
            torch.testing.assert_close(b[..., 0], b[..., 1])
            assert (fn(a + torch.rand_like(a)) >= b).all()


def test_paired_product_signed_zero_and_absence():
    from SigmaPi4 import Pi4
    pi = Pi4(3, 3, free=True, lane_dim=-1)
    with torch.no_grad():
        pi.raw.copy_(torch.tensor([[[1., 0., 0.], [0., -1., 0.], [0., 0., 0.]]]))
    x = torch.tensor([[[0., .5], [.25, 0.], [1., 1.]]])
    torch.testing.assert_close(pi(x), torch.tensor([[[0., .5], [0., .25], [0., 0.]]]))
    assert not pi(torch.zeros_like(x)).any()
    assert not pi.reverse(torch.zeros_like(x)).any()
    torch.testing.assert_close(pi.reverse(pi(x)), x * torch.tensor([[[1.], [1.], [0.]]]))


def test_cutoff_only_regularizes_reverse():
    w = torch.diag(torch.tensor([2., 2.**-16]))
    op = Operator(w)
    assert torch.equal(op.weight, w)
    assert torch.equal(op.M, torch.diag(torch.tensor([.5, 0.])))


def test_product_routes_presence_across_poles_and_ignores_unconnected_inputs():
    op = Operator(torch.tensor([[-.5, 0.]]), chart='pi')
    x = torch.tensor([[.25, 0.], [0., 0.]])
    torch.testing.assert_close(op.product(op.forward(x.clamp_min(1e-6).log()), x),
                               torch.tensor([[0., .5]]))
    x = x.flip(0)
    assert not op.product(op.forward(x.clamp_min(1e-6).log()), x).any()


def test_predictor_publication_reload_and_legacy_rejection():
    import pytest
    from SigmaPi4 import Sigma4
    model = Sigma4(3, 2).requires_grad_(False)
    first = model.operator()
    assert first is model.operator()
    model.weight.neg_()
    second = model.operator()
    assert first is not second
    torch.testing.assert_close(first.weight, -second.weight)
    copy = Sigma4(3, 2).requires_grad_(False)
    copy.load_state_dict(model.state_dict())
    torch.testing.assert_close(copy.operator().M, second.M)
    with pytest.raises(RuntimeError, match="migration"):
        copy.load_state_dict({"svd.raw_sigma": torch.ones(2)}, strict=False)


def test_rectangular_reverse_derivative():
    for shape in ((2, 3), (3, 2)):
        w = (torch.eye(*shape) + .1 * torch.rand(shape)).requires_grad_()
        y = torch.rand(shape[0], 4, 2)
        actual = Operator(w, lazy=True).reverse(y)
        ref = paired(torch.linalg.pinv(w), y)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), w)[0],
                                   torch.autograd.grad(ref.sum(), w)[0])


def test_presence_candidates_only_fill_unexplained_free_columns():
    from SigmaPi4 import SparseSigma4
    from SparseGraph import Sigma, reserve
    layer = SparseSigma4(5, 3, 2, n_candidates=1)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 1)
    layer.full_start = 1
    layer.set_w(layer.add_read(0, 0), .5)
    reserve(layer, 2, 1)
    with torch.no_grad():
        layer.rf_live[0] = True
        layer.rf_indices[0, 0] = 1
        layer.rf_weights[0, 0] = .5
        layer.candidate_weight.copy_(torch.tensor([[.1, .1, 0., .1, .1]]))
        layer.candidate_against.copy_(torch.tensor([[0., 0., .2, 0., 0.]]))
    layer._graph_matrix = Sigma(layer)
    ids = torch.arange(5)
    known = torch.tensor([[.4]]), ids[4:]
    # The established row fixes x0=.5, the adopted row fixes x1=.3.
    # The positive measurement contradicts both, and x3 is unsupported.
    # The negative measurement alone determines x2.
    sums = torch.tensor([[[.25, 0.]], [[.9, .12]], [[.15, 0.]]])
    support = torch.tensor([True, True, True, False, True])
    with accelerator_rules(), HostReads() as reads:
        out = layer.back_presence(sums, ids, known, support=support)
        free = layer.back_presence(sums, ids, known)
    reads.assert_boundary()
    torch.testing.assert_close(out[:, 0], torch.tensor([.5, .3, .6, 0., 0.]))
    # x3 alone would need 7.8 to explain the residual; presence ends at 1.
    torch.testing.assert_close(free[:, 0], torch.tensor([.5, .3, .6, 1., 0.]))


def test_conflicting_candidate_cannot_revise_an_established_percept():
    from SigmaPi4 import SparseSigma4
    from SparseGraph import Sigma
    layer = SparseSigma4(2, 2, 1, n_candidates=1)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 1)
    layer.full_start = 1
    layer.set_w(layer.add_read(0, 0), .5)
    with torch.no_grad():
        layer.candidate_weight.fill_(.25)
        layer.candidate_against.zero_()
    layer._graph_matrix = Sigma(layer)
    # Each stream has the same established percept and a different request.
    sums = torch.tensor([[[.25, 0.], [.25, 0.]], [[.125, 0.], [.25, 0.]]],
                        requires_grad=True)
    ids = torch.arange(2)
    fixed = layer.back_presence(sums, ids, support=torch.tensor([True, False]))
    torch.testing.assert_close(fixed, torch.tensor([[.5, .5], [0., 0.]]))
    result = layer.back_presence(sums, ids)
    torch.testing.assert_close(result, torch.tensor([[.5, .5], [0., .5]]))
    grad, = torch.autograd.grad(result[1].sum(), sums)
    torch.testing.assert_close(grad[..., 0], torch.tensor([[-2., -2.], [4., 4.]]))


def test_inverse_backward_accepts_bfloat16_cotangent():
    from SigmaPiOperator import _Inverse, inverse_matrix, factors
    w = torch.randn(4, 3, requires_grad=True)
    m = inverse_matrix(factors(w.detach()))
    cotangent = torch.randn_like(m)
    out_fp32 = _Inverse.apply(w, m)
    expected, = torch.autograd.grad(out_fp32, w, cotangent)
    out_bf16 = _Inverse.apply(w, m)
    actual, = torch.autograd.grad(out_bf16, w, cotangent.bfloat16())
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_numeric_support_varies_by_lane_and_extent():
    w = torch.tensor([[1., .5, .25], [.25, 1., .5]], requires_grad=True)
    support = torch.tensor([[[True, True, False], [False, True, False]],
                            [[True, False, True], [False, False, False]]])
    y = torch.rand(2, 2, 2)
    with accelerator_rules(), HostReads() as reads:
        actual = Operator(w, lazy=True).restricted_inverse(y, support)
    reads.assert_boundary()
    reference = torch.linalg.pinv(w.detach() * support.unsqueeze(-2))
    expected = (reference @ y.movedim(0, -1).unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(actual.movedim(0, -1), expected)
    actual.sum().backward()
    assert torch.isfinite(w.grad).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('rows,columns,rank', [(16, 65, 1), (16, 65, 2), (16, 65, 9), (40, 12, 3), (8, 8, 2)])
def test_inverse_of_a_map_restricted_to_few_columns_is_its_pseudo_inverse(rows, columns, rank, dtype):
    """Rounding in the null directions is not a supported direction. Counted
    as one, it lies in the span of the true ones, and completing the frame
    then turned them: an exact two-column solve lost half its answer."""
    from SigmaPiOperator import factors, inverse_matrix
    kept = torch.rand(64, columns).argsort(-1) < rank
    w = torch.randn(64, rows, columns, dtype=dtype) * kept[:, None]
    u, s, v = torch.vmap(factors)(w)
    assert ((s > 0).sum(-1) == rank).all()
    torch.testing.assert_close((u * s[:, None]) @ v.mT, w, rtol=0, atol=2e-5)
    # Read through the map, so a draw's conditioning is not the measure.
    back = torch.vmap(lambda a: inverse_matrix(factors(a)))(w)
    torch.testing.assert_close(w @ back @ w, w, rtol=0, atol=2e-3)


def test_a_lightly_read_column_is_recovered_beside_heavy_ones():
    """A float32 sum errs in proportion to its row, so a row of large weights
    must not outvote a small row, the only one to weigh a faint column well."""
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(3, 8, 1, n_candidates=8)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 8)
    layer.full_start = 0
    # Four heavy rows, and four light ones that read the same two places.
    weight = torch.tensor([[1.1e-4, .37, .13], [2.3e-4, .41, .29], [1.7e-4, .17, .43], [3.1e-4, .23, .31],
                           [1.3e-4, 3.7e-4, 1.9e-4], [2.9e-4, 1.1e-4, 4.1e-4], [1.9e-4, 2.3e-4, 2.9e-4],
                           [3.7e-4, 4.3e-4, 1.3e-4]])
    layer._full_weights_lanes = lambda cols: (weight[:, cols], torch.zeros(8, len(cols)))
    presence = torch.tensor([[1., 1., 0.], [1., 0., 1.], [1., 1., 1.]])
    sums = torch.stack((weight @ presence.T, torch.zeros(8, 3)), -1)
    out = layer._complete_inverse(torch.zeros(3, 3), sums, torch.arange(3), None, None, nonneg_both_lanes=True)
    torch.testing.assert_close(out, presence.T, rtol=0, atol=1e-6)


def test_the_candidate_gradient_bound_leaves_a_normalized_step_alone():
    """Adam's step does not grow with its gradient. Clamping one only turns
    the descent into steps of one size, which never settle."""
    from Optimizer import Adam, MultiOptimizer, SGD, normalized_step_parameters
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(4, 2, 2, symbols=None, n_candidates=2)
    ours, theirs = layer.candidate_weight, layer.candidate_against
    optimizer = MultiOptimizer([Adam([ours], lr=1.), SGD([theirs], lr=1.)])
    for parameter in (ours, theirs):
        parameter.grad = torch.ones_like(parameter)
    layer.bound_motor_gradients(1., normalized_step_parameters(optimizer))
    assert (ours.grad == 1.).all()
    assert (theirs.grad == .5 / 4).all()
    assert normalized_step_parameters(torch.optim.Adam([ours])) == {id(ours)}
