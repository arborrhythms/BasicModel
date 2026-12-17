"""Small reference problems for the shared paired operator."""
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
