import torch

from Symbols import FieldPi


def test_shared_coordinate_and_joint_product():
    pi = FieldPi(torch.tensor([[1., 0., 0.], [0., 1., 1.]]))
    codes = torch.tensor([[1., 1., -1.], [1., 0., 1.]])
    lanes = torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 1.]]])
    expected = torch.tensor([[[1., 1.], [1., 1.]], [[0., 0.], [0., 1.]]])
    assert torch.equal(pi(codes, lanes), expected)


def test_equal_fields_and_bounded_overlap():
    pi = FieldPi(torch.ones(1, 2))
    one = pi(torch.tensor([[.75, .5]]), torch.tensor([[1., 0.]]))
    two = pi(torch.tensor([[.5, .5], [.5, 0.]]), torch.tensor([[1., 0.], [1., 0.]]))
    assert torch.equal(one, two)
    torch.testing.assert_close(one, torch.tensor([[.375, 0.]]))
    two.sum().backward()
    assert torch.all(pi.field_exponents.grad < 0)
    restored = FieldPi(torch.zeros(1, 2))
    restored.load_state_dict(pi.state_dict())
    assert torch.equal(restored.field_exponents, pi.field_exponents)


def test_batch_specific_codes_are_pooled_per_stream_and_lane():
    codes = torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
    lanes = torch.tensor([[[.5, .1], [.5, .1]], [[.2, .6], [.2, .6]]])
    result = FieldPi(torch.eye(2))(codes, lanes)
    torch.testing.assert_close(result, torch.tensor([[[.5, .1], [.2, .6]], [[.2, .6], [.5, .1]]]))

def test_field_candidates_take_upper_loss_and_restore_without_address_conversion():
    from Layers import OrderFieldPi

    layer = OrderFieldPi(3, 3, 2)
    with torch.no_grad():
        layer.candidate_weight.copy_(torch.tensor([[1., 0., 0.], [0., 1., 1.]]))
        layer.candidate_gain.fill_(1.)
    pooled = torch.tensor([[[[.25, .5, .75], [.5, 0., 0.]]]])
    stated = torch.ones(3, 1, 1, 2)
    actual, dense = layer(pooled, stated)
    torch.testing.assert_close(actual, stated)
    torch.testing.assert_close(dense.flatten(), torch.tensor([.25, .5, .375, 0.]))
    dense.sum().backward()
    assert torch.all(layer.candidate_weight.grad[layer.candidate_weight > 0] < 0)
    restored = OrderFieldPi(3, 3, 2)
    restored.load_state_dict(layer.state_dict())
    torch.testing.assert_close(restored(pooled, stated)[1], dense)
    fresh = OrderFieldPi(3, 3, 2)
    fresh.load_state_dict({})
    assert not fresh.candidate_gain.any()
    torch.testing.assert_close(fresh(pooled, stated)[0], stated)
