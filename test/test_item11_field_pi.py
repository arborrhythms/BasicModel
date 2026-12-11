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
