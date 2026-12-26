"""Negation swaps sparse intension rails and independently exchanges poles."""
import torch


def test_not_swaps_a_full_concept_intension():
    from Language import NotLayer
    code = torch.tensor([[0., .125, .25, .375, .5, .625, .75, .875, 1., .5]], requires_grad=True)
    layer = NotLayer()
    from Intensions import positive
    value = positive(code)
    reflected = layer(value)
    torch.testing.assert_close(reflected.pos, torch.zeros_like(code), rtol=0, atol=0)
    torch.testing.assert_close(reflected.neg, code, rtol=0, atol=0)
    torch.testing.assert_close(layer.reverse(reflected), value, rtol=0, atol=0)
    reflected.neg.sum().backward()
    torch.testing.assert_close(code.grad, torch.ones_like(code), rtol=0, atol=0)


def test_not_keeps_the_explicit_pole_exchange():
    from Language import NotLayer
    layer = NotLayer(representation='poles')
    poles = torch.tensor([[.8, .3], [.6, .6], [0., 0.]])
    torch.testing.assert_close(layer(poles), poles.flip(-1), rtol=0, atol=0)
    torch.testing.assert_close(layer.reverse(layer(poles)), poles, rtol=0, atol=0)


def test_unary_generation_and_inverse_preserve_the_callers_representation():
    from types import SimpleNamespace
    from Language import NotLayer, OperatorControl
    from Intensions import Intension
    from Layers import UnaryOperation

    class Flip(UnaryOperation):
        inverse_kind = 'unary'
        invertible = True

        def reverse(self, value):
            return value.flip(-1)

    owner = OperatorControl.__new__(OperatorControl)
    ops = (SimpleNamespace(gl=NotLayer()), Flip(0, 0))
    choice = torch.tensor([0, 1, 0, 9])
    live = torch.tensor([True, True, False, True])
    pos = torch.tensor([[.75, .5], [.25, 1.], [0., .5], [1., 0.]])
    neg = torch.tensor([[.25, .8], [.75, 0.], [.2, .1], [1., .75]])
    def run(method, value):
        return method(value, choice, live, ops=ops, return_status=True)

    idea = Intension(pos, neg)
    generated, missing = run(owner.generate_unary_step, idea)
    assert isinstance(generated, Intension)
    assert missing.tolist() == [False, False, False, True]
    for original, other, actual in ((pos, neg, generated.pos), (neg, pos, generated.neg)):
        assert torch.equal(actual, torch.stack((other[0], original[1].flip(-1), *original[2:])))
    restored, unavailable = run(owner.reverse_unary_step, generated)
    assert torch.equal(restored.packed(), idea.packed())
    assert torch.equal(unavailable, missing)

    point, unavailable = run(owner.generate_unary_step, pos)
    assert torch.equal(point, torch.stack((torch.zeros_like(pos[0]), pos[1].flip(-1), *pos[2:])))
    assert torch.equal(unavailable, missing)
    restored, unavailable = run(owner.reverse_unary_step, point)
    assert unavailable.tolist() == [True, False, False, True]
    assert torch.equal(restored[0], point[0])
    assert torch.equal(restored[1:], pos[1:])
