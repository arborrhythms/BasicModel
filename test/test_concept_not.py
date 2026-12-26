"""Negation complements bounded forms and independently exchanges poles."""
import torch


def test_not_complements_a_full_concept_code():
    from Language import NotLayer
    code = torch.tensor([[0., .125, .25, .375, .5, .625, .75, .875, 1., .5]], requires_grad=True)
    layer = NotLayer()
    reflected = layer(code)
    torch.testing.assert_close(reflected, 1 - code, rtol=0, atol=0)
    torch.testing.assert_close(layer.reverse(reflected), code, rtol=0, atol=0)
    reflected.sum().backward()
    torch.testing.assert_close(code.grad, -torch.ones_like(code), rtol=0, atol=0)


def test_not_keeps_the_explicit_pole_exchange():
    from Language import NotLayer
    layer = NotLayer(representation='poles')
    poles = torch.tensor([[.8, .3], [.6, .6], [0., 0.]])
    torch.testing.assert_close(layer(poles), poles.flip(-1), rtol=0, atol=0)
    torch.testing.assert_close(layer.reverse(layer(poles)), poles, rtol=0, atol=0)
