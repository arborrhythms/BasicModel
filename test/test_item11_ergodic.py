"""Unseeded, balanced examples with an exact zero-gradient solution at symmetry."""
from types import SimpleNamespace as NS

import pytest
import torch

from MotorCortex import MotorNetwork
from SigmaPi4 import SigmaPi4Layer


def task(motor, enabled):
    if motor:
        network = MotorNetwork(4, 12, encoding=NS(fields_width=2, proprio_width=1, stm_width=1),
                               ergodic=enabled, certainty=True)
        encoded = NS(fields=torch.tensor([[2., -2.], [-2., 2.]]), tail=torch.zeros(2, 8),
                     proprio=torch.zeros(2, 1), stm=torch.zeros(2, 1))
        return network, network.stages[0], lambda: network._query(encoded)[0][:, :2]
    network = SigmaPi4Layer(2, 6, 2, zero=True, reduce_output=True, ergodic=enabled, certainty=True)
    lanes = torch.tensor([[[.9, .1], [.1, .9]], [[.1, .9], [.9, .1]]])
    return network, network, lambda: network(lanes)


@pytest.mark.parametrize('certainty', [False, True])
def test_certainty_anneals_only_updated_channels(certainty):
    layer = SigmaPi4Layer(4, 3, 2, ergodic=True, certainty=certainty, nonneg_sigma=True)
    layer.pi.raw.grad = torch.full_like(layer.pi.raw, 1e-9)
    layer.pi.raw.grad[:, :, 1] = 1
    layer.set_sigma(1.)
    for _ in range(3):
        layer.paramUpdate()
    noise = layer.pi.noise
    scale = torch.tensor([1., .5 if certainty else 1., 1.]) / 4
    torch.testing.assert_close(noise.offset, noise.draw * scale, rtol=0, atol=0)
    assert (layer.sigma.coefficients() >= 0).all()
    layer.eval()
    frozen = noise.draw.clone()
    layer.paramUpdate()
    assert torch.equal(noise.draw, frozen)


@pytest.mark.parametrize('enabled', [False, True])
def test_compiled_draw_is_reusable_without_retracing(enabled):
    from torch._dynamo.testing import CompileCounter
    layer = SigmaPi4Layer(4, 6, 3, reduce_output=True, ergodic=enabled, certainty=True)
    count = CompileCounter()
    compiled = torch.compile(layer, backend=count, fullgraph=True)
    x = torch.rand(2, 2, 4, requires_grad=True)
    for sigma in (.5, 0., 1.):
        layer.set_sigma(sigma)
        layer.paramUpdate()
        expected, actual = layer(x), compiled(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        params = (x, *layer.parameters())
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), params),
                                   torch.autograd.grad(expected.sum(), params), rtol=0, atol=0)
    assert count.frame_count == 1


def test_wide_zero_exponents_have_consistent_descent_at_motor_rate():
    layer = SigmaPi4Layer(128, 32, 16, ergodic=True, nonneg_sigma=True, zero=True)
    pi = layer.pi
    with torch.no_grad():
        pi.raw.zero_()
    optimizer = torch.optim.Adam(layer.parameters(), lr=5e-4)
    x = torch.full((2, 2, 128), .9)
    seen = [False, False]
    for _ in range(10):
        optimizer.zero_grad()
        loss = pi(x).mean() - layer.sigma.coefficients().mean()
        loss.backward()
        # Weights are drawn on both sides of zero and act by their size.
        # Descent enlarges each one on the side it was drawn.
        grad = layer.sigma.weight.grad * layer.sigma.noise(layer.sigma.weight).detach().sign()
        assert grad.max() <= 0 and grad.min() < 0
        # The same for a product within its exponent budget of one
        # (FormalSpec 3.2.3.3). A product at its budget is the weighted
        # geometric mean of what it reads: of equal inputs that is the
        # input, whatever the weights, and descent moves none of them.
        drawn = pi.noise(pi.raw).detach()
        grad = (pi.raw.grad * drawn.sign())[0]
        within = drawn[0].abs().sum(0) <= 1.
        if within.any():
            assert grad[:, within].max() <= 0 and grad[:, within].min() < 0
        if not within.all():
            assert grad[:, ~within].abs().max() < 1e-6
        seen[0] |= bool(within.any()); seen[1] |= bool((~within).any())
        optimizer.step()
        layer.paramUpdate()
    # The products began within the budget and descended to it.
    assert all(seen)
    layer.eval()
    assert pi(x).mean() < 1
    # Without exploration the weights began at exactly zero.
    assert layer.sigma.coefficients().mean() > 0
