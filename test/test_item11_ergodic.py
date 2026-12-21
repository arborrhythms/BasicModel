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


@pytest.mark.parametrize('motor', [False, True])
@pytest.mark.usefixtures('serial_loop')
def test_parameter_draw_escapes_zero_symmetry_and_learns_clean_target(motor):
    target = torch.tensor([[.25, -.25], [-.25, .25]])
    for enabled in (False, True):
        network, stage, read = task(motor, enabled)
        with torch.no_grad():
            for param in network.parameters():
                param.zero_()
        opt = torch.optim.Adam(network.parameters(), lr=.025)
        # Opposite labels cancel for any input-independent output. At zero
        # the clean exponents have zero derivative; verify symmetry breaks
        # within the opening redraws (a single redraw can land entirely <= 0).
        saw_pi_grad = False
        saw_asym = False
        for step in range(80):
            opt.zero_grad()
            value = read()
            (value - target).square().mean().backward()
            if step < 4:
                saw_pi_grad = saw_pi_grad or bool(stage.pi.raw.grad.ne(0).any())
                saw_asym = saw_asym or bool(value[:, 0].ne(value[:, 1]).any())
                if step == 3:
                    assert saw_pi_grad == enabled
                    assert saw_asym == enabled
            if not enabled:
                assert not stage.pi.raw.grad.ne(0).any()
                assert not value[:, 0].ne(value[:, 1]).any()
            network.paramUpdate()
            opt.step()
        network.eval()
        result = read()
        if enabled:
            assert (result - target).square().mean() < target.square().mean() / 2
        else:
            assert torch.equal(result, torch.zeros_like(target))
            assert all(not p.any() for p in network.parameters())


@pytest.mark.parametrize('motor', [False, True])
@pytest.mark.usefixtures('serial_loop')
def test_disabled_zero_sigma_and_eval_are_bit_exact_including_gradients(motor):
    clean, _, base = task(motor, False)
    noisy, stage, observed = task(motor, True)
    noisy.load_state_dict(clean.state_dict(), strict=True)
    def evaluate(model, fn):
        result = fn()
        return result, torch.autograd.grad(result.sum(), tuple(model.parameters()), allow_unused=True)
    reference = evaluate(clean, base)
    noisy.eval()
    torch.testing.assert_close(evaluate(noisy, observed), reference, rtol=0, atol=0)
    noisy.train()
    noisy.set_sigma(0)
    torch.testing.assert_close(evaluate(noisy, observed), reference, rtol=0, atol=0)
    noisy.set_sigma(.5)
    current = observed()
    assert not torch.equal(current, reference[0])
    assert torch.equal(current, observed())  # recomputation within a step
    noisy.paramUpdate()
    assert not torch.equal(current, observed())
    assert stage.pi.weights().min() >= 0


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


@pytest.mark.usefixtures('serial_loop')
def test_xml_and_cached_model_step_reach_motor_and_stack_once(monkeypatch):
    from Models import BaseModel
    from SigmaPi4 import SigmaPi4Stack
    from util import TheXMLConfig

    values = {'architecture.ergodic': True, 'architecture.training.certainty': True,
              'architecture.sigmaPiVersion': 4}
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs:
                        values[key] if key in values else get(key, *args, **kwargs))
    owner = torch.nn.Module()
    owner.spaces = ()
    owner.ergodic = True
    owner.motor = MotorNetwork(4, 12, encoding=NS(fields_width=2, proprio_width=1, stm_width=1))
    owner.stack = SigmaPi4Stack(2, 4)
    stage = owner.motor.stages[0]
    first, pi = owner.stack.stages[0].pi.noise, stage.pi.noise
    BaseModel.set_sigma(owner, 0)
    assert not first.offset.any() and not pi.offset.any()
    BaseModel.set_sigma(owner, .5)
    owner.stack.stages[0].pi.raw.grad = torch.ones_like(owner.stack.stages[0].pi.raw)
    monkeypatch.setattr(owner, "modules", lambda: pytest.fail("rescanned module tree"))
    stage.pi.raw.grad = torch.ones_like(stage.pi.raw)
    BaseModel.paramUpdate(owner)
    assert first.observations.eq(1).all() and pi.observations.eq(1).all()
    assert first.offset.any() and pi.offset.any()


@pytest.mark.usefixtures('serial_loop')
def test_motor_query_fullgraph_keeps_parameter_gradients():
    network, _, read = task(True, True)
    compiled = torch.compile(read, backend='aot_eager', fullgraph=True)
    for _ in range(2):
        expected, actual = read(), compiled()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        params = tuple(network.stages.parameters())
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), params),
                                   torch.autograd.grad(expected.sum(), params), rtol=0, atol=0)
        network.paramUpdate()


def test_wide_zero_exponents_have_consistent_descent_at_motor_rate():
    layer = SigmaPi4Layer(128, 32, 16, ergodic=True, nonneg_sigma=True, zero=True)
    pi = layer.pi
    # Each product's own slope: 32 products near one always share one unit of
    # mass, and the mean of those shares cannot change.
    pi.normalized = False
    with torch.no_grad():
        pi.raw.zero_()
    optimizer = torch.optim.Adam(layer.parameters(), lr=5e-4)
    x = torch.full((2, 2, 128), .9)
    for _ in range(10):
        optimizer.zero_grad()
        loss = pi(x).mean() - layer.sigma.coefficients().mean()
        loss.backward()
        # Weights are drawn on both sides of zero and act by their size.
        # Descent enlarges each one on the side it was drawn.
        for weight, noise in ((pi.raw, pi.noise), (layer.sigma.weight, layer.sigma.noise)):
            grad = weight.grad * noise(weight).detach().sign()
            assert grad.max() <= 0 and grad.min() < 0
        optimizer.step()
        layer.paramUpdate()
    layer.eval()
    assert pi(x).mean() < 1
    # Without exploration the weights began at exactly zero.
    assert layer.sigma.coefficients().mean() > 0


@pytest.mark.usefixtures('serial_loop')
def test_sigma_cache_follows_installation_and_replacement():
    from Models import BaseModel
    owner = torch.nn.Module()
    owner.spaces = ()
    owner.ergodic = True
    BaseModel.set_sigma(owner, 0.)
    for _ in range(2):
        owner.motor_network = MotorNetwork(4, 12, encoding=NS(
            fields_width=2, proprio_width=1, stm_width=1), ergodic=True, certainty=True)
        pi = owner.motor_network.stages[0].pi
        BaseModel.set_sigma(owner, 0.)
        assert not pi.noise.offset.any()
        BaseModel.set_sigma(owner, .5)
        pi.raw.grad = torch.ones_like(pi.raw)
        BaseModel.paramUpdate(owner)
        assert pi.noise.offset.any() and pi.noise.observations.eq(1).all()
