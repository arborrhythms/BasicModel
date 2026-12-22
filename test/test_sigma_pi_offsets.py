"""The offsets of the free Pi and of the normalized Sigma: a cone's aperture
and a hyperplane's distance from zero, inside the normalized bounds."""
import pytest
import torch

from InverseLearning import InverseSigmaPiConfig, InverseSigmaPiStackTrainer
from LocalLearning import LocalTrainingStep, teach
from SigmaPi4 import Pi4, Sigma4, SigmaPi4Stack


def _stack(**options):
    stack = SigmaPi4Stack(6, 4, hidden=16, reduce_output=True, **options)
    assert all(stage.sigma.normalized for stage in stack.stages)  # the default
    return stack


def test_a_free_pi_starts_with_no_offset_and_never_leaves_the_unit_interval():
    pi, plain = (Pi4(6, 8, free=True, hasBias=bias) for bias in (True, False))
    pi.normalized = plain.normalized = False
    x = torch.rand(5, 2, 6)
    with torch.no_grad():
        start = pi(x)
        plain.raw.copy_(pi.raw)
        torch.testing.assert_close(start, plain(x), rtol=0, atol=0)
        pi.biasWeight.uniform_(-2., 2.)
        narrowed = pi(x)
    assert (narrowed >= 0).all() and (narrowed <= start + 1e-6).all()
    # A free Pi's products are bounded one by one, by their exponent budget
    # (FormalSpec 3.2.3.3). Their sum is not capped: the normalized setting
    # leaves them as they are, and the gain returned is one.
    pi.normalized = True
    with torch.no_grad():
        same, gain = pi(x, return_gain=True)
    torch.testing.assert_close(same, narrowed, rtol=0, atol=0)
    assert (same <= 1.).all() and (gain == 1.).all()
    assert (same.sum((-1, -2)) > 1.).any()
    torch.testing.assert_close(narrowed, start * torch.exp(-pi.biasWeight.detach().view(-1, 2).T.abs()))


@pytest.mark.parametrize('scale', (0., .01, 1., 100.))
def test_a_normalized_sigmas_offset_keeps_the_outputs_mass_at_one(scale):
    sigma = Sigma4(6, 8, nonlinear=False, hasBias=True)
    assert sigma.normalized
    with torch.no_grad():
        sigma.weight.uniform_(0., 1.)
        sigma.bias.uniform_(-scale, scale)
        pairs = torch.rand(5, 6, 2)
        pairs /= pairs.sum((-1, -2), keepdim=True)
        out = sigma(pairs)
        silent = sigma(pairs * 0.)
    assert (out >= 0).all() and (out.sum((-1, -2)) <= 1. + 1e-5).all()
    # The offset stands where nothing is read.
    assert (float(silent.sum()) > 0) is (scale > 0)


@pytest.mark.parametrize('pairs', (1, 2))
@pytest.mark.parametrize('learner', ('inverse', 'local'))
def test_a_stack_learns_a_constant_it_reads_nothing_for(learner, pairs):
    """Only an offset can give an answer to an input that says nothing."""
    stack = _stack(pairs=pairs)
    x = torch.zeros(5, 2, 6)
    wanted = torch.tensor([.2, -.1, .1, 0.]).expand(5, 4)
    with torch.no_grad():
        assert not stack(x).any()
        before = float((stack(x) - wanted).square().mean())
    if learner == 'inverse':
        trainer = InverseSigmaPiStackTrainer(stack, InverseSigmaPiConfig(lr=.05, use_readout_gain=False, settle_steps=1))
        for _ in range(400):
            trainer.step(x, wanted, diagnostics=False)
    else:
        with torch.no_grad():
            for _ in range(400):
                step = LocalTrainingStep(.1)
                teach(stack, x, wanted - stack(x), step.q)
                for p, target in step.resolve().items():
                    p.copy_(target)
    with torch.no_grad():
        after = float((stack(x) - wanted).square().mean())
    print(learner, pairs, before, after)
    assert after < .1 * before


def test_a_stage_saved_without_a_pi_offset_reads_as_it_did():
    stack = _stack(pairs=2)
    x = torch.rand(5, 2, 6)
    with torch.no_grad():
        saved = {k: v.clone() for k, v in stack.state_dict().items()
                 if not k.endswith('pi.biasWeight') and k != 'stages.1.sigma.bias'}
        for stage in stack.stages:
            stage.pi.biasWeight.uniform_(.1, 1.)
            stage.sigma.bias.uniform_(.1, 1.)
        stack.load_state_dict(saved)
        for stage in stack.stages:
            assert not stage.pi.biasWeight.any() and not stage.sigma.bias.any()
