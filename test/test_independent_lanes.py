"""Dense Phase 1 tests. Conceptual-order maps deliberately remain paired."""
import pytest
import torch

from SigmaPi4 import Pi4, Sigma4, SigmaPi4Layer
from InverseLearning import InverseSigmaPiConfig, InverseSigmaPiStackTrainer


def test_not_and_both():
    from Language import NotLayer
    x = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    negate = NotLayer(representation='poles')
    assert torch.equal(negate(x), x[[0, 2, 1, 3]])
    assert torch.equal(negate(negate(x)), x)
    sigma = Sigma4(1, 1)
    y = sigma(x[:, None])
    assert torch.equal(y[0], torch.zeros_like(y[0]))
    torch.testing.assert_close(y[-1], torch.full_like(y[-1], 1/3))
    torch.testing.assert_close(sigma.reverse(y), x[:, None])


def test_dnf_and_independent_refutation():
    stage = SigmaPi4Layer(2, 3, 1, ergodic=False)
    assert sum(p.numel() for p in stage.parameters()) == 18
    assert stage.pi.coefficients().shape == (3, 4)
    assert stage.sigma.coefficients().shape == (2, 3)
    with torch.no_grad():
        stage.pi.raw.zero_()
        stage.pi.raw[0, [0, 2, 1, 3], [0, 0, 1, 2]] = 1
        stage.sigma.weight.copy_(torch.tensor([[1., 0., 0.], [0., 1., 1.]]))
    x = torch.rand(32, 2, 2)
    a, b = x.unbind(-1)
    # The conjunction's two unit exponents are twice a product's budget of
    # one (FormalSpec 3.2.3.3), so each is read as a half: the geometric
    # mean of the two literals. The products' sum is not capped.
    p = torch.stack(((a[:, 0]*b[:, 0]).sqrt(), a[:, 1], b[:, 1]), -1)
    y = torch.stack((p[:, 0], p[:, 1]+p[:, 2]), 1)
    torch.testing.assert_close(stage(x).squeeze(-1), y / (1 + y.sum(-1, True)))
    fish = Sigma4(1, 1, zero=True)
    with torch.no_grad():
        fish.weight[1, 0] = 1
    assert torch.equal(fish(torch.eye(2)[:, None])[:, 0], torch.tensor([[0., .5], [0., 0.]]))


@pytest.mark.parametrize('layer,key', [(Pi4(3, 2, free=True), 'raw'), (Sigma4(3, 2), 'weight')])
def test_reject_signed_checkpoint(layer, key):
    with pytest.raises(RuntimeError, match='migration'):
        layer.load_state_dict({key: torch.zeros(2, 3)}, strict=False)


@torch.no_grad()
def test_negation_transfer():
    # Teach complementary poles at one strength and test previously unseen strengths.
    stage = SigmaPi4Layer(1, 2, 1, ergodic=False)
    stage.sigma.weight.zero_()
    trainer = InverseSigmaPiStackTrainer(stage, InverseSigmaPiConfig(
        lr=.125, use_readout_gain=False, precision_normalize=False, frame_rate=0.))
    x = torch.eye(2)[..., None]
    target = x.flip(1) * .4
    before = stage.reverse(x[1:] * .4)
    assert not before.any()
    for i in range(101):
        if i in (0, 10, 50, 100):
            print(i, float((stage(x)-target).square().mean()))
        if i < 100:
            trainer.step(x, target)
    after = stage.reverse(x[1:] * .4)
    held = torch.cat([x * v for v in (.25, .5, .75)])
    hits = (stage(held).argmax(1) == held.flip(1).argmax(1)).sum()
    print('held', int(hits), 'reverse', before.tolist(), after.tolist())
    assert hits == 6 and after[0, 0, 0] > after[0, 1, 0]


def test_standalone_literal_widths_and_gain():
    pi = Pi4(3, 3)
    assert pi.weights().shape == (6, 6)
    assert Sigma4(3, 4).weight.shape == (8, 6)
    x = torch.ones(4, 2, 3)
    p, gain = pi(x, return_gain=True)
    assert (p.sum((-1, -2)) <= 1.).all()
    torch.testing.assert_close(pi.reverse(p, gain=gain), x)
