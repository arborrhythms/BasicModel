"""Standalone checks for the proposed sensory write boundary."""
import pytest
import torch

from SensoryField import SensoryField, integrate


def example():
    field = SensoryField(torch.tensor([[[.25, .75], [1., 0.]], [[.5, .25], [0., 0.]]]),
                         torch.tensor([[2, 1], [1, 0]]))
    look = torch.tensor([[[1., 0.], [0., 0.]], [[.5, .25], [0., 0.]]])
    imagined = torch.tensor([[[0., 1.], [1., 1.]], [[1., 1.], [.5, .25]]])
    return (field, look, torch.tensor([[True, True], [True, False]]),
            imagined, torch.tensor([[True, False], [False, True]]),
            torch.tensor([False, True]))


def test_blink_is_lane_local_and_zero_is_a_write():
    args = example()
    field = integrate(*args)
    assert torch.equal(field.count, torch.tensor([[4, 2], [1, 1]]))
    assert torch.equal(field.mean, torch.tensor([[[.375, .625], [.5, 0.]],
                                                 [[.5, .25], [.5, .25]]]))
    assert torch.equal(args[0].mean, example()[0].mean)


def test_simultaneous_writes_equal_either_order_and_absence_preserves_history():
    prior, x, a, y, b, blink = example()
    off = torch.zeros_like(a)
    keep = torch.zeros_like(blink)
    target = integrate(prior, x, a, y, b, blink)
    first = integrate(prior, x, a, y, off, blink)
    second = integrate(prior, x, off, y, b, blink)
    assert torch.equal(second.mean[0, 1], prior.mean[0, 1])
    torch.testing.assert_close(target, integrate(first, x, off, y, b, keep))
    torch.testing.assert_close(target, integrate(second, x, a, y, off, keep))
    cleared = integrate(prior, x, off, y, off, blink)
    assert not cleared.mean[1].any() and not cleared.count[1].any()


@pytest.mark.parametrize('backend', ['aot_eager', 'inductor'])
def test_fullgraph_write_credit_and_blink_gradient_boundary(backend):
    prior, x, a, y, b, blink = example()
    leaves = prior.mean.requires_grad_(), x.requires_grad_(), y.requires_grad_()
    args = prior, x, a, y, b, blink
    def run(fn):
        out = fn(*args)
        return out, torch.autograd.grad(out.mean.sum(), leaves)
    expected = run(integrate)
    torch.testing.assert_close(run(torch.compile(integrate, fullgraph=True, backend=backend)), expected)
    old, observed, imagined = expected[1]
    assert not old[1].any()
    assert torch.equal(old[0, 0], torch.full((2,), .5))
    assert torch.equal(observed[0, 0], torch.full((2,), .25))
    assert torch.equal(imagined[0, 0], observed[0, 0])
    assert not observed[~a].any() and not imagined[~b].any()


def test_repeated_looks_after_imagination():
    field = SensoryField(torch.zeros(1, 1, 2), torch.zeros(1, 1, dtype=torch.long))
    off = torch.zeros(1, 1, dtype=torch.bool)
    keep = off[:, 0]
    observed = torch.tensor([[[.2, 0.]]])
    imagined = torch.tensor([[[.8, 0.]]])
    field = integrate(field, observed, off, imagined, ~off, keep)
    for _ in range(3):
        field = integrate(field, observed, ~off, imagined, off, keep)
    assert field.count.item() == 4
    torch.testing.assert_close(field.mean, torch.tensor([[[.35, 0.]]]))
