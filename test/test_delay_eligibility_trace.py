"""Discounted local eligibility trace through perceptDelay."""
import pytest
import torch

from LocalLearning import DelayEligibilityTrace


def test_delay_trace_validates_gamma():
    for bad in (0.49, 0.86, 0.0, 1.0):
        with pytest.raises(ValueError, match='0.5, 0.85'):
            DelayEligibilityTrace((4, 2), batch=2, gamma=bad)
    trace = DelayEligibilityTrace((4, 2), batch=2, gamma=0.75)
    assert trace.z.shape == (2, 4, 2)


def test_delay_trace_exponential_decay_and_local_update():
    trace = DelayEligibilityTrace((3, 2), batch=2, gamma=0.5)
    g0 = torch.ones(2, 3, 2)
    g1 = torch.zeros(2, 3, 2)
    trace.observe(g0)
    trace.observe(g1)
    trace.observe(g1)
    # After two zero-grad ticks with gamma=0.5, trace decays to 0.25.
    torch.testing.assert_close(trace.z, torch.full((2, 3, 2), 0.25))
    err = torch.tensor([1.0, -1.0])
    per_lane = trace.delta(err, lr=0.4, reduce='none')
    assert not per_lane.requires_grad
    torch.testing.assert_close(per_lane[0], torch.full((3, 2), 0.1))
    torch.testing.assert_close(per_lane[1], torch.full((3, 2), -0.1))
    torch.testing.assert_close(trace.delta(err, lr=0.4, reduce='mean'), torch.zeros(3, 2))


def test_delay_trace_hard_reset_isolates_episodes():
    trace = DelayEligibilityTrace((2, 2), batch=3, gamma=0.8)
    trace.observe(torch.ones(3, 2, 2))
    trace.reset([True, False, True])
    assert not trace.z[0].any()
    assert torch.equal(trace.z[1], torch.ones(2, 2))
    assert not trace.z[2].any()
    # Mask prevents inactive lanes from accumulating new local gradients.
    trace.observe(torch.ones(3, 2, 2), mask=[False, True, False])
    assert not trace.z[0].any()
    torch.testing.assert_close(trace.z[1], torch.full((2, 2), 1.8))
    assert not trace.z[2].any()
