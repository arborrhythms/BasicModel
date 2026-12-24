"""On Metal the ordered member recurrence runs on the host and returns to the device."""
import pytest
import torch

import MemberCut


def tile(units=40, members=12, rows=3, width=4):
    counts = (torch.rand(units, members) > .6).float() * torch.randint(1, 3, (units, members))
    counts[:, 0] = 1.
    held = torch.rand(units, rows) > .4
    return [torch.randn(members, width) * .1, torch.randn(rows, width) * .1, torch.randn(rows, width) * .1,
            torch.rand(rows) * 5, torch.randint(0, 9, (rows,)), counts, counts.sum(-1, keepdim=True),
            counts > 0, held, torch.randint(0, members, (units, members))]


def test_the_cpu_recurrence_is_the_one_function():
    tensors = tile()
    for ours, theirs in zip(MemberCut.observe_ordered(tensors, .05, .99), MemberCut._observe_ordered(tensors, .05, .99)):
        assert torch.equal(ours, theirs)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs a Metal device')
def test_metal_returns_the_host_result_on_the_device():
    tensors = tile()
    expected = MemberCut._observe_ordered(tensors, .05, .99)
    got = MemberCut.observe_ordered([x.to('mps') for x in tensors], .05, .99)
    for ours, theirs in zip(got, expected):
        assert ours.device.type == 'mps' and ours.dtype == theirs.dtype
        assert torch.equal(ours.cpu(), theirs)
