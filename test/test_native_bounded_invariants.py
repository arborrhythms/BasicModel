"""Loop-invariant motion preserves exact carries, live weights, and assertions."""
import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from NativeScan import bounded_invariants


def step(state, count, weights, bias):
    matrix = weights.abs() / weights.abs().sum(-1, keepdim=True).clamp_min(1.)
    result = torch.tanh(state @ matrix + bias.sigmoid())
    torch._assert_async(result.isfinite().all(), 'invalid carried result')
    return result, count + 1


def test_fixed_weight_transforms_leave_the_recurrent_body_without_changing_values():
    state, count = torch.tensor([[.2,.7], [.4,.1]]), torch.tensor(0)
    weights, bias = torch.tensor([[.3,-.4],[.6,.8]]), torch.tensor([.1,-.2])
    program = make_fx(step)(state, count, weights, bias)
    opening, inner, lifted = bounded_invariants(program, 2)
    assert opening is not None and lifted
    ports = [n for n in opening.graph.nodes if n.op == 'placeholder']
    assert not ports[0].users and not ports[1].users
    inner_ports = [n for n in inner.graph.nodes if n.op == 'placeholder']
    assert not inner_ports[2].users and not inner_ports[3].users
    assert any('aten._assert_async' in str(n.target) for n in inner.graph.nodes)
    assert not any('aten._assert_async' in str(n.target) for n in opening.graph.nodes)
    for updated_weights in (weights, weights * 2):
        expected, actual = (state, count), (state, count)
        frozen = opening(state, count, updated_weights, bias)
        for _ in range(7):
            expected = step(*expected, updated_weights, bias)
            actual = inner(*actual, updated_weights, bias, *frozen)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match='invalid carried result'):
            inner(torch.full_like(state, torch.nan), count, updated_weights, bias, *frozen)


def test_state_dependent_work_is_never_lifted():
    value = torch.tensor([.25,.75])
    program = make_fx(lambda x: (x.sin() + x.square(),))(value)
    opening, inner, lifted = bounded_invariants(program, 1)
    assert opening is None and not lifted and inner is program
