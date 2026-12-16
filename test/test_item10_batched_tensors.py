"""Shared STM writes, carries, sparse admission and kept gates return what
their one-at-a-time forms return."""
import random

import pytest
import torch

from Layers import SparsePositiveSVDLayer
from Memory import STMChunks
from RoundTensors import choose_each


def _state(batch=3, capacity=4, width=5):
    state = []
    for value in STMChunks.empty(batch, capacity, width, device='cpu'):
        if value.is_floating_point():
            state.append(torch.rand_like(value))
        elif value.dtype == torch.bool:
            state.append(torch.rand(value.shape) > .5)
        else:
            state.append(torch.randint(-1, 3, value.shape, dtype=value.dtype))
    return tuple(state)


def _node_fields(state):
    return [f for f in range(len(state)) if f not in STMChunks._ROW_FIELDS]


def test_put_writes_what_single_writes_do():
    state = _state()
    nodes = state[STMChunks.ROWS].shape[1]
    source, target = torch.randint(0, nodes, (2, 3))
    target[0] = -1
    gate = torch.tensor([True, True, False])
    fields = _node_fields(state)
    members = {f: STMChunks.gather(state[f], source[:, None])[:, 0] for f in fields}
    expected = list(state)
    for field, member in members.items():
        expected[field] = STMChunks.write(state[field], target, member, gate)
    got = STMChunks.put(state, target, members, gate)
    assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(got, expected, strict=True))


@pytest.mark.parametrize('active', [True, False])
def test_choose_each_selects_every_pair_and_keeps_its_graph(active):
    old = [torch.rand(3, 2) for _ in range(7)] + [torch.arange(3)]
    new = [torch.rand(3, 2) for _ in range(7)] + [torch.arange(3) + 4]
    new[2] = old[2]
    new[4].requires_grad_()
    got = choose_each(torch.tensor(active), new, old)
    assert got[2] is old[2]
    assert all(torch.equal(g, n if active else o) for g, n, o in zip(got, new, old, strict=True))
    got[4].sum().backward()
    assert torch.equal(new[4].grad, torch.full((3, 2), float(active)))


def _one_at_a_time(layer, row, inputs, weights):
    return [layer.admit(row, inp, weight) for inp, weight in zip(inputs, weights, strict=True)]


def test_admit_all_places_entries_as_single_admissions_do():
    single, together = (SparsePositiveSVDLayer(40, 6, max_k=3, tied_headroom=20) for _ in range(2))
    for _ in range(6):
        row = random.randrange(6)
        inputs = [random.randrange(12) for _ in range(random.randrange(1, 7))]
        weights = [random.uniform(-.2, 1.) for _ in inputs]
        assert together.admit_all(row, inputs, weights) == _one_at_a_time(single, row, inputs, weights)
        for name in ('indices', 'mask', 'tied_next', '_active_out_buf'):
            assert torch.equal(getattr(together, name), getattr(single, name)), name
        assert together.active_out == single.active_out
        assert torch.equal(together.raw_values[together.mask], single.raw_values[single.mask])


def test_admit_all_keeps_what_fits_before_it_runs_out():
    layer = SparsePositiveSVDLayer(9, 1, max_k=2, tied_headroom=1)
    with pytest.raises(RuntimeError, match='capacity exhausted'):
        layer.admit_all(0, range(5), [1.] * 5)
    assert layer.indices[layer.mask].tolist() == [0, 1, 2, 3]


def test_gate_is_kept_until_its_weight_is_written_or_replaced():
    layer = SparsePositiveSVDLayer(6, 4, n_candidates=2)
    weight = torch.nn.Parameter(torch.rand(4, 6))

    def gate(w, key=()):
        got = layer._kept_gate('_weight_mass', w, key=key)
        assert torch.equal(got, layer.cross_weight_gate(w.detach().abs()))
        return got

    first = gate(weight)
    assert gate(weight) is first
    assert gate(weight, ('range',)) is not first
    kept = gate(weight)
    with torch.no_grad():
        weight[1].mul_(torch.rand(6))
    assert gate(weight) is not kept
    kept = gate(weight)
    optimizer = torch.optim.AdamW([weight])
    weight.sum().backward()
    optimizer.step()
    assert gate(weight) is not kept
    assert gate(torch.nn.Parameter(weight.detach().clone())) is not kept
    with torch.inference_mode():
        gate(torch.rand(4, 6))
