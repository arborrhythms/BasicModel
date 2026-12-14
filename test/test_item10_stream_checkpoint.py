"""An AMP-dependent auto batch changes capacity, not learned dimensions."""
import pytest
import torch

from MemoryCheckpoint import fit_stream_buffers


def buffers(width):
    return {
        'perceptualSpace.percept_expectation.context_mean': torch.zeros(width, 8),
        'perceptualSpace.percept_expectation.context_count': torch.zeros(width, dtype=torch.long),
        'conceptualSpaces.0.unit_delay_percepts': torch.zeros(2, 8, width, 2),
        'conceptualSpaces.0.unit_delay_concepts': torch.zeros(6, 9, width, 2),
        'conceptualSpaces.0.unit_delay_streams': torch.tensor([1, 1]),
        'reader.weight': torch.zeros(width, 8),
    }


def test_auto_stream_roundtrip():
    state = buffers(11)
    for t in state.values():
        t.flatten()[0] = 1
    original = {k: t.clone() for k, t in state.items()}
    target = buffers(20)
    fit_stream_buffers(state, target)
    for name, value in state.items():
        if name == 'reader.weight':
            assert value.shape == (11, 8)
        else:
            assert value.shape == target[name].shape
        assert value.sum() == original[name].sum()
    fit_stream_buffers(state, original)
    assert all(torch.equal(t, original[k]) for k, t in state.items())


def test_incompatible_feature_width_stays_visible_to_strict_load():
    state = buffers(11)
    key = 'perceptualSpace.percept_expectation.context_mean'
    state[key] = torch.zeros(11, 7)
    fit_stream_buffers(state, buffers(20))
    assert state[key].shape == (11, 7)


@pytest.mark.parametrize('key', ['perceptualSpace.percept_expectation.context_count',
                                 'conceptualSpaces.0.unit_delay_streams'])
def test_no_silent_loss_of_active_streams(key):
    state = buffers(20)
    state[key][-1] = 20
    with pytest.raises(ValueError, match='active'):
        fit_stream_buffers(state, buffers(11))


def test_interval_endpoints_stay_integral_through_grid_gather():
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry([('before', 3), ('text', 5)])
    grid = torch.arange(9 * 12).reshape(9, 12)

    def lookup(indices):
        addresses = registry.intervals('text', indices)
        return addresses, grid[addresses.clamp_min(0)]

    compiled = torch.compile(lookup, backend='aot_eager', fullgraph=True)
    expected = torch.tensor([[3, 4], [-1, -1], [7, 8]])
    addresses, values = compiled(torch.tensor([0, -1, 4], dtype=torch.int32))
    assert addresses.dtype == torch.int64
    assert torch.equal(addresses, expected)
    assert torch.equal(values, grid[expected.clamp_min(0)])
