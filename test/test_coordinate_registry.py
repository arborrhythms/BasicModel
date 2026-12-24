import pytest

import torch

from Layers import GrammarLayer, RadixLayer

from Spaces import Codebook, Embedding


def test_where_ranges_are_fixed_and_owned_by_the_model(tmp_path):
    from test_grounded_xor import grounded_model
    first, _ = grounded_model(tmp_path)
    layout = first.where_registry
    inputs, parts, wholes = [layout.slices[key] for key in ('text', 'parts', 'wholes')]
    assert layout.boxes['symbols'][0][:2] == (0, 0)
    assert layout.slices['symbols'][0] >= wholes[1]
    assert inputs[0] == 0 and inputs[1] == layout.slices['numeric'][0]
    assert layout.slices['numeric'][1] == layout.slices['scalar'][0]
    assert layout.slices['scalar'][1] == parts[0]
    assert parts[1] == wholes[0]
    assert first.perceptualSpace.subspace.what.where_offset == parts[0]
    assert first.wholeSpace.subspace.what.where_offset == wholes[0]
    first.perceptualSpace.percept_store.ensure_atomic_bytes([b'x', b'y'])
    assert first.where_registry is layout
    first.End()
    first.symbolSpace.soft_reset()
    GrammarLayer.set_chart_authority(None)
    del first
    import gc
    gc.collect()
    second, _ = grounded_model(tmp_path)
    assert second.where_registry.slices == layout.slices
    assert second.where_registry is not layout
    second.End()
    second.symbolSpace.soft_reset()


def test_internal_memory_has_no_separate_location(tmp_path):
    from copy import deepcopy
    from test_grounded_xor import grounded_model
    model, _ = grounded_model(tmp_path)
    try:
        registry = model.where_registry
        assert {'conceptual', 'concepts', 'mtm', 'ltm'}.isdisjoint(registry.slices)
        assert deepcopy(registry).slices == registry.slices
        # Identical tokens at different input occurrences keep their own locations.
        intervals = registry.intervals('text', torch.tensor([0, 1, -1]))
        assert intervals.tolist() == [[0, 1], [1, 2], [-1, -1]]
        assert registry.place(intervals[:2, 0]).tolist() == [[1, 0, 0], [2, 0, 0]]
        # Encoding periods in older checkpoints included the former MTM/LTM tail.
        assert registry.encoding.capacity == (registry.capacity + model._concept_owner().mtm.capacity
                                              + model.symbolSpace.ltm_store.capacity)
        unused = registry.slices['wholes'][1]
        assert registry.place([unused]).tolist() == [[-1, -1, -1]]
    finally:
        model.End()


def test_large_where_ranges_keep_symbol_row_addresses_exact():
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry([('parts', 1 << 25), ('symbols', 1 << 20)])
    rows = torch.tensor([1 << 19, (1 << 19) + 1, (1 << 19) + 2])
    where = registry.intervals('symbols', rows)
    assert (where[:, 1] - where[:, 0]).tolist() == [1, 1, 1]
    assert where[0, 1] == where[1, 0] and where[1, 1] == where[2, 0]



from functools import wraps

import pytest

import torch


@pytest.mark.usefixtures('property_wholes')
def test_model_owns_one_ladder_across_all_spaces(tmp_path):
    from test_packed_reconstruction_parity import build_model
    model = build_model(tmp_path, word_capacity=8)
    spaces = (model.inputSpace, model.perceptualSpace,
              *[model.wholeSpace], model.symbolSpace)
    assert len({id(space.subspace.whereEncoding) for space in spaces}) == 1
    assert len({id(space.subspace.whenEncoding) for space in spaces}) == 1
    assert model.where_encoding.maxVal > model.where_registry.capacity
    assert model.where_encoding.period_hf <= 256


def test_large_registry_addresses_roundtrip_through_both_phases():
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry([('text', 8192), ('parts', 400_000),
                              ('wholes', 400_000), ('symbols', 512_000_000)])
    encoding = registry.encoding
    addresses = torch.tensor([0, 8191, 8192, 2**24 + 1, 2**28 - 1,
                              registry.capacity - 2, registry.capacity - 1])
    bands = encoding.encode(addresses)
    assert bands.shape == (7, 4)
    assert bands.dtype == torch.float32
    torch.testing.assert_close(encoding.decode_index(bands), addresses)
    assert not torch.equal(bands[-1], bands[-2])


def test_where_wires_first_used_in_inference_still_receive_training_gradients():
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry([('text', 32)])
    address = torch.tensor([7])
    with torch.inference_mode():
        first = registry.band(address)
    training = registry.band(address)
    torch.testing.assert_close(first, training)
    grad, = torch.autograd.grad(training.sum(), registry.grid)
    assert grad.nonzero()[:, 0].unique().tolist() == [7]


def test_copy_preserves_the_single_registry_ladder():
    import copy
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry([('text', 32), ('parts', 512), ('symbols', 1024)])
    ladder, copied = copy.deepcopy((registry.encoding, registry))
    assert copied.encoding is ladder
    assert ladder is not registry.encoding


def test_content_only_encode_decode_preserves_all_coordinates(tmp_path):
    from test_packed_reconstruction_parity import build_model
    model = build_model(tmp_path, word_capacity=8)
    for space in (model.conceptualSpace, model.outputSpace):
        sub = space.subspace
        assert sub.nWhere == sub.nWhen == 0
        values = torch.arange(1., 2 * 3 * sub.nWhat + 1).reshape(2, 3, sub.nWhat)
        torch.testing.assert_close(sub.encode(values.clone()), values)
        decoded, where, when = sub.decode(values.clone())
        torch.testing.assert_close(decoded, values)
        assert where.count_nonzero() == when.count_nonzero() == 0
