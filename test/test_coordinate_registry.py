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
    assert layout.slices['symbols'][0] >= layout.slices['conceptual'][1]
    assert inputs[0] == 0 and inputs[1] == layout.slices['numeric'][0]
    assert layout.slices['numeric'][1] == layout.slices['scalar'][0]
    assert layout.slices['scalar'][1] == parts[0]
    assert parts[1] == wholes[0] and wholes[1] == layout.slices['conceptual'][0]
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


def test_input_occurrences_and_conceptual_slots_use_their_own_ranges():
    from WhereRegistry import WhereRegistry
    registry = WhereRegistry([('text', 256), ('parts', 64), ('wholes', 8),
                              ('conceptual', 128)])
    rows = torch.tensor([[12, 12, -1]])
    positions = torch.tensor([[0, 1, 2]])
    where = registry.intervals('text', torch.where(rows >= 0, positions, -1))
    assert where[0, 0, 1] <= where[0, 1, 0]
    assert where.dtype == torch.int64
    assert where[0, 0, 0] == registry.slices['text'][0]
    assert where[0, 2].tolist() == [-1., -1.]
    thought = registry.intervals('conceptual', rows)
    assert thought[0, 0, 0] == registry.slices['conceptual'][0] + 12
    torch.testing.assert_close(thought[0, 0], thought[0, 1])
    assert registry.slices['conceptual'][1] - registry.slices['conceptual'][0] == 128


def test_live_conceptual_eight_space_has_fixed_sinusoidal_slot_addresses(tmp_path):
    from test_grounded_xor import grounded_model
    model, _ = grounded_model(tmp_path)
    cs = model.conceptualSpace
    registry = model.where_registry
    start, end = registry.slices['conceptual']
    # One address for each place of a row's tree: the pool (stmNodes).
    assert cs.stm.capacity == 8
    places = cs.stm.nodes
    assert end - start == places == 512
    bands = cs.where.clone()
    from architecture import WHERE_WIRES
    assert bands.shape == (places, WHERE_WIRES)
    addresses = registry.decode(bands)
    torch.testing.assert_close(addresses, torch.arange(start, end))
    assert torch.unique(bands, dim=0).shape[0] == places
    for name, (other_start, other_end) in registry.slices.items():
        if name != 'conceptual':
            assert end <= other_start or start >= other_end
    # Locations index the tree's places, independently of identity and batch.
    cs.stm.begin_forward(2)
    cs.stm.push(0, torch.ones(cs.stm.concept_dim), concept_row=3)
    cs.stm.push(0, torch.ones(cs.stm.concept_dim), concept_row=3)
    torch.testing.assert_close(cs.where, bands, rtol=0, atol=0)
    cs.stm.clear()
    torch.testing.assert_close(cs.where, bands, rtol=0, atol=0)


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
