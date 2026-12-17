"""Compact host predicates keep their original addresses and exact boundaries."""
import torch
import pytest
from Spaces import _predicate_unit_spans
from test_wholespace_property_migration import _small_property_model


def fixture(tmp_path, mode):
    owner = _small_property_model(tmp_path).wholeSpace
    primitives = owner.subspace.what.primitive_properties
    with torch.no_grad():
        primitives.members.zero_()
        primitives.members[1, [49, 50]] = 1.
        primitives.members[5, [50, 51]] = 1.
        owner.atom_level.fill_(-8.)
        if mode == 'normal':
            owner.atom_level[257] = 8.
        elif mode == 'absent':
            owner.atom_level[260] = 8.
    idx = torch.tensor([[49, 49, 50, 51, 0], [50, 32, 49, 51, 0]])
    dense = torch.zeros(*idx.shape, owner._predicate_column_count(), dtype=torch.bool)
    dense.scatter_(2, idx[..., None], True)
    lookup = primitives.coefficients().detach().t() > .5
    lookup[0] = False
    dense[..., 256:] = lookup[idx]
    masks = owner._predicate_masks()
    expected = _predicate_unit_spans(dense, *masks)
    return owner, idx, dense, masks, expected


@pytest.mark.parametrize('mode', ['normal', 'cold', 'absent'])
def test_compact_predicates_preserve_spans_and_global_columns(tmp_path, mode):
    owner, idx, dense, masks, expected = fixture(tmp_path, mode)
    actual, packet = owner._unit_tiling_from_predicates(idx)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for row in range(idx.shape[0]):
        wanted = [(int(a), int(z)) for a, z in expected[row].tolist() if z > a]
        assert owner.unit_spans_of_bytes(bytes(idx[row].tolist())) == wanted
    slab, columns = packet if isinstance(packet, tuple) else (packet, torch.arange(dense.shape[-1]))
    present = dense.any((0, 1)).nonzero().flatten()
    assert torch.equal(columns, present), (columns, present)
    torch.testing.assert_close(slab, dense[..., present], atol=0, rtol=0)


@pytest.mark.parametrize('mode', ['normal', 'cold', 'absent'])
def test_compact_predicates_preserve_boundary_learning_evidence(tmp_path, mode):
    owner, idx, dense, masks, current = fixture(tmp_path, mode)
    candidates = [(('current',), current)]
    for c in dense.any((0, 1)).nonzero().flatten().tolist():
        if bool(masks[1][c]) or bool(masks[0][c]):
            continue
        changed = masks[0].clone()
        changed[c] = True
        candidates.append((('atom', c), _predicate_unit_spans(dense, changed, masks[1])))
    expected = {}
    vals = idx.tolist()
    for key, spans in candidates:
        rec = dict(surfaces={}, units=0, presentations=0)
        for b, row in enumerate(spans.tolist()):
            rec['presentations'] += 1
            for a, z in row:
                if z > a:
                    surface = bytes(vals[b][a:z])
                    rec['surfaces'][surface] = rec['surfaces'].get(surface, 0) + 1
                    rec['units'] += 1
        expected[key] = rec
    actual, packet = owner._unit_tiling_from_predicates(idx)
    owner._observe_candidate_tilings(idx, packet, actual)
    assert owner._boundary_evidence == expected


def test_candidate_evidence_is_independent_of_batch_partition(tmp_path):
    owner, idx, *_ = fixture(tmp_path, 'normal')
    def observe(rows):
        spans, packet = owner._unit_tiling_from_predicates(rows)
        owner._observe_candidate_tilings(rows, packet, spans)

    observe(idx)
    expected = owner.__dict__.pop('_boundary_evidence')
    for row in idx.split(1):
        observe(row)
    assert owner._boundary_evidence == expected


def test_incidental_suffix_does_not_pay_for_fragmenting_two_words(tmp_path):
    """The new addresses cost more than reusing the suffix once."""
    owner, *_ = fixture(tmp_path, 'cold')
    owner.boundary_update_every = 2
    owner.boundary_recurrence = 2
    owner.boundary_learning_rate = 1.
    before = owner.atom_level.detach().clone()
    for surface in (b'abcxxop', b'defxxop'):
        owner.observe_boundaries(torch.tensor([list(surface)]))
    owner._update_boundary_predicates()
    # Each pair of x atoms adds three addresses. In a fourteen-byte
    # window six addresses cost 24 bits and the shared tail saves 16.
    assert owner.atom_level[ord('x')] <= before[ord('x')]


def test_admitted_cuts_are_charged_once_without_reading_the_walk(tmp_path):
    from HostReads import HostReads, accelerator_rules
    owner, idx, *_ = fixture(tmp_path, 'normal')
    owner.boundary_learning_rate = 1.
    owner.observe_boundaries(idx)
    expected = owner.__dict__.pop('_boundary_evidence')
    distinct = owner.__dict__.pop('_boundary_distinct')
    observation = owner.boundary_observation(idx[:, None])
    assert '_boundary_evidence' not in vars(owner)
    with accelerator_rules(), HostReads() as census:
        owner._apply_boundary_observation(observation)
    census.assert_boundary()
    assert owner._boundary_evidence == expected
    assert owner._boundary_distinct == distinct
