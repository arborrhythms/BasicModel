"""Primitive property learning and concept evidence grounded in extents."""
import torch
import Spaces
from basic_fixtures import order_zero_expected, published_presence
import pytest

from test_cs_sparse_weights import _cs, _mint_row, _mint_field
from nomination_fixtures import recurrent_word
from order_fixtures import order_zero_reads


def test_different_positions_in_one_extent_supply_the_two_symbols():
    from test_concept_memberships import binary_features
    from basic_fixtures import with_own_codes
    from symbol_fixtures import readable
    cs = with_own_codes(_cs(), (48, 49))
    # Order zero reads only the rows that hold a concept: row 0 holds one.
    readable(cs, 0)
    native, _ = binary_features(cs, torch.tensor([[49, 48, 49, 49]]))
    extents = torch.tensor([[[0, 2], [2, 4]]])
    read = cs.cs_read_memberships(native, extents)
    # Read across the rows of the basic percepts that carry the property: a
    # part's presence in the extent times the property's lanes where the
    # part lies (rule 6); the property holds at 49 and not at 48.
    field, basic = cs._percept_field, cs.basic_percepts
    raw = torch.tensor([49, 48, 49, 49])
    # Item 1.4, §10.2: where the property does not hold (at 48) its row
    # reads nothing; nothing is read against.
    at = {49: torch.tensor([1., 0.]), 48: torch.tensor([0., 0.])}
    for reading, (start, end) in ((0, (0, 2)), (1, (2, 4))):
        for part in (48, 49):
            slot = field.keys.index(('bp', basic.index[((part,), (0,))]))
            presence = float((raw[start:end] == part).any())
            torch.testing.assert_close(field.values[slot, 0, reading].detach(), presence * at[part])
        # The concept is one number on one lane: nothing tells against a
        # concept of order zero, so it is never both.
        _, lanes = order_zero_expected(cs, 0, published_presence(cs, 0, reading))
        torch.testing.assert_close(read[0, 0, reading], lanes.to(read), atol=1e-5, rtol=1e-5)
    # Four part events and two brackets: six attended percepts.
    assert cs._percept_field.events.shape[1:] == (1, 6, 2)
    assert not hasattr(cs, "_cs_position_evidence")


def test_live_property_membership_is_a_learned_byte_definition(tmp_path):
    from test_wholespace_property_migration import _small_property_model
    model = _small_property_model(tmp_path)
    basis = model.wholeSpace.subspace.what
    assert hasattr(basis, 'primitive_properties'), 'fixed property tags are not a learned basis'
    assert basis.primitive_properties.members.shape == (8, 256)
    assert isinstance(basis.primitive_properties.members, torch.nn.Parameter)


def test_arbitrary_byte_subset_learns_without_a_predefined_name():
    from PerceptProperties import PrimitiveProperties
    basis = PrimitiveProperties(1)
    atoms = torch.arange(256)
    target = ((atoms % 7 == 3) | (atoms == 201)).float()
    optimizer = torch.optim.SGD(basis.parameters(), lr=.5)
    for _ in range(32):
        optimizer.zero_grad()
        loss = .5 * (basis(atoms)[:, 0] - target).square().sum()
        loss.backward()
        optimizer.step()
        basis.project()
    torch.testing.assert_close(basis(atoms)[:, 0], target, atol=1e-6, rtol=0)
    mixture = torch.zeros(2, 256)
    mixture[0, 3] = .4
    mixture[0, 10] = .5
    mixture[1, 4] = 1.
    torch.testing.assert_close(basis.from_primitives(mixture)[:, 0], torch.tensor([.5, 0.]))


def test_complement_requires_an_observation():
    from PerceptProperties import PrimitiveProperties
    basis = PrimitiveProperties(1)
    basis.teach(0, [48, 49], [0., 1.])
    observed = torch.tensor([[True, True, False]])
    values = torch.tensor([[48, 49, 48]])
    torch.testing.assert_close(basis(values, observed)[..., 0], torch.tensor([[0., 1., 0.]]))
    torch.testing.assert_close(basis.complement(values, observed)[..., 0], torch.tensor([[1., 0., 0.]]))


def test_property_union_and_part_conjunction_from_primitive_counts():
    from PerceptProperties import PrimitiveProperties, counts_in_spans
    basis = PrimitiveProperties(1)
    basis.teach(0, [48, 49], [0., 1.])
    values = torch.tensor([[48, 48], [48, 49], [49, 48], [49, 49], [0, 0]])
    spans = torch.tensor([[[0, 2]]]).expand(5, -1, -1)
    counts = counts_in_spans(values, spans, observed=values != 0)
    torch.testing.assert_close(basis.on_counts(counts, conjunctive=False).flatten(),
                               torch.tensor([0., 1., 1., 1., 0.]))
    torch.testing.assert_close(basis.on_counts(counts).flatten(),
                               torch.tensor([0., 0., 0., 1., 0.]))


def test_property_reverse_distributes_only_to_its_primitive_members():
    from PerceptProperties import PrimitiveProperties
    basis = PrimitiveProperties(1)
    basis.teach(0, [65, 66], [1., 1.])
    reverse = basis.reverse(torch.tensor([[.8]]))
    torch.testing.assert_close(reverse[0, 65:67], torch.tensor([.4, .4]))
    assert float(reverse.sum()) == pytest.approx(.8)
    assert int(torch.count_nonzero(reverse)) == 2


def test_word_read_reads_definitions_and_preserves_ordered_witness(tmp_path):
    from test_wholespace_property_migration import _small_property_model
    model = _small_property_model(tmp_path)
    ws = model.wholeSpace
    counts = ws.stage_word_primitives([['Ab', '7']], torch.ones(1, 2, dtype=torch.bool))
    primitive = ws.subspace.what.primitive_properties
    # The definitions are taught, not descended (no parameter is under
    # autograd): the word's event is a function of the definitions of its own
    # bytes, and of no other byte's.
    with torch.no_grad():
        event = ws.compute_word_property_event(counts[:, 0]).clone()
        kept = primitive.members.detach().clone()
        primitive.members[:, [120, 121]] += .25
        torch.testing.assert_close(ws.compute_word_property_event(counts[:, 0]), event, rtol=0, atol=0)
        primitive.members.copy_(kept)
        primitive.members[:, [65, 98]] += .25
        assert not torch.equal(ws.compute_word_property_event(counts[:, 0]), event)
        primitive.members.copy_(kept)
    assert counts[0, 0].sum() == 2
    assert counts[0, 1, :, 55].sum() == 1
    assert ws._staged_word_property_spans[0, 0, 0].tolist() == [0, 1]


def test_property_definition_has_one_checkpoint_owner(tmp_path):
    from test_wholespace_property_migration import _small_property_model
    model = _small_property_model(tmp_path)
    primitive = model.wholeSpace.subspace.what.primitive_properties
    keys = [k for k, v in model.state_dict().items() if v.data_ptr() == primitive.members.data_ptr()]
    assert len(keys) == 1
    with torch.no_grad():
        primitive.members[0, 65] = .7
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    extras = model._collect_structural_extras()
    with torch.no_grad():
        primitive.members[0, 65] = .2
    model.load_state_dict(saved)
    model._restore_structural_extras(extras)
    assert float(primitive.members[0, 65]) == pytest.approx(.7)


def test_old_acquired_predicate_migrates_into_primitive_parameters(tmp_path):
    from test_wholespace_property_migration import _small_property_model
    model = _small_property_model(tmp_path)
    extras = model._collect_structural_extras()
    entry = extras['whole_properties'][0]
    entry.setdefault('attributes', {})['_row_bytes'] = {'7': [97, 101]}
    model._restore_structural_extras(extras)
    ws = model.wholeSpace
    target = torch.zeros(256)
    target[[97, 101]] = 1.
    torch.testing.assert_close(ws.subspace.what.primitive_properties.members[7], target)
    assert '_row_bytes' not in ws.__dict__
    assert '_row_bytes' not in model._collect_structural_extras()['whole_properties'][0].get('attributes', {})


def test_property_priming_projects_direct_surface_rows(tmp_path):
    from test_grounded_xor import grounded_model
    model, _ = grounded_model(tmp_path)
    cs = model.conceptualSpaces[0]
    ps, ws = model.perceptualSpace, model.wholeSpace
    word, obj = cs._new_concepts(2, context='priming fixture')
    row = _mint_row(cs, 0, obj)
    _mint_row(cs, 0, word)
    cs.interpret.define(word, obj, description=dict(
        forms=('sample',), parts=((1, 3),), wholes=(0, 2)))
    cs.prime_seen(torch.tensor([row]), decay=1., bump=1.)
    cs._expected_knowing[0,row]=torch.tensor([.25,.75])
    cs.project_priming_to_towers(ps, ws)
    assert set((ps.priming_weights()[0] > 1).nonzero().flatten().tolist()) == {1, 3}
    assert set((ws.priming_weights()[0] > 1).nonzero().flatten().tolist()) == {0, 2}
    assert not hasattr(ws, '_pos_kind')




def test_extent_read_keeps_missing_distinct_from_observed_zero():
    from ConceptEvidence import in_extents
    pairs = torch.tensor([[[[1., 0.], [0., 1.]]]])
    positions = torch.tensor([[[0, 1], [1, 2]]])
    extent = torch.tensor([[[0, 2]]])
    field, retained = in_extents(pairs, positions, extent)
    torch.testing.assert_close(field.flatten(), torch.tensor([1., 1.]))
    assert retained.shape == (1, 1, 1, 2, 2)
    for index, expected in ((0, [1., 0.]), (1, [0., 1.])):
        field, _ = in_extents(pairs[..., index:index+1, :], positions[:, index:index+1], extent)
        torch.testing.assert_close(field.flatten(), torch.tensor(expected))


def test_grounded_read_has_one_owner_and_checkpoint_keeps_native_events(tmp_path):
    from test_grounded_xor import grounded_model
    model, x = grounded_model(tmp_path)
    cs = model.conceptualSpaces[0]
    from basic_fixtures import feature
    ids = model.perceptualSpace.percept_store.spell_out(b'01')
    feature(cs, 0, 'ws', 0, size=1.0, parts=ids)
    model.forward(x)
    carrier = model._combine_last_cs_sub
    optimizer = model.getOptimizer(lr=.001)
    # The order-zero member is the concept's entry in the order-zero Sigma,
    # which is what learns; the sidecar's round trip leaves the entries as
    # they are. One local trainer owns it and no optimizer group does.
    parameter = cs.order_zero.value
    held = sum(p is parameter for g in optimizer.param_groups for p in g['params'])
    assert held == 0
    assert model._inverse_session is optimizer and not parameter.requires_grad
    members = order_zero_reads(cs)
    assert members
    evidence = carrier._concept_activations.clone()
    perception = cs._percept_field.clone()
    where, when = carrier._concept_where.clone(), carrier._concept_when.clone()
    saved = model._collect_structural_extras()
    for name in ('activations', 'where', 'when'):
        object.__setattr__(carrier, '_concept_' + name, None)
    cs._percept_field = None
    model._restore_structural_extras(saved)
    assert order_zero_reads(cs) == members
    restored = model.conceptualSpaces[-1].subspace
    torch.testing.assert_close(restored._concept_activations, evidence)
    torch.testing.assert_close(restored._concept_where, where)
    torch.testing.assert_close(restored._concept_when, when)
    torch.testing.assert_close(cs._percept_field.events, perception.events)
    torch.testing.assert_close(cs._percept_field.spans, perception.spans)
    leg = model.symbolSpace.forward_concept_to_symbol(restored)
    # A symbol has no place: the leg carries no where of the field.
    assert leg is None or not hasattr(leg, '_concept_where')
    assert not hasattr(restored, '_concept_position_evidence')
    assert perception.spans[0, :2].tolist() == [[0, 1], [1, 2]]
    model.End()


