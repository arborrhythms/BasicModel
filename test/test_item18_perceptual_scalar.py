"""Perceptual bounds and the common order-zero collection reader (§13.1)."""
from sensory_fixtures import chart, charted_lessons
import inspect
from pathlib import Path
import pytest
import torch
from Models import BaseModel
from test_item18_finish import named_scalar_model, scalar_answer
from nomination_fixtures import recurrent_interpretation

_load_weights = BaseModel.load_weights


def test_shared_value_does_not_mix_two_words_definition_views(named_scalar_model):
    from ImagePercepts import observe, perceive_level as perceive
    from PerceptCollections import objects
    model, _ = named_scalar_model
    owner = model._concept_owner()
    native = model.perceptualSpace.percept_store
    words = [recurrent_interpretation(owner, native.spell_out(form.encode()),
        model.wholeSpace.property_rows_for_bytes(form), key=form)[0]
        for form in ('epsilon', 'zeta')]
    reference = ('bp', perceive(owner, chart(4.)))
    for _ in range(6):
        for word in words:
            assert observe(owner, word, chart(4.), reference, stream=0) is None
        assert all(not objects(owner, word) for word in words)
    # An explicitly supplied shared object still has independent testimony.
    from sensory_fixtures import declare_collection
    obj = declare_collection(owner, words[0], reference[1])
    declare_collection(owner, words[1], reference[1], obj=obj)
    for _ in range(6):
        for word in words:
            assert observe(owner, word, chart(4.), reference, stream=0) == obj
    identities = [objects(owner, word)[0] for word in words]
    assert len(set(identities)) == 1
    from WordTies import ties
    for word, identity in zip(words, identities):
        assert ties(owner).get(word, identity).views == 6


def test_basic_percept_reference_reads_without_a_concept_annotation(named_scalar_model):
    from ImagePercepts import perceive_level as perceive, code
    from MemberRead import read
    model, _ = named_scalar_model
    owner = model._concept_owner()
    reference = ('bp', perceive(owner, chart(4.)))
    torch.testing.assert_close(read(owner, reference), code(owner, chart(4.)))


def test_scalar_object_collects_value_bounded_basic_percepts(named_scalar_model):
    model, objects = named_scalar_model
    owner = model._concept_owner()
    cid = objects['alpha']
    assert owner._concept_allocator.order_of(cid) == 0
    row = owner._concept_row_of(cid)
    # The collection's members: the percepts it stated, of those its row is
    # wired to; a neighbour its wiring chose is no member.
    from PerceptCollections import definitions
    percepts = [percept for percept, _ in definitions(owner)[row]]
    assert percepts
    basic = owner.basic_percepts
    # One intensity modality (2026-12-27): 1 is itself, the greatest level.
    value = torch.tensor(1.)
    for percept in percepts:
        parts, wholes = basic.occurrences[percept]
        assert parts and wholes
        # Rule 55: in the parts half, the bins at or below the value, in
        # order; in the wholes half, its level's group.
        code = basic.code(percept)
        torch.testing.assert_close(code[:basic.identity_width],
                                   basic.value_code(value, basic.identity_width))
        torch.testing.assert_close(code[basic.identity_width:],
                                   basic.value_whole(value.to(basic.value_codes)))
        assert basic.felt([percept]).item() == pytest.approx(value.item())


def test_intervals_generalize_their_percepts_and_have_distinct_codes(named_scalar_model):
    from ImagePercepts import code, observe, reconstruct
    model, objects = named_scalar_model
    owner, store = model._concept_owner(), model.symbolSpace.ltm_store
    # Intensities from 0 to 1 are read as they are; the fixture's alpha and
    # beta are at 1 and its gamma, a number above 1, is charted below them.
    for form, value in (('alpha', .6), ('beta', .8)):
        word = owner.interpret.word_for_form(form)
        row = store.append_idea(code(owner, value))
        observe(owner, word, value, store.occurrence_of(row), stream=0)
    a, c = [owner.similarity_codebook.lookup_rows([owner._concept_row_of(objects[name])])[0]
            for name in ('alpha', 'gamma')]
    # One object for alpha and beta, widened by alpha, the word that made it;
    # beta's tie holds at .8. Its code is distinct from gamma's.
    assert objects['alpha'] == objects['beta']
    assert not torch.equal(a, c)
    assert set(reconstruct(owner, value=.7)) == {'alpha', 'beta'}
    assert set(reconstruct(owner, value=.9)) == {'alpha', 'beta'}
    assert reconstruct(owner, value=.3) == ()


def test_scalar_has_no_private_bounds_or_membership_reader():
    import ImagePercepts, FieldProjection
    # No second sensory module beside the image's (retired 2026-12-27).
    assert not Path('bin/ScalarPercepts.py').exists()
    assert not hasattr(ImagePercepts, 'state')
    assert not hasattr(ImagePercepts, 'membership')
    retired = 'field_' + 'memberships'
    for path in Path('bin').glob('*.py'):
        assert retired not in path.read_text(), path
    assert 'ImagePercepts' not in inspect.getsource(FieldProjection.wholes)


def test_point_and_native_read_share_the_collection_boundaries(named_scalar_model):
    from ImagePercepts import code, observe, reading
    from FieldProjection import wholes
    model, objects = named_scalar_model
    owner, store = model._concept_owner(), model.symbolSpace.ltm_store
    word = owner.interpret.word_for_form('alpha')
    row = store.append_idea(code(owner, .6))
    observe(owner, word, .6, store.occurrence_of(row), stream=0)
    # Compare the two readers at the declared unit weights used by the
    # independent boundary calculation below. The shared fixture trains
    # the concept before the comparison, which can suppress an endpoint.
    from PerceptCollections import definitions
    from symbol_fixtures import write_place
    concept_row = owner._concept_row_of(objects['alpha'])
    sigma = owner.install_order_zero()
    members = [percept for percept, _ in definitions(owner)[concept_row]]
    for percept in members:
        write_place(sigma, concept_row, percept, 1.)
    for value in (.3, .5, .6, .8, 1.):
        point = code(owner, value)[None, None]
        native, projected = reading(owner, point), wholes(owner, point)
        actual = [field.evidence[field.concept_ids == objects['alpha'], 0, 0]
                  for field in (native, projected)]
        torch.testing.assert_close(*actual)
        # Rule 55: the boundary is 0 or 1. The collection over [.6, 1] holds
        # a value inside it and reads nothing outside it: a percept's reading
        # has no against value (item 1.4, §9.17.5.11 Part 2).
        expected = [1., 0.] if .6 <= value <= 1. else [0., 0.]
        # The collection's boundaries are read at its basic percepts: each
        # member's two boundaries at the point, generalized, then required.
        basic = owner.basic_percepts
        bounds = basic.read_points(point, members)
        collection = basic.read_collection(bounds, torch.ones(len(members)).to(bounds))
        torch.testing.assert_close(collection[0, 0].to(torch.float32), torch.tensor(expected))
        # The one reader is that read of the collection's boundaries.
        torch.testing.assert_close(actual[0], collection[0, 0][None].to(actual[0]))


def test_value_percepts_use_the_basic_checkpoint_and_shared_retirement(named_scalar_model):
    import copy
    from ImagePercepts import reconstruct
    model, objects = named_scalar_model
    owner = model._concept_owner()
    basic = owner.basic_percepts
    before = tuple(reconstruct(owner, value=value) for value in (1., chart(2.), chart(4.)))
    saved = copy.deepcopy(basic.state_dict())
    basic.value_codes.zero_()
    basic.value_count.zero_()
    basic.index.clear()
    basic.load_state_dict(saved)
    assert tuple(reconstruct(owner, value=value) for value in (1., chart(2.), chart(4.))) == before
    owner._concept_allocator.retired.add(objects['alpha'])
    # Both words are tied to the one object: retired, it names neither.
    assert reconstruct(owner, value=1.) == ()
    assert reconstruct(owner, value=chart(2.)) == ('gamma',)


def test_text_uses_the_same_percept_collection_reader(named_scalar_model, monkeypatch):
    from PerceptCollections import observe
    model, _ = named_scalar_model
    owner = model._concept_owner()
    native = model.perceptualSpace.percept_store
    word, *_ = recurrent_interpretation(owner, native.spell_out(b'delta'),
        model.wholeSpace.property_rows_for_bytes('delta'), key='delta')
    source = owner.interpret.word_for_form('alpha')
    percept = owner.basic_percepts.words[source]
    from sensory_fixtures import declare_collection
    declare_collection(owner, word, percept)
    for view in range(6):
        from MemberRead import read
        store = model.symbolSpace.ltm_store
        row = store.append_idea(read(owner, ('bp', percept), ('bp', percept)))
        identity = observe(owner, word, percept, store.occurrence_of(row), stream=0)
    # Project the text percept through the same boundary reader as scalars.
    from FieldProjection import wholes
    calls = []
    shared = owner.basic_percepts.read_collection
    monkeypatch.setattr(owner.basic_percepts, 'read_collection',
                        lambda *args: (calls.append(True), shared(*args))[1])
    with torch.no_grad():
        field = wholes(owner, read(owner, ('bp', percept), ('bp', percept)))
    assert calls and identity in field.concept_ids.tolist()
    assert owner._concept_allocator.order_of(identity) == 0
    from PerceptCollections import definitions
    row = owner._csw_concept_row(0, identity)
    assert percept in dict(definitions(owner)[row])
    assert field.evidence[field.concept_ids == identity, 0, 0, 0].item() > 0


def test_known_percept_reference_without_an_event_row(named_scalar_model):
    from ImagePercepts import observe, perceive_level as perceive
    model, _ = named_scalar_model
    owner = model._concept_owner()
    native = model.perceptualSpace.percept_store
    word, *_ = recurrent_interpretation(owner, native.spell_out(b'delta'),
        model.wholeSpace.property_rows_for_bytes('delta'), key='delta')
    percept = perceive(owner, chart(2.))
    reference = ('bp', percept)
    from sensory_fixtures import declare_collection
    declared = declare_collection(owner, word, percept)
    for _ in range(6):
        identity = observe(owner, word, chart(2.), reference, stream=0)
        assert identity == declared
    assert identity is not None
    assert owner._concept_allocator.order_of(identity) == 0
    row = owner._concept_row_of(identity)
    # The percept is a member of the collection (it brought no concept by
    # nomination, so it is not among ``concept_percepts``).
    from PerceptCollections import definitions
    assert percept in [member for member, _ in definitions(owner)[row]]
    assert owner._closed_clause_store().location(reference) is None


def test_value_collection_restores_through_the_integrated_checkpoint(
        named_scalar_model, tmp_path, monkeypatch):
    from ImagePercepts import reconstruct
    from test_compiled_word_chunk import _tiny_canonical_model
    model, objects = named_scalar_model
    path = tmp_path / 'percept-collections.ckpt'
    model.save_weights(path)
    folder = tmp_path / 'restore'
    folder.mkdir()
    restored = _tiny_canonical_model(folder, monkeypatch, batch_size=1,
                                     episodic_concepts=model.symbolSpace.ltm_store.episodic_capacity)
    try:
        # The construction fixture disables automatic checkpoint loading.
        assert _load_weights(restored, path)
        owner = restored._concept_owner()
        assert reconstruct(owner, value=1.) == ('alpha', 'beta')
        assert reconstruct(owner, value=chart(2.)) == ('gamma',)
        assert reconstruct(owner, value=chart(4.)) == ()
        from ImagePercepts import named_forms
        from WordTies import ties
        for form, cid in objects.items():
            assert form in named_forms(owner, cid)
            assert owner._concept_allocator.order_of(cid) == 0
            assert ties(owner).get(owner.interpret.word_for_form(form), cid).views == 6
    finally:
        restored.End()
        restored.symbolSpace.soft_reset()


def test_repeated_scalar_observations_keep_evidence_without_admission_after_open_read(named_scalar_model, monkeypatch):
    from ImagePercepts import commit, perceive_level as perceive
    from PerceptCollections import definitions, objects
    model, _ = named_scalar_model
    owner = model._concept_owner()
    form = 'delta'
    native = model.perceptualSpace.percept_store
    word, *_ = recurrent_interpretation(owner, native.spell_out(form.encode()),
        model.wholeSpace.property_rows_for_bytes(form), key=form)
    percept = perceive(owner, chart(7.))
    model.train()
    # The opening's one attended lexical unit, as the stem stages it: the
    # sentence's bytes, the unit's span and its place in the attended mask
    # (``GroundedSequence.units``).
    surface = torch.tensor([list(form.encode())])
    monkeypatch.setattr(model.perceptualSpace, '_forward_input', dict(sentence_bytes=surface), raising=False)
    monkeypatch.setattr(model, '_attention_spans', torch.tensor([[[0, len(form)]]]), raising=False)
    monkeypatch.setattr(model, '_attention_forms', (None, None, None, torch.tensor([[True]])), raising=False)
    from GroundedSequence import units
    assert units(model, 0) == (form.encode(),)
    # The opening's one thing, at its place, and attention on it.
    from PerceptCollections import hold
    hold(model, {0: (dict(percept=percept, occurrence=('bp', percept), where=0),)}, attended={0: 0})
    owner._open_read()
    assert owner.order_zero.reading
    before = definitions(owner)
    for _ in range(6):
        commit(model, 0, torch.tensor([True]))
    assert not objects(owner, word)
    owner.admit_pending()
    assert not objects(owner, word)
    assert definitions(owner) == before
    entry, = [entry for entry in owner.mtm.entries.values() if entry.refinement.get('defining_word') == word]
    assert entry.count == 6 and entry.symbol is None
    assert entry.refinement['members'] == ((('bp', percept), ('bp', percept)),)
    assert not getattr(owner, '_pending_intensity_views', ())
