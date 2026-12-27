"""Scalar observations, explicitly declared collections and native references."""
import json
from pathlib import Path
import torch
import pytest
from nomination_fixtures import recurrent_interpretation
from sensory_fixtures import declare_collection
from ImagePercepts import perceive_level as perceive


def test_scalar_boxes_separate_observations_from_native_definitions(tmp_path,monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from ImagePercepts import code,level,observe,reconstruct
    model = _tiny_canonical_model(tmp_path,monkeypatch,batch_size=1)
    owner,store = model._concept_owner(),model.symbolSpace.ltm_store
    lesson = json.loads(Path('data/scalar_lessons.json').read_text())
    words={}
    for item in lesson['lessons']:
        text = item['text']
        parts = model.perceptualSpace.percept_store.spell_out(text.encode())
        word,*_ = recurrent_interpretation(owner, parts,model.wholeSpace.property_rows_for_bytes(text),key=text)
        words[text]=word
    before = set(owner._concept_allocator.concepts)
    for item in lesson['lessons']:
        if item['scalar'] is None:
            continue
        word = words[item['text']]
        percept = perceive(owner, item['scalar'])
        for _ in range(lesson['repetitions']):
            assert observe(owner, word, item['scalar'], ('bp', percept), stream=0) is None
        assert not owner.definitions.objects(word)
    assert set(owner._concept_allocator.concepts) == before
    for item in lesson['lessons']:
        if item['scalar'] is not None:
            declare_collection(owner, words[item['text']], perceive(owner, item['scalar']))
    for repeat in range(lesson['repetitions']):
        for item in lesson['lessons']:
            if item['scalar'] is None:continue
            point=code(owner,item['scalar'])
            row=store.append_idea(point,trust=1.,)
            observe(owner,words[item['text']],item['scalar'],store.occurrence_of(row),stream=0)
    objects=[]
    for item in lesson['lessons'][:3]:
        from PerceptCollections import objects as known
        identity, = known(owner, words[item['text']])
        row = owner._concept_row_of(identity)
        from WordTies import ties
        assert ties(owner).get(words[item['text']], identity).views == 6
        objects.append(identity)
        assert owner._concept_allocator.order_of(identity) == 0
        # One intensity modality (2026-12-27): a word's intensity is the
        # level its value fell to, itself from 0 to 1 and charted above 1.
        assert reconstruct(owner,word=words[item['text']]) == pytest.approx(level(item['scalar']), abs=.5/255)
        assert reconstruct(owner,value=item['scalar'])==(item['text'],)
        assert identity in owner.definitions.objects(words[item['text']])
    assert len(set(objects))==3
    assert not known(owner, words['unfelt'])
    assert reconstruct(owner,value=0.)==()
    assert reconstruct(owner,value=1.5)==()


def test_scalar_joins_the_actual_glance_in_its_modality_range(tmp_path,monkeypatch,eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path,monkeypatch,batch_size=1)
    model._tensor_peer_while_eager = True
    model.train()
    model.set_present(37)
    source = model.inputSpace.prepInput([dict(text='one',scalar=1.)])
    try:
        model.forward(source)
        field = model._sentence_open_fields[0]
        # The value is a scene of one pixel, read at the scene's one place;
        # the last reading is the words and the scene together.
        scene = model.where_registry.slices['scene']
        assert scene in [tuple(span) for span in field.where[0].tolist()]
        assert tuple(field.where[0,-1].tolist()) == (0, scene[1])
        owner = model._concept_owner()
        percept = model._intensity_present[0][0]['percept']
        assert owner.basic_percepts.occurrences[percept][1]
        current, _ = owner._delay_state('percept')
        # Present, to the share of the opening's readings that hold it (the
        # pixel's own and the joint one), and nothing against.
        assert float(current[percept, 0, 0]) > 0 and float(current[percept, 0, 1]) == 0
        assert model._intensity_present[0][0]['occurrence'] == ('bp', percept)
        assert model._intensity_present[0][0]['candidate'] in model._concept_owner().mtm.entries
        tick = int(field.when[0, 0, 0])
        assert tick >= 37
        assert field.when[0, -1].tolist() == [tick, tick + 1]
        assert owner.mtm.entries[('bp', percept)].when == tick
    finally:
        model.End()


def test_scalar_perception_keeps_percept_and_concept_references(tmp_path,monkeypatch,eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    from ImagePercepts import code,observe,decode
    model=_tiny_canonical_model(tmp_path,monkeypatch,batch_size=1)
    model._tensor_peer_while_eager=True
    owner,store=model._concept_owner(),model.symbolSpace.ltm_store
    lesson=json.loads(Path('data/scalar_lessons.json').read_text())
    for item in lesson['lessons']:
        raw=item['text'].encode()
        word,*_=recurrent_interpretation(owner, model.perceptualSpace.percept_store.spell_out(raw),
            model.wholeSpace.property_rows_for_bytes(item['text']),key=item['text'])
        if item['scalar'] is None:continue
        declare_collection(owner, word, perceive(owner, item['scalar']))
        for repeat in range(lesson['repetitions']):
            row=store.append_idea(code(owner,item['scalar']),trust=1.)
            observe(owner,word,item['scalar'],store.occurrence_of(row),stream=0)
    model.eval()
    try:
        for item in lesson['lessons'][:3]:
            model.forward(model.inputSpace.prepInput([dict(text=lesson['recognition_question'],scalar=item['scalar'])]))
            field=model._sentence_open_fields[0]
            assert decode(owner,field)[0]['words']==(item['text'],)
            # Native question recognition is deferred to compose_extend (§3.17).
            # Retain the membership and distinct-reference contract here.
            reference = model._intensity_present[0][0]['occurrence']
            assert reference[0] == 'bp'
            from PerceptCollections import objects as known
            word = owner.interpret.word_for_form(item['text'])
            identity, = known(owner, word)
            assert ('sym', identity) != reference
            assert owner._concept_allocator.order_of(identity) == 0
            torch.testing.assert_close(owner.mtm.value_of(reference), code(owner,item['scalar']))
    finally:model.End()


def test_scalar_only_presentation_closes_and_reconstructs_its_modalities(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    from ImagePercepts import code, observe
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1)
    model._tensor_peer_while_eager = True
    owner, store = model._concept_owner(), model.symbolSpace.ltm_store
    word, *_ = recurrent_interpretation(owner, model.perceptualSpace.percept_store.spell_out(b'one'),
        model.wholeSpace.property_rows_for_bytes('one'), key='one')
    declare_collection(owner, word, perceive(owner, 1.))
    for repeat in range(6):
        row = store.append_idea(code(owner, 1.), trust=1.)
        observe(owner, word, 1., store.occurrence_of(row), stream=0)
    model.eval()
    try:
        understanding = model.understand(model.inputSpace.prepInput([dict(text='', scalar=1.)]))
        result = model.reconstructModalities(understanding)
        assert result['scalar'][0]['number'] == pytest.approx(1.)
        assert result['scalar'][0]['words'] == ('one',)
        scalar_field = understanding.reconstruction_carriers['scalar_field']
        # No words were said: the pixel is read at the scene's one place,
        # and there is no joint reading.
        spans = [tuple(span) for span in scalar_field.where[0].tolist()]
        assert model.where_registry.slices['scene'] in spans and spans[-1][0] == spans[-1][1]
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_a_close_with_no_word_places_nothing():
    """A scalar alone has an empty word axis; its close must still read the slots.

    The sentence closes after its arrivals even when no word arrived. The
    close reads the placements of the STM slots, which then hold no word's
    witness: every slot is unoccupied and nothing is placed.
    """
    from SentenceAttention import SentenceField
    field = object.__new__(SentenceField)
    streams, slots = 2, 3
    field.support_window = torch.zeros(streams, slots, 0)
    field.where = torch.zeros(streams, 0, 2)
    field.when = torch.zeros(streams, 0, 2)
    field.support = torch.zeros(streams, 0, 1, 2)
    placed = field.placements()
    for name in ('where', 'when', 'lanes'):
        assert placed[name].shape == (streams, slots, 2)
        assert not bool(placed[name].any())
