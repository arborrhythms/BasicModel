"""A declared collection binds its perceived member by membership."""
from sensory_fixtures import chart, charted_lessons
from dataclasses import replace
import torch
import pytest
from test_item18_finish import make_named_scalar_model, named_scalar_model
from nomination_fixtures import recurrent_interpretation

@pytest.fixture
def collection_model(tmp_path, monkeypatch, eager_reading):
    # During the alpha readings the untrained model repeated lift.
    yield from make_named_scalar_model(tmp_path, monkeypatch,
        rules='look enqueue symbolize interpret act')


# Intensities from 0 to 1, read as they are (one intensity modality, 2026-12-27).
@pytest.mark.parametrize('value, belongs', [(1., True), (.8, True), (.6, True), (.3, False)])
def test_bind_percept_collection_reads_membership_not_coordinate_overlap(collection_model, value, belongs):
    from ImagePercepts import code,observe
    from Meaning import ConceptualMeaning
    from ThoughtReferences import with_slots,bindings
    model,_=collection_model
    owner=model._concept_owner();store=model.symbolSpace.ltm_store
    word,*_=recurrent_interpretation(owner, model.perceptualSpace.percept_store.spell_out(b'collection'),
        model.wholeSpace.property_rows_for_bytes('collection'),key='collection')
    # The membership probe assumes a declared collection. Repetition
    # alone no longer assigns a permanent concept to either witness.
    from ImagePercepts import perceive_level as perceive
    from sensory_fixtures import declare_collection
    declared = declare_collection(owner, word, perceive(owner, 1.))
    for witness in (1.,.6)*3:
        row=store.append_idea(code(owner,witness),trust=1.)
        collection=observe(owner,word,witness,store.occurrence_of(row),stream=0)
    assert collection == declared
    # The test supplies positive witnesses. A stated Sigma edge starts at a
    # random signed weight, so merely stating both endpoints need not define
    # the positive interval this membership test reads.
    from order_fixtures import set_order_zero_weight
    from PerceptCollections import definitions
    for row, edges in definitions(owner).items():
        for percept, _weight in edges:
            set_order_zero_weight(owner, row, percept, 1.)
    # The binding is read apart from speech: the motor says nothing.
    from reading_fixtures import say_nothing
    say_nothing(model)
    with torch.no_grad():
        understood=model.understand(model.inputSpace.prepInput([dict(text='collection',scalar=value)]))
        present=model._opening_things[0][0]
        description=owner.similarity_codebook.lookup_rows(owner._concept_row_of(collection))
        request=with_slots(ConceptualMeaning.from_description(description),(('referent',0),))
        request=replace(request,bindings=dict(bindings(request),_forward_references=((0,word),),
            _reference_sites=((0,(('member_order',0),)),)))
        result=owner.components.reference_close.bind_site(request,0,(),stream=0)
        if belongs:
            assert result['reference'][0] == 'sym'
            assert present['occurrence'][0] == 'bp'
            assert present['occurrence'] != result['reference']
        else:
            assert result.get('reference') is None
        if belongs:
            assert bindings(result['meaning'])['_evidence_kind']=='perception'
            from ThoughtStream import write
            kept = write(model, result['meaning'], row=0)
            assert store.referent_of(kept) == result['reference']
        if value == 2.:
            from BindingAnswers import matches, cost
            assert matches(model, result['meaning'], 'gamma')
            assert float(cost(model, result['meaning'], 'gamma')) == 0.
            assert not matches(model, result['meaning'], 'alpha')
            assert float(cost(model, result['meaning'], 'alpha')) > 0.
            from What import What
            # The bare word is read with no reading supplied and closes no
            # field (item 1.4: the loop forces no enqueue); the bound member
            # is the sentence's field here.
            from Understanding import SentenceEndState
            entry=SentenceEndState(result['meaning'])
            understood=replace(understood,sentence_states=(entry,))
            answer=model.resolveAnswer(understood,What.inference(0))
            # In the complete grammar the answer is the operands of the
            # executed act(meaning) calls (``output`` is named ``act`` since
            # d45277f9f7) and a closing with no emission is silent
            # (778e41ce78); a concluded meaning is no longer said of itself.
            # None was executed here.
            assert 'act' in model.grammatical_thoughts.executable_operation_ids
            assert model.reverseOutput(understood,answer).texts==('',)
            # Given to the writer as an emission gives it, but with no act
            # chosen, the bound member is not said even by a model taught
            # naming: speech requires act (a6802ab33b; Alec, 2026-12-07:
            # "if act() is not voluntary chosen, no action happens").
            from test_item18_finish import teach_naming
            teach_naming(model)
            meaning=result['meaning']
            emitted=replace(answer,conceptual_answer=meaning.roles[None],answer_meanings=((meaning,),))
            assert model.reverseOutput(understood,emitted).texts==('',)


def test_binding_a_lowered_collection_keeps_its_order_when_the_word_also_names_a_kind(named_scalar_model):
    from Meaning import ConceptualMeaning
    from ThoughtReferences import with_slots, bindings
    model, objects = named_scalar_model
    owner = model._concept_owner()
    word = owner.interpret.word_for_form('gamma')
    collection = objects['gamma']
    kind = owner.new_concept(order=1)
    owner.interpret.define(word, kind)
    assert owner.interpret.preferred(word, batch=None) == (kind,)
    with torch.no_grad():
        model.understand(model.inputSpace.prepInput([dict(text='gamma', scalar=chart(2.))]))
        point = owner.similarity_codebook.lookup_rows(owner._concept_row_of(collection))
        request = with_slots(ConceptualMeaning.from_description(point), (('referent', 0),))
        request = replace(request, bindings=dict(bindings(request),
            _forward_references=((0, word),), _reference_sites=((0, (('member_order', 0),)),)))
        result = owner.components.reference_close.bind_site(request, 0, (), stream=0)
        assert result.get('reference') == ('sym', collection)
        assert bindings(result['meaning'])['_evidence_kind'] == 'perception'
