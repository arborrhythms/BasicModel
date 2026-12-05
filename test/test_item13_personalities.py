import pytest
import torch

from test_item17_places import model_for


@pytest.mark.parametrize('name', ['Basic', 'Erasmus', 'Animus', 'Basho'])
def test_personality_configures_the_constructed_model(name, tmp_path, monkeypatch):
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'personality': name})
    try:
        assert model.personality == name.lower()
        owner = model._concept_owner()
        registry = model.where_registry
        index = torch.tensor([0, owner.nVectors - 1])
        positions = registry.place(registry.intervals('symbols', index)[:, 0])
        assert not positions[:, :2].any()
        assert (positions[:, 2] > 0).all()
        assert positions[1, 2] - positions[0, 2] == owner.nVectors - 1
        owner.install_order_zero()
        assert owner.order_zero.negation.scale == int(name in ('Basic', 'Basho'))
        assert (len(owner._order_caps()) == 1) == (name == 'Animus')
    finally:
        model.End()


def test_modal_lesson_holds_out_predicates_and_preserves_scope():
    from educate import modal_questions
    groups = modal_questions()
    assert {q.text for q in groups['train']}.isdisjoint(q.text for q in groups['test'])
    test = groups['test']
    context = ('There is evidence for this: the bird sings.',
               'There is evidence against this: the bird sings.')
    assert {q.text for q in test if q.context == context and q.answer == 'yes'} == {
        'Is it possible that the bird sings?', 'Is it unknown that the leaf falls?'}
    assert sum(q.answer == 'yes' for q in test) * 4 == len(test)


def test_free_personality_observation_restores_model_and_records_available_costs(tmp_path, monkeypatch):
    from AgeChart import Question
    from educate import personality_observations
    model = model_for(tmp_path, monkeypatch)
    model._tensor_peer_while_eager = True
    try:
        store = model.symbolSpace.ltm_store
        count = len(store)
        groups = personality_observations(model, {'speech': [Question('Hi', None)]})
        result, = groups['speech']
        assert isinstance(result['returned'], str) and 'expected' not in result
        assert 'clause_evidence' in result and len(store) == count
    finally:
        model.End()


def test_character_property_admission_starts_from_ignoto_and_retains_other_bytes(tmp_path, monkeypatch):
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'perceptsFromIgnoto': True})
    try:
        whole = model.wholeSpace
        basis = whole.subspace.what.primitive_properties
        assert not basis.observed.any()
        whole.stage_analysis_spans(torch.tensor([[65, 90, 65, 0]]))
        assert basis.observed.nonzero().tolist() == [[0, 65], [0, 90]]
        assert whole.member_cut.admitted.nonzero().flatten().tolist() == [65, 90]
        assert not basis.observed[1:].any()
    finally:
        model.End()
