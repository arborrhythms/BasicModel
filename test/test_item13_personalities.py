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
