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
