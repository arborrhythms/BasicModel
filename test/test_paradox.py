"""Paradox differs from Basic only in its order policy."""
from pathlib import Path

import pytest
import torch

DATA = Path(__file__).resolve().parents[1] / 'data'


def test_paradox_changes_only_ramification():
    from util import XMLConfig
    basic, paradox = (XMLConfig(path=DATA / name, defaults_path=DATA / 'model.xml')
                      for name in ('Basic.xml', 'Paradox.xml'))
    assert basic.get('architecture.ramsifiedOrders') is True
    assert paradox.get('architecture.ramsifiedOrders') is False
    paradox.set('architecture.ramsifiedOrders', True)
    assert basic.data == paradox.data


@pytest.mark.parametrize('profile', ['Paradox', 'Basic'])
def test_personality_controls_previous_tick_self_reference(profile):
    from data import Data
    from Models import BaseModel
    model, _ = BaseModel.from_config(str(DATA / (profile + '.xml')), data=Data())
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        row = owner._csw_concept_row(1, owner.new_concept(order=1))
        if profile == 'Basic':
            with pytest.raises(ValueError, match='self-edge'):
                owner.add_concept_edge(row, row)
        else:
            owner.add_concept_edge(row, row)
            column = store.delayed_column(row)
            assert (row, column) in store._index
            current = torch.zeros(store.nOutput, 1, 1, 2)
            previous = torch.zeros(store.nOutput, 1, 2)
            current[row, 0, 0, 0] = .75
            previous[row, 0, 0] = .25
            assert store.column_lanes(current, previous)[column, 0, 0, 0] == .25
    finally:
        model.End()
