"""Developmental capacities and the sentence walk's batch-local turn budget."""
from pathlib import Path

from lxml import etree
import pytest
import torch

import ModelAttention
from test_sentence_owned_attention import prepared_model


def test_attention_cap_resizes_across_batches_and_preserves_replay(monkeypatch):
    model = prepared_model(monkeypatch, sentence=True)
    model.inputSpace._ar_embedded_N = torch.ones(2, 10, 2)
    model.perceptualSpace._forward_input = {
        'word_texts': [['a'] * 10] * 2,
        'word_intervals': [[(i, i + 1) for i in range(10)]] * 2,
    }
    # Same padded shape every time. The longest row counts live units,
    # even when the last live position stays at ten.
    for units, turns in [(2, 16), (10, 32), (1, 12), (0, 8), (4, 24)]:
        active = torch.zeros(2, 10, dtype=torch.bool)
        active[0, :units // 2] = True
        active[1, 10 - units:] = True
        model.inputSpace._word_active_mask = active
        ModelAttention.stage_input(model)
        walk = model._attention_open(sentence=0)
        assert walk.limit.tolist() == [turns, turns]
        # The history's storage is the static bound the admitted slab
        # allows; the allowance itself is held on the device (920a08fcba).
        assert walk.history.actions.shape == (2, 32)
        assert model.attention_budget == 32
        reading = walk.reading()
        assert reading.actions.shape == reading.alternatives.shape == reading.probabilities.shape == (2, 32)
        assert reading.actions.eq(-1).all()
        assert not reading.alternatives.any() and not reading.probabilities.any()
        # The presentation's shared meter can still bind more tightly.
        model._attention_meters[0].require('look', 30)
        assert model._attention_open(sentence=0).limit.tolist() == [2, turns]


def test_the_pump_is_allowed_the_readings_inside_one_tile(monkeypatch):
    """A tiler that has learned no boundary gives a sentence as one tile. The
    pump admits the readings inside it, so its allowance is the reserved bound."""
    model = prepared_model(monkeypatch, sentence=True)
    model.single_pump = True
    model.inputSpace._ar_embedded_N = torch.ones(2, 10, 2)
    model.perceptualSpace._forward_input = {
        'word_texts': [['a'] * 10] * 2,
        'word_intervals': [[(i, i + 1) for i in range(10)]] * 2,
    }
    for units, turns in [(1, 32), (0, 8)]:
        active = torch.zeros(2, 10, dtype=torch.bool)
        active[:, :units] = True
        model.inputSpace._word_active_mask = active
        ModelAttention.stage_input(model)
        walk = model._attention_open(sentence=0)
        assert walk.limit.tolist() == [turns, turns]
        assert walk.history.actions.shape == (2, 32)


@pytest.mark.parametrize('capacity', [4096, 8192])
def test_developmental_config(capacity):
    data = Path(__file__).resolve().parents[1] / 'data'
    schema = etree.XMLSchema(etree.parse(str(data / 'model.xsd')))
    name = f'BasicModel_dev{capacity}'
    config = etree.parse(str(data / f'{name}.xml'))
    schema.assertValid(config)
    assert config.findtext('architecture/weightsPath') == f'{name}.ckpt'
    assert not config.findtext('architecture/training/seed')
    assert int(config.findtext('ConceptualSpace/nVectors')) == capacity
    for field in ('ConceptualSpace/activeVectors', 'PartSpace/nVectors', 'PartSpace/basicPerceptCapacity'):
        assert int(config.findtext(field)) == capacity // 2
