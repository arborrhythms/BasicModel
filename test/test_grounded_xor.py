"""Learn XOR through native, independently coded perceptual towers: the
numeric certificate (``numeric_xor``) on the fixture's configuration, its
exclusive-or learned at order zero by signed weights. No random seed is set,
and every declared run is an assertion.
"""
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

import pytest
import torch

import Language
import Models
from util import init_config
from test_wholespace_property_migration import _set_text

ROOT = Path(__file__).resolve().parents[1]


def grounded_model(tmp_path, pool=4, inventory=None, load_data=False, field_slots=None,
                   reconstruction_jitter=None):
    tree = ET.parse(ROOT / 'data/MM_text_fixture.xml')
    root = tree.getroot()
    slots = 2 * pool if field_slots is None else field_slots
    values = {
        'architecture/conceptLayers': 2,
        'architecture/bindingDepth': 2,
        'architecture/conceptBinding': 'aligned',
        'architecture/attentionPromotion': True, 'ConceptualSpace/mtmCapacity': 64,
        'architecture/training/autoload': False, 'architecture/training/maskRate': 0.,
        'InputSpace/nVectors': slots, 'InputSpace/nOutput': slots,
        'PartSpace/nInput': slots, 'PartSpace/nOutput': slots,
        'PartSpace/nVectors': 256, 'PartSpace/synthesis': 'meronomy',
        'PartSpace/chunkPromotionThreshold': 2,
        'ConceptualSpace/nInput': slots, 'ConceptualSpace/nOutput': slots,
        'ConceptualSpace/nVectors': 8 * pool if inventory is None else inventory,
        'WholeSpace/nInput': slots, 'WholeSpace/nOutput': slots,
        'WholeSpace/nVectors': 16,
        'WholeSpace/analysis': 'meronomy',
        'WholeSpace/divideWithinWhole': False, 'OutputSpace/nInput': slots,
    }
    if reconstruction_jitter is not None:
        values['architecture/reconstructionJitter'] = reconstruction_jitter
    if inventory is not None:
        values['architecture/mereologyRaise'] = True
    if load_data:
        values['architecture/data/dataset'] = 'xor'
    for key, value in values.items():
        _set_text(root, key, value)
    grammar = root.find('SymbolSpace/language/grammar')
    grammar.clear()
    compose = ET.SubElement(ET.SubElement(grammar, 'Symbolic'), 'compose')
    for tier, symbol, name in (('concepts', 'C', 'pi'), ('symbols', 'S', 'sigma')):
        ET.SubElement(ET.SubElement(compose, tier), 'rule').text = f'{symbol} = {name}({symbol})'
    path = tmp_path / 'grounded.xml'
    tree.write(path)
    init_config(path=str(path), defaults_path=str(ROOT / 'data/model.xml'))
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if load_data:
            from recon_bench import _build_model
            model, *_ = _build_model(str(path))
        else:
            model, _ = Models.BasicModel.from_config(str(path))
    model.eval()
    model.set_sigma(0.)
    x = torch.zeros(4, 1, slots, dtype=torch.long)
    x[:, 0, :2] = torch.tensor([[48, 48], [48, 49], [49, 48], [49, 49]])
    return model, x


@pytest.mark.parametrize('pool', [4, 8])
@pytest.mark.parametrize('trial', range(3))
def test_native_unseeded_xor(tmp_path, pool, trial):
    from numeric_xor import certificate
    tree = ET.parse(ROOT/'data/MM_xor_fixture.xml')
    _set_text(tree.getroot(),'ConceptualSpace/nVectors',8*pool)
    _set_text(tree.getroot(),'architecture/conceptLayers',2)
    path = tmp_path/'numeric.xml'
    tree.write(path)
    certificate(path)
