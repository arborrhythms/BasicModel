"""PropertySpace gating behind architecture.propertySpace and structural whole evidence."""
import xml.etree.ElementTree as ET
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))

from Spaces import PropertySpace, WholeSpace
from util import TheXMLConfig


def _load_model(tmp_path, *, property_space=None):
    xml_path = ROOT / "data" / "MM_early.xml"
    tree = ET.parse(xml_path)
    root = tree.getroot()
    arch = root.find("architecture")
    assert arch is not None
    existing = arch.find("propertySpace")
    if existing is not None:
        arch.remove(existing)
    if property_space is not None:
        el = ET.SubElement(arch, "propertySpace")
        el.text = "true" if property_space else "false"
    cfg_path = tmp_path / "model.xml"
    tree.write(cfg_path, encoding="unicode")
    TheXMLConfig.load(str(cfg_path))
    from Models import BasicModel
    model = BasicModel()
    model.create_from_config(str(cfg_path))
    return model


def test_distinct_whole_sources():
    assert WholeSpace is not PropertySpace
    assert PropertySpace.config_section == "PropertySpace"


def test_property_space_enabled_explicitly(tmp_path):
    model = _load_model(tmp_path, property_space=True)
    assert model.property_space is True
    assert model.propertySpace is not None
    assert model.wholeSpace is model.propertySpace
    assert isinstance(model.propertySpace, PropertySpace)
    assert model.propertySpace in model.spaces


def test_property_space_disabled_omits_module_and_params(tmp_path):
    model = _load_model(tmp_path, property_space=False)
    assert model.property_space is False
    assert model.propertySpace is None
    assert isinstance(model.wholeSpace, WholeSpace)
    assert all(not isinstance(sp, PropertySpace) for sp in model.spaces)
    assert all(not name.startswith(("propertySpace", "wholeSpace"))
               for name, _ in model.named_parameters())


@pytest.mark.parametrize('enabled', [False, True])
def test_both_whole_sources_read_and_train(tmp_path, monkeypatch, enabled):
    import torch
    from test_item17_places import model_for
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'propertySpace': enabled})
    try:
        assert (model.propertySpace is not None) == enabled
        texts = ['one two', 'three four']
        with torch.no_grad():
            model.runBatch(train=False, batchSize=2, split="train",
                           batch_override=(model.inputSpace.prepInput(texts), torch.empty(2, 0)))
        optimizer = model.getOptimizer(lr=1e-3)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        batch = (model.inputSpace.prepInput(texts), torch.empty(2, 0))
        model.runBatch(train=True, batchSize=2, split='train', optimizer=optimizer,
                       batch_override=batch)
        assert (model.propertySpace is not None) == enabled
        assert any(not torch.equal(before[name], p) for name, p in model.named_parameters()
                   if name in before and p.shape == before[name].shape)
    finally:
        model.End()


def test_property_free_units_agree_with_inputspace():
    import torch
    from Meronomy import percept_spans, percept_span_table
    raw = bytes(range(256)) + b'One42!\t two'
    rows = torch.tensor([list(raw), [0]*len(raw)])
    spans, empty = percept_span_table(rows)
    assert not empty.any()
    assert [tuple(pair) for pair in spans.tolist() if pair[1]] == percept_spans(raw)

def test_default_wholes_are_proper_containers_and_reach_both_pi_reads(tmp_path):
    import torch
    model = _load_model(tmp_path)
    assert not model.property_space and model.propertySpace is None
    ws = model.wholeSpace
    assert isinstance(ws, WholeSpace) and ws is not model.perceptualSpace
    inventory = model.perceptualSpace.percept_store.identity
    basic = inventory.basic
    parts = inventory.admit(b'bc')
    row = basic.reserve(parts, ())
    lower, top = basic.subspace_bounds(row)
    assert top.numel() and top.eq(1).all()
    inventory.admit(b'cb')
    inventory.admit(b'abc')
    inventory.admit(b'bcd')
    inventory.admit(b'abc')
    assert set(ws.holders(inventory, parts[-1])) == {
        inventory.word_rows[b'abc'], inventory.word_rows[b'bcd']}
    after, upper = basic.subspace_bounds(row)
    assert torch.equal(after, lower) and upper.lt(1).any()
    assert torch.equal(ws.stage(inventory, torch.tensor([[[parts[-1], -1]]]))[0, 0, inventory.width:], upper)
    assert ws.holders(inventory, inventory.word_rows[b'abc']) == ()
    assert ws.holders(inventory, inventory.word_rows[b'bc']) == ws.holders(inventory, parts[-1])
    assert torch.equal(basic.bank_codes([row])[0], torch.cat((lower, upper)))
    data = torch.tensor([[98, 99]])
    spans = torch.tensor([[[0, 2]]])
    point = basic._occurrence_what((None, None, None, data, None), spans, ())
    assert torch.equal(point[0, 0, basic.identity_width:], upper)
    cs = model.conceptualSpaces[0]
    concept = cs.new_concept()
    cs.add_enclosing_wholes(concept, parts)
    cs.add_enclosing_wholes(concept, parts)
    assert set(cs.concept_wholes(concept)) == {
        ('ps', inventory.word_rows[b'abc']), ('ps', inventory.word_rows[b'bcd'])}


def test_partspace_enclosing_wholes_tighten_mereological_bound_without_property_space(tmp_path, monkeypatch):
    import torch
    from test_item17_places import model_for
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'propertySpace': False})
    try:
        assert model.propertySpace is None
        ps = model.perceptualSpace
        store = ps.percept_store
        assert store is not None
        sub_id = store.insert(b"ca")
        whole_id = store.insert(b"cat")
        wholes = ps.enclosing_wholes((sub_id,))
        assert whole_id in wholes
        assert sub_id not in wholes

        basic = model._concept_owner().basic_percepts
        assert basic.whole is None
        if basic.property_width:
            r_unbounded = basic.reserve((sub_id,), ())
            r_bounded = basic.reserve((sub_id,), (whole_id,))
            _, prop_unbounded = basic.subspace_bounds(r_unbounded)
            _, prop_bounded = basic.subspace_bounds(r_bounded)
            assert torch.all(prop_bounded <= prop_unbounded + 1e-6)
    finally:
        model.End()
