"""PropertySpace gating behind architecture.propertySpace and alias checks."""
import xml.etree.ElementTree as ET
from pathlib import Path
import sys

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


def test_property_space_alias():
    assert WholeSpace is PropertySpace
    assert PropertySpace.config_section == "PropertySpace"


def test_property_space_enabled_by_default(tmp_path):
    model = _load_model(tmp_path, property_space=None)
    assert model.property_space is True
    assert model.propertySpace is not None
    assert model.wholeSpace is model.propertySpace
    assert isinstance(model.propertySpace, PropertySpace)
    assert model.propertySpace in model.spaces


def test_property_space_disabled_omits_module_and_params(tmp_path):
    model = _load_model(tmp_path, property_space=False)
    assert model.property_space is False
    assert model.propertySpace is None
    assert model.wholeSpace is None
    assert all(not isinstance(sp, PropertySpace) for sp in model.spaces)
    assert all(not name.startswith(("propertySpace", "wholeSpace"))
               for name, _ in model.named_parameters())
