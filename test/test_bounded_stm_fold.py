"""Bounded-STM fold gates: capacity invariant + per-word ingestion."""
import pytest
import os, sys
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)
import torch, warnings
import Models, Language
from util import init_config

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(_PROJECT, "data")

def _model():
    init_config(path=os.path.join(_DATA, "MM_grammar.xml"),
                defaults_path=os.path.join(_DATA, "model.xml"))
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        m, _ = Models.BasicModel.from_config(os.path.join(_DATA, "MM_grammar.xml"))
    Models.TheData.load("xor")
    return m

@pytest.mark.usefixtures('eager_reading')
def test_stm_never_exceeds_cap_after_forward():
    m = _model(); m.train()
    cap = int(m.conceptualSpace.stm.capacity)
    loader = m.inputSpace.data.data_loader(split="train", num_streams=1)
    items, _ = next(iter(loader))
    x = m.inputSpace.prepInput(items)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        m.forward(x)
    depth = m.conceptualSpace.stm._depth
    assert int(depth.max().item()) <= cap, f"STM depth {int(depth.max())} > cap {cap}"


def test_compose_single_reduction_space_role():
    m = _model()
    layer = m.symbolSpace.languageLayer.operation_layer
    assert layer is m._stm_reducer()
    assert layer.r_reduce >= 8
    assert [op.gl.rule_name for op in layer.unary_ops] == ['measure', 'symbolize', 'interpret', 'sign']
    assert any(isinstance(op.gl, Language.BindLayer) for op in layer.ops)
    assert not hasattr(layer, 'attention_operations')


def test_lift_lower_stay_invertible_cs_ops():
    assert Language.ChangeLayer.space_role == Language.LowerLayer.space_role == 'CS'
    assert Language.ChangeLayer.invertible
    assert not Language.LowerLayer.invertible
    assert Language.LowerLayer.inverse_kind == 'right'

