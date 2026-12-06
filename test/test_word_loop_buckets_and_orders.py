"""Fixed word-loop buckets and explicit STM order provenance."""

import functools
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")

import torch
import torch.nn as nn
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bin"))

from Spaces import InputSpace
from recon_bench import _build_model, _resolve_config


def _surface(n):
    return " ".join("word" for i in range(int(n)))


def test_smallest_fixed_word_bucket_is_selected():
    inp = SimpleNamespace()
    ps = SimpleNamespace()
    for n in (1, 16, 17, 33, 65, 129, 256):
        sub = SimpleNamespace(_host_tokens=[[_surface(n)]])
        got = InputSpace.select_occurrence_width(
            inp, sub, 256, perceptual_space=ps)
        assert got == n
        assert inp._occurrence_width == n
        assert ps._occurrence_width == n
        assert inp._occurrence_count_host == n
        assert inp._word_count_host == n


def test_overlong_sentence_is_rejected_not_clipped():
    inp = SimpleNamespace()
    sub = SimpleNamespace(_host_tokens=[[_surface(257)]])
    with pytest.raises(ValueError, match="rather than clipping"):
        InputSpace.select_occurrence_width(inp, sub, 256)
    # Scene pixels count together with word units against occurrenceCapacity.
    inp_scene = SimpleNamespace(_scenes=[[(0, 0, 0, 1.0)] * 4])
    sub_scene = SimpleNamespace(_host_tokens=[[_surface(13)]])
    with pytest.raises(ValueError, match="rather than clipping"):
        InputSpace.select_occurrence_width(inp_scene, sub_scene, 16)
    assert InputSpace.select_occurrence_width(inp_scene, sub_scene, 32) == 13
    assert inp_scene._occurrence_count_host == 17


def test_single_dynamic_capacity_accepts_short_and_long_complete_sentences():
    inp = SimpleNamespace()
    ps = SimpleNamespace()
    for n in (1, 64, 65, 128, 256):
        sub = SimpleNamespace(_host_tokens=[[_surface(n)]])
        assert InputSpace.select_occurrence_width(
            inp, sub, 256, perceptual_space=ps) == n
        assert inp._word_count_host == n
    with pytest.raises(ValueError, match="rather than clipping"):
        InputSpace.select_occurrence_width(
            inp, SimpleNamespace(_host_tokens=[[_surface(257)]]), 256)


def test_basicmodel_declares_one_dynamic_capacity_and_independent_inventories():
    root = ET.parse(ROOT / "data" / "BasicModel.xml").getroot()
    assert root.find("./architecture/serialWordBuckets") is None
    assert root.find("./architecture/serialWordCapacity") is None
    assert int(root.findtext("./architecture/occurrenceCapacity")) == 256
    ps = int(root.findtext("./PartSpace/nVectors"))
    assert root.find("./PartSpace/maxVectors") is None
    cs = int(root.findtext("./ConceptualSpace/nVectors"))
    ws = int(root.findtext("./WholeSpace/nVectors"))
    # All three dictionaries are separate namespaces. Alignment binds only
    # the two eight-location live fields; it does not equate row capacities.
    assert ps == 32768
    assert cs == 65536
    assert ws == 9
    assert root.find("./WholeSpace/propertyBasis") is None
    assert int(root.findtext("./ConceptualSpace/activeVectors")) == 32768
    assert root.find("./WholeSpace/activeVectors") is None
    # PS/WS recurse in native 128-WHAT events. Their sparse codebook
    # activations arrive at CS already decoded to 1024 WHAT; CS performs no
    # feature-width conversion. XML dimensions include the shared band
    # (8 wires before the place had three axes: 104 and 1000 then).
    from architecture import WHERE_WIRES, WHEN_WIRES
    band = WHERE_WIRES + WHEN_WIRES
    assert int(root.findtext("./PartSpace/nDim")) == 96 + band
    assert int(root.findtext("./PartSpace/nOutputDim")) == 96 + band
    assert int(root.findtext("./WholeSpace/nDim")) == 96 + band
    assert int(root.findtext("./WholeSpace/nOutputDim")) == 96 + band
    assert int(root.findtext("./ConceptualSpace/nInputDim")) == 992 + band
    assert int(root.findtext("./ConceptualSpace/nDim")) == 992 + band
    assert int(root.findtext("./ConceptualSpace/nOutputDim")) == 992 + band
    assert int(root.findtext("./ConceptualSpace/nOutput")) == 8
    assert int(root.findtext("./WholeSpace/nOutput")) == 8
    assert root.findtext("./architecture/weightsPath") == "BasicModel.ckpt"


@functools.lru_cache(maxsize=1)
def _grammar_model():
    torch.manual_seed(19)
    return _build_model(_resolve_config("data/MM_grammar.xml"))[0]


def test_one_operation_layer_owns_both_arities():
    from Language import BindLayer
    model = _grammar_model()
    shared = model.symbolSpace.languageLayer.operation_layer
    assert model._stm_reducer() is shared
    assert shared.r_reduce > 0
    assert [op.gl.rule_name for op in shared.unary_ops] == ['measure', 'symbolize', 'interpret', 'sign']
    assert sum(isinstance(op.gl, BindLayer) for op in shared.ops) == 1
    assert not hasattr(shared, 'attention_operations')
    assert not hasattr(model.symbolSpace.languageLayer, '_unary_layers')
