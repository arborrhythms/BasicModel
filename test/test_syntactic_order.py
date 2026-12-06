"""syntacticOrder caps the fixed serial closing operation budget.

  * read from <architecture><syntacticOrder>, default 0 (unbounded/inert);
  * 0 uses the full fixed 2K budget; STOP is eligible once the row fits;
  * a positive value limits the closing to that many joint operation rounds;
  * unary rounds do not shrink the sequence, so an exhausted budget can leave
    an incomplete forest. Binary-only fixtures below isolate the cap itself.
"""
import os, sys, warnings, tempfile
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")
_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)
import pytest
import torch

_DATA = os.path.join(os.path.dirname(_BIN), "data")
_DEFAULTS = os.path.join(_DATA, "model.xml")


def _build(name):
    import Models, Language
    from util import init_config
    p = os.path.join(_DATA, name)
    init_config(path=p, defaults_path=_DEFAULTS)
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        m, _ = Models.BasicModel.from_config(p)
    return m


def _fill_stm(m, depth):
    """Seed the STM with ``depth`` distinct non-trivial constituents (newest at
    slot 0) on a single batch row, then return (cap, dim)."""
    stm = m.conceptualSpace.stm
    cap = int(stm.capacity)
    dim = int(stm.concept_dim)
    stm.begin_forward(1, device=torch.device("cpu"))
    buf = torch.zeros(1, cap, dim)
    for k in range(depth):
        buf[0, k, :] = float(k + 1) * 0.1   # distinct, non-zero per slot
    stm._buffer = buf
    stm._depth = torch.tensor([depth], dtype=torch.long)
    return cap, dim


def test_syntactic_order_defaults_zero_and_reads_config():
    # Default (no knob) is 0 = unbounded; an explicit value is read.
    m = _build("XOR_grammar.xml")
    assert int(getattr(m, "syntacticOrder", 0)) == 0
    m.End()
    from Layers import GrammarLayer
    GrammarLayer.set_chart_authority(None)
    del m
    import gc
    gc.collect()

    # A temp config that sets the knob is honoured.
    src = open(os.path.join(_DATA, "XOR_grammar.xml")).read()
    assert "<conceptLayers>" in src
    src2 = src.replace("<conceptLayers>",
                       "<syntacticOrder>2</syntacticOrder>\n    <conceptLayers>", 1)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", delete=False)
    tmp.write(src2); tmp.close()
    try:
        import Models, Language
        from util import init_config
        init_config(path=tmp.name, defaults_path=_DEFAULTS)
        Language.TheGrammar._configured = False
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            m2, _ = Models.BasicModel.from_config(tmp.name)
        assert int(m2.syntacticOrder) == 2
    finally:
        os.unlink(tmp.name)


def test_syntactic_order_negative_rejected():
    # A negative value is rejected (the XSD's nonNegativeInteger restriction
    # fires at load; the code guard mirrors conceptLayers's for non-XML paths).
    from util import init_config
    src = open(os.path.join(_DATA, "XOR_grammar.xml")).read().replace(
        "<conceptLayers>",
        "<syntacticOrder>-1</syntacticOrder>\n    <conceptLayers>", 1)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", delete=False)
    tmp.write(src); tmp.close()
    try:
        with pytest.raises(ValueError):
            init_config(path=tmp.name, defaults_path=_DEFAULTS)
    finally:
        os.unlink(tmp.name)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
