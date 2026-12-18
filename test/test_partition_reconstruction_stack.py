"""Tests for the reconstruction stack (rule_ids + word_ids) on SymbolSpace.

Task 5.1 (TDD harness) -- failing tests written BEFORE Task 5.2 implementation.

SymbolSpace cannot be constructed in isolation -- it requires real
PartSpace, ConceptualSpace, and WholeSpace objects.  We build the
minimal chain using _populate_test_config + direct Space constructors, the
same pattern used by test_partition_pos_codebook.py.
"""
import os
import sys
import pytest
import torch

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bin')
_TEST = os.path.dirname(os.path.abspath(__file__))
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)
if _TEST not in sys.path:
    sys.path.insert(0, _TEST)

import Models
import Spaces
import Language
from test_basicmodel import _populate_test_config


# ---------------------------------------------------------------------------
# Minimal space chain builder
# ---------------------------------------------------------------------------

def _make_word_space(nSymbols=3, symbolDim=4, conceptDim=4, nPercepts=3):
    """Construct the minimal SymbolSpace via TheXMLConfig + direct constructors.

    Builds the full PartSpace -> ConceptualSpace -> WholeSpace chain
    required by SymbolSpace.__init__, then constructs SymbolSpace from it.

    SymbolSpace is NOT an isolated object: it back-wires all three home spaces
    via attach_wordSpace(), configures TheGrammar, and reads TheXMLConfig for
    TruthLayer capacity and discourse gating.  The minimal chain is therefore
    required -- there is no lighter-weight path.
    """
    _populate_test_config(
        inputDim=conceptDim,
        perceptDim=conceptDim,
        conceptDim=conceptDim,
        symbolDim=symbolDim,
        wordDim=symbolDim,
        outputDim=symbolDim,
        nInput=nPercepts,
        nPercepts=nPercepts,
        nConcepts=nSymbols,
        nSymbols=nSymbols,
        nWords=nSymbols,
        nOutput=nSymbols,
        nWhere=0,
        nWhen=0,
    )

    # Shapes mirror Models.BasicModel._create_spaces for the non-flatten path.
    inputShape   = [nPercepts,  conceptDim]
    spaceShape   = [nSymbols,   symbolDim]
    outputShape  = [nSymbols,   symbolDim]

    percept_space   = Spaces.PartSpace(inputShape, spaceShape, outputShape)
    concept_space   = Spaces.ConceptualSpace(inputShape, spaceShape, outputShape)
    symbolic_space  = Spaces.WholeSpace(inputShape, spaceShape, outputShape)

    # Reset grammar so SymbolSubSpace.__init__ can (re)configure it cleanly.
    Language.TheGrammar._configured = False

    from memory_fixtures import working_symbol_store
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Language, "LTM0", working_symbol_store)
        ss = Language.SymbolSubSpace(
            perceptualSpace=percept_space,
            conceptualSpace=concept_space,
            wholeSpace=symbolic_space,
            nPercepts=nPercepts,
            nConcepts=nSymbols,
            nSymbols=nSymbols,
            concept_dim=conceptDim,
            symbol_dim=symbolDim,
        )
    return ss


# ---------------------------------------------------------------------------
# Task 5.1 -- reconstruction stack contract tests (expected to FAIL before 5.2)
# ---------------------------------------------------------------------------

def test_reconstruction_stack_records_rule_and_word():
    ss = _make_word_space()
    ss.record_derivation(rule_id=3, word_id=7)
    ss.record_derivation(rule_id=1, word_id=9)
    assert ss.reconstruction_stack.depth(0) == 2
    top = ss.reconstruction_stack.peek(0)
    assert top == (1, 9)


def test_reconstruction_stack_roundtrip():
    ss = _make_word_space()
    entries = [(2, 5), (0, 8), (4, 1)]
    for rid, wid in entries:
        ss.record_derivation(rule_id=rid, word_id=wid)
    for rid, wid in reversed(entries):
        assert ss.reconstruction_stack.pop(0) == (rid, wid)
    assert ss.reconstruction_stack.depth(0) == 0


# ---------------------------------------------------------------------------
# Task 5.3 -- discourse predictor input width narrowed to S only
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_activation_predictor_parameter_width_does_not_scale_with_bank(monkeypatch, sigma_pi):
    from Layers import SymbolExpectation
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        sigma_pi if key == 'architecture.sigmaPiPredictors' else get(key, *args, **kwargs)))
    small=SymbolExpectation(4,6,8,concept_dim=12)
    small.set_symbol_bank(torch.eye(small.concept_dim))
    large=SymbolExpectation(100000,6,8,concept_dim=12)
    large.set_symbol_bank(torch.eye(large.concept_dim))
    assert [p.shape for p in small.parameters()]==[p.shape for p in large.parameters()]
    assert small._inter_predictor.use_sigma_pi == sigma_pi
    context = small._inter_predictor.context
    # The context's inputs: the linear first layer's, or the Sigma/Pi stack's.
    assert (context.inputs if sigma_pi else context[0].in_features) == 4 * 12
    assert small.word_predictor is small._inter_predictor
