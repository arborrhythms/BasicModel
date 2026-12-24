"""Category embedding lookup on a standalone symbolic space."""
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
    concept_space   = Spaces.ConceptualSpace(inputShape, [nSymbols, conceptDim],
                                              [nSymbols, conceptDim])
    symbolic_space  = Spaces.PropertySpace(inputShape, spaceShape, outputShape)

    # Reset grammar so SymbolSubSpace.__init__ can (re)configure it cleanly.
    Language.TheGrammar._configured = False

    # This has no percept time band: use a working store for this isolated
    # embedding fixture, preserving its width and both capacities.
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
# Task 3.2 -- PoS codebook tests
# ---------------------------------------------------------------------------

def test_pos_codebook_shape():
    """PoS category embedding is 64 x 4.

    Post-2026-05-20: ``category_codebook`` (Codebook) was retired in
    favor of ``category_embedding`` (nn.Embedding). Shape is preserved.
    """
    ss = _make_word_space()
    assert ss.category_embedding.weight.shape == (64, 4)


def test_pos_codebook_lookup_deterministic():
    """Same symbolic-activation pattern always maps to the same PoS row."""
    ss = _make_word_space()
    active = torch.tensor([0.9, 0.0, 0.3])  # 3 symbols (matches nSymbols=3)
    v1 = ss.pos_lookup(active)
    v2 = ss.pos_lookup(active)
    assert torch.allclose(v1, v2)
    assert v1.shape == (4,)


def test_category_lookup_needs_no_derivation_stack():
    ss = _make_word_space()
    assert not hasattr(ss, 'category_stack')
    value = ss.category_lookup(0)
    value.sum().backward()
    assert torch.equal(ss.category_embedding.weight.grad[0], torch.ones_like(value))
