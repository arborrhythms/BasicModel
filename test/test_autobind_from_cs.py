"""Perceptual chunks keep their bytes without automatic lexical concepts."""

from __future__ import annotations

import os
import sys
import unittest

import torch
from Spaces import _concept_alloc_of

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
_BIN = os.path.join(_PROJECT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

_DATA_DIR = os.path.join(_PROJECT, "data")
_CONFIG = os.path.join(_DATA_DIR, "MM_text_fixture.xml")
_DEFAULTS = os.path.join(_DATA_DIR, "model.xml")


def _make_radix_model():
    """Build the MM_xor radix-chunking model."""
    import warnings
    import Models
    import Language
    from util import init_config
    init_config(path=_CONFIG, defaults_path=_DEFAULTS)
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        m, _ = Models.BasicModel.from_config(_CONFIG)
    Models.TheData.load("xor")
    m.eval()
    return m


class TestChunkOwnership(unittest.TestCase):
    def test_no_automatic_word_class(self):
        from Spaces import ConceptualSpace, PartSpace
        for space in (ConceptualSpace, PartSpace):
            self.assertFalse(hasattr(space, '_maybe_autobind_words'))
            self.assertFalse(hasattr(space, '_register_recognized_word'))

    def test_each_cs_has_perceptual_and_terminal_ws_refs(self):
        m = _make_radix_model()
        terminal_ss = m.wholeSpace
        ps = m.perceptualSpace
        for i, cs in enumerate(m.conceptualSpaces):
            self.assertTrue(
                hasattr(cs, 'perceptualSpace_ref'),
                f"ConceptualSpace[{i}] missing perceptualSpace_ref")
            self.assertIs(cs.perceptualSpace_ref, ps,
                          f"ConceptualSpace[{i}].perceptualSpace_ref "
                          f"must point at the canonical PartSpace")
            self.assertTrue(
                hasattr(cs, 'terminalSymbolSpace_ref'),
                f"ConceptualSpace[{i}] missing "
                f"terminalSymbolSpace_ref")
            self.assertIs(
                cs.terminalSymbolSpace_ref, terminal_ss,
                f"ConceptualSpace[{i}].terminalSymbolSpace_ref must "
                f"point at the terminal WholeSpace "
                f"(wholeSpaces[-1])",
            )


    def test_explicit_definition_survives_reset_without_taxonomy_growth(self):
        m = _make_radix_model()
        cs, ps = m.conceptualSpaces[0], m.perceptualSpace
        store = ps.percept_store
        raw = b"taskg_unique"
        pid = store.insert(raw, init_vector=torch.rand(store.dim))
        for declared in (False, True):
            if declared:
                cs.interpret.declare_word([pid], cs.wholeSpace_ref.property_rows_for_bytes(raw),
                                          form=raw.decode())
            before = dict(_concept_alloc_of(cs).word_forms)
            for _ in range(8):
                ps._forward_input = dict(indices=torch.tensor([[pid]]), percept_store=store)
                cs._finish_percept_input()
            self.assertEqual(_concept_alloc_of(cs).word_forms, before)
            self.assertEqual(store.bytes_for(pid), raw)
            self.assertFalse(hasattr(cs, '_words_concept_id'))
            self.assertEqual(cs.interpret.word_for_form(raw) is not None, declared)

    def test_padding_has_no_identity(self):
        model = _make_radix_model()
        cs = model._concept_owner()
        model.perceptualSpace._forward_input = dict(indices=torch.tensor([[-1, -1]]))
        before = _concept_alloc_of(cs).next_id
        cs._finish_percept_input()
        self.assertEqual(_concept_alloc_of(cs).next_id, before)


if __name__ == "__main__":
    unittest.main()
