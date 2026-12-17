"""Regression: runtime-split ingestion via ``runEpoch(split="runtime")`` and
``store_truths`` must work end-to-end.

Two pre-existing bugs (each masked the next) blocked truth ingestion -- the
documented ``store_truths`` path
``with TheData.runtime_batch(texts): self.runEpoch(split="runtime")``:

  1. ``runEpoch``'s ``inference`` early-branch called ``runBatch`` WITHOUT a
     ``batch_override`` (the retired ARIR fast-path), so every
     ``runEpoch(split="runtime")`` raised "runBatch: no batch_override
     supplied". FIX: runtime shares the normal data-driven loop with the eval
     splits (training=False); ``data_loader`` maps ``runtime`` -> the
     ``train_input`` that ``runtime_batch`` stages.
  2. The former recorder mixed event-width and content-width tensors. The
     common sentence closing now writes the actual conceptual end state;
     provenance supplies trust without deciding its grammatical kind.


Run on CPU; MM_grammar is serial (sentenceProtocol ON), so store_truths
exercises the §6c prelude recording path that crashed.
"""

from __future__ import annotations

import pytest

import os
import sys
import unittest
import warnings

import torch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
_BIN = os.path.join(_PROJECT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)
_DATA = os.path.join(_PROJECT, "data")

_CACHE = []

#: The evidence the controlled reading gives each assertion.
_READ = .8


def _model():
    """Build the (serial, truth-layer-bearing) MM_grammar model once."""
    if not _CACHE:
        from util import init_config
        import Language
        import Models
        init_config(path=os.path.join(_DATA, "MM_grammar.xml"),
                    defaults_path=os.path.join(_DATA, "model.xml"))
        Language.TheGrammar._configured = False
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            from configuration_fixtures import order_allocation
            with order_allocation('MM_grammar.xml', (8, 0, 0)) as path:
                # The configured rows are the eight free ones and the seats
                # of order zero, one for each thought operation of the
                # grammar (PartsOfSpeech.order_reservations; ``measure``
                # joined them in 45bb79e3aa).
                import xml.etree.ElementTree as ET
                from PartsOfSpeech import order_reservations
                tree = ET.parse(path)
                grammar = Language.Grammar()
                grammar.load_from_grammar_file(tree.find('SymbolSpace/language/grammar').text)
                tree.find('ConceptualSpace/nVectors').text = str(order_reservations(grammar)[0] + 8)
                tree.write(path, encoding='unicode')
                m, _ = Models.BasicModel.from_config(path)
        Models.TheData.load("xor")
        # These provenance fixtures supply absolute ideas. Reading a bare form
        # alone no longer testifies to its object; witness all four explicitly.
        from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
        from reading_fixtures import supply_object
        _stage_fullgraph_tensor_peer(m, ["hello world loving there"])
        for word in sorted(m._concept_owner().interpret.objectless()):
            supply_object(m._concept_owner(), word)
        m._staged_in_sub = None  # Ingestion owns its subsequent lexical staging.
        # This tests ingestion and external provenance. Its untrained chooser
        # receives an explicit absolute reading; parsing quality is separate.
        from reading_fixtures import force_absolute_reading
        force_absolute_reading(m)
        # The fixture supplies the reading too: the look in source order and
        # the enqueue after each look (the loop forces none, item 1.4); no
        # untaught chooser under learned legality (item 1.2) decides them.
        from reading_fixtures import SourceOrder, take_binary_rules
        m._attention_supplied_reading = SourceOrder()
        take_binary_rules(m, pytest.MonkeyPatch(), operation='conjunction')
        # A source's trust weights the reader's evidence (c54730c54a), and
        # this untrained reader gives none. Supply a controlled reading for
        # each assertion, as test_ltm_consolidation does.
        from dataclasses import replace
        from reading_fixtures import wrap_ltm_method
        def identify(write, _target):
            def identified(clause, **kwargs):
                kwargs['evidence'] = (_READ, 0.)
                return write(replace(clause, evidence=(_READ, 0.)), **kwargs)
            return identified
        wrap_ltm_method(m.symbolSpace.ltm_store, 'write_clause', identify)
        _CACHE.append((m, Models))
    return _CACHE[0]


class TestRuntimeSplitIngestion(unittest.TestCase):
    def tearDown(self):
        # Independent ingestion cases must not inherit another case's covers.
        for model, _ in _CACHE:
            model.End()
            model.symbolSpace.soft_reset()
        _CACHE.clear()

    @pytest.mark.usefixtures('taught_models')
    @pytest.mark.usefixtures('eager_reading')
    def test_runepoch_runtime_split_no_raise(self):
        # Bug 1: this raised "runBatch: no batch_override supplied".
        m, Models = _model()
        with torch.no_grad(), Models.TheData.runtime_batch(
                ["hello world", "hello there"]):
            out = m.runEpoch(batchSize=2, split="runtime")
        self.assertIsInstance(out, tuple)

    @pytest.mark.usefixtures('taught_models')
    def test_data_loader_runtime_maps_to_train_input(self):
        # ``runtime`` has no ``runtime_input`` attr; it must map to the
        # ``train_input`` runtime_batch staged (was an AttributeError on
        # ``getattr(self, "runtime_input")`` once runtime reached data_loader).
        m, Models = _model()
        with Models.TheData.runtime_batch(["aa", "bb", "cc"]):
            loader = m.inputSpace.data.data_loader(
                split="runtime", num_streams=3)
            self.assertEqual(loader.dataset.num_streams, 3)

    @pytest.mark.usefixtures('taught_models')
    def test_store_truths_records_truths(self):
        # The supplied signed trust weights the reading's evidence pair.
        m, Models = _model()
        store = m.symbolSpace.ltm_store
        m.store_truths([{"content": "hello world", "trust": 0.9},
                        {"content": "loving there", "trust": 0.4}])
        rows = store.trust[:len(store)].ne(0).nonzero().flatten()
        self.assertEqual(rows.numel(), 2)
        torch.testing.assert_close(store.trust[rows], _READ * torch.tensor([.9, .4]))
        self.assertIn('trust', store.state_dict())

    @pytest.mark.usefixtures('taught_models')
    @pytest.mark.usefixtures('eager_reading')
    def test_store_truths_repeated_lists_append_immutable_claims(self):
        # Resubmission appends; previous claims keep their original trust.
        m, Models = _model()
        store = m.symbolSpace.ltm_store
        m.store_truths([{"content": "hello world", "trust": 0.8}])
        rows = store.trust[:len(store)].ne(0).nonzero().flatten()
        self.assertEqual(rows.numel(), 1)
        torch.testing.assert_close(store.trust[rows], _READ * torch.tensor([.8]))
        m.store_truths([{"content": "loving world", "trust": 0.6}])
        rows = store.trust[:len(store)].ne(0).nonzero().flatten()
        self.assertEqual(rows.numel(), 2)
        torch.testing.assert_close(store.trust[rows], _READ * torch.tensor([.8,.6]))


if __name__ == "__main__":
    unittest.main()
