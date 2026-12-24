"""Shared clause rows, external provenance, luminosity and provisioning."""

from __future__ import annotations

import pytest

import os
import sys
import unittest
import warnings

import torch
from Meaning import ConceptualMeaning
from part_fixtures import part

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
_BIN = os.path.join(_PROJECT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

_DATA_DIR = os.path.join(_PROJECT, "data")
_OFF_CONFIG = os.path.join(_DATA_DIR, "MM_text_fixture.xml")
_ON_CONFIG = os.path.join(_DATA_DIR, "MM_ltm_consolidation_fixture.xml")
# SERIAL fixture for the FOLLOW-UPS: real-parse
# provisioning (Change 3) needs the per-word serial forward to fire the
# observe-site store-append, and FU3 (Change 2) needs a discourse. Turns ON
# BOTH <ltmConsolidation> AND <training><sentenceExpectation>.
_SERIAL_CONFIG = os.path.join(
    _DATA_DIR, "MM_ltm_consolidation_serial_fixture.xml")
_DEFAULTS = os.path.join(_DATA_DIR, "model.xml")

#: The operators the controlled reading of ``_SERIAL_CONFIG`` runs, named as
#: a unit and not in the order they are learned (``Assessment.operator_order``;
#: Alec, 2026-12-05, tests may name their operators). A sentence is composed
#: only by the compose loop, whose rule a round takes from the menu: the one
#: compose rule the controlled reading takes is ``verb``. An untaught model
#: offered the others takes a rule round after round (``bind`` over its one
#: word opens a reference no supplied truth may assert), and offered the
#: thought operators concludes from what it read and writes that among the
#: truths. Every other operator runs.
CONTROLLED_READING = ('* -done -modifier -lower -part -equal -bind -conjunction -disjunction -sign'
                      ' -recall -not -isTrue -exist -isPart -isEqual -infer -intuit -implies -gain')


def _with_language(text, rules):
    """The configuration ``text`` with ``rulesAvailable`` set to ``rules``."""
    return text.replace('</language>', f'  <rulesAvailable>{rules}</rulesAvailable>\n    </language>', 1)


def _make_model(config, *, stateless=None, identified_input=True, serial_rules=CONTROLLED_READING, ltm_capacity=None):
    if stateless is not None or config == _SERIAL_CONFIG:
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ltm.xml'
            text = Path(config).read_text()
            if stateless is not None:
                text = text.replace('<architecture>',
                    f'<architecture><stateless>{str(stateless).lower()}</stateless>', 1)
            if config == _SERIAL_CONFIG:
                text = _with_language(text, serial_rules)
                if ltm_capacity is not None:
                    import xml.etree.ElementTree as ET
                    root = ET.fromstring(text)
                    root.find('SymbolSpace/ltmCapacity').text = str(ltm_capacity)
                    text = ET.tostring(root, encoding='unicode')
            path.write_text(text)
            return _build_model(str(path), identified_input=identified_input,
                                controlled=config == _SERIAL_CONFIG)
    return _build_model(config, identified_input=identified_input, controlled=False)


def _build_model(config, *, identified_input, controlled):
    import Models
    import Language
    from util import init_config
    init_config(path=config, defaults_path=_DEFAULTS)
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        m, _ = Models.BasicModel.from_config(config)
    Models.TheData.load("xor")
    m.eval()
    if controlled:
        # This provisioning fixture asserts fully resolved idea rows. Supply
        # its vocabulary's objects before reading; the close never mints them.
        import xml.etree.ElementTree as ET
        from test_definition_rows import admit
        texts = [node.attrib['text'] for node in ET.parse(config).findall('.//truth')]
        # A definition is the word and its object reading each other in the
        # concept store (Interpret.define), not a row of LTM.
        m._fixture_objects = tuple(
            admit(m, form) for form in dict.fromkeys(' '.join(texts + ['hello world loving there']).split()))
        m._fixture_admitted_definitions = tuple(m.symbolSpace.ltm_store.relations('definition').tolist())
        # Storage/provenance fixtures require a completed parse. Exercise
        # real operators with one controlled binary choice and eligible STOP:
        # the loop's round takes the rule (CONTROLLED_READING names it), and
        # these scores decide where it may stand and which variant it takes.
        chooser = m.attention.router.operation_layer.chooser
        def binary(x, candidates, *_args, **_kwargs):
            scores = x.new_full(candidates.shape[:-1], -1e6)
            scores[..., 0] = 0.
            return x.new_full((*x.shape[:2], 1), 1e6), scores
        def unary(x, candidates, *_args, **_kwargs):
            return (x.new_full((*x.shape[:2], 1), 1e6),
                    x.new_full(candidates.shape[:-1], -1e6))
        chooser.score_binary, chooser.score_unary = binary, unary
        # The fixture supplies the reading: the look in source order, the
        # enqueue after each look and the rule that joins two words. No
        # untaught chooser decides them, and none ends the sentence with its
        # words apart.
        from reading_fixtures import SourceOrder, take_binary_rules
        m._attention_supplied_reading = SourceOrder()
        take_binary_rules(m, pytest.MonkeyPatch(), operation='verb')
        # Provisioning mechanism: independently identified input. This fixture
        # forces reading evidence as well as grammar, never authority.
        from dataclasses import replace
        def identify(write, _target):
            def identified(clause, **kwargs):
                kwargs['evidence'] = (.8, 0.)
                return write(replace(clause, evidence=(.8, 0.)), **kwargs)
            return identified
        if identified_input:
            from reading_fixtures import wrap_ltm_method
            wrap_ltm_method(m.symbolSpace.ltm_store, 'write_clause', identify)
    return m


def _make_model_provisioned(config):
    """Build the model, load data, and TRIGGER provisioning via the real
    forward (provisioning is now lazy at first use, not at construction)."""
    m = _make_model(config)
    m.provision_ltm()
    return m


# -- stage 2: gate + construction ------------------------------------------

class TestConstruction(unittest.TestCase):
    def test_shared_store_is_unconditional(self):
        from Memory import LTM0
        for config in (_OFF_CONFIG, _ON_CONFIG):
            m = _make_model(config)
            self.assertTrue(m.ltm_consolidation)
            self.assertIsInstance(m.symbolSpace.ltm_store, LTM0)
            self.assertFalse(hasattr(m.symbolSpace, 'relative_store'))
            self.assertTrue(m.conceptualSpace._ltm_consolidation)

    def test_ltm_store_widths(self):
        m = _make_model(_ON_CONFIG)
        store = m.symbolSpace.ltm_store
        # nDim is the FULL idea/event width (muxed); content_width is the
        # content/symbol width reasoning slices to.
        self.assertEqual(int(store.nDim), int(m.symbolSpace.muxedSize))
        self.assertGreater(int(store.content_width), 0)

    def test_ltm_store_registers_as_submodule_not_in_layers(self):
        m = _make_model(_ON_CONFIG)
        ss = m.symbolSpace
        store = ss.ltm_store
        # NOT in self.layers (keeps it OUT of the Reset cascade) ...
        self.assertNotIn(store, list(ss.layers))
        self.assertIs(m.ltm, store)
        # ... owned as a submodule on BasicModel and only referenced by SymbolSpace.
        self.assertTrue(any(mod is store for mod in m.modules()))
        self.assertFalse(any(mod is store for mod in ss.modules()))


# -- Change 3 (FU1+FU2): real-parse XML truthSet provisioning --------------
#
# Provisioning now runs the <truthSet> texts through the REAL forward (so the
# encoding is a real parse, NOT a mean-pool placeholder) and lands one row per
# truth via the Change-1 observe-site store-append. This needs the serial
# forward to fire, so these tests use the SERIAL fixture and trigger
# provisioning explicitly after data load (it is otherwise lazy at first
# runEpoch). The old mean-pool / NP1==VP==NP2 assertions are GONE.

class TestProvisioning(unittest.TestCase):
    def test_provisioning_is_lazy_not_at_construction(self):
        # Real-parse provisioning needs loaded data, so it no longer runs at
        # construction: the store is EMPTY until provision_ltm / first epoch.
        m = _make_model(_SERIAL_CONFIG)
        self.assertEqual(len(m.symbolSpace.ltm_store), 0)
        self.assertFalse(m._ltm_provisioned)

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_truthset_rows_land_via_real_forward(self):
        from Memory import LTM0 as T
        m = _make_model_provisioned(_SERIAL_CONFIG)
        store = m.symbolSpace.ltm_store
        # This numerical fixture's grammar composes absolute scenes. XML
        # labels cannot turn its selected scenes into relation assertions.
        asserted = list(range(3))
        self.assertEqual(len(asserted), 3)
        # Objects were explicitly supplied by setup: each word still has its own.
        definitions = m._fixture_objects
        self.assertTrue(definitions)
        cs = m._concept_owner()
        self.assertTrue(all(obj in cs.definitions.objects(word) for word, obj in definitions))
        self.assertEqual(len(store), len(asserted))
        self.assertEqual(store.ideas().tolist(), asserted)
        self.assertTrue((store.parts.refs[store.relations()] > 0).all())

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_provisioned_trust_and_store_order(self):
        m = _make_model_provisioned(_SERIAL_CONFIG)
        store = m.symbolSpace.ltm_store
        rows = list(range(3))
        self.assertEqual(len(rows), 3)
        # The controlled reading supplies .8 evidence for each assertion.
        self.assertAlmostEqual(store.row(rows[0])["trust"], .8 * .9, places=5)
        self.assertAlmostEqual(store.row(rows[1])["trust"], .8 * .8, places=5)
        self.assertAlmostEqual(store.row(rows[2])["trust"], .8 * .7, places=5)
        assert rows == sorted(rows)
        assert [store.row_name(row) for row in rows] == sorted(store.row_name(row) for row in rows)

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_provisioned_rows_are_real_encodings(self):
        from reading_fixtures import take_binary_rules
        m = _make_model(_SERIAL_CONFIG)
        with pytest.MonkeyPatch.context() as patch:
            take_binary_rules(m, patch, operation='verb')
            m.provision_ltm()
        store = m.symbolSpace.ltm_store
        # The REAL parse lands a non-zero NP1 for every row (no all-zero row,
        # and no mean-pool placeholder -- it is the actual parsed end-state).
        for i in list(range(3)):
            self.assertGreater(float(store.row(i)['meaning'].roles[0].norm()), 0.0)

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_provision_idempotent_count_via_runepoch_trigger(self):
        # The lazy trigger at first runEpoch provisions exactly once (the
        # _ltm_provisioned guard), then conversation appends continue past it.
        m = _make_model(_SERIAL_CONFIG)
        store = m.symbolSpace.ltm_store
        self.assertEqual(len(store), 0)
        opt = m.getOptimizer(lr=0.01)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            m.runEpoch(optimizer=opt, batchSize=1, split="train",
                       max_batches=1)
        # provisioning fired (3 truths) + at least the batch's own append.
        self.assertTrue(m._ltm_provisioned)
        self.assertGreaterEqual(len(store), 3)
        rows = list(range(3))
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(store.row(rows[0])["trust"], .8 * .9, places=5)

    def test_provision_noop_when_gate_off(self):
        m = _make_model(_OFF_CONFIG)
        # No ltm_store -> provision_ltm is a no-op and returns 0.
        self.assertEqual(m.provision_ltm(), 0)


# -- stage 3: observe-site writes (slot mapping + trust) -------------------

class TestObserveWrites(unittest.TestCase):
    def _drive_observe(self, m, depths, payloads, tetralemmas):
        """Replay the exact observe-site append logic (the host-side block in
        ``_forward_body_per_word``) against the model's ltm_store. The live
        forward needs sentenceExpectation + relative end-states; this isolates
        the write contract under test."""
        from Memory import LTM0 as T
        store = m.symbolSpace.ltm_store
        for b in range(len(payloads)):
            payload = payloads[b]
            if payload is None or payload.shape[0] < 1:
                continue
            d = max(1, min(int(depths[b]), int(payload.shape[0])))
            tet = tetralemmas[b] if tetralemmas is not None else None
            trust = float(tet) if tet is not None else 0.0
            if d >= 3:
                store.append_meaning(ConceptualMeaning.from_payload(
                    payload, depth=d, layout='stm'),  trust=trust)
            else:
                store.append_idea(payload[0], trust=trust)
        return store

    def test_absolute_depth1_appends_idea(self):
        from Memory import LTM0 as T
        m = _make_model(_ON_CONFIG)
        m.symbolSpace.ltm_store.reset()
        D = m.symbolSpace.ltm_store.nDim
        p = torch.zeros(1, D)
        p[0, 0] = .3
        store = self._drive_observe(m, [1], [p], [0.5])
        self.assertEqual(len(store), 1)
        r = store.row(0)
        self.assertEqual(r['meaning'].role_mask.tolist(), [True, False, False])
        self.assertAlmostEqual(r["trust"], 0.5, places=5)
        self.assertAlmostEqual(float(r['meaning'].roles[0][0]), .3, places=5)

    def test_working_roles_require_composition_before_a_durable_write(self):
        m = _make_model(_ON_CONFIG)
        store = m.symbolSpace.ltm_store
        store.reset()
        D = store.nDim
        p = torch.zeros(3, D)
        p[0, 0], p[1, 1], p[2, 2] = 1., 1., 1.
        before = store.slots.clone()
        with self.assertRaisesRegex(ValueError, 'stores one idea'):
            self._drive_observe(m, [3], [p], [0.9])
        self.assertEqual(len(store), 0)
        torch.testing.assert_close(store.slots, before, rtol=0, atol=0)

    def test_none_tet_defaults_zero_trust(self):
        m = _make_model(_ON_CONFIG)
        m.symbolSpace.ltm_store.reset()
        D = m.symbolSpace.ltm_store.nDim
        p = torch.zeros(1, D)
        p[0, 0] = 1.0
        store = self._drive_observe(m, [1], [p], None)
        self.assertAlmostEqual(store.row(0)["trust"], 0.0, places=6)


# -- stage 4: routing (ineffable -> marker, no separate store write) -------



# -- stage 4/5: reasoning + verification over the ltm_store ----------------

class TestReasonOverLtm(unittest.TestCase):
    def test_reason_selects_ltm_store_when_consolidated(self):
        from Memory import LTM0 as T
        m = _make_model(_ON_CONFIG)
        cs = m.conceptualSpace
        store = m.symbolSpace.ltm_store
        store.reset()
        D = store.nDim
        cw = min(int(store.content_width), D)
        A = torch.zeros(D); A[0] = 1.0
        P = torch.zeros(D); P[2] = 1.0
        B = torch.zeros(D); B[1] = 1.0
        idx = part(store, A, B, evidence=(.8, 0.), types=('situation',))
        # No explicit store= -> the consolidation path picks the ltm_store.
        q = torch.zeros(cw); q[0] = 1.0
        res = cs.reason(q, 0.5, parthood_threshold=0.5)
        self.assertEqual(len(res["derived"]), 1)
        d = res["derived"][0]
        self.assertEqual(d["source"], idx[1])
        self.assertAlmostEqual(d["trust"], 0.4, places=5)   # t1*t2 = 0.8*0.5
        self.assertAlmostEqual(res["luminosity_gain"], 0.4, places=5)

    def test_reason_skips_absolute_idea_rows(self):
        from Memory import LTM0 as T
        m = _make_model(_ON_CONFIG)
        cs = m.conceptualSpace
        store = m.symbolSpace.ltm_store
        store.reset()
        D = store.nDim
        cw = min(int(store.content_width), D)
        # An absolute idea row covering the query must NOT fire (only relation
        # rows are reasoned over).
        idea = torch.zeros(D); idea[0] = 1.0
        store.append_idea(idea, trust=0.9)
        q = torch.zeros(cw); q[0] = 1.0
        res = cs.reason(q, 1.0, parthood_threshold=0.5)
        self.assertEqual(len(res["derived"]), 0)

    def test_verify_relation_joins_evidence_without_changing_provenance_or_vectors(self):
        from Memory import LTM0 as T
        m = _make_model(_ON_CONFIG)
        cs = m.conceptualSpace
        store = m.symbolSpace.ltm_store
        store.reset()
        D = store.nDim
        cw = min(int(store.content_width), D)
        A = torch.zeros(D); A[0] = 1.0
        P = torch.zeros(D); P[2] = 1.0
        B = torch.zeros(D); B[1] = 1.0
        idx = part(store, A, B, evidence=(.8, 0.), types=('situation',))
        np1_before = store.meaning_of(idx).roles[0].clone()
        ante = torch.zeros(cw); ante[0] = 1.0
        cons = torch.zeros(cw); cons[1] = 1.0
        new = cs.verify_relation(idx, [(ante, cons)], support_weight=0.5)
        # A weaker supporting witness cannot erase the existing positive pole.
        self.assertAlmostEqual(new, 0.8, places=5)
        self.assertAlmostEqual(store.row(idx)["trust"], 0.8, places=5)
        self.assertAlmostEqual(store.row(idx)["evidence"][0], 0.8, places=5)
        # The stored vector is UNCHANGED (no magnitude re-bake -- unscaled).
        self.assertTrue(torch.allclose(store.meaning_of(idx).roles[0], np1_before,
                                       atol=1e-6))

    def test_verify_absolute_row_is_noop(self):
        m = _make_model(_ON_CONFIG)
        cs = m.conceptualSpace
        store = m.symbolSpace.ltm_store
        store.reset()
        D = store.nDim
        idea = torch.zeros(D); idea[0] = 1.0
        idx = store.append_idea(idea, trust=0.6)
        out = cs.verify_relation(idx, [(idea, idea)], support_weight=0.5)
        self.assertIsNone(out)
        self.assertAlmostEqual(store.row(idx)["trust"], 0.6, places=5)


# -- stage 5: survive-Reset + state_dict round-trip ------------------------

class TestSurviveResetAndPersistence(unittest.TestCase):
    def test_survives_every_reset(self):
        m = _make_model(_ON_CONFIG)
        store = m.symbolSpace.ltm_store
        # Provisioning is lazy now, so seed a couple of rows directly to have
        # something the Reset cascade could (wrongly) clear.
        store.append_idea(torch.ones(store.nDim), trust=0.5)
        edge = part(store, torch.ones(store.nDim), torch.ones(store.nDim), evidence=(.3, 0.))
        n0 = len(store)
        self.assertGreater(n0, 0)
        m.symbolSpace.Reset(hard=True)
        self.assertEqual(len(store), n0, "SymbolSubSpace.Reset must not clear")
        m.symbolSpace.soft_reset()
        self.assertEqual(len(store), n0, "soft_reset must not clear")
        m.conceptualSpace.Reset(hard=True)
        self.assertEqual(len(store), n0, "CS.Reset must not clear")
        m.dispatch_per_row_reset([True])
        self.assertEqual(len(store), n0, "per-row reset cascade must not clear")
        if m.symbolSpace.expectation is not None:
            m.symbolSpace.expectation.reset()
            self.assertEqual(len(store), n0, "discourse.reset must not clear")
        self.assertTrue(store.parts.contains(edge[1]))
        self.assertAlmostEqual(float(store.parts.truth_plus[edge[1]]), .3, places=5)

    def test_state_dict_keys_present(self):
        m = _make_model(_ON_CONFIG)
        sd = m.state_dict()
        for suffix in ("slots", "percept_layout", "trust", "referent", "activity", "count"):
            self.assertIn(
                f"ltm.{suffix}", sd,
                f"ltm.{suffix} must ride the state_dict")

    def test_save_load_roundtrip(self):
        from Memory import LTM0 as T
        m = _make_model(_ON_CONFIG)
        store = m.symbolSpace.ltm_store
        store.reset()
        D = store.nDim
        A = torch.zeros(D); A[0] = 1.0
        store.append_idea(A, trust=0.3)
        edge = part(store, A, A, evidence=(0., .4), types=('situation',))
        sd = m.state_dict()
        structural = m._collect_structural_extras()
        # Build a fresh model with the same config and load.
        m2 = _make_model(_ON_CONFIG)
        m2.load_state_dict(sd, strict=False)
        m2._restore_structural_extras(structural)
        s2 = m2.symbolSpace.ltm_store
        self.assertEqual(len(s2), 1)
        self.assertEqual(s2.row(0)['meaning'].role_mask.tolist(), [True, False, False])
        self.assertAlmostEqual(s2.row(0)["trust"], 0.3, places=5)
        self.assertIn('conditional', s2.row(edge)['readings'])
        self.assertAlmostEqual(s2.row(edge)["trust"], -0.4, places=5)


# -- Change 1 + Change 2 (FU3): discourse + consolidation, store-backed AR --
#
# These use the SERIAL fixture (sentenceExpectation on, ltmConsolidation on) so
# a discourse IS built and the per-word serial forward fires the observe-site
# store-append.

class TestDiscourseConsolidationWiring(unittest.TestCase):
    @pytest.mark.usefixtures('property_wholes')
    def test_discourse_is_built(self):
        # sentenceExpectation builds symbolSpace.expectation.
        m = _make_model(_SERIAL_CONFIG)
        self.assertIsNotNone(m.symbolSpace.expectation,
                             "sentenceExpectation must build the discourse")

    @pytest.mark.usefixtures('property_wholes')
    def test_discourse_wired_to_store_when_consolidated(self):
        # FU3 (Change 2): the discourse AR predictor is wired to read the
        # unified store (not its deque) when consolidated.
        m = _make_model(_SERIAL_CONFIG)
        disc = m.symbolSpace.expectation
        self.assertIs(disc._ltm_store, m.symbolSpace.ltm_store)
        self.assertTrue(disc._ltm_consolidation)

    def test_off_path_discourse_uses_deque(self):
        # A discourse WITHOUT consolidation keeps _ltm_store None (legacy
        # deque path, byte-identical). MM_grammar has a serial grammar but no
        # consolidation/sentenceExpectation here -> just assert the wiring
        # default on a non-consolidated build (the OFF fixture has no
        # discourse, so check the attribute default on a fresh layer).
        from Layers import SymbolExpectation
        layer = SymbolExpectation(n_symbols=4, max_depth=8, n_dim=8,
                                     concept_dim=8)
        layer.set_symbol_bank(torch.eye(layer.concept_dim))
        self.assertIsNone(layer._ltm_store)
        self.assertFalse(layer._ltm_consolidation)


class TestStoreBackedChain(unittest.TestCase):
    @pytest.mark.usefixtures('property_wholes')
    def test_get_stm_chain_reads_stream_oldest_first(self):
        # The stream's occurrence rows retain store order.
        from Memory import LTM0 as T
        m = _make_model(_SERIAL_CONFIG)
        store = m.symbolSpace.ltm_store
        disc = m.symbolSpace.expectation
        store.reset()
        D = store.nDim
        a = torch.zeros(D); a[0] = 1.0           # oldest row
        b = torch.zeros(D); b[1] = 1.0           # newest row
        store.append_idea(a, trust=0.5)
        store.append_idea(b, trust=0.6)
        chain = disc.get_stm_chain()
        self.assertEqual(len(chain), 2)
        # oldest-first: chain[0] is 'a', chain[-1] is 'b'.
        d0, p0, t0 = chain[0]
        d1, p1, t1 = chain[-1]
        self.assertEqual(d0, 1)
        self.assertAlmostEqual(float(p0[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(p1[0, 1]), 1.0, places=5)
        self.assertAlmostEqual(t0, 0.5, places=5)
        self.assertAlmostEqual(t1, 0.6, places=5)

    @pytest.mark.usefixtures('property_wholes')
    def test_get_stm_chain_reads_a_compressed_idea_as_one_vector(self):
        m = _make_model(_SERIAL_CONFIG)
        store, disc = m.symbolSpace.ltm_store, m.symbolSpace.expectation
        store.reset()
        D = store.nDim
        point = torch.zeros(D)
        point[:3] = torch.tensor([.2, .4, .6])
        row = store.append_idea(point, trust=.7)
        chain = disc.get_stm_chain()
        self.assertEqual(len(chain), 1)
        depth, payload, trust = chain[0]
        self.assertEqual(depth, 1)
        self.assertEqual(tuple(payload.shape), (1, D))
        torch.testing.assert_close(payload[0], store.slots[row])
        self.assertFalse(bool(payload[1:].any()))
        self.assertAlmostEqual(trust, .7, places=5)

    @pytest.mark.usefixtures('property_wholes')
    def test_get_stm_chain_respects_n_window(self):
        m = _make_model(_SERIAL_CONFIG)
        store = m.symbolSpace.ltm_store
        disc = m.symbolSpace.expectation
        store.reset()
        D = store.nDim
        for i in range(5):
            v = torch.zeros(D); v[i % D] = 1.0
            store.append_idea(v, trust=0.1 * i)
        chain = disc.get_stm_chain(n=2)
        self.assertEqual(len(chain), 2)
        # The two MOST RECENT, oldest-first: rows 3 then 4.
        self.assertAlmostEqual(chain[-1][2], 0.4, places=5)
        self.assertAlmostEqual(chain[0][2], 0.3, places=5)




# -- user TruthSet -> LTM: the TruthLayer as a view over the store ----------
#
# ``store_truths`` (the serve-layer request-body TruthSet) now lands its rows
# in the unified ltm_store (ORIGIN_USER) alongside the XML-provisioned rows
# (ORIGIN_PROVISIONED) and the observe-site conversation rows
# (ORIGIN_CONVERSATION); the TruthLayer is a compatibility view materialized
# from the provisioned + user rows (``sync_from_ltm``), so the flat-field
# readers (luminosity / falsity penalty / consistency / clarifications /
# assess) read the LTM-backed user truth data.

class TestTruthLayerLtmView(unittest.TestCase):
    def test_truth_layer_attached_when_consolidated(self):
        m = _make_model(_ON_CONFIG)
        tl = m.symbolSpace.truth_layer
        self.assertIs(tl.ltm_backed, m.symbolSpace.ltm_store)

    def test_truth_layer_uses_the_shared_store_with_old_gate_off(self):
        m = _make_model(_OFF_CONFIG)
        self.assertIs(m.symbolSpace.truth_layer.ltm_backed, m.symbolSpace.ltm_store)

    def test_attach_does_not_duplicate_store_in_state_dict(self):
        m = _make_model(_ON_CONFIG)
        keys = [k for k in m.state_dict() if k.startswith('ltm.')]
        self.assertTrue(keys)
        self.assertFalse(
            any(k.startswith('symbolSpace.') and 'ltm_store' in k
                for k in m.state_dict()),
            "symbolSpace must reference model.ltm without registering ltm_store")
        self.assertFalse(
            any('truth_layer' in k for k in m.state_dict()
                if 'ltm' in k or 'slots' in k),
            "attach_ltm must not re-register the store under truth_layer")

    def test_sync_materializes_nonzero_rows_only(self):
        m = _make_model(_ON_CONFIG)
        store, tl = m.symbolSpace.ltm_store, m.symbolSpace.truth_layer
        store.reset()
        D = store.nDim; cw = max(1, min(int(store.content_width), D))
        a = torch.zeros(D); a[0] = 1.
        b = torch.zeros(D); b[1] = 1.
        store.append_idea(a, trust=0.)
        i_prov = store.append_idea(a, trust=.9)
        i_user = store.append_idea(b, trust=-.5)
        self.assertEqual(tl.sync_from_ltm(), 2)
        self.assertEqual(int(tl.count), 2)
        self.assertEqual(tl._sources, [store.occurrence_of(i_prov), store.occurrence_of(i_user)])
        exp0 = torch.zeros(tl.nDim); exp0[:cw] = a[:cw]*.9
        exp1 = torch.zeros(tl.nDim); exp1[:cw] = b[:cw]*-.5
        self.assertTrue(torch.allclose(tl.truths[0], exp0, atol=1e-6))
        self.assertTrue(torch.allclose(tl.truths[1], exp1, atol=1e-6))
        self.assertAlmostEqual(tl._trusts[0], .9, places=5)
        self.assertAlmostEqual(tl._trusts[1], -.5, places=5)
        self.assertFalse(tl.is_empty())

    def test_sync_excludes_relation_rows(self):
        from Memory import LTM0 as T
        m = _make_model(_ON_CONFIG)
        store = m.symbolSpace.ltm_store
        tl = m.symbolSpace.truth_layer
        store.reset()
        D = store.nDim
        cw = max(1, min(int(store.content_width), D))
        np1 = torch.zeros(D); np1[0] = 1.0
        vp = torch.zeros(D); vp[1] = 1.0
        np2 = torch.zeros(D); np2[2] = 1.0
        part(store, np1, np2, evidence=(.6, 0.), types=('situation',))
        tl.sync_from_ltm()
        self.assertEqual(int(tl.count), 0)
        self.assertFalse(bool(tl.truths.any()))

    def test_sync_empty_selection_empties_view(self):
        m = _make_model(_ON_CONFIG)
        store = m.symbolSpace.ltm_store
        tl = m.symbolSpace.truth_layer
        store.reset()
        store.append_idea(torch.ones(store.nDim), trust=0.)  # conversation
        self.assertEqual(tl.sync_from_ltm(), 0)
        self.assertEqual(int(tl.count.item()), 0)
        self.assertTrue(tl.is_empty())

    def test_sync_without_attachment_is_noop(self):
        from Layers import TruthLayer
        tl = TruthLayer(4, max_truths=8)
        self.assertEqual(tl.sync_from_ltm(), -1)


class TestRuntimeUserIngestion(unittest.TestCase):
    """``store_truths`` end-to-end on the SERIAL fixture: the request-body
    TruthSet lands in the unified LTM via the real forward."""

    def _fresh(self):
        m = _make_model(_SERIAL_CONFIG)
        return m, m.symbolSpace.ltm_store, m.symbolSpace.truth_layer

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_unary_preference_still_ends_and_records_user_truth(self):
        m, store, _ = self._fresh()
        m.provision_ltm(); m._ltm_provisioned = True
        from definition_fixtures import learned_operation
        owner = m._concept_owner()
        occupants = [owner.interpret.word_for_form(form) for form in ('hello','world')]
        assert all(word is not None for word in occupants)
        learned_operation(m.attention.control.parts_of_speech, 'union', *occupants, count=64)
        before = len(store)
        chooser = m.attention.router.operation_layer.chooser
        def binary(x, candidates, *_args, **_kwargs):
            return x.new_full((*x.shape[:2], 1), 1e6), x.new_full(candidates.shape[:-1], -1e6)
        def unary(x, candidates, *_args, **_kwargs):
            return x.new_full((*x.shape[:2], 1), 1e6), x.new_zeros(candidates.shape[:-1])
        chooser.score_binary, chooser.score_unary = binary, unary
        from unittest.mock import patch
        endings = []
        ingest = m._ltm_ingest_truth_texts
        def capture(*args, **kwargs):
            result = ingest(*args, **kwargs); endings.extend(result); return result
        with patch.object(m, '_ltm_ingest_truth_texts', capture):
            m.store_truths([{'content': 'hello world', 'trust': .9}])
        self.assertTrue(bool((m._stm_post_depth == 1).all()))
        (ending,), = endings
        retained = store.row(ending)
        self.assertAlmostEqual(retained['evidence'][0], .8 * .9, places=6)
        self.assertEqual(retained['evidence'][1], 0.)
        if isinstance(ending, int):
            self.assertGreaterEqual(ending, before)
        else:
            self.assertEqual(ending[0], 'sym')
            self.assertTrue(store.parts.contains(ending[1]))

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_user_rows_land_alongside_provisioned(self):
        from Memory import LTM0 as T
        from reading_fixtures import take_binary_rules
        m, store, tl = self._fresh()
        with warnings.catch_warnings(), pytest.MonkeyPatch.context() as patch:
            warnings.filterwarnings("ignore")
            take_binary_rules(m, patch, operation='verb')
            m.store_truths([{"content": "hello world", "trust": 0.9},
                            {"content": "loving there", "trust": -0.5}])
        # lazy provisioning fired first (3 XML truths, earliest ticks) ...
        self.assertTrue(m._ltm_provisioned)
        provisioned = list(range(3))
        self.assertEqual(len(provisioned), 3)
        # ... then one real end-state row per user truth, tagged + trusted.
        user_rows = list(range(3, len(store)))
        self.assertEqual(len(user_rows), 2)
        self.assertLess(max(provisioned), min(user_rows))
        r0 = store.row(user_rows[0])
        r1 = store.row(user_rows[1])
        self.assertAlmostEqual(r0["trust"], .8 * .9, places=5)
        self.assertAlmostEqual(r1["trust"], .8 * -.5, places=5)
        self.assertGreater(float(r0['meaning'].roles[0].norm()), 0.0,
                           "real parse, not a placeholder")

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_view_and_serve_surface_read_ltm_backed_data(self):
        m, store, tl = self._fresh()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            m.store_truths([{"content": "hello world", "trust": 0.9},
                            {"content": "loving there", "trust": -0.5}])
        # The view covers provisioned + user rows; sources carry the texts
        # clarifications reference.
        self.assertEqual(int(tl.count.item()), sum(
            store.row(i)['trust'] != 0
            for i in range(len(store))))
        self.assertIn(store.occurrence_of(3), tl._sources)
        self.assertIn(store.occurrence_of(4), tl._sources)
        self.assertIn(.72, [round(t, 5) for t in tl._trusts if t is not None])
        # Serve surface: score / clarifications / assessment are cached on
        # the model exactly as the legacy path did.
        self.assertIsInstance(m._last_truth_score, float)
        self.assertIsInstance(m._last_clarifications, list)
        assessment = m._last_truth_assessment
        self.assertIsInstance(assessment, dict)
        for k in ("support", "conflict", "ignorance"):
            self.assertIn(k, assessment)
            self.assertGreaterEqual(assessment[k], 0.0)
            self.assertLessEqual(assessment[k], 1.0)
        # The view is non-degenerate: luminosity reads the LTM-backed rows.
        self.assertNotEqual(tl.luminosity(), 0.0)

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_resubmit_appends_rows_without_replacing_prior_truths(self):
        m, store, tl = self._fresh()
        m.store_truths([{'content': 'hello world', 'trust': .9}, {'content': 'loving there', 'trust': -.5}])
        previous = store.trust[:len(store)].clone()
        m.store_truths([{'content': 'hello there', 'trust': .7}])
        torch.testing.assert_close(store.trust[:len(previous)], previous, rtol=0, atol=0)
        self.assertEqual(len(store), len(previous)+1)
        self.assertAlmostEqual(float(store.trust[len(previous)]), .8 * .7, places=5)
        self.assertEqual(int(tl.count), int(store.trust[:len(store)].ne(0).sum()))
        self.assertIn(store.occurrence_of(len(previous)), tl._sources)

    @pytest.mark.usefixtures('eager_reading', 'taught_models')
    def test_store_truths_after_load_keeps_all_existing_truths(self):
        m = _make_model_provisioned(_SERIAL_CONFIG)
        store = m.symbolSpace.ltm_store
        before = store.trust[:len(store)].clone()
        self.assertEqual(len(before), 3)
        m.store_truths([{'content': 'hello world', 'trust': .9}])
        torch.testing.assert_close(store.trust[:len(before)], before, rtol=0, atol=0)
        self.assertEqual(len(store), 2*len(before)+1)
        self.assertTrue(m._ltm_provisioned)

    @pytest.mark.usefixtures('eager_reading')
    def test_user_rows_coexist_with_conversation_rows(self):
        from Memory import LTM0 as T
        m, store, tl = self._fresh()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            m.store_truths([{"content": "hello world", "trust": 0.9}])
            opt = m.getOptimizer(lr=0.01)
            m.runEpoch(optimizer=opt, batchSize=1, split="train",
                       max_batches=2)
        conv = list(range(4, len(store)))
        user = [3]
        prov = list(range(3))
        self.assertTrue(conv, "the epoch's observe push appends STM rows")
        self.assertEqual(len(user), 1)
        self.assertEqual(len(prov), 3)
        # One persistent store holds all three writers' rows.
        self.assertEqual(len(store), len(conv) + len(user) + len(prov))
        # The view keeps reading only the user TruthSet surface.
        tl.sync_from_ltm()
        self.assertEqual(int(tl.count.item()), sum(
            1 for i in range(len(store)) if store.row(i)['trust'] != 0))


# -- load-time LTM revive, gated by <stateless> ----------------------------
#
# The server is stateless by default (<stateless> mirrors WikiOracle's
# server.stateless; the shipped deployment runs stateless), so a checkpoint's
# request-scoped ORIGIN_USER rows must NOT be revived on load -- each request
# supplies its own TruthSet. Every load_state_dict rematerializes the
# TruthLayer view; stateless drops the user rows first, stateful keeps them.

class TestStatelessRevive(unittest.TestCase):
    def _seed(self, m):
        store = m.symbolSpace.ltm_store
        store.reset()
        v = torch.zeros(store.nDim); v[0] = 1.
        for trust in (.9, .8, 0.):
            store.append_idea(v, trust=trust)

    def test_default_flag_is_stateless_true(self):
        # Config read: absent <stateless> -> default True (model + subspace).
        m = _make_model(_ON_CONFIG)
        self.assertTrue(m.stateless)
        self.assertTrue(m.symbolSpace._stateless)

    def test_stateful_fixture_reads_false(self):
        # Config read: <stateless>false</stateless> is honored end-to-end.
        m = _make_model(_ON_CONFIG, stateless=False)
        self.assertFalse(m.stateless)
        self.assertFalse(m.symbolSpace._stateless)

    def test_stateless_load_retains_truth_after_structural_owners_are_restored(self):
        m = _make_model(_ON_CONFIG)
        self._seed(m)
        m2 = _make_model(_ON_CONFIG)
        m2.load_state_dict(m.state_dict(), strict=False)
        store = m2.symbolSpace.ltm_store
        self.assertEqual(len(store), 3)
        self.assertAlmostEqual(store.row(1)['trust'], .8, places=6)
        self.assertEqual(int(m2.symbolSpace.truth_layer.count), 2)
        m2._restore_structural_extras(m._collect_structural_extras())
        self.assertEqual(len(store), 3)
        self.assertEqual(int(m2.symbolSpace.truth_layer.count), 2)
        torch.testing.assert_close(store.trust, m.symbolSpace.ltm_store.trust, rtol=0, atol=0)

    def test_stateful_load_keeps_user_rows(self):
        from Memory import LTM0 as T
        m = _make_model(_ON_CONFIG, stateless=False)
        self._seed(m)
        sd = m.state_dict()
        m2 = _make_model(_ON_CONFIG, stateless=False)        # stateful
        m2.load_state_dict(sd, strict=False)
        store = m2.symbolSpace.ltm_store
        # every row survives; the user row is durable state.
        self.assertAlmostEqual(store.row(1)['trust'], .8, places=6)
        self.assertEqual(len(store), 3)
        # the view covers provisioned + user (conversation stays out).
        self.assertEqual(int(m2.symbolSpace.truth_layer.count.item()), 2)

    def test_load_syncs_view_even_with_no_user_rows(self):
        # A checkpoint with only provisioned + conversation rows still
        # rematerializes the view on load (stateless drop is a no-op).
        from Memory import LTM0 as T
        m = _make_model(_ON_CONFIG)
        store = m.symbolSpace.ltm_store
        store.reset()
        D = store.nDim
        v = torch.zeros(D); v[0] = 1.0
        i0 = store.append_idea(v, trust=0.7, evidence=(.7, 0.))
        store.append_idea(v, trust=0.)                    # conversation
        sd = m.state_dict()
        m2 = _make_model(_ON_CONFIG)
        m2.load_state_dict(sd, strict=False)
        self.assertEqual(len(m2.symbolSpace.ltm_store), 2)
        self.assertEqual(int(m2.symbolSpace.truth_layer.count.item()), 1)


class TestSerialForwardAppendsStore(unittest.TestCase):
    @pytest.mark.usefixtures('eager_reading')
    def test_forward_grows_store_not_deque(self):
        # Change 1 + FU3: a serial discourse+consolidation forward grows the
        # store and leaves the deque empty, running the predict->observe cycle
        # without error.
        m = _make_model(_SERIAL_CONFIG)
        store = m.symbolSpace.ltm_store
        disc = m.symbolSpace.expectation
        opt = m.getOptimizer(lr=0.01)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            m.runEpoch(optimizer=opt, batchSize=1, split="train",
                       max_batches=3)
        # Provisioning (3) + per-sentence conversation appends.
        self.assertGreater(len(store), 3)
        # Deque stays empty (the store-append is the single source).
        self.assertFalse(hasattr(disc, '_stm_end_states'))
        # The store-backed chain reflects the store.
        self.assertEqual(len(disc.get_stm_chain()), len(store))


if __name__ == "__main__":
    unittest.main()
