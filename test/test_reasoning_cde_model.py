"""Normal thought model configuration, provisioning and public boundaries.

Chooser optimizer and actual credit are covered by test_unified_thought_controller.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bin'))

import unittest
import torch
import pytest
from fineweb_artifacts import fineweb_checkpoint, fineweb_trained_model

import Models
from Models import BaseModel
from reasoning import QuerySpec

_DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
_CONFIG = os.path.join(_DATA, 'MM_query_reasoning.xml')


class TestReasoningCDEModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Models.TheData.load('queries')
        cls.m, _ = BaseModel.from_config(_CONFIG)
        # Public-boundary and optimizer mechanisms use a supplied reading.
        # The separate provisioning learning assertion requires its checkpoint.
        from reading_fixtures import force_absolute_reading
        force_absolute_reading(cls.m)

    @pytest.fixture(autouse=True)
    def trained_provisioning(self, request):
        if request.node.name == 'test_truthset_provisions_source_rows':
            self.m = request.getfixturevalue('fineweb_trained_model')

    def test_gates_on(self):
        self.assertEqual(self.m.attention_budget, 16)
        self.assertEqual(self.m.selected_thought_policy_weight, 0.)
        self.assertFalse(hasattr(self.m, 'selected_thought_choosers'))
        self.assertFalse(hasattr(self.m, "_intervening_generator"))
        for cs in self.m.conceptualSpaces:
            self.assertFalse(hasattr(cs, 'intraSentenceLayer'))
            self.assertFalse(any('intra' in key for key in cs.state_dict()))

    @pytest.mark.phase("fineweb")
    @pytest.mark.requires_mental_age("what is cat ?")
    def test_truthset_provisions_source_rows(self):
        store = self.m.symbolSpace.ltm_store
        # This is a learning assertion, with no supplied relation annotation.
        written = self.m._ltm_ingest_truth_texts(store,
            ['socrates is a human', 'humans are mortal'], trusts=[.9, .9])
        # The ingress result associates each source with its native writes;
        # Part has no duplicate source-text or relation-kind column.
        assert len(written) == 2
        for group in written:
            rows = [store.row(store.location(reference)) for reference in group
                    if isinstance(store.location(reference), tuple)]
            assert rows
            assert all(abs(row['evidence'][0] - .9) < 1e-6 for row in rows)


    @pytest.mark.slow
    @pytest.mark.usefixtures("eager_reading")
    def test_training_step_uses_the_normal_policy_configuration(self):
        self.m.dispatch_per_row_reset([True])
        opt = self.m.getOptimizer(lr=0.01)
        self.m.runEpoch(optimizer=opt, batchSize=6, split='train',
                        max_batches=1)

    @pytest.mark.usefixtures('eager_reading')
    def test_answer_query_degrades_gracefully(self):
        # Every completed field can offer a thought after mode retirement.
        # A surface without open slots can decline or return a bounded episode.
        out = self.m.answer_query('hello there')
        self.assertTrue(out is None or isinstance(out, dict))
        if out is not None:
            self.assertLessEqual(out['work'], self.m.attention_budget)
            self.assertIn(out['posture'], ('TRUE', 'FALSE', 'BOTH', 'NEITHER', 'UNKNOWN'))
        out = self.m.answer_query('is socrates part of mortal?')
        self.assertTrue(out is None or isinstance(out, dict))

    def test_reason_about_returns_honest_posture(self):
        # Order-zero vectors now have a geometric part effect. They still
        # cannot manufacture taxonomy identities or a native proof path.
        cs = self.m.conceptualSpace
        width = cs.outputShape[-1]
        from reasoning import TruthGroundedReasoner, UNKNOWN
        from test_thought_model_fixture import force_requested_thought
        query = QuerySpec.from_surface('part', torch.ones(width), torch.ones(width))
        # Check identity at the graph boundary. The later thought episode
        # is free to retain its own conclusion.
        before = dict(cs._concept_allocator.concepts)
        proof = TruthGroundedReasoner(self.m).evaluate(query)
        self.assertEqual(proof['posture'], UNKNOWN)
        self.assertIn('unbound_concept_reference', proof['incomplete'])
        self.assertFalse(proof['path'])
        self.assertEqual(cs._concept_allocator.concepts, before)
        self.addCleanup(delattr, self.m, '_choose_selected_thought_action')
        force_requested_thought(self.m)
        result = self.m.reason_about(query)
        self.assertEqual(result.result.domain, 'conceptual-containment')
        self.assertEqual(result.support_true, 1.)
        self.assertFalse(result.result.evidence.get('path'))
        with self.assertRaises((ValueError, TypeError)):
            self.m.reason_about(QuerySpec.from_surface(
                'part', torch.ones(width - 1), torch.ones(width - 1)))


if __name__ == '__main__':
    unittest.main()
