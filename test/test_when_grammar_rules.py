"""PREPOSITION grammar rules + signal-router binding (Phase 1, Tasks 1.3 / 1.4).

doc/plans/2026-06-03-contextual-bind-preposition-when.md "Operation 1:
PREPOSITION". The op fires automatically once it is (a) in
``GRAMMAR_LAYER_CLASSES``, (b) constructible with ``cls()``, and (c)
named by a ``<rule>`` in ``data/complete.grammar``.
These tests assert the grammar carries the role-only rule and that the
production wiring path (``SymbolSubSpace._resolve_rule_layer``) resolves it
to a ``PrepositionLayer``. Hard rule: no global POS inventory.
"""

import math, os, sys, unittest
from pathlib import Path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

from Language import PrepositionLayer


def _load_complete():
    """Load the broad role-only grammar via the standard path."""
    from Language import Grammar
    g = Grammar()
    g.load_from_grammar_file("complete.grammar")
    return g


def _load_preposition():
    """A grammar declaring the ``preposition`` rules that commit 28e060c45e
    retired from ``complete.grammar``; the lines are the retired ones verbatim."""
    from Language import Grammar
    from chunk_fixtures import RETIRED_COMPOSE
    g = Grammar()
    g.configure({'compose': {'rule': [RETIRED_COMPOSE['preposition']]},
                 'generate': {'rule': ['preposition_argin1, preposition_argin2 = '
                                       'preposition.reverse(preposition_argout1)']}})
    return g


class TestPrepositionGrammarRules(unittest.TestCase):
    def test_preposition_rule_present(self):
        """A grammar that declares ``preposition`` carries it as a compose
        rule; the broad grammar retired it (28e060c45e)."""
        names = {r.method_name for r in _load_complete().rules_upward if r.method_name}
        self.assertNotIn("preposition", names)
        g = _load_preposition()
        names = {r.method_name for r in g.rules_upward if r.method_name}
        self.assertIn("preposition", names)

    def test_preposition_forward_reverse_pairing(self):
        """``preposition`` has both a compose (upward) and a generate
        (downward) rule on the collapsed I/O roles."""
        g = _load_preposition()
        up = [r for r in g.rules_upward if r.method_name == "preposition"]
        dn = [r for r in g.rules_downward if r.method_name == "preposition"]
        self.assertTrue(up, "no forward preposition rule")
        self.assertTrue(dn, "no reverse preposition rule")
        self.assertEqual(up[0].lhs, "preposition_argout1")
        self.assertEqual(up[0].rhs_symbols,
                         ("preposition_argin1", "preposition_argin2"))


class TestBindGrammarRules(unittest.TestCase):
    """Binding has one binary compose face, a unary thought face and no inverse."""

    def test_bind_rule_present(self):
        g = _load_complete()
        names = {r.semantic_id for r in g.thought_operations}
        self.assertIn("bind", names)

    def test_bind_has_one_forward_chart_rule_and_no_inverse(self):
        g = _load_complete()
        up = [r for r in g.rules_upward if r.method_name == "bind" and '.forward(' in r.canonical]
        dn = [r for r in g.rules_downward if r.method_name == "bind"]
        self.assertEqual(len(up), 1)
        self.assertEqual(up[0].arity, 2)
        self.assertEqual(up[0].head_role, 1)
        self.assertFalse(dn)
        op = next(op for op in g.thought_operations if op.semantic_id == 'bind')
        self.assertEqual(op.operand_roles, ('argin1',))
        self.assertEqual(op.result_role, 'argout1')
        # The unary thought face is not a composing binary signature.
        self.assertEqual(op.forward_rule_ids, ())
        self.assertEqual(len(op.forms), 1)
        self.assertEqual((op.forms[0].structural_id, op.forms[0].operand_roles,
                          op.forms[0].result_role), ('bind', ('argin1',), 'argout1'))
        self.assertFalse(op.reverse_rule_ids)


class TestPrepositionSignalRouterBinding(unittest.TestCase):
    """Task 1.4: the auto-wiring contract -- ``_wire_signal_router_grammar
    _ops`` resolves the ``preposition`` rule to a ``PrepositionLayer`` via
    ``SymbolSubSpace._resolve_rule_layer(space_role, name)``.

    Verification path: we call the REAL production method
    ``SymbolSubSpace._resolve_rule_layer('CS', 'preposition')``. That method
    only reads ``self._host_layer_registry`` before falling through to
    ``GRAMMAR_LAYER_CLASSES['preposition']()`` (the ``cls()`` call), so we
    build a bare SymbolSubSpace via ``__new__`` with an empty host registry
    rather than the heavy 3-space constructor. This exercises the genuine
    lookup-order -> ``cls()`` path the wiring uses; preposition is not
    pre-registered in any host registry, so it resolves through the
    fresh-instance branch exactly as a parameter-free op should.
    """

    def test_resolve_rule_layer_yields_preposition_layer(self):
        from Language import SymbolSubSpace
        ss = SymbolSubSpace.__new__(SymbolSubSpace)   # bypass the multi-space ctor
        torch.nn.Module.__init__(ss)
        ss.muxedSize = 8
        ss._host_layer_registry = {}              # the only attr the method reads
        layer = ss._resolve_rule_layer('CS', 'preposition')
        self.assertIsInstance(layer, PrepositionLayer)
        self.assertEqual(layer.space_role, 'CS')

    def test_auto_wiring_contract_holds(self):
        """Guard the three conditions that make the op fire automatically:
        registered class, ``cls()`` constructibility, CS-space_role."""
        from Language import GRAMMAR_LAYER_CLASSES
        self.assertIs(GRAMMAR_LAYER_CLASSES['preposition'], PrepositionLayer)
        inst = PrepositionLayer()             # the cls() call _resolve_rule_layer makes
        self.assertEqual(inst.space_role, 'CS')


class TestMentalModelWhenEnabled(unittest.TestCase):
    """Located events use the one global four-channel time ladder.

    Content-only layouts retain zero band width while referring to the same
    encoder. Input and perceptual events must still carry the complete band.
    """

    def test_when_enabled_at_width_four_with_start_ladder(self):
        import os, warnings
        import Models, Language
        from util import init_config
        data = str(Path(__file__).resolve().parent.parent / "data")
        path = os.path.join(data, "MentalModel.xml")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            init_config(path=path, defaults_path=os.path.join(data, "model.xml"))
            Language.TheGrammar._configured = False
            model, _cfg = Models.BasicModel.from_config(path)
            model.eval()
        carriers = [(n, m) for n, m in model.named_modules()
                    if getattr(m, "whenEncoding", None) is not None
                    and hasattr(m, "nWhen")]
        self.assertTrue(carriers, "no whenEncoding carriers found in MentalModel")
        enabled = []
        for name, mod in carriers:
            we = mod.whenEncoding
            # The model clock uses a tensor-backed subclass of the same ladder.
            from Spaces import DocumentWhenEncoding
            from RowTime import encoder
            self.assertIsInstance(we, DocumentWhenEncoding, name)
            self.assertEqual(we.maxVal, encoder().maxVal, name)
            self.assertIs(we, model.when_encoding, name)
            self.assertIn(mod.nWhen, (0, we.nDim), name)
            if mod.nWhen == 4:
                enabled.append(name)
        # .when is genuinely ON at width 4 for the input + perceptual subspaces.
        self.assertTrue(any("inputSpace.subspace" in n for n in enabled), enabled)
        self.assertTrue(any("perceptualSpace" in n for n in enabled), enabled)


if __name__ == "__main__":
    unittest.main()
