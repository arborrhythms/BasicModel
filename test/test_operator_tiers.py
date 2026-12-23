"""Tests for the 3-tier operator classification table in bin/OperationSeats.py."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from OperationSeats import (
    OPERATOR_TIERS,
    OperatorTier,
    OperationSeats,
    Seat,
    TIER1_WFF_DESCENT,
    TIER2_THOUGHT_DESCENT,
    TIER3_SUMMIT_CONTROL,
    is_thinking_operator,
    is_wff_operator,
    operator_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPLETE_GRAMMAR = REPO_ROOT / 'data' / 'complete.grammar'
_RULE_OP_RE = re.compile(r'=\s*([A-Za-z][A-Za-z0-9_-]*)\s*\(')


def _grammar_declared_operators() -> set[str]:
    root = ET.parse(COMPLETE_GRAMMAR).getroot()
    sym = root.find('Symbolic')
    assert sym is not None
    names: set[str] = set()
    for section_name in ('compose', 'thought'):
        section = sym.find(section_name)
        assert section is not None
        for op in section.findall('operator'):
            if op.text and op.text.strip():
                names.add(op.text.strip())
        for rule in section.findall('rule'):
            if rule.text:
                m = _RULE_OP_RE.search(rule.text)
                if m:
                    names.add(m.group(1))
    return names


def test_tiers_are_pairwise_disjoint_and_indexed():
    assert TIER1_WFF_DESCENT.isdisjoint(TIER2_THOUGHT_DESCENT)
    assert TIER1_WFF_DESCENT.isdisjoint(TIER3_SUMMIT_CONTROL)
    assert TIER2_THOUGHT_DESCENT.isdisjoint(TIER3_SUMMIT_CONTROL)
    union = TIER1_WFF_DESCENT | TIER2_THOUGHT_DESCENT | TIER3_SUMMIT_CONTROL
    assert set(OPERATOR_TIERS) == union
    for name in TIER1_WFF_DESCENT:
        assert operator_tier(name) is OperatorTier.WFF_DESCENT
    for name in TIER2_THOUGHT_DESCENT:
        assert operator_tier(name) is OperatorTier.THOUGHT_DESCENT
    for name in TIER3_SUMMIT_CONTROL:
        assert operator_tier(name) is OperatorTier.SUMMIT_CONTROL


def test_complete_grammar_operators_are_fully_classified():
    declared = _grammar_declared_operators()
    assert declared, 'expected operators in data/complete.grammar'
    unclassified = sorted(name for name in declared if operator_tier(name) is None)
    assert unclassified == [], f'unclassified operators in complete.grammar: {unclassified}'


def test_tier_predicates_enforce_wff_vs_thinking_split():
    for name in ('intersection', 'union', 'part', 'whole', 'not', 'implies', 'project'):
        assert operator_tier(name) is OperatorTier.WFF_DESCENT
        assert is_wff_operator(name) is True
        assert is_thinking_operator(name) is False

    for name in ('symbolize', 'interpret', 'visualize', 'imagine', 'lift', 'lower'):
        assert operator_tier(name) is OperatorTier.THOUGHT_DESCENT
        assert is_wff_operator(name) is False
        assert is_thinking_operator(name) is True

    for name in ('look', 'enqueue', 'dequeue', 'apply', 'remember', 'bind', 'act', 'done'):
        assert operator_tier(name) is OperatorTier.SUMMIT_CONTROL
        assert is_wff_operator(name) is False
        assert is_thinking_operator(name) is True

    assert operator_tier('nonexistent_op') is None
    assert is_wff_operator('nonexistent_op') is False
    assert is_thinking_operator('nonexistent_op') is False


def test_seat_backwards_compatibility_and_operation_seats_tier_population():
    s3 = Seat(1, 'part', True)
    assert s3.native is None
    assert s3.tier is None
    s4 = Seat(2, 'look', False, {'k': 'v'})
    assert s4.native == {'k': 'v'}
    assert s4.tier is None

    class _DummyOwner:
        def prebuild_operator_concepts(self, names):
            return {n: 100 + i for i, n in enumerate(names)}

    seats = OperationSeats(_DummyOwner(), ('part', 'visualize', 'bind'))
    assert seats['part'].tier is OperatorTier.WFF_DESCENT
    assert seats['visualize'].tier is OperatorTier.THOUGHT_DESCENT
    assert seats['bind'].tier is OperatorTier.SUMMIT_CONTROL
