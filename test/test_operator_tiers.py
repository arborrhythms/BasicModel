"""Tests for the 2-tier operator classification table in bin/OperationSeats.py."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from OperationSeats import (
    OPERATOR_TIERS,
    OperatorTier,
    OperationSeats,
    Seat,
    THINKING_OPERATORS,
    TWO_SLOT_OPERATORS,
    WFF_OPERATORS,
    is_thinking_operator,
    is_wff_operator,
    operator_slot_budget,
    operator_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPLETE_GRAMMAR = REPO_ROOT / 'data' / 'complete.grammar'
_RULE_OP_RE = re.compile(r'=\s*([A-Za-z][A-Za-z0-9_-]*)\s*\(')
_DELIMITER_RE = re.compile(r'Delimiter[1-9][0-9]*')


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


def test_tiers_are_disjoint_and_indexed():
    assert WFF_OPERATORS.isdisjoint(THINKING_OPERATORS)
    assert set(OPERATOR_TIERS) == WFF_OPERATORS | THINKING_OPERATORS
    for name in WFF_OPERATORS:
        assert operator_tier(name) is OperatorTier.WFF
    for name in THINKING_OPERATORS:
        assert operator_tier(name) is OperatorTier.THINKING


def test_complete_grammar_operators_are_fully_classified():
    declared = {
        name for name in _grammar_declared_operators()
        if _DELIMITER_RE.fullmatch(name) is None
    }
    assert declared, 'expected operators in data/complete.grammar'
    unclassified = sorted(name for name in declared if operator_tier(name) is None)
    assert unclassified == [], f'unclassified operators in complete.grammar: {unclassified}'


def test_tier_predicates_enforce_wff_vs_thinking_split():
    for name in ('intersection', 'union', 'part', 'whole', 'not', 'implies', 'project'):
        assert operator_tier(name) is OperatorTier.WFF
        assert is_wff_operator(name) is True
        assert is_thinking_operator(name) is False

    for name in (
        'symbolize', 'interpret', 'visualize', 'imagine', 'lift', 'lower',
        'look', 'enqueue', 'dequeue', 'apply', 'remember', 'bind', 'act', 'done',
    ):
        assert operator_tier(name) is OperatorTier.THINKING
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
    assert seats['part'].tier is OperatorTier.WFF
    assert seats['visualize'].tier is OperatorTier.THINKING
    assert seats['bind'].tier is OperatorTier.THINKING


def test_operator_slot_budget_matches_two_slot_subset():
    import pytest

    assert TWO_SLOT_OPERATORS < set(OPERATOR_TIERS)
    assert TWO_SLOT_OPERATORS == frozenset(
        {'extend', 'imagine', 'intersection', 'union', 'remember', 'bind'}
    )
    for name in OPERATOR_TIERS:
        budget = operator_slot_budget(name)
        assert budget in (1, 2)
        assert budget == (2 if name in TWO_SLOT_OPERATORS else 1)
    with pytest.raises(KeyError):
        operator_slot_budget('nonexistent_op')
