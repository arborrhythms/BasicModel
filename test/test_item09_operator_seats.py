"""Keep Ruling 6's feasibility table exhaustive as shipped grammars evolve."""
from collections import Counter
from pathlib import Path
import re

from Language import Grammar
from PartsOfSpeech import formal_arguments, operation_names, order_reservations


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'doc/plans/2026-12-23-operator-seat-audit.md'


def classified(section):
    names = Counter()
    for line in section.splitlines():
        if not line.startswith('| `'):
            continue
        _, ops, category, reason, _ = line.split('|')
        assert category.strip() in {'Direct', 'Hybrid', 'External'}
        assert reason.strip()
        names.update(re.findall(r'`([^`]+)`', ops))
    return names


def test_every_shipped_seat_has_one_feasibility_decision_per_face():
    upward, thought = set(), set()
    for path in sorted((ROOT / 'data').glob('*.grammar')):
        grammar = Grammar()
        grammar.load_from_grammar_file(path.name)
        operations = operation_names(grammar.rules_upward)
        thought_ids = {op.semantic_id for op in grammar.thought_operations}
        own = {op.semantic_id for op in grammar.thought_operations if op.predicate_identity is None}
        assert order_reservations(grammar) == (
            len(own), len(formal_arguments(grammar.rules_upward)), len(operations))
        upward.update(operations)
        thought.update(thought_ids)
    report = AUDIT.read_text()
    first, second = report.split('## Thought identities')
    assert classified(first) == Counter(upward)
    assert classified(second) == Counter(thought)
    assert f'{len(upward)} distinct upward names and {len(thought)} thought' in first
