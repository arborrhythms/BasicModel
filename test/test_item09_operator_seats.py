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


def test_direct_seats_paired_forward_and_inverse():
    import torch
    from Language import NotLayer, NullLayer, SumLayer, ProductLayer
    from SigmaPiOperator import Operator
    from OperationSeats import is_thinking_operator

    # Signed singleton edges route both poles, including a zero on one side.
    x = torch.cat((torch.eye(2), torch.rand(31, 2)))
    y = torch.rand_like(x)
    for weight, layer in ((-1., NotLayer(representation='poles')), (1., NullLayer())):
        route = Operator(x.new_tensor([[weight]]), lazy=True)
        result = route.forward(x[None])[0]
        assert torch.equal(result, layer(x))
        assert torch.equal(route.forward(result[None])[0], x)
        assert torch.equal(layer.reverse(result), x)
    average = Operator(x.new_tensor([[.5, .5]]), lazy=True)
    pair = torch.stack((x, y))
    result = average.forward(pair)[0]
    assert torch.equal(result, SumLayer()(x, y))
    # The mean lacks the operands needed for a unique inverse.
    assert torch.equal(result, average.forward(pair.flip(0))[0])
    pi = Operator(x.new_ones(1, 2), chart='pi', lazy=True)
    # Test exact products and zero support on the binary subdomain.
    bits = torch.cartesian_prod(torch.arange(2), torch.arange(2)).float()
    values = torch.stack((bits, bits.flip(-1)))
    logs = pi.forward(values.clamp_min(1.).log())
    assert torch.equal(pi.product(logs, values)[0], ProductLayer()(*values))
    assert is_thinking_operator('swap') and is_thinking_operator('bind')
