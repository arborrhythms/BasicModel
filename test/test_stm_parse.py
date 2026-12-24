"""Chooser heads match the independent action replay during the migration."""
from types import SimpleNamespace

import pytest
import torch

from Memory import STMChunks, OCCURRENCE, SYMBOL, RELATION
from ReadingIndex import ReadingIndex
from Spaces import LanguageOperationChoice
import STMParse


@pytest.fixture(params=['cpu', 'mps'])
def device(request):
    if request.param == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('requires Metal')
    return torch.device(request.param)


def reference(index, symbols):
    """The old write_edges construction, including its pair allocation order."""
    pairs, heads = [], {}
    def join(left, right):
        pairs.append((left, right))
        return RELATION, len(pairs) - 1
    def sequence(children):
        head = None
        for child in reversed(children):
            head = child if head is None else join(child, head)
        return head
    for at, (kind, local, word) in enumerate(index.steps):
        if kind == 0:
            heads[at] = OCCURRENCE, 100 + word
        elif kind in (1, 2):
            op = symbols[local if kind == 1 else 2 + local]
            heads[at] = join((SYMBOL, op), sequence([heads[child] for child in index.operands[at]]))
    return pairs, sequence([heads[root] for root in index.roots])


# A swap acts on a node of the STM tree chosen by content, which the action
# replay does not see; it has its own test below.
READINGS = [
    [(0, -1, 0)],
    [(0, -1, 0), (0, -1, 1), (0, -1, 2)],
    [(0, -1, 0), (0, -1, 1), (1, 0, -1), (0, -1, 2), (1, 0, -1)],
    [(0, -1, 0), (0, -1, 1), (1, 0, -1)],
    [(0, -1, 0), (0, -1, 1), (2, 0, 1), (1, 0, -1)],
    [(0, -1, 0), (1, 1, -1), (0, -1, 1), (2, 0, 0)],
    [(0, -1, 0), (0, -1, 1), (1, 0, -1), (0, -1, 2), (0, -1, 3),
     (1, 0, -1), (1, 0, -1), (2, 0, 0)],
]


def batch(device, *, compiled=False):
    count, capacity, width = len(READINGS), 8, 3
    longest = max(map(len, READINGS))
    state = STMChunks.empty(count, capacity, width, device=device)
    pairs = torch.zeros(count, 2 * longest, 2, 2, dtype=torch.long, device=device)
    order = torch.full((count, longest), -1, dtype=torch.long, device=device)
    symbols = torch.tensor([71, 72, 73], device=device)
    binary, unary = torch.tensor([0, 1], device=device), torch.tensor([2], device=device)
    execute = STMParse.apply
    if compiled:
        execute = torch.compile(execute, backend='eager', fullgraph=True)
    for turn in range(longest):
        step = torch.tensor([row[turn] if turn < len(row) else (-1, -1, -1)
                             for row in READINGS], device=device)
        kind, local, word = step.unbind(-1)
        state, _ = STMChunks.deposit(state, state[0].new_ones(count, width), kind == 0)
        state = STMParse.push(state, word, kind == 0)
        active = kind > 0
        choice = LanguageOperationChoice(state[0].new_ones(count, width), kind, word.clamp_min(0),
            local, active, state[0].new_ones(count), local, active,
            head_role=torch.where(torch.arange(count, device=device) % 2 == 0, 1, 2),
            stack_arity=torch.where((kind == 1) & (local == 1), 1, 2))
        after = STMChunks.apply_choice(state, choice)
        # Fixations need not visit source columns in ascending order.
        column = torch.full((count,), longest - 1 - turn, device=device)
        state, pairs, order = execute(state, after, choice, column, pairs, order, symbols, binary, unary)
    return state, pairs, order


@pytest.mark.parametrize('compiled', [False, True])
def test_chooser_heads_match_replay_for_unequal_partial_rows(device, compiled):
    state, pairs, order = batch(device, compiled=compiled)
    language = SimpleNamespace(_compose_binary_rules=[SimpleNamespace(method_name='sum'),
                                SimpleNamespace(method_name='bind')])
    heads = STMParse.roots(state)
    for row, steps in enumerate(READINGS):
        words = sum(kind == 0 for kind, _, _ in steps)
        index = ReadingIndex(torch.tensor(steps), words, language)
        # The copy is one host transfer of its tensors together (7919cec8d5),
        # so the word positions are on the device of the pairs, as the
        # sentence trace holds them.
        result = STMParse.copy_pairs(pairs[row], heads[row], torch.arange(words, device=device),
                                    range(100, 100 + words), order[row])
        assert result == reference(index, [71, 72, 73])
        assert int((order[row] >= 0).sum()) == sum(kind > 0 for kind, _, _ in steps)
        assert int((pairs[row, 1::2, 0, 0] == SYMBOL).sum()) == sum(kind in (1, 2) for kind, _, _ in steps)


def test_swap_exchanges_the_pair_record_of_the_binary_node_it_swaps():
    state = STMChunks.empty(1, 8, 3)
    pairs = torch.zeros(1, 8, 2, 2, dtype=torch.long)
    order = torch.full((1, 4), -1, dtype=torch.long)
    symbols, binary, unary = torch.tensor([71, 72, 73]), torch.tensor([0, 1]), torch.tensor([2])
    gate = torch.tensor([True])
    for word in range(2):
        state, _ = STMChunks.deposit(state, state[0].new_ones(1, 3), gate)
        state = STMParse.push(state, torch.tensor([word]), gate)
    def act(kind, column):
        nonlocal state, pairs, order
        choice = LanguageOperationChoice(state[0].new_ones(1, 3), torch.tensor([kind]), torch.tensor([0]),
            torch.tensor([0]), gate, state[0].new_ones(1), torch.tensor([0]), gate,
            head_role=torch.tensor([1]), stack_arity=torch.tensor([2]))
        after = STMChunks.apply_choice(state, choice)
        state, pairs, order = STMParse.apply(state, after, choice, torch.tensor([column]), pairs, order,
                                             symbols, binary, unary)
    act(1, 0)
    before = pairs[0, 0].clone()
    act(3, 1)
    assert pairs[0, 0].tolist() == before.flip(0).tolist()
    assert pairs[0, 0].tolist() == [[OCCURRENCE, 1], [OCCURRENCE, 0]]


@pytest.mark.usefixtures('eager_reading')
def test_live_sentence_uses_heads_and_device_costs_without_index_replay(monkeypatch):
    from pathlib import Path
    from test_mm_xor import _fresh_model, _PROJECT
    from ParseForest import ParseForest
    from SentencePath import operator_count, load_cost
    model = _fresh_model(str(Path(_PROJECT) / 'data/XOR_grammar.xml'))[0]
    new_schedule = model._parse_program
    observed = []
    def schedule(sentence=None):
        result = new_schedule(sentence)
        observed.append(True)
        return result
    def forbidden(*args, **kwargs):
        raise AssertionError('ordinary sentence replayed an action stack')
    monkeypatch.setattr(model, '_parse_program', schedule)
    monkeypatch.setattr(ReadingIndex, '__init__', forbidden)
    original = model._sentence_observation
    def observation(*args, **kwargs):
        result = original(*args, **kwargs)
        like = result['mask'].float()
        legacy = {key: value for key, value in result.items() if key not in ('application_count', 'memory_load')}
        torch.testing.assert_close(operator_count(model.attention.control, result, None, like),
            operator_count(model.attention.control, legacy, None, like), rtol=0, atol=0)
        torch.testing.assert_close(load_cost(model, result, like), load_cost(model, legacy, like), rtol=0, atol=0)
        assert all(isinstance(entry.action_index, ParseForest) for entry in result['entries'] if entry is not None)
        return result
    monkeypatch.setattr(model, '_sentence_observation', observation)
    with torch.no_grad():
        for _ in range(3):
            model.understand(model.inputSpace.prepInput(['red blue red', 'blue red', 'red', '']))
            model.End()
            model.dispatch_per_row_reset([True] * 4)
    assert observed


def test_packed_window_change_reuses_apply_graph():
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    regions = {'stm_parse_apply': torch.compile(STMParse._apply_core, backend=counter, fullgraph=True)}
    state = STMChunks.empty(1, 8, 3)
    gate = torch.tensor([True])
    for word in range(2):
        state, _ = STMChunks.deposit(state, state[0].new_ones(1, 3), gate)
        state = STMParse.push(state, torch.tensor([word]), gate)
    choice = LanguageOperationChoice(state[0].new_ones(1, 3), torch.tensor([1]), torch.tensor([0]),
        torch.tensor([0]), gate, state[0].new_ones(1), torch.tensor([0]), gate,
        head_role=torch.tensor([1]), stack_arity=torch.tensor([2]))
    after = STMChunks.apply_choice(state, choice)
    for width in (108, 104):
        pairs = torch.zeros(1, 2 * width, 2, 2, dtype=torch.long)
        order = torch.full((1, width), -1, dtype=torch.long)
        args = (state, after, choice, torch.tensor([width - 1]), pairs, order,
                torch.tensor([71, 72, 73]), torch.tensor([0, 1]), torch.tensor([2]))
        result = STMParse.apply(*args, _regions=regions)
        torch.testing.assert_close(result, STMParse.apply(*args), rtol=0, atol=0)
        assert counter.frame_count == 1
