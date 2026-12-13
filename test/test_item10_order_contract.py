"""Item 1.0 order variables, bounds, and recursive lookup in the working tree."""
from types import SimpleNamespace

import pytest
import torch

from Language import Grammar, load_grammar
from Memory import STMChunks as C
from OrderContract import Contract, catalog, menu, reverse_menu, rule_id, tree_types


def tree(rows, blocks=(3, 3, 3)):
    state = C.empty(1, 4, 6, order_caps=blocks)
    for row in rows:
        state, _ = C.deposit(state, torch.ones(1, 6), torch.ones(1, dtype=torch.bool),
                             row=torch.tensor([row]), order=17)
    return state


def apply(state, name):
    selected = SimpleNamespace(kind=torch.tensor([1 if catalog()[name].arity == 2 else 2]),
        applied=torch.tensor([True]), position=torch.tensor([0]), head_role=None, stack_arity=None,
        operator=torch.tensor([18]), rule_id=torch.tensor([rule_id(name)]), candidate=torch.ones(1, 6),
        chunk=None, identity=None, order=torch.tensor([17]))
    return C.apply_choice(state, selected)


def test_operator_order_variables_and_reverse():
    grammar = Grammar()
    grammar.configure(load_grammar('complete.grammar'))
    for rule in grammar.rules_upward:
        if rule.method_name != 'swap':
            assert rule.order_contract == grammar.order_contracts[rule.method_name]
    for rule in grammar.rules_downward:
        if rule.method_name != 'swap':
            assert rule.order_contract == grammar.order_contracts[rule.method_name]
    part = grammar.order_contracts['part']
    assert part.result((2, 2), 3) == 2
    assert part.result((1, 2), 3) == 2
    assert part.reverse(1, 3) == ((0, 1), (1, 1), (2, 1))
    assert part.category(('IDEA', 'IDEA')) == 'REL'
    assert grammar.order_contracts['lift'].reverse(0, 3) == ()
    assert grammar.order_contracts['pending'].open_roles == 1
    with pytest.raises(ValueError, match='ambiguous'):
        grammar.configure({'Symbolic': {'compose': {'rule': {
            '_': 'O1 = part(I1, I2)', 'sentence': 'S S:REL', 'orders': 'i j:k'}}}})


def test_derived_type_changes_with_seats_and_ordered_operands_in_one_graph():
    state = apply(tree([4, 7]), 'part')
    # The same live node can become an operand in another expression.
    state, _ = C.deposit(state, torch.ones(1, 6), torch.tensor([True]), row=torch.tensor([0]))
    state = apply(state, 'compound')
    assert state[C.RESERVED].numel() == 0
    assert C.positions(state)[0, :5].tolist() == [-1, -1, -1, -1, 0]
    compiled = torch.compile(tree_types, backend='eager', fullgraph=True)
    for row, expected in ((7, 2), (3, 1), (1, 0), (-1, -1)):
        state[C.ROWS][0, 1] = row
        eager = tree_types(state)
        torch.testing.assert_close(compiled(state), eager, atol=0, rtol=0)
        assert eager[0][0, [2, 4]].tolist() == [expected, expected]
        assert eager[1][0, [2, 4]].tolist() == ([2, 1] if row >= 0 else [0, 0])
    state[C.ROWS][0, 1] = 7
    state[C.CHILDREN][0, 2, 0] = 4
    assert C.orders(state)[0, [2, 4]].tolist() == [-1, -1]


@pytest.mark.parametrize('rows,op,blocks', [
    ([7], 'lift', (3, 3, 3)), ([0], 'lower', (3, 3, 3)), ([0], 'lift', (3, 0, 3)),
    ([7], 'not', (3, 3, 3)), ([2, 4], 'add', (3, 3, 3)), ([-1], 'sign', (3, 3, 3))])
def test_bad_projection_category_and_unknown_leave_all_columns_intact(rows, op, blocks):
    before = tree(rows, blocks)
    frozen = tuple(t.clone() for t in before)
    after = apply(before, op)
    torch.testing.assert_close(after, frozen, rtol=0, atol=0)


def test_forward_and_reverse_use_same_bounded_table():
    binary = torch.tensor([rule_id('part'), rule_id('add')])
    unary = torch.tensor([rule_id('lift'), rule_id('lower')])
    state = tree([0, 7])
    pair, single = menu(binary, unary, torch.tensor([[0, 2]]),
                        torch.tensor([[1, 1]]), state[C.BLOCK_ENDS])
    assert pair.tolist() == [[[True, False]]]
    assert single.tolist() == [[[True, False], [False, True]]]
    assert reverse_menu(state, unary).tolist() == [[False, True]]
    relation = apply(state, 'part')
    assert reverse_menu(relation, binary).tolist() == [[True, False]]
