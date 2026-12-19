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


@pytest.mark.parametrize('op,category', [('bind', 1), ('modifier', 2)])
def test_derived_type_changes_with_seats_and_ordered_operands_in_one_graph(op, category):
    state = apply(tree([4, 7]), 'part')
    # The same live node can become an operand in another expression.
    state, _ = C.deposit(state, torch.ones(1, 6), torch.tensor([True]), row=torch.tensor([0]))
    if op == 'bind':
        # Bind takes the first operand's category and the second's order.
        state = C.with_roots(state, state[C.ROOTS][:, [1, 0, 2, 3]])
    state = apply(state, op)
    assert state[C.RESERVED].numel() == 0
    assert C.positions(state)[0, :5].tolist() == [-1, -1, -1, -1, 0]
    compiled = torch.compile(tree_types, backend='eager', fullgraph=True)
    for row, expected in ((7, 2), (3, 1), (1, 0), (-1, -1)):
        state[C.ROWS][0, 1] = row
        eager = tree_types(state)
        torch.testing.assert_close(compiled(state), eager, atol=0, rtol=0)
        assert eager[0][0, [2, 4]].tolist() == [expected, expected]
        # The modifier keeps its head's category: the part's judgment.
        assert eager[1][0, [2, 4]].tolist() == ([2, category] if row >= 0 else [0, 0])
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


def _random_forest(batch, nodes, blocks, *, spoil):
    """Typed nodes over earlier nodes, shared operands included. ``spoil``
    is the chance that a link is redirected anywhere: cycles, missing and
    outside operands, and illegal applications."""
    import OrderContract as O
    state = list(C.empty(batch, nodes, 2, order_caps=blocks, nodes=nodes))
    nodes, total = state[C.ROWS].shape[1], sum(blocks)
    table, limit = O._tables(len(blocks), len(O._contracts), torch.device('cpu'))[0], len(blocks)
    for b in range(batch):
        place = torch.randperm(nodes).tolist()
        kinds = []
        for n, at in enumerate(place):
            choices = [] if n < 2 or torch.rand(()) < .3 else [
                (r, i, j) for r in torch.randperm(len(O._contracts))[:6].tolist()
                for i, j in [torch.randint(n, (2,)).tolist()]
                if table[r, kinds[i], kinds[j] if O._contracts[r].arity == 2 else 0] > 0]
            if choices:
                rule, i, j = choices[0]
                binary = O._contracts[rule].arity == 2
                state[C.RULE][b, at] = rule
                state[C.CHILDREN][b, at] = torch.tensor([place[i], place[j] if binary else -1])
                kinds.append(int(table[rule, kinds[i], kinds[j] if binary else 0]))
            else:
                state[C.ROWS][b, at] = row = int(torch.randint(total, ()))
                kinds.append(1 + int((row >= torch.tensor(blocks).cumsum(0)).sum()))
            if torch.rand(()) < spoil:
                state[C.CHILDREN][b, at, int(torch.randint(2, ()))] = int(torch.randint(-1, nodes + 2, ()))
            if torch.rand(()) < spoil:
                state[C.ROWS][b, at] = int(torch.randint(-1, total, ()))
            if torch.rand(()) < spoil / 2:
                state[C.OPERATOR][b, at] = int(torch.randint(total, ()))
                state[C.RULE][b, at] = -1
            if torch.rand(()) < spoil / 2:
                state[C.RULE][b, at] = int(torch.randint(len(O._contracts) + 2, ()))
    return tuple(state)


def test_path_and_level_resolution_agree_on_shared_cyclic_and_illegal_trees():
    import OrderContract as O
    typed = applied = 0
    for spoil in (0., .02, .1, .4):
        for blocks in ((3,), (3, 3), (4, 2, 3), (2, 2, 2, 2, 2), (3, 0, 3)):
            for nodes in (2, 7, 33, 128):
                state = _random_forest(3, nodes, blocks, spoil=spoil)
                expected = O._resolve_tree_types(state, by_level=True)
                got = O._resolve_tree_types(state)
                assert all(map(torch.equal, got, expected)), (spoil, blocks, nodes)
                live = got[0] >= 0
                typed, applied = typed + int(live.sum()), applied + int((live & (state[C.RULE] >= 0)).sum())
    assert applied > typed / 5 > 100


def test_path_resolution_follows_the_longest_chain_of_orders():
    import OrderContract as O
    blocks, nodes = (2,) * 8, 128
    state = list(C.empty(1, nodes, 2, order_caps=blocks, nodes=nodes))
    state[C.ROWS][0, 0] = 0
    up, down, join = (rule_id(name) for name in ('lift', 'lower', 'implies'))
    orders = [0]
    for n in range(1, nodes):
        rule = join if n % 5 == 0 else up if orders[-1] < 7 and (n // 7) % 2 == 0 else down if orders[-1] else up
        state[C.RULE][0, n] = rule
        state[C.CHILDREN][0, n] = torch.tensor([n - 1, n - 2 if rule == join else -1])
        orders.append(max(orders[-1], orders[-2]) if rule == join else orders[-1] + (1 if rule == up else -1))
    got = O._resolve_tree_types(tuple(state))
    assert got[0][0, :nodes].tolist() == orders
    assert all(map(torch.equal, got, O._resolve_tree_types(tuple(state), by_level=True)))


def test_path_resolution_is_exact_under_bf16_autocast_and_captures():
    import OrderContract as O
    eager = O._resolve_tree_types
    captured = torch.compile(eager, backend='eager', fullgraph=True)
    for blocks in ((2,) * 8, (3, 3)):
        state = _random_forest(3, 128, blocks, spoil=.02)
        expected = eager(state, by_level=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            assert all(map(torch.equal, eager(state), expected))
            assert all(map(torch.equal, captured(state), expected))
