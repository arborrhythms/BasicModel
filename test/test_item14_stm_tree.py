"""STM as one rooted tree for each row (item 1.4, sections 3.3 and 3.4).

Each test is one bullet: the vine counted from the head with the newest at
the end, the circle, the push and its drop with eight entries on the vine or
every place held, a binary and a unary rule at the end of the vine, inorder reading, swap by content, the
inverse of a unary, ``next`` round the circle, and the two resets.
"""
from types import SimpleNamespace

import pytest
import torch

from Memory import STMChunks as C
from Memory import ShortTermMemory

WIDTH = 8


def empty(batch=2):
    return C.empty(batch, 8, WIDTH)


def word(token, batch=2):
    value = torch.zeros(batch, WIDTH)
    value[:, token % WIDTH] = token
    return value


def push(state, token, gate):
    return C.deposit(state, word(token, len(gate)), gate, order=token)[0]


def choice(kind, gate, *, candidate=None, position=0, local_op=0):
    batch = len(gate)
    return SimpleNamespace(applied=gate, kind=torch.full((batch,), kind), position=torch.full((batch,), position),
                           candidate=torch.zeros(batch, WIDTH) if candidate is None else candidate,
                           order=None, head_role=None, stack_arity=torch.full((batch,), 2),
                           identity=None, chunk=None, local_op=torch.full((batch,), local_op))


def tokens(state, nodes):
    """The order recorded at each node: a word's token."""
    return [int(state[C.ORDERS][0, n]) for n in nodes]


def read_order(state, row=0):
    order = C.inorder(state)[row]
    return [int(state[C.ORDERS][row, n]) for n in order.tolist() if n >= 0]


def three(gate=None):
    gate = torch.tensor([True, True]) if gate is None else gate
    state = empty()
    for token in (10, 11, 12):
        state = push(state, token, gate)
    return state


def test_vine_counted_from_head_newest_at_end():
    state = three()
    head = C.at(state, int(state[C.DEPTH][0]) - 1)
    assert int(state[C.DEPTH][0]) == 3
    assert int(state[C.STACK][0, head[0]]) == 0
    assert tokens(state, [int(head[0]), int(C.at(state)[0])]) == [10, 12]
    assert int(state[C.STACK][0, C.at(state)[0]]) == 2
    assert read_order(state) == [10, 11, 12]


def test_end_links_to_head_and_walk_comes_round():
    state = three()
    links = C.links(state)
    end, head = C.at(state)[0], C.at(state, 2)[0]
    assert int(links[0, end]) == int(head)
    seen, node = [], int(head)
    for _ in range(4):
        seen.append(int(state[C.ORDERS][0, node]))
        node = int(links[0, node])
    assert seen == [10, 11, 12, 10]


def test_push_drops_new_node_with_eight_on_the_vine():
    state = empty()
    gate = torch.tensor([False, True])
    for token in range(20, 28):
        state = push(state, token, gate)
    assert int(state[C.DEPTH][1]) == 8 and C.entries(state) == 8
    before = tuple(value.clone() for value in state)
    state, index = C.deposit(state, word(28), gate, order=28)
    assert int(index[1]) == -1
    for field in (C.STACK, C.CHILDREN, C.ORDERS, C.DEPTH):
        assert torch.equal(state[field], before[field])
    assert read_order(state, 1) == list(range(20, 28))


def test_what_a_rule_made_leaves_the_count_of_eight():
    state = empty()
    gate = torch.tensor([True, True])
    for token in range(20, 28):
        state = push(state, token, gate)
    state = C.apply_choice(state, choice(1, gate))
    state, index = C.deposit(state, word(28), gate, order=28)
    assert int(index[0]) >= 0 and int(state[C.DEPTH][0]) == 8
    assert int(C.held(state)[0].sum()) == 10
    assert read_order(state) == list(range(20, 29))


def test_the_tree_is_stored_in_twice_the_vine():
    state = empty()
    assert state[C.STACK].shape[1] == C.nodes(8) == 16
    gate = torch.tensor([True, True])
    for token in range(20, 28):
        state = push(state, token, gate)
    for _ in range(7):
        state = C.apply_choice(state, choice(1, gate))
    state = push(state, 28, gate)
    assert bool(C.held(state)[0].all()) and int(state[C.DEPTH][0]) == 2
    state, index = C.deposit(state, word(29), gate, order=29)
    assert int(index[0]) == -1
    assert read_order(state) == list(range(20, 29))


def test_binary_rule_leaves_one_node_over_the_last_two():
    state = three()
    end, previous = int(C.at(state)[0]), int(C.at(state, 1)[0])
    state = C.apply_choice(state, choice(1, torch.tensor([True, False]), candidate=torch.ones(2, WIDTH)))
    node = int(C.at(state)[0])
    assert int(state[C.DEPTH][0]) == 2 and int(state[C.DEPTH][1]) == 3
    assert state[C.CHILDREN][0, node].tolist() == [previous, end]
    assert int(C.held(state)[0].sum()) == 4
    assert torch.equal(state[C.BUFFER][0, node], torch.ones(WIDTH))
    assert int(state[C.STACK][0, end]) == -1 and int(state[C.STACK][0, previous]) == -1
    assert read_order(state) == [10, 11, 12]
    assert int(C.links(state)[0, node]) == int(C.at(state, 1)[0])


def test_unary_rule_leaves_its_node_over_the_last_entry():
    """The tree is not reduced: a unary rule's node takes the place of the
    entry it read, which hangs under it as its left alone and keeps its value."""
    state = three()
    end = int(C.at(state)[0])
    held = int(C.held(state)[0].sum())
    before = state[C.BUFFER][0, end].clone()
    state = C.apply_choice(state, choice(2, torch.tensor([True, True]), candidate=torch.ones(2, WIDTH)))
    node = int(C.at(state)[0])
    assert node != end and int(state[C.STACK][0, end]) == -1
    assert state[C.CHILDREN][0, node].tolist() == [end, -1]
    assert state[C.CHILDREN][0, end].tolist() == [-1, -1]
    assert torch.equal(state[C.BUFFER][0, node], torch.ones(WIDTH))
    assert torch.equal(state[C.BUFFER][0, end], before)
    assert int(C.parents(state)[0, end]) == node
    assert int(C.held(state)[0].sum()) == held + 1
    assert int(state[C.DEPTH][0]) == 3
    assert read_order(state) == [10, 11, 12]


def test_whole_sentence_reduces_to_one_node_at_the_root():
    state = three()
    for _ in range(2):
        state = C.apply_choice(state, choice(1, torch.tensor([True, True])))
    root = int(C.at(state)[0])
    assert int(state[C.DEPTH][0]) == 1 and int(state[C.STACK][0, root]) == 0
    assert int(C.held(state)[0].sum()) == 5
    assert read_order(state) == [10, 11, 12]


def test_rule_with_every_place_held_places_nothing():
    state = empty()
    gate = torch.tensor([True, True])
    for token in range(20, 28):
        state = push(state, token, gate)
    for _ in range(7):
        state = C.apply_choice(state, choice(1, gate))
    state = push(state, 28, gate)
    before = tuple(value.clone() for value in state)
    state = C.apply_choice(state, choice(1, gate))
    for field in (C.STACK, C.CHILDREN, C.BUFFER, C.DEPTH, C.READ):
        assert torch.equal(state[field], before[field])


def test_swap_by_content_exchanges_the_sides_of_a_binary_node():
    state = three()
    state = C.apply_choice(state, choice(1, torch.tensor([True, True]), candidate=word(11) + word(12)))
    state = C.apply_choice(state, choice(1, torch.tensor([True, True]), candidate=word(10)))
    # The query matches the node over (11 12), not the root.
    query = word(11) + word(12)
    state = C.apply_choice(state, choice(3, torch.tensor([True, False]), candidate=query))
    assert read_order(state, 0) == [10, 12, 11]
    assert read_order(state, 1) == [10, 11, 12]
    state = C.apply_choice(state, choice(3, torch.tensor([True, False]), candidate=query))
    assert read_order(state, 0) == [10, 11, 12]


def test_swap_with_no_binary_node_changes_nothing():
    state = three()
    after = C.apply_choice(state, choice(3, torch.tensor([True, True]), candidate=word(11)))
    assert torch.equal(after[C.CHILDREN], state[C.CHILDREN])
    assert read_order(after) == [10, 11, 12]


def test_next_walks_from_head_round_the_circle():
    state = three()
    gate = torch.tensor([True, False])
    seen = []
    for _ in range(4):
        state = C.advance(state, gate)
        seen.append(int(state[C.ORDERS][0, state[C.PLACE][0]]))
    assert seen == [10, 11, 12, 10]
    assert int(state[C.PLACE][1]) == -1


def test_next_follows_a_place_a_rule_took():
    state = three()
    gate = torch.tensor([True, True])
    for _ in range(3):
        state = C.advance(state, gate)
    state = C.apply_choice(state, choice(1, gate))
    assert int(state[C.PLACE][0]) == int(C.at(state)[0])
    state = C.advance(state, gate)
    assert int(state[C.PLACE][0]) == int(C.at(state, 1)[0])


def test_next_with_an_empty_tree_keeps_no_place():
    state = C.advance(empty(), torch.tensor([True, True]))
    assert state[C.PLACE].tolist() == [-1, -1]


def test_soft_reset_clears_the_tree():
    state = three()
    state = C.apply_choice(state, choice(1, torch.tensor([True, True])))
    state = C.advance(state, torch.tensor([True, True]))
    state = C.soft_reset_rows(state, torch.tensor([True, False]))
    assert int(C.held(state)[0].sum()) == 0 and int(state[C.DEPTH][0]) == 0
    assert int(state[C.PLACE][0]) == -1 and int((state[C.READ][0] > 0).sum()) == 0
    assert int(C.held(state)[1].sum()) == 4


def test_hard_reset_clears_the_tree_and_the_discourse():
    # A memory of the hand-built tree's own places (a model's pool is stmNodes).
    stm = ShortTermMemory(batch=2, capacity=8, concept_dim=WIDTH, nodes=C.nodes(8))
    stm.set_state(three())
    told = ((0., 0., 0., 1.), None)
    stm._thought_contents = ((told, *stm._thought_contents[0][1:]), stm._thought_contents[1])
    stm.clear(hard=False)
    assert int(C.held(stm.state).sum()) == 0
    assert stm._thought_contents[0][0] == told
    stm.set_state(three())
    stm.clear()
    assert int(C.held(stm.state).sum()) == 0
    assert stm._thought_contents[0][0] is None


def test_kept_close_leaves_one_node():
    state = three()
    refs = torch.zeros(2, 2, 2, dtype=torch.long)
    state = C.keep_close(state, torch.tensor([True, True]), refs=refs)
    assert int(C.held(state)[0].sum()) == 1 and int(state[C.DEPTH][0]) == 1
    assert read_order(state) == [12]


def test_next_is_an_operator_of_the_inventory_and_runs(tmp_path, monkeypatch):
    from Language import Grammar, LanguageSpace
    from test_item17_places import model_for
    holder = SimpleNamespace(compose_operators=())
    Grammar._read_compose_operators(holder, {'operator': ['attend', 'done', 'next']})
    assert holder.compose_operators == ('attend', 'done', 'next')
    assert 'next' in LanguageSpace.TREE_OPERATORS
    model = model_for(tmp_path, monkeypatch)
    try:
        language = model.languageSpace
        assert 'next' in language.rule_names
        assert bool(language.runs('next'))
    finally:
        model.End()


def test_reading_replays_a_swap_of_the_node_it_names():
    from ReadingIndex import ReadingIndex
    language = SimpleNamespace(_compose_binary_rules=(SimpleNamespace(method_name='join'),))
    # Shift 0, shift 1, join (action 2), shift 2, join (action 4), swap the
    # node of action 2: the inner node, not the newest pair.
    actions = torch.tensor([[0, -1, 0], [0, -1, 1], [1, 0, -1], [0, -1, 2], [1, 0, -1], [3, 0, 2]])
    reading = ReadingIndex(actions, 3, language)
    assert reading.operands[2] == (1, 0)
    assert reading.operands[4] == (2, 3)
    assert reading.roots == (4,)
    assert reading.steps[5] == (3, 0, 2)
    with pytest.raises(ValueError, match='binary rule made'):
        ReadingIndex(torch.tensor([[0, -1, 0], [3, 0, 0]]), 1, language)


def test_recorded_program_names_the_swapped_rule_by_its_action():
    from ReadingIndex import recorded_program
    # One sentence of two words, each with three rounds (columns 3w to
    # 3w+2): the join at word 1's second round (column 4), and a swap at its
    # third (column 5) naming the join's column.
    W, S = 2, 3 * 2 + 2
    kind = torch.full((1, S), -1)
    op = torch.full((1, S), -1)
    offsets = torch.full((1, S), -1)
    kind[0, 4], op[0, 4] = 1, 0
    kind[0, 5], op[0, 5], offsets[0, 5] = 3, 0, 4
    active = torch.tensor([[True, True]])
    words, actions, targets, columns = recorded_program(
        torch.tensor([[0, 1]]), active, torch.zeros(1, W, dtype=torch.long), active, kind, op, offsets,
        torch.zeros(1, S, dtype=torch.bool), 2, 1, 2, 8, None, False)
    steps = [tuple(row) for row in actions[0].tolist() if row[0] >= 0]
    assert steps[2][0] == 1 and steps[3] == (3, 0, 2)


def _prefix_by_hand(state, row):
    """Each vine entry's subtree from the head, a node before its left and right."""
    children, stack = state[C.CHILDREN][row].tolist(), state[C.STACK][row].tolist()
    order = []

    def visit(node):
        order.append(node)
        for child in children[node]:
            if child >= 0:
                visit(child)
    for _, node in sorted((place, node) for node, place in enumerate(stack) if place >= 0):
        visit(node)
    return order


def test_prefix_reads_each_operator_before_what_it_read():
    """Words pushed and rules taken at random, binary, unary and swap: the
    prefix order is each vine entry's subtree from the head, every rule's
    node before its left and its right, and holds every node of the tree."""
    generator = torch.Generator().manual_seed(3)
    for capacity, nodes in ((8, None), (8, 64), (4, 512)):
        state = C.empty(3, capacity, WIDTH, nodes=nodes)
        operators = torch.arange(3) + 100
        for step in range(40):
            kind = int(torch.randint(0, 4, (1,), generator=generator))
            rows = torch.rand(3, generator=generator) < .8
            if kind == 0:
                state, _ = C.deposit(state, torch.rand(3, WIDTH, generator=generator), rows, order=0)
            else:
                state = C.apply_choice(state, SimpleNamespace(
                    applied=rows, kind=torch.full((3,), kind), position=torch.zeros(3, dtype=torch.long),
                    candidate=torch.rand(3, WIDTH, generator=generator), order=None, head_role=None,
                    stack_arity=torch.full((3,), 2), identity=None, chunk=None, operator=operators + step))
            order = C.prefix(state)
            held = C.held(state)
            for row in range(3):
                expected = _prefix_by_hand(state, row)
                assert [n for n in order[row].tolist() if n >= 0] == expected, (capacity, nodes, step, row)
                assert sorted(expected) == held[row].nonzero().flatten().tolist()
    # Every rule's node names its operator, and a leaf names none.
    made = state[C.CHILDREN][..., 0] >= 0
    assert bool((state[C.OPERATOR][made & C.held(state)] >= 100).all())
    assert bool((state[C.OPERATOR][~made] == -1).all())


def test_prefix_of_an_empty_tree_is_empty():
    assert bool((C.prefix(empty()) == -1).all())
