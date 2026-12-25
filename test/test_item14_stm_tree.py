"""STM as one rooted tree for each row (item 1.4, sections 3.3 and 3.4).

Each test is one bullet: the vine counted from the head with the newest at
the end, the push and its drop with eight entries on the vine or
every place held, a binary and a unary rule at the end of the vine, the leaves in preorder, swap by content, the
inverse of a unary, the root, ``next`` and ``dequeue``, and the two resets.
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
    """Read each token from its one-hot word vector."""
    return [int(state[C.BUFFER][0, n].sum()) for n in nodes]


def read_order(state, row=0):
    order = C.leaf_order(state)[row]
    return [int(state[C.BUFFER][row, n].sum()) for n in order.tolist() if n >= 0]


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
    assert int(C.positions(state)[0, head[0]]) == 0
    assert tokens(state, [int(head[0]), int(C.at(state)[0])]) == [10, 12]
    assert int(C.positions(state)[0, C.at(state)[0]]) == 2
    assert read_order(state) == [10, 11, 12]


def test_push_drops_new_node_with_eight_on_the_vine():
    state = empty()
    gate = torch.tensor([False, True])
    for token in range(20, 28):
        state = push(state, token, gate)
    assert int(state[C.DEPTH][1]) == 8 and C.entries(state) == 8
    before = tuple(value.clone() for value in state)
    state, index = C.deposit(state, word(28), gate, order=28)
    assert int(index[1]) == -1
    for field in (C.ROOTS, C.CHILDREN, C.RULE, C.DEPTH):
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
    assert state[C.ROWS].shape[1] == C.nodes(8) == 16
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
    assert int(C.positions(state)[0, end]) == -1 and int(C.positions(state)[0, previous]) == -1
    assert read_order(state) == [10, 11, 12]


def test_unary_rule_leaves_its_node_over_the_last_entry():
    """The tree is not reduced: a unary rule's node takes the place of the
    entry it read, which hangs under it as its left alone and keeps its value."""
    state = three()
    end = int(C.at(state)[0])
    held = int(C.held(state)[0].sum())
    before = state[C.BUFFER][0, end].clone()
    state = C.apply_choice(state, choice(2, torch.tensor([True, True]), candidate=torch.ones(2, WIDTH)))
    node = int(C.at(state)[0])
    assert node != end and int(C.positions(state)[0, end]) == -1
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
    assert int(state[C.DEPTH][0]) == 1 and int(C.positions(state)[0, root]) == 0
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
    for field in (C.ROOTS, C.CHILDREN, C.BUFFER, C.DEPTH, C.READ):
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


def test_the_root_is_the_head_of_the_vine():
    state = three(torch.tensor([True, False]))
    root = C.root(state)
    assert int(state[C.BUFFER][0, root[0]].sum()) == 10
    assert int(root[1]) == -1


def test_tick_decay_and_lowest_recency_root():
    """``look`` and ``cognize`` linearly decay STM recency by ``1/8`` per tick,
    and full-STM replacement evicts the lowest-recency root (and its subtree)."""
    state = empty()
    gate = torch.tensor([True, False])
    state, n0 = C.deposit(state, word(10), gate, order=10)
    assert float(state[C.RECENCY][0, n0[0]]) == pytest.approx(1.0)
    for _ in range(2):
        state = C.tick_decay(state, gate, decay=0.125)
    assert float(state[C.RECENCY][0, n0[0]]) == pytest.approx(0.75)
    assert float(state[C.RECENCY][1, n0[1]].item()) == 0.0
    state, n1 = C.deposit(state, word(11), gate, order=11)
    assert float(state[C.RECENCY][0, n1[0]]) == pytest.approx(1.0)
    assert int(C.lowest_recency_root(state)[0]) == int(n0[0])
    # Full vine replacement evicts lowest-recency root on gated rows when replace_lowest_recency=True.
    full = empty()
    g_all = torch.tensor([True, True])
    for tok in range(20, 28):
        full, _ = C.deposit(full, word(tok), g_all, order=tok)
    full = C.tick_decay(full, torch.tensor([True, False]), decay=0.125)
    full, inserted = C.deposit(full, word(99), torch.tensor([True, False]), order=99, replace_lowest_recency=True)
    assert int(inserted[0]) >= 0
    assert 99 in read_order(full, 0) and 20 not in read_order(full, 0)
    assert read_order(full, 1) == list(range(20, 28))


def test_dequeue_removes_the_root_and_what_is_under_it():
    state = three()
    gate = torch.tensor([True, True])
    # Leaves 10, then 11, then 12; apply binary rule over (11, 12) so vine holds 10 then composed node,
    # then dequeue drops 10 (the root) leaving the composed node on stream 0.
    state = C.apply_choice(state, choice(1, gate))
    held = int(C.held(state)[0].sum())
    state = C.dequeue(state, torch.tensor([True, False]))
    assert read_order(state, 0) == [11, 12] and int(state[C.DEPTH][0]) == 1
    assert int(C.held(state)[0].sum()) == held - 1
    assert read_order(state, 1) == [10, 11, 12]


def test_dequeue_with_an_empty_tree_changes_nothing():
    state = C.dequeue(empty(), torch.tensor([True, True]))
    assert int(C.held(state).sum()) == 0 and state[C.DEPTH].tolist() == [0, 0]


def test_soft_reset_clears_the_tree():
    state = three()
    state = C.apply_choice(state, choice(1, torch.tensor([True, True])))
    state = C.soft_reset_rows(state, torch.tensor([True, False]))
    assert int(C.held(state)[0].sum()) == 0 and int(state[C.DEPTH][0]) == 0
    assert int((state[C.READ][0] > 0).sum()) == 0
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


def test_apply_is_an_operator_of_the_inventory_and_runs(tmp_path, monkeypatch):
    from Language import Grammar, OperatorControl
    from test_item17_places import model_for
    listed = Grammar._read_loop_operators(SimpleNamespace(), {'operator': ['look', 'done', 'apply']}, 'compose')
    assert listed == ('look', 'done', 'apply')
    assert 'apply' in OperatorControl.TREE_OPERATORS
    assert 'next' not in OperatorControl.TREE_OPERATORS
    model = model_for(tmp_path, monkeypatch)
    try:
        language = model.attention.control
        assert 'apply' in language.rule_names
        assert bool(language.runs('apply'))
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


def _prefix_by_hand(state, row):
    """Each vine entry's subtree from the head, a node before its left and right."""
    children, stack = state[C.CHILDREN][row].tolist(), C.positions(state)[row].tolist()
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


def test_act_reads_the_root_and_paint_puts_it_beside_what_was_painted():
    state = three()
    gate = torch.tensor([True, True])
    marks = torch.arange(state[C.PERCEPTS].shape[1])[None, :, None].expand_as(state[C.PERCEPTS]).to(state[C.PERCEPTS])
    held = list(state)
    held[C.PERCEPTS] = torch.where(C.held(state)[..., None], marks, -1)
    state = tuple(held)
    empty_reading = C.held_percepts(state, torch.zeros_like(C.held(state)))
    painted = (*empty_reading, torch.zeros(2, dtype=torch.long))
    first = int(C.root(state)[0])
    painted = C.paint(painted, C.act(state, torch.tensor([True, False])))
    assert painted[3].tolist() == [1, 0]
    assert int(painted[0][0, 0, 0]) == first and bool((painted[0][0, 1:] < 0).all())
    assert bool((painted[0][1] < 0).all())
    state = C.dequeue(state, gate)
    second = int(C.root(state)[0])
    painted = C.paint(painted, C.act(state, gate))
    assert painted[3].tolist() == [2, 1]
    assert painted[0][0, :2, 0].tolist() == [first, second]
    assert int(painted[0][1, 0, 0]) == second
    # C.act leaves the tree intact; C.dequeue drops the root.
    assert int(state[C.DEPTH][0]) == 2


def test_a_recorded_swap_names_the_action_of_the_rule_that_made_its_node():
    """The journal holds a swap's node as the trace column of the binary
    rule that made it. The packed program names it as the reading replays
    it (``ReadingIndex``): by that rule's place among the actions, after
    the words are interleaved."""
    from STMParse import program
    from ReadingIndex import ReadingIndex
    # Three words arrive before any rule; the trace's columns 5, 6 and 7
    # hold a join, a swap of the node the join made, and a join.
    width, columns = 3, 8
    word_events = torch.tensor([[[0, 0], [0, 1], [0, 2]]])
    order = torch.full((1, columns), -1)
    kind, local, offsets = (torch.full((1, columns), -1) for _ in range(3))
    order[0, 5:] = torch.arange(3)
    kind[0, 5:] = torch.tensor([1, 3, 1])
    local[0, 5:] = 0
    offsets[0, 6] = 5
    owners = torch.zeros(1, columns, dtype=torch.long)
    _, actions, _, placed = program(word_events, order, kind, local, offsets,
                                    torch.zeros(1, width, dtype=torch.long), owners, 0, 1, 9, 8)
    assert actions[0, :6].tolist() == [[0, -1, 0], [0, -1, 1], [0, -1, 2], [1, 0, -1], [3, 0, 3], [1, 0, -1]]
    assert placed[0, :6].tolist() == [-1, -1, -1, 5, 6, 7]
    language = SimpleNamespace(_compose_binary_rules=(SimpleNamespace(method_name='join'),))
    reading = ReadingIndex(actions[0], 3, language, padded=True)
    assert reading.operands[3] == (2, 1) and reading.roots == (5,)
