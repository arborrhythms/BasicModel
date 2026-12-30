"""The recurrent parse frontier contains no concept-width columns."""
from types import SimpleNamespace

import torch

from FrontierValues import FrontierValues
from GraphPump import located_value
from Intensions import Intension
from Memory import ParseFrontier as C
from Spaces import Codebook


def codec(tree):
    book = Codebook()
    book.W = torch.nn.Parameter(torch.rand(8, tree[C.BUFFER].size(-1)))
    owner = SimpleNamespace(similarity_codebook=book)
    model = SimpleNamespace(_concept_owner=lambda: owner,
                            symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(when_start=12)))
    return FrontierValues(model, tree)


def test_frontier_recurrence_has_no_vector_banks():
    tree = C.empty(2, 64, 1052, percepts=1)
    compact = codec(tree).compact(tree)
    assert not any(1052 in column.shape for column in compact)
    def size(state):
        return sum(t.numel() * t.element_size() for t in state)
    assert 73.8 < (size(tree) - size(compact)) * 24 / 2**20 < 74


def test_located_leaf_and_opening_poles_survive_negation_and_rollover():
    tree = C.empty(2, 4, 24, percepts=1)
    active = torch.ones(2, dtype=torch.bool)
    idea = Intension(torch.rand(2, 24), torch.rand(2, 24))
    tree, first = C.deposit(tree, idea, active)
    values = codec(tree)
    compact = values.compact(tree)
    refs, gains = compact[C.BUFFER], compact[C.INTENSION]
    negated = C.put(compact, first, {C.BUFFER: C.gather(refs, first).flip(-1),
                                     C.INTENSION: C.gather(gains, first).flip(-1)}, active)
    assert torch.equal(values.read(negated, first)[1], idea.swapped().packed())
    rows = torch.tensor([1, 5])
    where = torch.rand_like(tree[C.WHERE][:, 0])
    when = torch.rand_like(tree[C.WHEN][:, 0])
    point = located_value(values.book.lookup_rows(rows, streams=True), where, when, 12, 24)
    def push(state):
        return C.deposit(state, point, active, row=rows, where=where, when=when)[0]
    expected, actual = push(tree), push(compact)
    mask = torch.tensor([True, False])
    for left, right in zip(C.soft_reset_rows(expected, mask),
                           values.dense(C.soft_reset_rows(actual, mask)), strict=True):
        assert torch.equal(left, right)
    lane = torch.tensor([1, 0])
    targets = torch.stack((first, C.at(actual)), 1)
    x, y = values.presentations(actual, lane, targets)
    assert torch.equal(x, C.gather(expected[C.BUFFER], first)[lane])
    assert torch.equal(y, point[lane])


def test_store_resolves_each_clause_before_reused_slots_can_alias():
    from SentenceAttends import REM_TREE
    tree = C.empty(2, 4, 24, percepts=1)
    values = codec(tree)
    active = torch.ones(2, dtype=torch.bool)
    expected = []
    clauses = []
    for row in (1, 3):
        compact = values.compact(tree)
        rows = torch.tensor([row, row + 1])
        leaf = values.book.lookup_rows(rows, streams=True)
        where = torch.rand_like(tree[C.WHERE][:, 0])
        when = torch.rand_like(tree[C.WHEN][:, 0])
        point = located_value(leaf, where, when, 12, 24)
        compact, child = C.deposit(compact, point, active, row=rows, where=where, when=when)
        compact, root = C.deposit(compact, point, active, row=rows, where=where, when=when)
        children = torch.stack((child, torch.full_like(child, -1)), 1)
        compact = C.put(compact, root, {C.CHILDREN: children}, active)
        clauses.append(C.clause(compact, root=root))
        expected.append(point)
    columns = [torch.stack([clause[name] for clause in clauses], 1) for name in REM_TREE]
    roots = torch.rand(2, 2, 24)
    columns[0] = (columns[0], (columns[0] > 0).float(), roots)
    records = values.records((None, *columns), REM_TREE)
    for index, point in enumerate(expected):
        assert torch.equal(C.gather(records[1][:, index], child), point)
        assert torch.equal(C.gather(records[1][:, index], root), roots[:, index])


def test_swap_node_matches_dense_swap_node():
    active = torch.ones(2, dtype=torch.bool)
    # Empty opening: exercises the factorized table-matmul fast path.
    empty = C.empty(2, 6, 24, percepts=1)
    values = codec(empty)
    assert not values.has_opening and values.opening is None
    compact = values.compact(empty)
    for row_ids in ([1, 2], [3, 4], [5, 6]):
        rows = torch.tensor(row_ids)
        where = torch.rand_like(empty[C.WHERE][:, 0])
        when = torch.rand_like(empty[C.WHEN][:, 0])
        point = located_value(values.book.lookup_rows(rows, streams=True), where, when, 12, 24)
        compact, node = C.deposit(compact, point, active, row=rows, where=where, when=when)
        children = torch.stack((node, node), 1)
        compact = C.put(compact, node, {C.CHILDREN: children}, active)
        if row_ids == [3, 4]:
            # Negate row 0's middle binary root.
            refs = C.gather(compact[C.SOURCES], node).flip(-1)
            gains = C.gather(compact[C.GAINS], node).flip(-1)
            compact = C.put(compact, node, {C.SOURCES: refs, C.GAINS: gains}, torch.tensor([True, False]))
        elif row_ids == [5, 6]:
            # Scale gains on the last binary root.
            refs = C.gather(compact[C.SOURCES], node)
            gains = C.gather(compact[C.GAINS], node) * torch.tensor([[0.25], [2.0]])
            compact = C.put(compact, node, {C.SOURCES: refs, C.GAINS: gains}, active)
    query = torch.rand(2, 24)
    assert torch.equal(values.swap_node(compact, query), C.swap_node(values.dense(compact), query))

    # Non-empty opening: falls back to dense comparison and matches exactly.
    opened = C.empty(2, 6, 24, percepts=1)
    idea = Intension(torch.rand(2, 24), torch.rand(2, 24))
    opened, first = C.deposit(opened, idea, active)
    opened = C.put(opened, first, {C.CHILDREN: torch.stack((first, first), 1)}, active)
    open_values = codec(opened)
    assert open_values.has_opening and open_values.opening is not None
    open_compact = open_values.compact(opened)
    rows = torch.tensor([2, 6])
    where = torch.rand_like(opened[C.WHERE][:, 0])
    when = torch.rand_like(opened[C.WHEN][:, 0])
    point = located_value(open_values.book.lookup_rows(rows, streams=True), where, when, 12, 24)
    open_compact, second = C.deposit(open_compact, point, active, row=rows, where=where, when=when)
    open_compact = C.put(open_compact, second, {C.CHILDREN: torch.stack((first, second), 1)}, active)
    assert torch.equal(open_values.swap_node(open_compact, query),
                       C.swap_node(open_values.dense(open_compact), query))
