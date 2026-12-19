"""Durable syntax is recalled into the live tree bank without reading text."""
import weakref
import pytest
import torch

from Memory import LTM0, MediumTermMemory, ShortTermMemory, STMChunks as C
from OrderContract import rule_id
from test_cs_sparse_weights import _cs, _mint_row
from test_item14_stm_tree import choice


def reversed_roots(*, method='part', operator=17, orders=(2, 2)):
    owner = _cs(nS=64, order=3)
    store = LTM0(owner.nDim, capacity=32)
    mtm = MediumTermMemory(16, streams=2, concept_dim=owner.nDim)
    basis = torch.eye(owner.nDim)
    # A preceding, unrelated row will be compacted out.
    store.append_idea(basis[-1], trust=.5)
    seats = [_mint_row(owner, order, owner.new_concept()) for order in orders]
    gate = torch.ones(1, dtype=torch.bool)
    clauses = []
    for stream, operands in enumerate(((0, 1), (1, 0))):
        state = C.empty(1, 3, owner.nDim, order_caps=owner._order_caps())
        for operand in operands:
            state, _ = C.deposit(state, basis[operand:operand+1], gate,
                                 row=torch.tensor([seats[operand]]), named=True)
        selected = choice(1, gate, candidate=basis[4+stream:5+stream])
        selected.operator = torch.tensor([operator])
        selected.rule_id = torch.tensor([rule_id(method)])
        state = C.apply_choice(state, selected)
        root = int(C.root(state)[0])
        state[C.TRUTH][0, root] = torch.tensor([.75, .125])
        state[C.WHERE][0, root, 0] = .25
        state[C.WHEN][0, root, 1] = .5
        clauses.append({name: value[0] for name, value in C.clause(state).items()})
    result = store.write_wff(clauses, limit=2, owner=owner)
    return owner, store, mtm, tuple(store.occurrence_of(r) for r in result['roots'])


@pytest.mark.parametrize('orders', [(0, 0), (1, 2), (2, 2)])
def test_recalled_clauses_share_operands_across_sleep_and_release(tmp_path, orders):
    from test_sleep_implicit_raising import _sleep, _reload
    owner, store, mtm, names = reversed_roots(orders=orders)
    original = [store.location(name) for name in names]
    store.compact_rows(range(1, len(store)))
    assert all(store.location(name) == row - 1 for name, row in zip(names, original))
    _sleep(owner, store)
    store = _reload(store, tmp_path / 'trees.pt')
    store._concept_owner = weakref.ref(owner)
    before = len(store), len(store.parts), store.slots.clone()
    working = ShortTermMemory(2, 3, owner.nDim, order_caps=owner._order_caps())
    state = working.recall(store, mtm, stream=0, occurrences=names)
    # The second stream takes the normal ranking and no sentence input.
    state = working.recall(store, mtm, stream=1, query=torch.eye(owner.nDim)[4])
    assert state[C.DEPTH].tolist() == [2, 1]
    assert C.held(state).sum(1).tolist() == [4, 3]
    roots = state[C.ROOTS][0, :2]
    assert C.orders(state)[0, roots].tolist() == list(reversed(orders))
    assert state[C.REFS][0, roots, 0, 1].tolist() == [name[2] for name in names]
    assert state[C.CHILDREN][0, roots[0]].tolist() == state[C.CHILDREN][0, roots[1]].flip(0).tolist()
    assert state[C.TRUTH][0, roots[0]].tolist() == [.75, .125]
    assert state[C.WHERE][0, roots[0], 0] == .25 and state[C.WHEN][0, roots[0], 1] == .5
    assert mtm.pin_count(names[0][2]) == 2
    assert store.recall_into(state, mtm, occurrences=names) is state
    for name in names:
        view = store.tree_reading(store.location(name))
        assert view.category == 'REL' and view.has_rel and not view.s0
    working.set_state(C.dequeue(state, torch.tensor([True, False])))
    assert mtm.pin_count(names[0][2]) == 1
    survivor = working.state[C.BUFFER][0, C.root(working.state)[0]].clone()
    state, _ = C.deposit(working.state, torch.randn(2, owner.nDim), torch.tensor([True, False]))
    assert torch.equal(state[C.BUFFER][0, C.root(state)[0]], survivor)
    assert before[:2] == (len(store), len(store.parts))
    assert torch.equal(before[2], store.slots)
    with pytest.raises(ValueError, match='pinned'):
        store.compact_rows(())
    working.set_state(C.empty(2, 3, owner.nDim, nodes=working.nodes, order_caps=owner._order_caps()))
    assert not mtm.pin_count(names[0][2])
    store.compact_rows(())


def test_no_partial_recall_on_overflow_dangling_or_cyclic_links():
    from RecalledTrees import LEFT
    owner, store, mtm, names = reversed_roots()
    short = C.empty(1, 1, owner.nDim, nodes=8, order_caps=owner._order_caps())
    assert store.recall_into(short, mtm, owner=owner, occurrences=names) is short
    state = C.empty(1, 3, owner.nDim, order_caps=owner._order_caps())
    small = MediumTermMemory(2, streams=1, concept_dim=owner.nDim)
    assert store.recall_into(state, small, owner=owner, occurrences=names) is state
    assert not small.pin_count(names[0][2])
    with pytest.raises(ValueError, match='unavailable'):
        store.recall_into(state, mtm, owner=owner, occurrences=[names[0], 9999])
    store.tree_links[store.location(names[1]), LEFT] = names[1][2]
    with pytest.raises(ValueError, match='cyclic'):
        store.recall_into(state, mtm, owner=owner, occurrences=names)
    assert not mtm.pin_count(names[0][2])
    assert not C.held(state).any()


def test_no_order_witness_even_when_migrating_an_unresolved_legacy_node():
    owner, store, mtm, names = reversed_roots()
    state = {k: v.clone() for k, v in store.state_dict().items() if not k.startswith('tree_')}
    row = store.location(names[0])
    # A witness without an operation identity cannot certify S0.
    state['referent'][row] = torch.tensor([0, 2])
    state['order'] = torch.full((store.capacity,), 2, dtype=torch.int8)
    fresh = LTM0(owner.nDim, capacity=32)
    fresh._concept_owner = weakref.ref(owner)
    fresh.load_state_dict(state)
    assert fresh.referent[row].tolist() == [0, -1]
    assert names[0][2] in fresh.unresolved_trees and fresh.order_of_row(row) == -1
    assert 'order' not in fresh.state_dict()
    with pytest.raises(ValueError, match='unresolved'):
        fresh.recall_into(C.empty(1, 2, owner.nDim, order_caps=owner._order_caps()),
                          mtm, occurrences=names)


def test_invalid_idea_operands_do_not_enter_a_judgment_only_operator():
    owner, store, mtm, names = reversed_roots()
    state = C.empty(1, 2, owner.nDim, order_caps=owner._order_caps())
    state = store.recall_into(state, mtm, occurrences=names[:1], owner=owner)
    clause = {key: value[0] for key, value in C.clause(state).items()}
    # The chooser already blocks this application. Validate the storage
    # boundary independently using a malformed incoming record.
    clause['rule'][clause['root']] = rule_id('conjunction')
    before = len(store)
    with pytest.raises(ValueError, match='invalid tree operand'):
        store.write_wff([clause], owner=owner)
    assert len(store) == before


def test_recalled_judgment_as_a_shared_operand_does_not_become_s0():
    owner, store, mtm, names = reversed_roots()
    state = C.empty(1, 3, owner.nDim, nodes=10, order_caps=owner._order_caps())
    state = store.recall_into(state, mtm, occurrences=names, owner=owner)
    gate = torch.ones(1, dtype=torch.bool)
    for _ in range(2):
        selected = choice(1, gate, candidate=torch.ones(1, owner.nDim))
        selected.operator, selected.rule_id = torch.tensor([18]), torch.tensor([rule_id('modifier')])
        state = C.apply_choice(state, selected)
        if _ == 0:
            child = state[C.CHILDREN][0, C.root(state)[0], 0]
            state = C.resume(state, child.reshape(1), gate)
    clause = {k: v[0] for k, v in C.clause(state).items()}
    root, = store.write_wff([clause], owner=owner)['roots']
    reading = store.tree_reading(root, owner=owner)
    # A modifier keeps its head's category, here the recalled judgment's.
    assert reading.category == 'REL' and reading.has_rel and not reading.s0
    assert reading.order == 2


def test_normal_ranked_reader_installs_children_without_a_text_path():
    from EpisodicMemory import recall, held_rows
    owner, store, _, names = reversed_roots()
    store._concept_owner = weakref.ref(owner)
    frame, = recall(store, torch.eye(owner.nDim)[4], max_records=1)['value']
    assert frame['occurrence'] == names[0]
    assert not store.push_recalled(frame, stream=0, work=None, cache=False)
    state = owner.stm.state
    assert C.held(state).sum() == 3
    assert set(held_rows(store, owner.stm, 0)) == {
        store.location(names[0]), *store.operands_of(store.location(names[0]))}
    assert owner.mtm.pin_count(names[0][2]) == 1


def test_recalled_shared_operands_and_working_root_execute_together():
    from CognitiveState import CognitiveState
    from RootExecution import RootExecutor
    from test_item10_root_execution import assert_same
    owner, store, mtm, names = reversed_roots(method='surface', orders=(0, 0))
    store._concept_owner = weakref.ref(owner)
    working = ShortTermMemory(2, 3, owner.nDim, order_caps=owner._order_caps())
    tree = working.recall(store, mtm, stream=0, occurrences=names)
    tree, _ = C.deposit(tree, torch.ones(2, owner.nDim), torch.tensor([True, False]),
                        row=torch.tensor([0, 0]), named=True)
    executor = RootExecutor([(17, 2, lambda a, b: a + 2*b, 'surface')])
    field = CognitiveState.from_open(torch.zeros(2, owner.nVectors, 2))
    serial = field.execute_roots(tree, executor, ticks=3, concurrent=False)
    parallel = field.execute_roots(tree, executor, ticks=3, concurrent=True)
    assert parallel.ready[0].all()
    assert_same(serial, parallel)
