"""Ragged ordered roots, shared applications and delay at tick boundaries."""
from types import SimpleNamespace

import pytest
import torch

from CognitiveState import CognitiveState
from Language import SurfaceLayer, _BinaryGrammarOpAdapter
from Memory import STMChunks as C
from OrderContract import rule_id
from RootExecution import RootExecutor


def surface():
    layer = SurfaceLayer(4, 4).double()
    return _BinaryGrammarOpAdapter(layer)


def roots():
    # A and B in reversed roles, a third occurrence of A with a different
    # binding, and a shared application as the left child of a deeper rule.
    batch, capacity, dim = 3, 4, 4
    tree = list(C.empty(batch, capacity, dim, nodes=8, order_caps=(4, 4, 4), dtype=torch.float64))
    tree[C.ROWS][:, :3] = torch.tensor([0, 1, 0])
    tree[C.BUFFER][:, :3] = torch.tensor(
        [[.15, .2, .75, .25], [.6, .4, .3, .9], [.4, .25, .7, .3]])
    tree[C.IDENTITY][:, :3] = torch.tensor([51, 52, 53])
    tree[C.TIMELINE][:, :3] = torch.tensor([2, 2, 3])
    tree[C.CHILDREN][:, 3:7] = torch.tensor([[0, 1], [1, 0], [2, 1], [3, 1]])
    tree[C.OPERATOR][:, 3:7] = 101
    tree[C.RULE][:, 3:7] = rule_id('surface')
    tree[C.CHILDREN][:, 7, 0] = 0
    tree[C.OPERATOR][:, 7] = 102
    tree[C.RULE][:, 7] = rule_id('pending')
    tree[C.BUFFER].requires_grad_()
    from Intensions import positive
    tree[C.INTENSION] = positive(tree[C.BUFFER]).packed()
    positions = torch.tensor([[3, 4, 5, 6], [3, 7, -1, -1], [-1, -1, -1, -1]])
    return C.with_roots(tuple(tree), positions)


def assert_same(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_real_grammar_kernel_and_shared_roles():
    adapter = surface()
    language = SimpleNamespace(
        language_layer=SimpleNamespace(operation_layer=SimpleNamespace(
            pair_rewrites=(False,), bind_rules=(False,), ops=(adapter,), unary_ops=())),
        parts_of_speech=SimpleNamespace(_operation_symbols=torch.tensor([101])),
        _parse_binary_operators=torch.tensor([0]), _parse_unary_operators=torch.empty(0, dtype=torch.long),
        _compose_binary_rules=(SimpleNamespace(method_name='surface'),), _compose_unary_rules=())
    executor = RootExecutor.from_language(language, batch_trainable=True)
    tree = roots()
    field = CognitiveState.from_open(torch.zeros(3, 12, 2))
    calls = []
    with adapter.register_forward_hook(lambda op, args, made: calls.append(len(made))):
        reference = field.execute_roots(tree, executor, ticks=3)
        assert calls == [1] * 10  # Five applications, one bounded call per rail.
        calls.clear()
        run = field.execute_roots(tree, executor, ticks=3, concurrent=True)
        assert calls == [4, 4, 1, 1]  # Two independent rails per ready batch.
    assert_same(reference, run)
    assert run.ready.tolist() == [[True] * 4, [True, False, False, False], [False] * 4]
    assert not run.failed.any()
    assert run.costs[1, 1] == 0  # The pending root stays suspended.
    assert [int(t.advanced.sum()) for t in run.history] == [5, 4, 1]
    assert not run.history[1].complete[0, 3]
    values = run.history[-1].values
    from Intensions import Intension, collapse_edge
    for index, (left, right) in enumerate(((0, 1), (1, 0), (2, 1), (3, 1))):
        first, second = (Intension.from_packed(run.tree[C.INTENSION][0, node]) for node in (left, right))
        expected = Intension(*(adapter(first[rail][None, None], second[rail][None, None])[0, 0] for rail in range(2)))
        assert_same(values[0, index], collapse_edge(expected))
    assert not torch.equal(values[0, 0], values[0, 1])
    assert not torch.equal(values[0, 0], values[0, 2])
    # The old graph and unselected rows stay intact. Re-read the deeper
    # root by symbol without an LTM write, replay or new inventory row.
    assert tree[C.BUFFER][:, 3:].eq(0).all()
    assert not run.tree[C.BUFFER][2, 3:].any()
    cog, view = run.view()
    read = view.read(view.symbols(view.roots[:, 3]))
    assert_same(read[0], values[0, 3])
    assert cog.bind_slots == tree[C.BUFFER].shape[1]
    def gradients(result):
        return torch.autograd.grad(result.history[-1].values.sum(), tree[C.BUFFER])
    g, ref = gradients(run), gradients(reference)
    assert_same(g, ref)
    assert g[0][0, :3].abs().sum(-1).gt(0).all()
    assert not g[0][2].any()  # idle streams contribute no gradient


@pytest.mark.parametrize('concurrent', (False, True))
def test_one_fullgraph_is_independent_of_root_count(concurrent):
    from torch._dynamo.testing import CompileCounter
    table = [(101, 2, surface(), 'surface')]
    executor = RootExecutor(table, batch_trainable=True)
    tree = roots()
    field = CognitiveState.from_open(torch.zeros(3, 12, 2))
    counter = CompileCounter()
    run = torch.compile(executor, backend=counter, fullgraph=True)
    for count in (1, 2, 4, 0):
        selected = (tree[C.ROOTS] >= 0) & (torch.arange(4) < count)
        expected = executor(field, tree, selected, ticks=3, concurrent=False)
        actual = run(field, tree, selected, ticks=3, concurrent=concurrent)
        assert_same(actual, expected)
        def grad(result):
            return torch.autograd.grad(result.history[-1].values.sum(), tree[C.BUFFER])
        assert_same(grad(actual), grad(expected))
    assert counter.frame_count == 1


def test_recurrence_reads_previous_and_publishes_once_per_tick():
    tree = list(C.empty(2, 4, 3, order_caps=(1, 5)))
    tree[C.ROWS][0, :4] = torch.tensor([2, 3, 4, 4])
    tree[C.TRUTH][0, 2:4] = torch.tensor([[.8, .1], [.3, .7]])
    tree = C.with_roots(tuple(tree), torch.tensor([[0, 1, 2, 3], [-1] * 4]))
    delayed = torch.full_like(tree[C.ROWS], -1)
    delayed[0, :2] = torch.tensor([1, 2])
    source = torch.zeros(2, 6, 2)
    source[0, 0] = torch.tensor([.2, .9])
    prior = torch.zeros_like(source)
    prior[0, 1] = source[0, 0]
    field = CognitiveState.from_open(source, previous=prior)
    strict = RootExecutor([], ramsified_orders=True)
    open_ = RootExecutor([], ramsified_orders=False)
    refused = strict(field, tree, dependencies=delayed, ticks=2)
    assert refused.failed[0].tolist() == [True, True, False, False]
    assert (refused.costs[0, :2] == strict.illegal_cost).all()
    assert_same(refused.field.symbols[0, :4], source[0, :4])
    recurring = open_(field, tree, dependencies=delayed, ticks=2, concurrent=True)
    assert_same(recurring, open_(field, tree, dependencies=delayed, ticks=2, concurrent=False))
    compiled = torch.compile(open_, backend='eager', fullgraph=True)
    assert_same(compiled(field, tree, dependencies=delayed, ticks=2, concurrent=True), recurring)
    assert not recurring.failed.any()
    assert not recurring.history[0].symbols[0, 3].any()
    assert_same(recurring.history[0].symbols[0, 2], source[0, 0])
    assert_same(recurring.history[1].symbols[0, 3], source[0, 0])
    assert_same(recurring.field.symbols[0, 4], torch.tensor([.8, .7]))
    assert not recurring.field.symbols[1].any()
    delayed[0] = -1
    delayed[0, 2] = 0
    for executor in (strict, open_):
        lower = executor(field, tree, dependencies=delayed, ticks=1)
        assert not lower.failed.any()
        assert_same(lower.field.symbols[0, 4], torch.tensor([.3, .9]))


def test_wrong_order_or_kernel_fails_once_and_preserves_the_tree():
    tree = roots()
    tree[C.OPERATOR][0, 3] = 712
    tree[C.ROWS][0, 2] = 999
    selection = torch.zeros_like(tree[C.ROOTS], dtype=torch.bool)
    selection[0] = torch.tensor([True, False, True, True])
    executor = RootExecutor([(101, 2, surface(), 'surface')])
    field = CognitiveState.from_open(torch.zeros(3, 12, 2))
    result = executor(field, tree, selection, ticks=3, concurrent=True)
    assert_same(result.failed, selection)
    assert_same(result.costs, selection.double() * executor.illegal_cost)
    assert_same(result.tree, tree)
    assert_same(result.field, field)


def test_pending_is_closed_only_for_the_consuming_application():
    tree = roots()
    # Node 7 is pending. Node 5 consumes it. Node 6 is an unrelated
    # operator over the same pending child and must remain open.
    tree[C.CHILDREN][0, 5:7] = torch.tensor([[1, 7], [1, 7]])
    tree[C.RULE][0, 5] = rule_id('modifier')
    tree[C.OPERATOR][0, 5] = 103
    positions = tree[C.ROOTS].clone()
    positions[0] = torch.tensor([7, 5, 6, -1])
    tree = C.with_roots(tree, positions)
    field = CognitiveState.from_open(torch.zeros(3, 12, 2))
    executor = RootExecutor([(101, 2, surface(), 'surface')])
    result = executor(field, tree, ticks=3, concurrent=True)
    assert not result.failed.any()
    assert result.ready[0].tolist() == [False, True, False, False]
    assert_same(result.tree[C.CHILDREN], tree[C.CHILDREN])


def test_recalled_reversed_clauses_run_beside_a_local_root_after_sleep(tmp_path):
    from Language import PartLayer
    from test_item10_direct_recall import reversed_roots
    from test_sleep_implicit_raising import _sleep, _reload

    owner, store, mtm, names = reversed_roots(orders=(1, 2))
    store.compact_rows(range(1, len(store)))
    _sleep(owner, store)
    store = _reload(store, tmp_path / 'executable.pt')
    durable = store.slots.clone()
    state = C.empty(1, 3, owner.nDim, nodes=8, order_caps=owner._order_caps())
    state = store.recall_into(state, mtm, owner=owner, occurrences=names)
    first = C.vine(state)[0, 0]
    child = state[C.CHILDREN][0, first, 0]
    row = state[C.ROWS][0, child]
    state, _ = C.deposit(state, torch.eye(owner.nDim)[3:4], torch.tensor([True]),
                         row=row[None], activation=torch.tensor([.75]))
    field = CognitiveState.from_open(torch.zeros(1, owner.nVectors, 2))
    executor = RootExecutor([(17, 2, _BinaryGrammarOpAdapter(PartLayer()), 'part')])
    outcome = field.execute_roots(state, executor, ticks=2, concurrent=True)
    assert_same(outcome, field.execute_roots(state, executor, ticks=2))
    assert outcome.ready.all()
    assert outcome.field.symbols[0, row, 0] == .75
    _, view = outcome.view()
    symbols = view.symbols(view.roots)
    assert_same(view.read(symbols[:, 0]), torch.eye(owner.nDim)[1:2])
    assert_same(view.read(symbols[:, 1]), torch.eye(owner.nDim)[0:1])
    assert_same(view.read(symbols[:, 2]), torch.eye(owner.nDim)[3:4])
    assert view.order(symbols[:, 0]).item() == 2
    assert view.order(symbols[:, 1]).item() == 1
    assert_same(store.slots, durable)
    assert_same(outcome.tree[C.REFS], state[C.REFS])
    assert [mtm.pin_count(name[2]) for name in names] == [1, 1]


def test_sigma_pi_dispatch_and_gradients_over_one_shared_bank():
    """Microbenchmark. The same three ticks and two active streams in both modes."""
    import time
    from SigmaPi4 import SigmaPi4Layer

    class Pair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = SigmaPi4Layer(8, 8, 4, reduce_output=True).double()

        def forward(self, left, right):
            positive = torch.cat((left, right), dim=-1)
            return self.layer(torch.stack((positive, 1 - positive), -2))

    tree = roots()
    pair = Pair()
    table = [(101, 2, pair, 'surface')]
    executor = RootExecutor(table, batch_trainable=True)
    field = CognitiveState.from_open(torch.zeros(3, 12, 2))
    results = []
    for concurrent, calls in ((False, 5), (True, 2)):
        pi, sigma = [], []
        with (pair.layer.pi.register_forward_hook(lambda *args: pi.append(1)),
              pair.layer.sigma.register_forward_hook(lambda *args: sigma.append(1))):
            run = executor(field, tree, ticks=3, concurrent=concurrent)
        assert len(pi) == len(sigma) == 2 * calls
        leaf_and_weights = (tree[C.BUFFER], *pair.parameters())
        gradients = torch.autograd.grad(run.history[-1].values.sum(), leaf_and_weights)
        results.append((run, gradients))
        with torch.no_grad():
            repeats = 20
            start = time.perf_counter()
            for _ in range(repeats):
                executor(field, tree, ticks=3, concurrent=concurrent)
            elapsed = time.perf_counter() - start
        advances = sum(int(t.advanced.sum()) for t in run.history)
        print(f'concurrent={concurrent} ticks=3 nodes={advances} pi={len(pi)} sigma={len(sigma)} '
              f'active_streams_per_second={2 * repeats / elapsed:.1f}')
    torch.testing.assert_close(*results)
    exact = RootExecutor(table)(field, tree, ticks=3, concurrent=True)
    grads = torch.autograd.grad(exact.history[-1].values.sum(), leaf_and_weights)
    assert_same((exact, grads), results[0])


def mixed_bank(batch):
    """Two reversed LTM clauses, a working reference and a competing local write."""
    from Language import PartLayer
    from test_item10_direct_recall import reversed_roots

    owner, store, mtm, names = reversed_roots(orders=(1, 2))
    tree = C.empty(1, 4, owner.nDim, nodes=8, order_caps=owner._order_caps())
    tree = store.recall_into(tree, mtm, owner=owner, occurrences=names)
    first, second = C.vine(tree)[0, :2]
    child = tree[C.CHILDREN][0, first, 0]
    assert child == tree[C.CHILDREN][0, second, 1]
    tree = C.with_roots(tree, torch.tensor([[first, second, child, -1]]))
    seat = tree[C.ROWS][0, child]
    tree, _ = C.deposit(tree, torch.eye(owner.nDim)[3:4], torch.tensor([True]),
                        row=seat[None], activation=torch.tensor([.75]))
    # Replicate the admitted bank, never alias stream storage.
    tree = tuple(t.repeat(batch, *([1] * (t.ndim - 1))) if torch.is_tensor(t) and t.ndim else t
                 for t in tree)
    tree[C.BUFFER].requires_grad_()
    from Intensions import positive
    tree = list(tree)
    tree[C.INTENSION] = positive(tree[C.BUFFER]).packed()
    tree = tuple(tree)
    tree[C.TRUTH].requires_grad_()
    field = CognitiveState.from_open(torch.zeros(batch, owner.nVectors, 2, requires_grad=True),
                                     previous=torch.rand(batch, owner.nVectors, 2, requires_grad=True))
    deps = torch.full_like(tree[C.ROWS], -1)
    deps[:, child] = seat
    executor = RootExecutor([(17, 2, _BinaryGrammarOpAdapter(PartLayer()), 'part')],
                            ramsified_orders=False)
    return field, tree, deps, executor, store, mtm, names


def test_mixed_bank_exact_ticks_and_backward():
    field, tree, deps, execute, store, mtm, names = mixed_bank(4)
    assert not execute.ordered  # AOT exercises the concurrent kernel path.
    before = [x.clone() for x in store.buffers()]
    held = [mtm.pin_count(name[2]) for name in names]
    compiled = torch.compile(execute, backend='aot_eager', fullgraph=True)
    selected = torch.arange(4)[None] < torch.tensor([[0], [1], [2], [4]])

    def run(fn, concurrent):
        out = fn(field, tree, selected, dependencies=deps, ticks=2, concurrent=concurrent)
        objective = sum(t.values.sum() + t.symbols.sum() for t in out.history)
        grads = torch.autograd.grad(objective, (tree[C.BUFFER], tree[C.TRUTH], field.symbols, field.previous))
        assert grads[0].any() and grads[3].any() and not grads[0][0].any()
        assert_same(before, list(store.buffers()))
        assert held == [mtm.pin_count(name[2]) for name in names]
        return out, grads

    reference = run(execute, False)
    assert_same(reference[0].ready, selected)
    assert not reference[0].failed.any()
    for fn, concurrent in ((execute, True), (compiled, False), (compiled, True)):
        assert_same(run(fn, concurrent), reference)

    # A broken edge on one recalled application must not poison its sibling.
    tree[C.OPERATOR][2, C.vine(tree)[2, 0]] = 712
    broken = run(execute, False)
    assert broken[0].failed.sum() == 1 and broken[0].failed[2, 0]
    assert broken[0].costs[2, 0] == execute.illegal_cost
    assert broken[0].ready[2, 1]
    assert_same(run(compiled, True), broken)


def test_automatic_close_matches_tick_execution_without_host_dispatch():
    from HostReads import HostReads, accelerator_rules
    from TreeEvaluation import compiled
    adapter = surface()
    language = SimpleNamespace(
        language_layer=SimpleNamespace(operation_layer=SimpleNamespace(
            pair_rewrites=(False,), bind_rules=(False,), ops=(adapter,), unary_ops=())),
        parts_of_speech=SimpleNamespace(_operation_symbols=torch.tensor([101])),
        _parse_binary_operators=torch.tensor([0]), _parse_unary_operators=torch.empty(0, dtype=torch.long),
        _compose_binary_rules=(SimpleNamespace(method_name='surface'),), _compose_unary_rules=())
    executor = RootExecutor.from_language(language)
    tree = roots()
    tree[C.ACTIVATIONS].fill_(.6)
    tree[C.ROWS][:, 3:7] = 2
    field = CognitiveState.from_open(torch.zeros(3, 12, 2))
    for present in (torch.tensor([True, False, False]), torch.tensor([False, False, True])):
        if present[0]:
            expected = executor(field, tree, (C.vine(tree) >= 0) & present[:, None],
                                ticks=8, concurrent=True, settle=True)
            ref_field, ref_tree = expected.field, expected.tree
        else:
            ref_field, ref_tree = field, compiled(language, tree)
        with accelerator_rules(), HostReads() as census:
            out, updated = executor.automatic(language, field, tree, present)
        census.assert_boundary()
        assert_same(out, ref_field)
        assert_same(updated, ref_tree)
        assert_same(torch.autograd.grad(updated[C.BUFFER].sum(), tree[C.BUFFER]),
                    torch.autograd.grad(ref_tree[C.BUFFER].sum(), tree[C.BUFFER]))
