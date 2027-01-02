import pytest
import torch

from CognitiveState import CognitiveState
from CompactSTM import Forest, polarize


def test_paired_conflict():
    state = CognitiveState.from_open(torch.zeros(1, 1, 2)).temporal(3)
    point = torch.ones(1, 1, 4)
    for poles in torch.eye(2):
        state = state.advance(poles[None, None], point, torch.tensor([True]))
    assert torch.equal(state.points_at(0), state.points_at(1))
    assert torch.equal(state.extension_at(0), state.extension_at(1).flip(-1))
    assert not torch.equal(state.extension_at(0), state.extension_at(1))


def fresh(b=1, d=4):
    return Forest.empty(torch.empty(b, 1), d)


def put(f, x, addr, children=None, *, negative=False, inline=False):
    point = torch.zeros(len(f.clock), f.points.size(-1))
    point[:, x] = 1
    live = torch.ones(len(point), dtype=torch.bool)
    syntax = torch.full_like(f.address, addr)
    evidence = torch.eye(2)[int(negative)].expand(len(point), 2)
    ids = torch.tensor([children]).expand(len(point), -1) if children is not None else None
    result = f.write(point, evidence, live, syntax, children=ids, inline=inline)
    result.check()
    return result.tick(live, point[:, None], syntax)


def test_compact_conflict_and_age():
    f = put(put(fresh(), 0, 0), 0, 1, negative=True)
    p, a, _ = f.read(0)
    q, b, _ = f.read(1)
    field = torch.rand(1, 13, 2)
    assert torch.equal(p, q)
    assert torch.equal(polarize(field, a), polarize(field, b).flip(-1))
    old = f.tick(torch.tensor([True]), f.heads, f.address-1)
    assert (old.activation()[..., 1] < f.activation()[..., 1]).all()
    assert torch.equal(old.read(0)[0], p)
    assert torch.equal(old.read(0)[1], a)


def walk(f, key):
    slot = key.item()
    length = int(f.nodes[0, slot, 0, 1])
    for i in range(length):
        link = f.nodes[:, slot, i, 2:3]
        if link.item():
            yield from walk(f, f.follow(link))
        else:
            yield int(f.points[0, slot, i, :-1].argmax())


@pytest.mark.parametrize('inline', [True, False])
def test_repeated_dog_and_ordered_descents(inline):
    # see=0, dog=1, chase=2, mouse=3. Separate occurrences share a point.
    f = put(put(put(fresh(), 1, 0), 1, 1), 3, 2)
    f = put(f, 2, 3, (1, 2), inline=inline)
    f = put(f, 0, 4, (0, 3))
    assert list(walk(f, f.recent())) == [0, 1, 2, 1, 3]
    assert list(walk(f, f.recent(1))) == [2, 1, 3]
    cue = torch.tensor([[0., 1., 0., 0.]])
    perm = torch.tensor([5, 1, 6, 2, 7, 3, 0, 4])
    g = Forest(*(v[:, perm] if i < 4 else v for i, v in enumerate(f)))
    assert list(walk(g, g.recent())) == list(walk(f, f.recent()))
    for a, b in zip(f.read(f.nearest(cue)[0]), g.read(g.nearest(cue)[0])):
        assert torch.equal(a, b)
    g = put(g, 2, 5)
    f = put(f, 2, 5)
    assert torch.equal(f.read(0)[0], g.read(0)[0])


def test_hard_reset_padding_eviction_and_snapshot():
    from Valuation import Ledger
    f = put(fresh(2), 1, 1)
    f = f.finish(torch.tensor([True, False]))
    assert f.previous().sum(1).tolist() == [1, 0]
    for i in range(14):
        f = put(f, 2, i+2)
    assert f.previous().sum(1).tolist() == [1, 0]
    assert f.activation(False).eq(1).all()
    saved = Ledger()
    saved.forest = f
    restored = Ledger()
    restored.load(saved.save(), True)
    assert all(torch.equal(a, b) for a, b in zip(restored.forest, f))
    restored.reset([True, False])
    assert all(not t[0].any() for t in restored.forest)
    assert all(torch.equal(a[1], b[1]) for a, b in zip(restored.forest, f))
    with pytest.raises(ValueError, match='stale'):
        restored.forest.follow(torch.ones(2, 1, dtype=torch.long))


def test_full_capacity_explicit_error():
    f = put(fresh(), 0, 0)
    for i in range(1, 8):
        f = put(f, 1, i, (i-1, -1))
    with pytest.raises(RuntimeError, match='capacity'):
        put(f, 2, 8, (7, -1))


def test_no_temporal_graph_storage():
    def build(v):
        s = CognitiveState.from_open(torch.empty(2, v, 2)).temporal(64, compact=True)
        assert s.trace is None and s.focus_bank is None and s.syntax_bank is None
        return sum(t.numel()*t.element_size() for t in s.forest)
    assert build(31) == build(1000000)


def test_basic_lattice():
    from CompactSTM import apply_basic
    a, b = torch.rand(2, 77), torch.rand(2, 77)
    assert torch.equal(apply_basic('union', a, b), a.maximum(b))
    assert torch.equal(apply_basic('intersection', a, b), a.minimum(b))
    assert torch.equal(apply_basic('complement', a, b), a*(1.-b))
    assert torch.equal(apply_basic('overlap', a, b), (a*b).sqrt())
    assert torch.equal(apply_basic('part', a.minimum(b), b), b)
    assert not torch.equal(apply_basic('part', a, b), apply_basic('part', b, a))


def test_basic_descent_and_ascent(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from test_item14_tree_operators import supplied
    import CompactSTM
    monkeypatch.setenv('BASICMODEL_STM', 'compact')
    model = lesson(tmp_path, monkeypatch, 'look done act activate union intersection',
                   {'attentionBudget': 12, 'fourCortices': True, 'dualClock': True, 'perceptDelay': True})
    seen = []
    original = CompactSTM.ascend_basic
    def record(owner, bank, pending, current):
        seen.append(pending[:, -1].clone())
        return original(owner, bank, pending, current)
    monkeypatch.setattr(CompactSTM, 'ascend_basic', record)
    try:
        model.eval()
        with torch.no_grad():
            supplied(model, monkeypatch, ['union', 'intersection'] * 20)
            model.conversation([dict(text='bat'), dict(text='bag'), dict(text='cub')])
        assert torch.cat(seen).sum() >= 2
        owner = model._concept_owner()
        assert owner._concept_ring.shape[1] == 2
    finally:
        model.End()


def test_parser_prefix_shared_leaf_and_overflow():
    from Memory import ParseFrontier as C
    from TreeRead import compact_prefix
    # see(dog, chase(dog, mouse)), with the same parser leaf used twice.
    tree = {C.CHILDREN: torch.tensor([[[1, 2], [-1, -1], [1, 3], [-1, -1]]]),
            C.ROWS: torch.arange(4)[None], C.BUFFER: torch.eye(4)[None],
            C.TRUTH: torch.eye(2)[torch.tensor([[0, 1, 0, 1]])],
            C.BLOCK_ENDS: torch.tensor([[4]])}
    point = torch.tensor([[1., 0., 0., 0., 0.]])
    root = torch.tensor([0])
    f = fresh()
    result = compact_prefix(tree, root, point, f, None)
    values, poles, meta, overflow = result
    assert not overflow.any()
    assert values[0, :5, :-1].argmax(1).tolist() == [0, 1, 2, 1, 3]
    assert meta[0, :5, 1].tolist() == [5, 1, 3, 1, 1]
    assert meta[0, :5, 0].tolist() == [0, 1, 2, 5, 6]
    assert torch.equal(poles[:, 1], poles[:, 3])
    f = Forest.empty(point, 4, width=3)
    result = compact_prefix(tree, root, point, f, None)
    with pytest.raises(RuntimeError, match='oversized'):
        f.write(point, poles[:, 0], root == 0, root, witnesses=result).check()


def test_stale_reference_rejected_at_boundary():
    f = put(put(fresh(), 1, 0), 2, 1, (0, -1))
    f.slots[:, 0].zero_()
    with pytest.raises(ValueError, match='stale'):
        f.check()


def test_branch_descent_after_parser_reuse():
    f = put(put(put(fresh(), 1, 0), 1, 1), 3, 2)
    f = put(f, 2, 3, (1, 2), inline=True)
    f = put(f, 0, 4, (0, 3))
    f = f.finish(torch.tensor([True]))
    f = put(f, 3, 4)
    handle = f.read(1)[2]
    for g in (f, Forest(*(t.flip(1) if i < 4 else t for i, t in enumerate(f)))):
        points, emit, nested = g.arguments(handle)
        assert emit.tolist() == [[True, False]]
        assert points[0, 0, :-1].argmax() == 1
        child = g.read(nested[:, 1])[2]
        points, emit, nested = g.arguments(child)
        assert emit.all() and (nested == -1).all()
        assert points[0, :, :-1].argmax(1).tolist() == [1, 3]


def test_ambiguous_cues_and_one_back_are_balanced_and_blind():
    from collections import Counter
    from AgeChart import WORD_PAIRS, degraded_words, previous_sentences
    words = [x for pair in WORD_PAIRS for x in pair]
    for game in (degraded_words, lambda split, count: previous_sentences(split, count, single=True)):
        train, exam = (game(partition, 48) for partition in ('train', 'test'))
        assert len(train) == len(exam) == 48
        assert not set(map(repr, train)).intersection(map(repr, exam))
        for partition in (train, exam):
            assert Counter(q.answer for q in partition) == Counter({word: 6 for word in words})


def test_frozen_lane_ignores_extra_pumps_and_hard_reset_releases_pin():
    f = put(fresh(2), 1, 0).finish(torch.tensor([True, True]))
    live = torch.tensor([True, False])
    for i in range(10):
        point = torch.rand(2, 5)
        g = f.write(point, torch.eye(2), live, torch.full_like(f.address, i))
        g = g.tick(live, point[:, None], torch.full_like(f.address, i))
        assert all(torch.equal(x[1], y[1]) for x, y in zip(f, g))
        f = g
    assert f.previous().sum(1).tolist() == [1, 1]
    g = f.finish(live, live)
    assert all(not t[0].any() for t in g)
    assert all(torch.equal(x[1], y[1]) for x, y in zip(f, g))


def test_temporary_storage_never_materializes_a_graph_per_phrase():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    b, v = 2, 100_003

    class AllocationAudit(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            for t in tree_leaves(output):
                if isinstance(t, torch.Tensor):
                    assert t.numel() < b*8*v*2, (func, t.shape)
            return output

    live = torch.zeros(b, v, 2)
    with AllocationAudit():
        state = CognitiveState.from_open(live).temporal(4, compact=True)
        f = put(state.forest, 1, 0).finish(torch.ones(b, dtype=torch.bool))
        f = put(f, 2, 1)
        key, valid = f.nearest(torch.zeros(b, 4))
        assert valid.all()
        assert polarize(live, f.read(key)[1]).shape == live.shape
        assert f.detached().points.shape[:2] == (b, 8)


@pytest.mark.parametrize('mode', ['full', 'compressed'])
def test_two_input_attention_and_delayed_projection(tmp_path, monkeypatch, mode):
    from test_item18_expect import lesson
    monkeypatch.setenv('BASICMODEL_STM', 'compact')
    monkeypatch.setenv('BASICMODEL_ATTENTION_GRAPH', mode)
    model = lesson(tmp_path, monkeypatch, 'look done act activate recall',
                   {'fourCortices': True, 'attentionHeads': 2, 'dualClock': True,
                    'perceptDelay': True, 'attentionBudget': 8})
    try:
        model.eval()
        attention = model.attention
        net = attention.network
        dim = net.downward.dim
        def forbidden(*a, **kw):
            raise AssertionError('compact attention called the paired contact reader')
        monkeypatch.setattr(net.downward, 'read', forbidden)
        graph = torch.rand(2, net.cortex.rows, 2)
        stm = Forest.empty(graph, dim, heads=2)
        live = torch.ones(2, dtype=torch.bool)
        index = torch.zeros(2, dtype=torch.long)
        point = torch.rand(2, dim+1)
        written = stm.write(point, torch.eye(2), live, index)
        written = written.tick(live, stm.heads, index).finish(live)
        permuted = Forest(*(v.flip(1) if i < 4 else v for i, v in enumerate(written)))
        cortex = graph if mode == 'full' else net.cortex.compress(graph)
        with torch.no_grad():
            heads, orders, bank = attention(cortex, written)
            assert heads.shape == (2, 2, dim) and orders.shape == (2, 2)
            assert ((orders >= 0) & (orders <= net.downward.orders-1)).all()
            assert bank.scores.shape == (2, len(net.critic.names)-1)
            assert bank.idle.shape == (2, 3)
            other_heads, other_orders, other = attention(cortex, permuted)
            assert all(torch.equal(a, b) for a, b in (
                (heads, other_heads), (orders, other_orders), (bank.scores, other.scores),
                (bank.value[0], other.value[0])))
            empty = attention(cortex, stm)[2]
            assert not torch.equal(bank.encoded, empty.encoded)
            assert not torch.equal(bank.value[0], empty.value[0])
            monkeypatch.setattr(net, 'stm_control', 'no-stm')
            blocked = attention(cortex, written)[2]
            assert torch.equal(blocked.value[0], empty.value[0])
            monkeypatch.setattr(net, 'stm_control', 'natural')
            seen = []
            def check(module, args, result):
                field, memory = args
                assert isinstance(memory, Forest)
                assert field.shape[1:] == ((net.cortex.rows, 2) if mode == 'full' else (net.cortex.width,))
                assert len(result) == 3
                seen.append(memory.previous().any().item())
            hook = attention.register_forward_hook(check)
            model.conversation([dict(text='bat'), dict(text='bag')])
            hook.remove()
            assert any(seen) and not seen[0]
    finally:
        model.End()
