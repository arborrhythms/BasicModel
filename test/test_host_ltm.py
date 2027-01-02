"""Admission and deterministic recall with a deliberately undersized MTM."""
import copy
import time

import pytest
import torch

from Memory import memory_candidates
from MemoryCache import empty_requests, stage_recall, submit


def test_merge_before_overflow():
    cues = torch.arange(66.).view(-1, 1)
    state = empty_requests(cues)
    state = submit(state, cues[:64], torch.ones(64, dtype=torch.bool))
    values, valid, dropped = submit(state, cues[[0, 64, 65]], torch.tensor([True, True, False]))
    assert valid.all() and dropped.item() == 1
    assert values[:, 0].tolist() == [*range(2, 64), 0, 64]


@pytest.fixture
def small(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, ltm_capacity=32)
    mtm = model._concept_owner().mtm
    mtm.resident_rows = 6
    object.__setattr__(mtm, 'idea_cache', None)
    d = model.ltm
    for point in torch.eye(d.nDim)[:12]:
        d.append_idea(point, trust=.5)
    yield model, mtm, d
    model.End()


def ask(cache, q):
    cache.requests = submit(cache.requests, q, torch.ones(len(q), dtype=torch.bool))


def read(d, cache, q):
    names, bank, state = stage_recall(d, cache.store, None, None, len(q))
    for _ in range(2):
        _, _, _, w, _, used, row, available = memory_candidates(q, bank, state)
        assert available.all()
        state = w, used
        yield [names[i] for i in row.tolist()]


def test_next_brick_all_lanes_full_and_pinned(small):
    model, mtm, d = small
    q = d.slots[:1].clone()
    with mtm.resident_ideas(model):
        cache = mtm.idea_cache
        assert cache.store.capacity == 6
        assert d.row_name(0) not in next(read(d, cache, q))
        ask(cache, q)
    d.activity[0] = 0.
    with mtm.resident_ideas(model):
        assert cache.store.pinned[cache.store.index_of_row(d.row_name(0))]
        assert list(read(d, cache, q.expand(2, -1))) == [[d.row_name(0)] * 2] * 2
        for i in range(6 - len(cache.store)):
            cache.store.append_idea(q[0] + i + 2., trust=.5)
        assert len(cache.store) == 6 and cache.store.index_of_row(d.row_name(0)) is not None
    assert not cache.store.pinned.any()


def test_rejection_rolls_back_and_own_brick_is_searchable(small):
    model, mtm, d = small
    q = d.slots[:1] + 3.
    with mtm.resident_ideas(model):
        cache = mtm.idea_cache
    before = tuple(cache.store._occupied_names()[2])
    with pytest.raises(RuntimeError, match='reject'):
        with mtm.resident_ideas(model):
            cache.store.weight[0] += 1.
            cache.store.append_idea(q[0], trust=.6)
            ask(cache, q)
            raise RuntimeError('reject')
    assert cache.requests is None and len(d) == 12
    assert tuple(cache.store._occupied_names()[2]) == before
    assert cache.store.weight[0] == d.weight[d.index_of_row(before[0])]
    with mtm.resident_ideas(model):
        name = cache.store.row_name(cache.store.append_idea(q[0], trust=.6))
        ask(cache, q)
    assert cache.store.pinned[cache.store.index_of_row(name)]
    assert d.trust[d.index_of_row(name)] == .6


def test_slow_search_resume_and_held_answers(small, monkeypatch):
    model, mtm, d = small
    with mtm.resident_ideas(model):
        cache = mtm.idea_cache
        ask(cache, d.slots[:8])
    assert cache.last['held'] > 0
    saved = copy.deepcopy(d.state_dict())

    def continuation():
        results = []
        for _ in range(3):
            with mtm.resident_ideas(model):
                c = mtm.idea_cache
                results.append((list(read(d, c, d.slots[:8])), c.store.pinned.tolist()))
                ask(c, d.slots[:1])
        return results

    expected = continuation()
    final = copy.deepcopy(d.state_dict())
    d.load_state_dict(saved)
    object.__setattr__(mtm, 'idea_cache', None)
    import MemoryCache
    search = MemoryCache.search_host
    def slow(*args):
        time.sleep(.02)
        return search(*args)
    monkeypatch.setattr(MemoryCache, 'search_host', slow)
    assert continuation() == expected
    for key, value in final.items():
        assert torch.equal(d.state_dict()[key], value), key


def test_real_walk_queues_recall_and_marks_only_the_used_row(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read as run
    from test_item14_tree_operators import supplied
    model = lesson(tmp_path, monkeypatch, 'look done act activate store recall', {'attentionBudget': 8})
    try:
        d = model.ltm
        mtm = model._concept_owner().mtm
        mtm.resident_rows = 8
        for p in torch.eye(d.nDim)[:12]:
            d.append_idea(p, trust=.5)
        d.weight[:12] = torch.linspace(.1, .9, 12)
        before = d.weight[:12].clone()
        supplied(model, monkeypatch, ['recall'])
        with torch.no_grad():
            run(model, 'alpha')
        assert mtm.idea_cache.last['requests'] == 1
        assert d.residence[:, 1].count_nonzero() == 1
        assert torch.equal(d.weight[:12], before)
    finally:
        model.End()


def test_all_resident_and_empty_banks(small):
    model, mtm, d = small
    d.reset()
    with mtm.resident_ideas(model):
        c = mtm.idea_cache
        assert c.requests is None
        _, bank, state = stage_recall(d, c.store, None, None, 1)
        assert not memory_candidates(d.slots[:1], bank, state)[-1].any()
        c.store.append_idea(torch.ones(d.nDim), trust=.5)
    with mtm.resident_ideas(model):
        assert c.requests is None
        assert list(read(d, c, -100 * d.slots[:1])) == [[d.row_name(0)]] * 2


def test_constituent_and_parent_admitted_together(small):
    from Memory import OCCURRENCE
    model, mtm, d = small
    d.parts.add((OCCURRENCE, d.row_name(0)), (OCCURRENCE, d.row_name(1)), truth_plus=1., position=0)
    with mtm.resident_ideas(model):
        c = mtm.idea_cache
        assert c.store.index_of_row(d.row_name(0)) is None
        ask(c, d.slots[:1])
    with mtm.resident_ideas(model):
        for row in (0, 1):
            assert c.store.pinned[c.store.index_of_row(d.row_name(row))]
        assert list(read(d, c, d.slots[:1])) == [[d.row_name(1)]] * 2
