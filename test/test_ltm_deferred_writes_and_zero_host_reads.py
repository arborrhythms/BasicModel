"""Unit tests for MereologicalCodes.derive caching, zero-host-read Memory.Relations, and LTM write deferral."""
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(ROOT / "bin"))
if str(ROOT / "test") not in sys.path:
    sys.path.insert(0, str(ROOT / "test"))


@contextmanager
def count_host_reads():
    """Count Tensor.__bool__, Tensor.tolist, and Tensor.item calls inside a block."""
    counts = {"bool": 0, "tolist": 0, "item": 0}
    orig_bool = torch.Tensor.__bool__
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item

    def tracked_bool(self):
        counts["bool"] += 1
        return orig_bool(self)

    def tracked_tolist(self):
        counts["tolist"] += 1
        return orig_tolist(self)

    def tracked_item(self):
        counts["item"] += 1
        return orig_item(self)

    torch.Tensor.__bool__ = tracked_bool
    torch.Tensor.tolist = tracked_tolist
    torch.Tensor.item = tracked_item
    try:
        yield counts
    finally:
        torch.Tensor.__bool__ = orig_bool
        torch.Tensor.tolist = orig_tolist
        torch.Tensor.item = orig_item


def test_mereological_derive_cached_lookup_matches_exactly_with_zero_host_reads(monkeypatch):
    from test_review13_subspaces import fixture, word
    import PerceptCollections

    cs, cb, ps, alloc = fixture()
    a = word(cs, [(4, 0.75), (7, -0.25)])
    b = word(cs, [((4, 7), 1.0)])
    rows = torch.tensor([a, b], dtype=torch.long)

    # First compute exact uncached reference values and warm begin_forward().
    cb.mereology._form_valid.zero_()
    expected_pair = cb.mereology.derive(rows).clone()
    expected_all = cb.mereology.derive(slice(None)).clone()
    expected_scalar = cb.mereology.derive(a).clone()

    cb.mereology.begin_forward()
    assert cb.mereology._w_cache_state is not None

    # No percept collections exist -> definitions() must short-circuit without order_zero_reads().
    called_o0 = []
    orig_o0 = cs.order_zero_reads
    monkeypatch.setattr(cs, "order_zero_reads", lambda: called_o0.append(1) or orig_o0())
    assert PerceptCollections.definitions(cs) == {}
    assert called_o0 == []

    # Repeated intra-sentence lookups via lookup_rows / getW perform 0 host reads.
    with count_host_reads() as counts:
        got_pair = cb.lookup_rows(rows)
        got_streamed = cb.lookup_rows(rows[None].expand(2, -1), streams=True)
        got_scalar = cb.lookup_rows(a)
        got_w = cb.getW()
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert torch.equal(got_pair, expected_pair)
    assert torch.equal(got_streamed, expected_pair[None].expand(2, -1, -1))
    assert torch.equal(got_scalar, expected_scalar)
    assert torch.equal(got_w, expected_all)

    # Mutating placement + trust.lengths hits Fast Path 2 with 0 host reads and matches fresh derive().
    with torch.no_grad():
        cb.mereology.placement[a, 0] = 0.6
        cb.trust.lengths[a, 0] = 0.5
    with count_host_reads() as counts2:
        updated = cb.lookup_rows(rows)
    assert counts2 == {"bool": 0, "tolist": 0, "item": 0}
    cb.mereology._auto_resync = False
    cb.mereology._w_cache_state = None
    cb.mereology._form_valid.zero_()
    fresh = cb.mereology.derive(rows)
    assert torch.equal(updated, fresh)

    # Mutating native perceptual codebook also re-syncs accurately.
    cb.mereology.begin_forward()
    assert cb.mereology._w_cache_state is not None
    with torch.no_grad():
        ps.W[4, 1] += 0.15
    recomputed = cb.lookup_rows(rows)
    cb.mereology._auto_resync = False
    cb.mereology._w_cache_state = None
    cb.mereology._form_valid.zero_()
    fresh2 = cb.mereology.derive(rows)
    assert torch.equal(recomputed, fresh2)


def test_relations_remove_retain_and_mtm_links_do_zero_host_reads():
    from Memory import LTM1, MTM1, MTMLinks, SYMBOL, LINK_IDENTITY, LINK_PENDING, _cache_inc_link, _cache_dec_link, _cache_clear_kind

    rel = LTM1(capacity=32)
    r1 = rel.add(10, 20, truth_plus=1.0)
    r2 = rel.add(20, 30, truth_plus=1.0)
    r3 = rel.add((rel.RELATION, r1), (rel.RELATION, r2), ref_kinds=(rel.RELATION, rel.RELATION), truth_plus=0.5)
    assert len(rel) == 3
    epoch_before = rel._symbol_epoch

    # Remove leaf-independent parent relation r3 via remove() -> zero host reads.
    with count_host_reads() as counts:
        rel.remove((rel.RELATION, r1), (rel.RELATION, r2))
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert len(rel) == 2 and not rel.contains(r3) and rel.contains(r1) and rel.contains(r2)
    assert rel._symbol_epoch == epoch_before

    # Re-add r3 and test retain() directly -> zero host reads.
    r3 = rel.add((rel.RELATION, r1), (rel.RELATION, r2), ref_kinds=(rel.RELATION, rel.RELATION), truth_plus=0.5)
    assert len(rel) == 3
    with count_host_reads() as counts:
        rel.retain([r1, r2])
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert len(rel) == 2 and not rel.contains(r3) and rel.contains(r1) and rel.contains(r2)
    assert rel._symbol_epoch == epoch_before

    # Now remove a SYMBOL->SYMBOL edge: zero host reads, increments _symbol_epoch, updates relation_order.
    with count_host_reads() as counts:
        rel.remove(10, 20)
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert len(rel) == 1 and rel.find(10, 20) is None and rel.find(20, 30) == r2
    assert rel._symbol_epoch == epoch_before + 1
    assert rel.relation_order[0].item() == r2 and rel.relation_order[1].item() == -1

    # Also test remove_symbol on indexed endpoints with zero host reads.
    rel.add(40, 50, truth_plus=1.0)
    with count_host_reads() as counts:
        rel.remove_symbol(50)
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert len(rel) == 1 and rel.find(40, 50) is None

    # Test MTMLinks _cache_dec_link and _cache_clear_kind with zero host reads.
    links = MTMLinks(capacity=32)
    pool = SimpleNamespace(_cache=SimpleNamespace(parts=links))
    _cache_inc_link(pool, (SYMBOL, 1), (SYMBOL, 2), LINK_IDENTITY)
    _cache_inc_link(pool, (SYMBOL, 3), (SYMBOL, 4), LINK_PENDING)
    _cache_inc_link(pool, (SYMBOL, 5), (SYMBOL, 6), LINK_IDENTITY)
    links._index()
    links._sort()

    with count_host_reads() as counts:
        _cache_dec_link(pool, (SYMBOL, 1), (SYMBOL, 2), LINK_IDENTITY)
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert links.find((SYMBOL, 1), (SYMBOL, 2)) is None

    with count_host_reads() as counts:
        _cache_clear_kind(pool, LINK_PENDING)
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert links.find((SYMBOL, 3), (SYMBOL, 4)) is None
    assert links.find((SYMBOL, 5), (SYMBOL, 6)) is not None

    # MTM1 retains the same inherited zero-host-read behavior.
    mtm1 = MTM1(capacity=16, strength=1.0)
    e = mtm1.add(7, 8, truth_plus=1.0)
    assert e is not None
    with count_host_reads() as counts:
        mtm1.remove(7, 8)
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert len(mtm1) == 0


def test_ltm_read_only_during_sentence_and_flushed_at_reset():
    from Memory import LTM0, StagedIdeas
    import MemoryActivity
    from Language import SymbolSpace

    store = LTM0(nDim=20, capacity=16, percept_width=16, relation_capacity=32, episodic_concepts=2)
    p0 = torch.zeros(20)
    p0[0] = 1.0
    p1 = torch.zeros(20)
    p1[1] = 1.0
    r0 = store.append_idea(p0, trust=0.8)
    n0 = store.row_name(r0)
    rel0 = store.parts.add(11, 12, truth_plus=1.0)
    act_before = float(store.activity[r0])

    ss = SimpleNamespace(
        ltm_store=store,
        _clear_word_references=lambda batch=None: None,
        subspace=SimpleNamespace(Reset=lambda batch=None, hard=True: None),
    )

    with store.read_only_sentence():
        # Reads remain allowed and see existing LTM state.
        assert store.location(('ltm', store.address_domain, n0)) == r0
        assert store.parts.find(11, 12) == rel0

        # LTM writes during the sentence are deferred, NOT written immediately.
        ret = store.append_idea(p1, trust=0.9)
        assert ret is None
        rel_ret = store.parts.add(21, 22, truth_plus=0.75)
        assert rel_ret is None
        store.parts.remove(11, 12)
        MemoryActivity.accessed(store, r0)

        assert len(store) == 1
        assert len(store.parts) == 1 and store.parts.contains(rel0)
        assert float(store.activity[r0]) == act_before
        assert len(store.pending_writes) == 4

    # Exiting read_only_sentence preserves pending writes until between-sentence Reset().
    assert not store.writes_deferred
    assert len(store) == 1
    assert len(store.pending_writes) == 4

    # Calling SymbolSpace.Reset(hard=False) (between-sentence soft reset) flushes all queued writes in order.
    SymbolSpace.Reset(ss, batch=0, hard=False)
    assert len(store.pending_writes) == 0
    assert len(store) == 2
    assert store.parts.find(11, 12) is None
    assert store.parts.find(21, 22) is not None
    assert float(store.activity[r0]) > act_before

    # StagedIdeas (MTM) is NOT made read-only even if defer_writes is called on parent or itself.
    from Memory import MediumTermMemory
    mtm = MediumTermMemory(capacity=8, n_vectors=16)
    staged = mtm.staging_store(store)
    staged.defer_writes(True)
    with store.read_only_sentence():
        idx = staged.append_idea(p1, trust=0.5)
        assert idx == 0 and len(staged) == 1
        assert len(store.pending_writes) == 0

    # Deferred retain_idea_batch + written_complete replays retained rows cleanly on flush.
    staged.row_names[0] = 77
    staged.referent[0] = 88
    rows_arg = torch.tensor([0], dtype=torch.long)
    names_arg = staged.row_names[rows_arg]
    refs_arg = staged.referent[rows_arg]
    called_rows = []
    orig_wc = MemoryActivity.written_complete

    def track_wc(target_store, rows):
        if target_store is store and not store.writes_deferred:
            called_rows.append(list(rows))
        return orig_wc(target_store, rows)

    orig_mod_wc = MemoryActivity.written_complete
    MemoryActivity.written_complete = track_wc
    try:
        with store.read_only_sentence():
            retained = store.retain_idea_batch([(staged, rows_arg, names_arg, refs_arg)], written=True)
            assert len(retained) == 0
            orig_mod_wc(store, retained)
            assert len(store) == 2
        flushed = store.flush_pending_writes()
        assert flushed == 2
        assert len(store) == 3
        assert called_rows == [[2]]
    finally:
        MemoryActivity.written_complete = orig_mod_wc
