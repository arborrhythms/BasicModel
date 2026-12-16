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


def test_relations_remove_and_retain_do_zero_host_reads():
    from Memory import Relations

    rel = Relations(capacity=32)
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


def test_ltm_read_only_during_sentence_and_flushed_at_reset():
    from Memory import Ideas, LongTermMemory
    import MemoryActivity
    from Language import SymbolSpace

    store = LongTermMemory(nDim=20, capacity=16, percept_width=16, relation_capacity=32, episodic_concepts=2)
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

    # Working Ideas stores are NOT made read-only even during read_only_sentence().
    working = Ideas(20, capacity=16, percept_width=16, relation_capacity=32, episodic_concepts=2,
                    address_domain='stm-v1', working=True)
    with store.read_only_sentence():
        idx = working.append_idea(p1, trust=0.5)
        assert idx == 0 and len(working) == 1
        assert len(store.pending_writes) == 0

    # Deferred retain_idea_batch + written_complete replays retained rows cleanly on flush.
    working.row_names[0] = 77
    working.referent[0] = 88
    rows_arg = torch.tensor([0], dtype=torch.long)
    names_arg = working.row_names[rows_arg]
    refs_arg = working.referent[rows_arg]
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
            retained = store.retain_idea_batch([(working, rows_arg, names_arg, refs_arg)], written=True)
            assert len(retained) == 0
            orig_mod_wc(store, retained)
            assert len(store) == 2
        flushed = store.flush_pending_writes()
        assert flushed == 2
        assert len(store) == 3
        assert called_rows == [[2]]
    finally:
        MemoryActivity.written_complete = orig_mod_wc


def test_relation_tables_are_device_masks_and_close_nested_removal_without_reads():
    from Memory import Relations
    rel = Relations(capacity=64)
    a = rel.add(40, 41, truth_plus=1.0)
    b = rel.add(42, 43, truth_plus=1.0)
    ab = rel.add((rel.RELATION, a), (rel.RELATION, b), ref_kinds=(rel.RELATION, rel.RELATION))
    top = rel.add((rel.RELATION, ab), 44, ref_kinds=(rel.RELATION, rel.SYMBOL))
    keep = rel.add(45, 46, truth_plus=1.0)
    hop = rel.add_transition(7, 8)
    # The transition is a relation row, marked on the device and read as no part.
    assert bool(rel.transition[hop]) and rel.transition_rows() == frozenset({hop})
    assert rel.parts((rel.OCCURRENCE, 8)) == () and rel.wholes((rel.OCCURRENCE, 7)) == ()
    assert rel.rows_referencing(rel.SYMBOL, 41) == (a,)
    assert rel.match_rows((rel.SYMBOL, 40), (rel.SYMBOL, 41)).nonzero().flatten().tolist() == [a]
    epoch = rel._symbol_epoch
    # Removing symbol 41 takes its pair and both relations built over it.
    with count_host_reads() as counts:
        rel.remove_symbol(41)
    assert counts == {"bool": 0, "tolist": 0, "item": 0}
    assert len(rel) == 3
    assert not any(rel.contains(row) for row in (a, ab, top))
    assert rel.contains(b) and rel.contains(keep) and rel.contains(hop)
    assert rel._symbol_epoch == epoch + 1
    order = rel.relation_order[:len(rel)].tolist()
    assert sorted(order) == sorted([b, keep, hop]) and rel.relation_order[len(rel)].item() == -1
    # Cold views agree with the device table, including across a checkpoint.
    state = rel.state_dict()
    restored = Relations(capacity=64)
    restored.load_state_dict(state)
    assert restored._endpoints == rel._endpoints and restored.transition_rows() == frozenset({hop})
