"""Stage 2B tests: unified flat M0/M1 memory tensors, MTM ObjectStore timelines, and STM flat_view."""
import torch
import pytest


def test_ltm0_order_views_checkpoint_migration_and_inner_product_recall():
    from EpisodicMemory import query as episode_query
    from Memory import IDENTITY, LTM0, OCCURRENCE, SYMBOL

    torch.manual_seed(0)
    # Use content width + WHERE_WIRES(12) + 4 = 32 so where/when bands exist natively.
    D = 32
    store = LTM0(D, capacity=8, percept_width=D, episodic_concepts=0)
    assert 'order' in store.columns
    assert store.episodic_capacity == 0

    vec_a = torch.zeros(D)
    vec_a[:4] = torch.tensor([1.0, 0.2, 0.0, 0.0])
    vec_a[16:28] = torch.tensor([1.0] + [0.0] * 11)   # where band
    vec_a[28:32] = torch.tensor([0.1, 0.0, 0.0, 0.0])  # when band at t0

    vec_b = torch.zeros(D)
    vec_b[:4] = torch.tensor([0.0, 0.0, 1.0, 0.3])
    vec_b[16:28] = torch.tensor([0.0, 1.0] + [0.0] * 10)
    vec_b[28:32] = torch.tensor([0.9, 0.0, 0.0, 0.0])  # when band at t1

    row_a = store.append_idea(vec_a, trust=0.8, referent=('sym', 5), order=0)
    row_b = store.append_idea(vec_b, trust=-0.6, referent=('id', 9), order=2)

    assert int(store.order[row_a]) == 0
    assert int(store.order[row_b]) == 2
    assert store.intension.data_ptr() == store.slots.data_ptr()
    torch.testing.assert_close(store.evidence[row_a], torch.tensor([0.8, 0.0]))
    torch.testing.assert_close(store.evidence[row_b], torch.tensor([0.0, 0.6]))
    assert int(store.concept_ids[row_a]) == 5 and int(store.concept_ids[row_b]) == -1
    assert int(store.identity_ids[row_b]) == 9 and int(store.identity_ids[row_a]) == -1

    # Inner-product recall without and with .when filter.
    scores, idx = store.recall_intension(store.slots[row_b], top_k=2)
    assert int(idx[0]) == row_b and float(scores[0]) > 0.99

    scores_raw, idx_raw = store.recall_intension(vec_b, top_k=2)
    assert int(idx_raw[0]) == row_b and float(scores_raw[0]) > 0.8 and float(scores_raw[0]) > float(scores_raw[1])

    scores_w, idx_w = store.recall_intension(
        store.slots[row_a], top_k=2, where=store.slots[row_a, 16:28], when=store.slots[row_a, 28:32])
    assert int(idx_w[0]) == row_a and float(scores_w[0]) > 0.99

    # Batched query [B, D]
    bs, bi = store.recall_intension(torch.stack((vec_a, vec_b)), top_k=1)
    assert bi.squeeze(-1).tolist() == [row_a, row_b]
    assert bs.shape == (2, 1)

    # EpisodicMemory.query routes tensor intension queries via recall_intension when episodic_capacity == 0.
    qres = episode_query(store, vec_b, max_records=2)
    assert len(qres['value']) == 2
    assert qres['value'][0]['index'] == row_b

    # Backward-compatible strict load when checkpoint lacks `order`.
    legacy = {k: v.clone() for k, v in store.state_dict().items() if not k.endswith('order')}
    reloaded = LTM0(D, capacity=8, percept_width=D, episodic_concepts=0)
    reloaded.load_state_dict(legacy, strict=True)
    assert int(reloaded.order[row_a]) == -1

    # Compaction preserves order and drops unselected slots cleanly.
    store.compact_rows([row_b])
    assert len(store) == 1
    assert int(store.order[0]) == 2 and int(store.order[1]) == -1


def test_basic_model_xml_retires_episodic_concepts():
    from Models import BaseModel
    from data import Data

    model, _ = BaseModel.from_config('data/BasicModel.xml', data=Data())
    try:
        assert model.ltm.episodic_capacity == 0
        assert model.ltm.episodic_concepts.shape[1] == 0
        assert model.ltm.episodic_values.shape[1] == 0
        assert hasattr(model.mtm, 'bind_links') and not hasattr(model.mtm, 'objects')
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_ltm1_is_operator_free_and_infers_relation_kinds():
    from Memory import (
        IDENTITY, LTM0, LTM1, OCCURRENCE, RELATION, REL_HASA, REL_IMPLIES,
        REL_ISA, REL_PART, REL_TYPE, SYMBOL,
    )

    m0 = LTM0(24, capacity=8, percept_width=24, episodic_concepts=0)
    v_t0 = torch.zeros(24)
    v_t0[20:24] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    v_t1 = torch.zeros(24)
    v_t1[20:24] = torch.tensor([2.0, 0.0, 0.0, 0.0])
    v_eq0 = torch.zeros(24)

    r0 = m0.append_idea(v_t0, order=0)
    r1 = m0.append_idea(v_t1, order=1)
    r2 = m0.append_idea(v_eq0, order=0)
    r3 = m0.append_idea(v_eq0, order=2)
    # _write_point stamps .when with present_stamp; set explicit timestamps so t0 != t1 vs equal.
    m0.slots[r0, 20:24] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    m0.slots[r1, 20:24] = torch.tensor([2.0, 0.0, 0.0, 0.0])
    m0.slots[r2, 20:24].zero_()
    m0.slots[r3, 20:24].zero_()

    m1 = LTM1(capacity=16)
    assert 'op' not in m1.columns and 'operator' not in m1.columns

    # Sequence over distinct timestamps -> REL_IMPLIES
    k_imp_time = m1.add((OCCURRENCE, m0.row_name(r0)), (OCCURRENCE, m0.row_name(r1)), truth_plus=1.0)
    # Occurrence(order 0) in Occurrence(order 2) at same zero time -> REL_ISA
    k_isa_occ = m1.add((OCCURRENCE, m0.row_name(r2)), (OCCURRENCE, m0.row_name(r3)), truth_plus=1.0)
    # Occurrence(order 0) -> Symbol -> REL_ISA
    k_isa_sym = m1.add((OCCURRENCE, m0.row_name(r0)), (SYMBOL, 7), truth_plus=1.0)
    # Symbol -> Occurrence (property attribution) -> REL_HASA
    k_hasa = m1.add((SYMBOL, 7), (OCCURRENCE, m0.row_name(r0)), truth_plus=1.0)
    # Symbol -> Symbol (no concept-owner taxonomy) -> REL_PART
    k_part = m1.add((SYMBOL, 7), (SYMBOL, 8), truth_plus=1.0)
    # Relation -> Relation -> REL_IMPLIES
    k_rel = m1.add((RELATION, k_isa_sym), (RELATION, k_hasa), truth_plus=1.0)

    inferred = m1.infer_relation_kind([k_imp_time, k_isa_occ, k_isa_sym, k_hasa, k_part, k_rel], m0=m0)
    assert inferred.tolist() == [REL_IMPLIES, REL_ISA, REL_ISA, REL_HASA, REL_PART, REL_IMPLIES]

    # With concept owner supplying distinct orders for SYMBOL endpoints -> REL_TYPE
    class FakeOwner:
        def _concept_row_of(self, cid):
            return {7: 0, 8: 1}.get(int(cid))
        def _row_order(self, row):
            return {0: 0, 1: 2}.get(int(row), 0)
        def symbol_order(self, cid):
            return {7: 0, 8: 2}.get(int(cid))

    import weakref
    fake_owner = FakeOwner()
    m1._concept_owner = weakref.ref(fake_owner)
    assert int(m1.infer_relation_kind(k_part, m0=m0)) == REL_TYPE

    # Identity -> Symbol -> REL_ISA
    k_id_sym = m1.add((IDENTITY, 12), (SYMBOL, 9), truth_plus=1.0)
    assert int(m1.infer_relation_kind(k_id_sym, m0=m0)) == REL_ISA


def test_mtm_temporary_pools_red_balloon_timeline_and_bind():
    from Memory import MediumTermMemory
    from TemporaryPools import BindSymbolLinks

    D = 8
    pools = BindSymbolLinks(batch_size=2, bind_slots=4, max_members=8, width=D)
    BALLOON, POPPED, TRASHED = 11, 13, 14

    v1 = torch.tensor([1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # sentence 1: red balloon
    v2 = torch.tensor([0.7, 0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0])  # sentence 2: popped balloon
    v3 = torch.tensor([0.6, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.0])  # sentence 3: threw it in trash

    seat, slot = pools.bind(
        0,
        {"occ_id": 1, "intension": v1, "predicate": v1, "tick": 10},
        {"occ_id": 2, "intension": v2, "predicate": v2, "tick": 20},
        base_symbols=16,
    )
    assert seat == 16 and slot == 0
    pools.bind(
        0,
        {"occ_id": 2, "intension": v2, "predicate": v2, "tick": 20},
        {"occ_id": 3, "intension": v3, "predicate": v3, "tick": 30},
        base_symbols=16,
    )

    tl = pools.query_timeline(0, 1, by_occ=True)
    assert tl["slot"] == slot
    assert [m["occ_id"] for m in tl["occurrences"]] == [1, 2, 3]
    assert [m["tick"] for m in tl["occurrences"]] == [10, 20, 30]
    torch.testing.assert_close(tl["earliest"]["predicate"], v1)
    torch.testing.assert_close(tl["latest"]["predicate"], v3)
    assert pools.query_timeline(0, 2, by_occ=True, at_tick=20)["latest"]["occ_id"] == 2

    # Refcounting (two binds -> refcount 2) and scheduled deletion sweep cleanly.
    assert int(pools.sigma_refcount[0, slot]) == 2
    assert pools.release_ref(0, slot) == 1
    assert not bool(pools.sigma_scheduled_delete[0, slot])
    assert pools.release_ref(0, slot) == 0
    assert bool(pools.sigma_scheduled_delete[0, slot])
    pools.sweep_deleted(0)
    assert not bool(pools.sigma_active[0, slot])

    # Stream 1 stays completely independent; resize and reset clean.
    assert pools.binding_slot_of(1, 1) == -1
    pools.reset([0])
    assert pools.binding_slot_of(0, 1) == -1
    pools.resize_streams(4)
    assert pools.sigma_active.shape == (4, 4)

    # MediumTermMemory exposes BindSymbolLinks on .bind_links with retired candidate/cache/Pi pools gone.
    mtm = MediumTermMemory(capacity=8, horizon=4, n_vectors=16, field_width=D, streams=2, concept_dim=D)
    assert isinstance(mtm.bind_links, BindSymbolLinks)
    assert not hasattr(mtm, "pools") and not hasattr(mtm, "_retrieved_meta")
    assert not hasattr(mtm, "objects") and not hasattr(mtm, "remembered_buffer")
    assert not hasattr(mtm, "candidate_growth") and not hasattr(mtm, "_cache")
    tok = mtm.open(('s', 0, 1), kind=BALLOON, when=1, value=v1)
    mtm.bind(tok, ('s', 1, 2), kind=POPPED, when=2, value=v2)
    assert int(mtm.bind_links.sigma_active[0].sum()) == 1
    mtm_tl = mtm.bind_links.query_timeline(0, 0)
    assert [m["occ_id"] for m in mtm_tl["occurrences"]] == [int(mtm.entries[tok].transient), 2]
    _ = TRASHED


def test_stm_flat_view_and_export_m0_order():
    from types import SimpleNamespace
    from Memory import STMChunks, STMFlatView, ShortTermMemory

    torch.manual_seed(0)
    B, C, D = 2, 4, 8
    stm = ShortTermMemory(batch=B, capacity=C, concept_dim=D)
    x0 = torch.randn(B, D)
    x1 = torch.randn(B, D)
    gate_all = torch.ones(B, dtype=torch.bool)

    s = stm.state
    s, _ = STMChunks.deposit(s, x0, gate_all, order=torch.full((B,), 0, dtype=torch.long),
                             row=torch.full((B,), 3, dtype=torch.long))
    s, _ = STMChunks.deposit(s, x1, gate_all, order=torch.full((B,), 2, dtype=torch.long),
                             row=torch.full((B,), 5, dtype=torch.long))

    cand = torch.randn(B, D)
    choice = SimpleNamespace(
        applied=gate_all,
        kind=torch.ones(B, dtype=torch.long),
        stack_arity=torch.full((B,), 2, dtype=torch.long),
        position=torch.zeros(B, dtype=torch.long),
        head_role=torch.ones(B, dtype=torch.long),
        candidate=cand,
        order=torch.full((B,), 1, dtype=torch.long),
        operator=torch.full((B,), 42, dtype=torch.long),
        identity=None,
        chunk=None,
    )
    s = STMChunks.apply_choice(s, choice)
    stm.set_state(s)

    flat = stm.flat_view()
    assert isinstance(flat, STMFlatView)
    K = STMChunks.nodes(C)
    assert flat.intension.shape == (B, K, D)
    assert flat.evidence.shape == (B, K, 2)
    assert flat.order.shape == (B, K)
    assert flat.concept.shape == (B, K)
    assert flat.identity.shape == (B, K)
    assert flat.children.shape == (B, K, 2)
    assert flat.op.shape == (B, K)
    assert flat.vine.shape == (B, C)
    assert int(flat.depth[0]) == 1

    root_idx = int(flat.vine[0, 0])
    assert root_idx >= 0
    assert int(flat.op[0, root_idx]) == 42
    assert int(flat.order[0, root_idx]) == 1
    left_c, right_c = flat.children[0, root_idx].tolist()
    assert left_c >= 0 and right_c >= 0
    assert int(flat.order[0, left_c]) == 0 and int(flat.concept[0, left_c]) == 3
    assert int(flat.order[0, right_c]) == 2 and int(flat.concept[0, right_c]) == 5

    stm0, stm1 = stm.export_ideas_relations(stream=0)
    assert set(stm0.order[:len(stm0)].tolist()) == {0, 1, 2}
    assert len(stm1) == 1

    if hasattr(torch, 'compile'):
        def fn(*tensors):
            return tuple(STMChunks.flat_view(tensors))

        compiled = torch.compile(fn, fullgraph=True, backend='eager')
        eager_out = fn(*s)
        comp_out = compiled(*s)
        for e, c in zip(eager_out, comp_out, strict=True):
            torch.testing.assert_close(c, e, atol=0, rtol=0)
