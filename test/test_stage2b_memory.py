"""Stage 2B tests: unified flat M0/M1 memory tensors, MTM ObjectStore timelines, and STM flat_view."""
import torch
import pytest


def test_ltm0_order_views_checkpoint_migration_and_inner_product_recall():
    from EpisodicMemory import recall as episode_query
    from Memory import IDENTITY, LTM0, OCCURRENCE, SYMBOL

    torch.manual_seed(0)
    # 16 of content, then the native bands: a start and an end, and a time.
    D = 44
    store = LTM0(D, capacity=8, percept_width=D, episodic_concepts=0)
    assert 'order' not in store.columns and 'order' not in store.state_dict()
    assert store.episodic_capacity == 0

    vec_a = torch.zeros(D)
    vec_a[:4] = torch.tensor([1.0, 0.2, 0.0, 0.0])
    vec_a[16:40] = torch.tensor([1.0] + [0.0] * 23)   # where band
    vec_a[40:44] = torch.tensor([0.1, 0.0, 0.0, 0.0])  # when band at t0

    vec_b = torch.zeros(D)
    vec_b[:4] = torch.tensor([0.0, 0.0, 1.0, 0.3])
    vec_b[16:40] = torch.tensor([0.0, 1.0] + [0.0] * 22)
    vec_b[40:44] = torch.tensor([0.9, 0.0, 0.0, 0.0])  # when band at t1

    row_a = store.append_idea(vec_a, trust=0.8, referent=('sym', 5), order=0)
    row_b = store.append_idea(vec_b, trust=-0.6, referent=('id', 9), order=2)

    # No inventory is attached to this standalone store.
    assert int(store.order[row_a]) == int(store.order[row_b]) == -1
    assert store.intension.data_ptr() == store.slots.data_ptr()
    torch.testing.assert_close(store.evidence[row_a], torch.tensor([0.8, 0.0]))
    torch.testing.assert_close(store.evidence[row_b], torch.tensor([0.0, 0.6]))
    assert int(store.concept_ids[row_a]) == 5 and int(store.concept_ids[row_b]) == -1
    assert int(store.identity_ids[row_b]) == 9 and int(store.identity_ids[row_a]) == -1

    # Squared-distance matching over the whole intension, without and with a .where filter.
    scores, idx = store.recall_intension(store.slots[row_b], top_k=2)
    assert int(idx[0]) == row_b and float(scores[0]) > 0.99

    scores_raw, idx_raw = store.recall_intension(vec_b, top_k=2)
    assert int(idx_raw[0]) == row_b and float(scores_raw[0]) > 0.8 and float(scores_raw[0]) > float(scores_raw[1])

    scores_w, idx_w = store.recall_intension(
        store.slots[row_a], top_k=2, where=store.slots[row_a, 16:40])
    assert int(idx_w[0]) == row_a and float(scores_w[0]) > 0.99

    # Batched query [B, D]
    bs, bi = store.recall_intension(torch.stack((vec_a, vec_b)), top_k=1)
    assert bi.squeeze(-1).tolist() == [row_a, row_b]
    assert bs.shape == (2, 1)

    # EpisodicMemory.query routes tensor intension queries via recall_intension when episodic_capacity == 0.
    qres = episode_query(store, vec_b, max_records=2)
    # The squared-distance score of the unrelated row falls below min_score=0.
    assert 2 * vec_b.dot(vec_a) - vec_a.square().sum() < 0
    assert len(qres['value']) == 1
    assert qres['value'][0]['index'] == row_b

    # Backward-compatible strict load when checkpoint lacks `order`.
    legacy = {k: v.clone() for k, v in store.state_dict().items() if not k.endswith('order')}
    reloaded = LTM0(D, capacity=8, percept_width=D, episodic_concepts=0)
    reloaded.load_state_dict(legacy, strict=True)
    assert int(reloaded.order[row_a]) == -1

    # Compaction preserves order and drops unselected slots cleanly.
    store.compact_rows([row_b])
    assert len(store) == 1
    assert int(store.identity_ids[0]) == 9 and int(store.order[1]) == -1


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


def test_ltm1_is_operator_free():
    from Memory import LTM1
    m1 = LTM1(capacity=16)
    assert 'op' not in m1.columns and 'operator' not in m1.columns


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
    from OrderContract import rule_id

    torch.manual_seed(0)
    B, C, D = 2, 4, 8
    stm = ShortTermMemory(batch=B, capacity=C, concept_dim=D, order_caps=(4, 1, 1))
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
        # eaeed6868d derives a node's order from its grammar contract and its
        # operands' seats, not from the choice: implies takes the maximum.
        rule_id=torch.full((B,), rule_id('implies'), dtype=torch.long),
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
    assert int(flat.order[0, root_idx]) == 2
    left_c, right_c = flat.children[0, root_idx].tolist()
    assert left_c >= 0 and right_c >= 0
    assert int(flat.order[0, left_c]) == 0 and int(flat.concept[0, left_c]) == 3
    assert int(flat.order[0, right_c]) == 2 and int(flat.concept[0, right_c]) == 5

    stm0, stm1 = stm.export_ideas_relations(stream=0)
    # eaeed6868d stores no order for a working idea: it is derived from its
    # seat, and this standalone export has no inventory to derive it from.
    assert set(stm0.order[:len(stm0)].tolist()) == {0}
    assert len(stm1) == 1

    if hasattr(torch, 'compile'):
        def fn(*tensors):
            return tuple(STMChunks.flat_view(tensors))

        compiled = torch.compile(fn, fullgraph=True, backend='eager')
        eager_out = fn(*s)
        comp_out = compiled(*s)
        for e, c in zip(eager_out, comp_out, strict=True):
            torch.testing.assert_close(c, e, atol=0, rtol=0)


def test_recall_intension_uses_squared_norms_without_normalizing():
    from Memory import LTM0
    D = 44
    store = LTM0(D, capacity=8, percept_width=D, episodic_concepts=0)
    vec_a = torch.zeros(D)
    vec_a[:4] = torch.tensor([3.0, 4.0, 0.0, 0.0])  # norm = 5
    vec_b = torch.zeros(D)
    vec_b[:4] = torch.tensor([0.0, 0.0, 6.0, 8.0])  # norm = 10

    row_a = store.append_idea(vec_a, trust=0.7)
    row_b = store.append_idea(vec_b, trust=0.9)
    assert store._slot_sq_norm_stamp == (id(store.slots), store.slots._version)

    expected_a = vec_a.square().sum()
    expected_b = vec_b.square().sum()
    torch.testing.assert_close(store._slot_sq_norm[row_a], expected_a)
    torch.testing.assert_close(store._slot_sq_norm[row_b], expected_b)

    # Recall must use the cached _slot_sq_norm without calling norm/copy on slots.
    saved_unit = store._slot_sq_norm.clone()
    orig_norm = torch.Tensor.norm
    norm_calls = []

    def spy_norm(self, *args, **kwargs):
        norm_calls.append(tuple(self.shape))
        return orig_norm(self, *args, **kwargs)

    torch.Tensor.norm = spy_norm
    try:
        scores, idx = store.recall_intension(vec_b, top_k=2)
    finally:
        torch.Tensor.norm = orig_norm

    assert int(idx[0]) == row_b
    assert abs(float(scores[0]) - 100.) < 1e-5
    assert not norm_calls
    torch.testing.assert_close(store._slot_sq_norm[:2], saved_unit[:2])

    # Compaction preserves _slot_sq_norm and exact recall scores.
    store.compact_rows([row_b])
    torch.testing.assert_close(store._slot_sq_norm[0], expected_b)
    scores_c, idx_c = store.recall_intension(vec_b, top_k=1)
    assert int(idx_c[0]) == 0 and abs(float(scores_c[0]) - 100.) < 1e-5

    # Reloading via strict load_state_dict recomputes _slot_sq_norm at load time.
    state = {k: v.clone() for k, v in store.state_dict().items()}
    reloaded = LTM0(D, capacity=8, percept_width=D, episodic_concepts=0)
    reloaded.load_state_dict(state, strict=True)
    scores_r, idx_r = reloaded.recall_intension(vec_b, top_k=1)
    assert int(idx_r[0]) == 0 and abs(float(scores_r[0]) - 100.) < 1e-5
    torch.testing.assert_close(reloaded._slot_sq_norm[0], expected_b)
