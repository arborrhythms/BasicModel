"""Tests for canonical Ideas/Relations stores, any-order Ideas, and legacy class retirement."""
import collections
import importlib
from types import SimpleNamespace
import pytest
import torch


def test_retired_legacy_classes_and_ledger_views_absent():
    import Memory

    retired = (
        "STM0",
        "STM1",
        "MTM0",
        "MTM1",
        "StagedIdeas",
        "MTMPairRows",
        "MTMLinks",
        "_TokenLedgerView",
        "_NameLedgerView",
        "_PendingLedgerView",
        "_SightingLedgerView",
        "_PlacementLedgerView",
        "LINK_IDENTITY",
        "LINK_PENDING",
        "LINK_RETRIEVED",
        "LINK_PERCEPT",
        "LINK_SYMBOL",
        "_cache_inc_link",
        "_cache_dec_link",
        "_cache_clear_kind",
    )
    for name in retired:
        assert not hasattr(Memory, name), f"{name} must not exist in Memory"

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("CandidateGrowth")

    mtm = Memory.MediumTermMemory(capacity=4, n_vectors=8)
    for attr in (
        "_cache",
        "_ledger_views",
        "m0",
        "m1",
        "staged",
        "relations",
        "candidate_growth",
        "m1_pairs",
        "pair_relations",
        "candidates",
        "idea_store",
        "reserve_relation_pools",
        "staging_store",
        "_close_staged_ideas",
        "_staged_ideas",
    ):
        assert not hasattr(mtm, attr), f"MediumTermMemory.{attr} must be retired"
    from ReferenceLedger import ReferenceLedger
    assert isinstance(mtm.reference_ledger, ReferenceLedger)
    assert not any(isinstance(v, (dict, list, set)) for k, v in mtm.__dict__.items() if not k.startswith('_'))
    assert isinstance(mtm.entries, dict)
    assert isinstance(mtm.names, dict)
    assert isinstance(mtm.pending, dict)
    for retired_lex in ("sightings", "_sightings_map", "sight", "word_pool", "word_ties",
                        "_placement_contexts", "placement_contexts", "record_placement_context",
                        "set_placement_contexts", "promote_candidates"):
        assert not hasattr(mtm, retired_lex), f"MediumTermMemory.{retired_lex} moved off MTM"


def test_ideas_carries_any_order_through_write_recall_compact_reset_and_checkpoint():
    from Memory import Ideas, LongTermMemory, MediumTermMemory
    from Meaning import ConceptualMeaning
    from architecture import WHERE_WIRES, WHEN_WIRES

    width = WHERE_WIRES + WHEN_WIRES + 8
    store = LongTermMemory(width, capacity=16, percept_width=WHERE_WIRES + WHEN_WIRES, relation_capacity=16)

    # Stored orders across -1, 0, 1, 2, 3 without needing referent fallback when order >= 0.
    rows = []
    for k, ord_val in enumerate((-1, 0, 1, 2, 3)):
        vec = torch.zeros(width)
        vec[WHERE_WIRES + WHEN_WIRES + k] = 1.0
        idx = store.append_idea(vec, trust=0.8, order=ord_val)
        rows.append(idx)
        assert int(store.order[idx]) == ord_val
        expected_resolved = 0 if ord_val == -1 else ord_val
        assert store.order_of_row(idx) == expected_resolved

    # Verify _ensure_observations cache uses unseated expression witnesses.
    store._ensure_observations()
    assert store._coordinate_counts.shape == (4, width)
    assert float(store._coordinate_counts[3, WHERE_WIRES + WHEN_WIRES + 4]) == 1.0

    # recall_intension(..., order=k) matches strictly the requested conceptual order.
    for k in (0, 1, 2, 3):
        query = torch.zeros(width)
        query[WHERE_WIRES + WHEN_WIRES + (k + 1)] = 1.0
        scores, indices = store.recall_intension(query, order=k, min_score=0.1)
        assert int(indices[0]) == rows[k + 1] and float(scores[0]) > 0.9
        assert bool((indices[1:] == -1).all())

    # Checkpoint roundtrip preserves order, and missing 'order' backfills to -1.
    saved = {k: v.clone() for k, v in store.state_dict().items()}
    reloaded = LongTermMemory(width, capacity=16, percept_width=WHERE_WIRES + WHEN_WIRES, relation_capacity=16)
    reloaded.load_state_dict(saved)
    assert reloaded.order[:5].tolist() == [-1, 0, 1, 2, 3]

    assert "order" not in saved
    legacy_saved = {k: v.clone() for k, v in saved.items()}
    legacy_saved["referent"][:, 1] = -1  # legacy unseated rows without witnesses
    backfilled = LongTermMemory(width, capacity=16, percept_width=WHERE_WIRES + WHEN_WIRES, relation_capacity=16)
    backfilled.load_state_dict(legacy_saved)
    assert backfilled.order[:5].tolist() == [-1, -1, -1, -1, -1]

    # compact_rows preserves remaining orders and resets unused tail entries to -1.
    store.compact_rows([rows[2], rows[4]])
    assert len(store) == 2
    assert store.order[:2].tolist() == [1, 3]
    assert bool((store.order[2:] == -1).all())

    # reset() clears order entries back to -1.
    store.reset()
    assert len(store) == 0
    assert bool((store.order == -1).all())

    # Working Ideas -> LongTermMemory.consolidate_idea -> LongTermMemory retains order.
    working = Ideas(width, capacity=8, percept_width=0, relation_capacity=8, address_domain="stm-v1", working=True)
    m = ConceptualMeaning.from_description(torch.ones(width) * 0.5)
    w_row = working.append_meaning(m, order=3)
    assert int(working.order[w_row]) == 3
    ltm_row = store.consolidate_idea(working, working.row_name(w_row), (0.9, 0.0), None, None, 1.0)
    assert int(store.order[ltm_row]) == 3

    # retain_idea_batch copies order directly across working Ideas -> LongTermMemory.
    w2 = working.append_idea(torch.ones(width) * 0.25, trust=0.7, order=2)
    rows_t = torch.tensor([w2], dtype=torch.long)
    retained = store.retain_idea_batch([(working, rows_t, working.row_names[rows_t], working.referent[rows_t])])
    assert len(retained) == 1
    assert int(store.order[list(retained)[0]]) == 2


def test_memory_consolidation_keeps_unseated_expression_order():
    import MemoryConsolidation
    from part_fixtures import native_store

    store, _ = native_store(width=4, capacity=16, order_limit=4, episodic_concepts=1)
    idx = store.append_idea(torch.tensor([1.0, 0.5, 0.0, 0.0]), trust=1.0, surprise=0.95, order=2)
    owner = store._concept_owner()
    alloc = owner._concept_allocator
    promoted = MemoryConsolidation.consolidate(owner, store, rows=[idx], written_now=True)
    assert len(promoted) == 1
    symbol = store.referent_of(idx)[1]
    assert alloc.order_of(symbol) == 2

    # With stored order == -1 and an empty episodic slot row, falls back to concrete order 0.
    idx_unset = store.append_idea(torch.tensor([0.2, 0.8, 0.0, 0.0]), trust=1.0, surprise=0.95, order=-1)
    promoted2 = MemoryConsolidation.consolidate(owner, store, rows=[idx_unset], written_now=True)
    assert len(promoted2) == 1
    symbol2 = store.referent_of(idx_unset)[1]
    assert alloc.order_of(symbol2) == 0


def test_stm_exports_and_retrieved_cache():
    from Memory import Ideas, MediumTermMemory, OCCURRENCE, Relations, ShortTermMemory
    from STMWorkspace import DecayingSTM

    # ShortTermMemory.export_ideas_relations produces working Ideas and Relations.
    stm = ShortTermMemory(batch=1, capacity=4, concept_dim=6, nodes=8).to("cpu")
    with torch.no_grad():
        stm._live_buffer[0, 0] = torch.ones(6)
        stm._live_buffer[0, 1] = torch.ones(6) * 2.0
        stm._live_buffer[0, 2] = torch.ones(6) * 3.0
        stm._live_chunk_children[0, 2] = torch.tensor([0, 1])
        stm._live_chunk_stack[0, 2] = 0
        stm._live_depth[0] = 1
    out_ideas, out_rels = stm.export_ideas_relations(stream=0)
    assert isinstance(out_ideas, Ideas) and out_ideas._working_mode
    assert isinstance(out_rels, Relations)
    assert len(out_ideas) == 3 and len(out_rels) == 1

    # DecayingSTM.ideas_relations_dict returns canonical 'ideas' and 'relations' keys.
    ws_state = DecayingSTM.empty(1, max_chunks=4, width=6)
    state = DecayingSTM.ideas_relations_dict(ws_state)
    assert "ideas" in state and "relations" in state

    # MediumTermMemory manages high-order temporary Sigma bind links with refcounting & scheduled deletion (no LTM cache).
    from TemporaryPools import BindSymbolLinks
    mtm = MediumTermMemory(capacity=3, horizon=2, n_vectors=8, field_width=6, streams=1, concept_dim=6)
    assert isinstance(mtm.bind_links, BindSymbolLinks)
    for retired_attr in ("cache_retrieved", "retrieved", "evict_retrieved", "clear_retrieved",
                         "_retrieved_meta", "consolidate_idea", "consolidate_heads", "read_occurrences",
                         "demote_check", "pools"):
        assert not hasattr(mtm, retired_attr)
    v1 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    v2 = torch.tensor([0.5, 1.0, 0.0, 0.0, 0.0, 0.0])
    seat, slot = mtm.bind_links.bind(
        0,
        {"occ_id": 10, "intension": v1, "predicate": v1, "tick": 1},
        {"occ_id": 11, "intension": v2, "predicate": v2, "tick": 2},
        base_symbols=8,
    )
    assert seat == 8 and int(mtm.bind_links.sigma_refcount[0, slot]) == 1
    assert not bool(mtm.bind_links.sigma_scheduled_delete[0, slot])
    mtm.bind_links.add_ref(0, slot)
    assert int(mtm.bind_links.sigma_refcount[0, slot]) == 2
    assert mtm.bind_links.release_ref(0, slot) == 1
    assert not bool(mtm.bind_links.sigma_scheduled_delete[0, slot])
    assert mtm.bind_links.release_ref(0, slot) == 0
    assert bool(mtm.bind_links.sigma_scheduled_delete[0, slot])
    mtm.bind_links.sweep_deleted(0)
    assert not bool(mtm.bind_links.sigma_active[0, slot])
    assert mtm.bind_links.binding_slot_of(0, 10) == -1


def test_recall_and_consolidation_follow_seat_despite_stale_checkpoint_order():
    import MemoryConsolidation
    from part_fixtures import native_store
    store, _ = native_store(width=4, capacity=8, order_limit=4)
    owner = store._concept_owner()
    symbol = owner.new_concept(order=2)
    seat = owner._csw_concept_row(2, symbol)
    assert owner._row_order(seat) == 2
    point = torch.tensor([1., .5, .0, .0])
    store.append_idea(point, trust=.5)
    row = store.append_idea(point, referent=('sym', symbol), trust=1., surprise=.95, order=1)
    legacy = {k: v.clone() for k, v in store.state_dict().items()}
    legacy['order'] = torch.full((store.capacity,), 1, dtype=torch.int8)
    store.load_state_dict(legacy, strict=True)
    store.compact_rows([row])
    assert store.order_of_row(0) == 2
    assert store.recall_intension(point, order=2, top_k=1)[1].item() == 0
    assert store.recall_intension(point, order=1, top_k=1)[1].item() == -1
    assert len(MemoryConsolidation.consolidate(owner, store, rows=[0], written_now=True)) == 1
    assert owner.symbol_order(store.referent_of(0)[1]) == 2


def test_stm_uses_current_seat_and_preserves_unseated_expression_through_reset():
    from Memory import STMChunks as C
    state = C.empty(2, 3, 4, order_caps=(2, 0, 3))
    gate = torch.ones(2, dtype=torch.bool)
    state, _ = C.deposit(state, torch.ones(2, 4), gate, row=torch.tensor([2, -1]), order=1)
    assert C.orders(state)[:, 0].tolist() == [2, 1]
    assert state[C.EXPRESSION][:, 0].tolist() == [-1, 1]
    state[C.ROWS][0, 0] = 0
    assert C.clause(state)['orders'][:, 0].tolist() == [0, 1]
    state = C.soft_reset_rows(state, torch.tensor([True, False]))
    assert C.orders(state)[:, 0].tolist() == [-1, 1]
    assert state[C.BLOCK_ENDS].tolist() == [[2, 2, 5], [2, 2, 5]]
