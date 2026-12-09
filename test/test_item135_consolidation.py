"""Tests for inter-pass hippocampal Consolidation (item 1.35)."""

from pathlib import Path
import sys

import pytest
import torch

BIN_DIR = Path(__file__).resolve().parents[1] / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from Consolidation import Consolidation, PendingRelation, _matching_slots, parthood_activity_ratio
from Layers import SparsePositiveSVDLayer
from util import TheXMLConfig


def test_consolidation_reads_default_repeats():
    cons = Consolidation()
    assert cons.repeats == int(TheXMLConfig.get("architecture.consolidationRepeats", default=16))
    assert cons.repeats == 16


def test_sigma_has_a_replay_respects_trust_stop_and_full_trust():
    sigma_half = SparsePositiveSVDLayer(8, 4, max_k=8, n_candidates=4)
    sigma_full = SparsePositiveSVDLayer(8, 4, max_k=8, n_candidates=4)
    cons = Consolidation()

    stats_half = cons.run([PendingRelation(2, 1, row_handle=10, kind="has-a", trust=0.5)], sigma_layer=sigma_half)
    ratio_half = float(parthood_activity_ratio(sigma_half, 2, 1, mode="sigma").detach())
    assert stats_half["admitted"] == 1
    assert stats_half["replayed"] >= 1
    assert 0.5 <= ratio_half < 1.0
    assert float(sigma_half.svd_s_inv.abs().sum()) > 0.0

    stats_full = cons.run([PendingRelation(2, 1, row_handle=11, kind="has-a", trust=1.0)], sigma_layer=sigma_full)
    ratio_full = float(parthood_activity_ratio(sigma_full, 2, 1, mode="sigma").item())
    assert stats_full["admitted"] == 1
    assert ratio_full >= 1.0


def test_pi_is_a_replay_relaxes_contractive_weight_to_trust():
    pi_half = SparsePositiveSVDLayer(8, 4, max_k=8, n_candidates=4)
    pi_full = SparsePositiveSVDLayer(8, 4, max_k=8, n_candidates=4)
    cons = Consolidation()

    stats_half = cons.run([PendingRelation(3, 0, row_handle=20, kind="is-a", trust=0.5)], pi_layer=pi_half)
    ratio_half = float(parthood_activity_ratio(pi_half, 3, 0, mode="pi").item())
    slots_half = _matching_slots(pi_half, 0, 3)
    assert stats_half["admitted"] == 1
    assert len(slots_half) == 1
    w_half = float(pi_half.weights()[slots_half[0]].item())
    assert 1.0 <= w_half <= 2.0 + 1e-5
    assert 0.5 - 1e-5 <= ratio_half < 1.0

    stats_full = cons.run([PendingRelation(3, 0, row_handle=21, kind="is-a", trust=1.0)], pi_layer=pi_full)
    ratio_full = float(parthood_activity_ratio(pi_full, 3, 0, mode="pi").item())
    slots_full = _matching_slots(pi_full, 0, 3)
    assert stats_full["admitted"] == 1
    assert len(slots_full) == 1
    assert abs(float(pi_full.weights()[slots_full[0]].item()) - 1.0) <= 1e-5
    assert ratio_full >= 1.0 - 1e-5


def test_unverified_relation_is_rejected_without_weight_mutation():
    sigma = SparsePositiveSVDLayer(6, 3, max_k=8, n_candidates=4)
    raw_before = sigma.raw_values.detach().clone()
    cand_before = sigma.candidate_weight.detach().clone()
    mask_before = sigma.mask.clone()

    cons = Consolidation()
    stats = cons.run(
        [PendingRelation(1, 0, row_handle=99, kind="has-a", trust=1.0)],
        sigma_layer=sigma,
        evidence_fn=lambda _handle: False,
    )
    assert stats == {"replayed": 0, "rejected": 1, "admitted": 0, "forgotten": 0}
    assert torch.equal(sigma.raw_values.detach(), raw_before)
    assert torch.equal(sigma.candidate_weight.detach(), cand_before)
    assert torch.equal(sigma.mask, mask_before)


def test_repeated_admission_creates_no_duplicate_and_stops_when_satisfied():
    sigma = SparsePositiveSVDLayer(8, 4, max_k=8, n_candidates=4)
    cons = Consolidation()
    cons.run([PendingRelation(4, 2, row_handle=1, kind="has-a", trust=0.5)], sigma_layer=sigma)
    slots_1 = _matching_slots(sigma, 2, 4)
    assert len(slots_1) == 1
    raw_after_first = sigma.raw_values.detach().clone()

    # Replaying again at already-satisfied trust=0.5 is a strict no-op.
    stats_noop = cons.run([PendingRelation(4, 2, row_handle=1, kind="has-a", trust=0.5)], sigma_layer=sigma)
    assert stats_noop == {"replayed": 0, "rejected": 0, "admitted": 0, "forgotten": 0}
    assert torch.equal(sigma.raw_values.detach(), raw_after_first)
    assert _matching_slots(sigma, 2, 4) == slots_1

    # Replaying at higher trust=1.0 reuses the existing slot rather than admitting a second one.
    stats_raise = cons.run([PendingRelation(4, 2, row_handle=1, kind="has-a", trust=1.0)], sigma_layer=sigma)
    assert stats_raise["admitted"] == 0
    assert stats_raise["replayed"] >= 1
    assert _matching_slots(sigma, 2, 4) == slots_1
    assert float(parthood_activity_ratio(sigma, 4, 2, mode="sigma").item()) >= 1.0


def test_ninth_member_routes_to_tied_extension_preserving_first_eight():
    sigma = SparsePositiveSVDLayer(12, 3, max_k=8, n_candidates=4, tied_headroom=8)
    for k in range(8):
        sigma.admit(0, k, 0.25 + k * 0.0625)
    first_eight_idx = sigma.indices[0].clone()
    first_eight_val = sigma.raw_values.detach()[0].clone()
    sigma.consolidate()

    cons = Consolidation()
    stats = cons.run([PendingRelation(9, 0, row_handle=5, kind="has-a", trust=0.5)], sigma_layer=sigma)
    assert stats["admitted"] == 1
    chain = sigma.tied_chain(0)
    assert len(chain) == 2
    assert torch.equal(sigma.indices[0], first_eight_idx)
    assert torch.equal(sigma.raw_values.detach()[0], first_eight_val)
    slots = _matching_slots(sigma, 0, 9)
    assert len(slots) == 1 and slots[0][0] == chain[1]
    assert float(parthood_activity_ratio(sigma, 9, 0, mode="sigma").item()) >= 0.5


def test_zeroed_entries_are_forgotten_and_refresh_svd_buffers():
    sigma = SparsePositiveSVDLayer(6, 3, max_k=8, n_candidates=4)
    sigma.admit(0, 1, 1.0)
    sigma.admit(1, 2, 1.0)
    sigma.consolidate()
    # Zero one entry below 2**-10 so consolidation forgets it and refreshes SVD.
    with torch.no_grad():
        sigma.raw_values.data[0, 0] = 0.0

    stats = Consolidation().run([], sigma_layer=sigma)
    assert stats["forgotten"] == 1
    assert not bool(sigma.mask[0, 0])
    y = torch.zeros((1, sigma.max_out))
    y[0, 0] = 1.0
    rec = sigma.reverse_linear(y)
    assert float(rec.detach().abs().max()) <= 1e-6


def test_empty_pending_leaves_all_parameters_unchanged():
    sigma = SparsePositiveSVDLayer(6, 3, max_k=8, n_candidates=4)
    sigma.admit(0, 1, 0.5)
    sigma.consolidate()
    pi = SparsePositiveSVDLayer(6, 3, max_k=8, n_candidates=4)
    pi.admit(0, 2, 1.0)
    pi.consolidate()

    snap = {
        "s_raw": sigma.raw_values.detach().clone(),
        "s_cand": sigma.candidate_weight.detach().clone(),
        "s_u": sigma.svd_u.clone(),
        "p_raw": pi.raw_values.detach().clone(),
        "p_cand": pi.candidate_weight.detach().clone(),
        "p_u": pi.svd_u.clone(),
    }
    stats = Consolidation().run([], sigma_layer=sigma, pi_layer=pi)
    assert stats == {"replayed": 0, "rejected": 0, "admitted": 0, "forgotten": 0}
    assert torch.equal(sigma.raw_values.detach(), snap["s_raw"])
    assert torch.equal(sigma.candidate_weight.detach(), snap["s_cand"])
    assert torch.equal(sigma.svd_u, snap["s_u"])
    assert torch.equal(pi.raw_values.detach(), snap["p_raw"])
    assert torch.equal(pi.candidate_weight.detach(), snap["p_cand"])
    assert torch.equal(pi.svd_u, snap["p_u"])


def _seed_store_rows():
    from test_cs_sparse_weights import _cs, _mint_row
    cs = _cs(nS=64, order=3)
    store = cs._concept_allocator.layer(0)
    a_id, b_id = cs.new_concept(), cs.new_concept()
    a_row = _mint_row(cs, 0, a_id)
    b_row = _mint_row(cs, 1, b_id)
    store.symbol_table.principal(a_row, a_id)
    store.symbol_table.principal(b_row, b_id)
    return cs, store, a_id, b_id, a_row, b_row


def test_space_queues_relation_without_admitting_until_consolidation():
    cs, store, a_id, b_id, a_row, b_row = _seed_store_rows()
    cs.queue_relation(a_id, b_id, row_handle=0, kind="has-a", trust=0.5)
    assert len(cs.pending_relations()) == 1
    found = store.sigma_of(b_row)
    assert found is None or found[1].find(found[2], store.column_of_row(a_row)) is None

    cs.admit_pending()
    assert cs.pending_relations() == []
    _, sigma, local = store.sigma_of(b_row)
    place = sigma.find(local, store.column_of_row(a_row))
    assert place is not None
    assert float(sigma.w()[place].detach()) >= 0.5


def test_space_consolidation_reads_ltm1_evidence_and_rejects_unverified():
    from Memory import SYMBOL
    from test_cs_sparse_weights import _mint_row
    cs, store, a_id, b_id, a_row, b_row = _seed_store_rows()
    # Occupy b_row's diagonal slot first so a_row lands in a non-diagonal slot starting < 0.5.
    anchor_id = cs.new_concept()
    anchor_row = _mint_row(cs, 0, anchor_id)
    store.symbol_table.principal(anchor_row, anchor_id)
    assert store.state(b_row, store.column_of_row(anchor_row)) is not None

    handle = cs._concept_allocator.parts.add((SYMBOL, a_id), (SYMBOL, b_id), truth_plus=0.5, truth_minus=0.0)
    cs.queue_relation(a_id, b_id, row_handle=handle, kind="has-a")
    rejected = cs.consolidate_pending(evidence_fn=lambda _h: False)
    assert rejected == {"replayed": 0, "rejected": 1, "admitted": 0, "forgotten": 0}
    found = store.sigma_of(b_row)
    assert found is None or found[1].find(found[2], store.column_of_row(a_row)) is None

    cs.queue_relation(a_id, b_id, row_handle=handle, kind="has-a")
    accepted = cs.consolidate_pending()
    assert accepted["admitted"] == 1
    assert accepted["replayed"] >= 1
    _, sigma, local = store.sigma_of(b_row)
    col = store.column_of_row(a_row)
    place = sigma.find(local, col)
    assert place is not None
    assert float(sigma.w()[place].detach()) >= 0.5

    # Repeating the same relation at satisfied trust admits no duplicate and stops with replayed == 0.
    w_before = sigma.value.detach().clone()
    cs.queue_relation(a_id, b_id, row_handle=handle, kind="has-a")
    repeat = cs.consolidate_pending()
    assert repeat == {"replayed": 0, "rejected": 0, "admitted": 0, "forgotten": 0}
    assert torch.equal(sigma.value.detach(), w_before)


def test_space_consolidation_extends_full_row_onto_tied_concept():
    from test_cs_sparse_weights import _cs, _mint_row
    cs = _cs(nS=64, order=3)
    store = cs._concept_allocator.layer(0)
    members = []
    for k in range(9):
        mid = cs.new_concept()
        mrow = _mint_row(cs, 0, mid)
        store.symbol_table.principal(mrow, mid)
        members.append((mid, mrow))
    kind_id = cs.new_concept()
    kind_row = _mint_row(cs, 1, kind_id)
    store.symbol_table.principal(kind_row, kind_id)
    for _, mrow in members[:8]:
        assert store.state(kind_row, store.column_of_row(mrow)) is not None
    _, sigma, local = store.sigma_of(kind_row)
    first_eight_table = sigma.table[local].clone()
    first_eight_weights = sigma.value.detach().view(sigma.nOutput, sigma.K)[local].clone()

    m9_id, m9_row = members[8]
    cs.queue_relation(m9_id, kind_id, row_handle=0, kind="has-a", trust=0.5)
    stats = cs.consolidate_pending()
    assert stats["admitted"] == 1
    assert torch.equal(sigma.table[local], first_eight_table)
    assert torch.equal(sigma.value.detach().view(sigma.nOutput, sigma.K)[local], first_eight_weights)
    tied = store.tied(kind_row)
    assert len(tied) == 1
    _, ext_sigma, ext_local = store.sigma_of(tied[0])
    place = ext_sigma.find(ext_local, store.column_of_row(m9_row))
    assert place is not None
    assert float(ext_sigma.w()[place].detach()) >= 0.5


def test_space_consolidation_empty_pending_is_noop():
    cs, store, a_id, b_id, a_row, b_row = _seed_store_rows()
    assert cs.implies(a_id, b_id)
    _, sigma, _ = store.sigma_of(b_row)
    snap = sigma.value.detach().clone()
    stats = cs.consolidate_pending()
    assert stats == {"replayed": 0, "rejected": 0, "admitted": 0, "forgotten": 0}
    assert torch.equal(sigma.value.detach(), snap)


def test_space_admit_pending_works_inside_no_grad():
    from test_cs_sparse_weights import _mint_row
    cs, store, a_id, b_id, a_row, b_row = _seed_store_rows()
    anchor_id = cs.new_concept()
    anchor_row = _mint_row(cs, 0, anchor_id)
    store.symbol_table.principal(anchor_row, anchor_id)
    assert store.state(b_row, store.column_of_row(anchor_row)) is not None

    cs.queue_relation(a_id, b_id, row_handle=0, kind="has-a", trust=0.5)
    with torch.no_grad():
        cs.admit_pending()
    assert cs.pending_relations() == []
    _, sigma, local = store.sigma_of(b_row)
    place = sigma.find(local, store.column_of_row(a_row))
    assert place is not None
    assert float(sigma.w()[place].detach()) >= 0.5


@pytest.mark.parametrize("operation", ["part", "has-a"])
def test_part_closing_queues_relation_for_admit_pending(operation):
    from ClauseRow import Clause, Composition
    from Meaning import ConceptualMeaning
    from Memory import LTM0, RELATION, SYMBOL
    from PartClosing import PartClosing

    cs, store, a_id, b_id, a_row, b_row = _seed_store_rows()
    alloc = cs._concept_allocator
    ltm = LTM0(int(cs.nDim), capacity=16)
    closing = PartClosing(cs, ltm)
    v = torch.zeros(int(cs.nDim))
    left = Composition(v, reference=a_id, order=0)
    right = Composition(v, reference=b_id, order=1)
    # wheel part of bicycle; bicycle has wheel. Both train the same Sigma edge.
    if operation == "has-a":
        left, right = right, left
    root = Composition(v, children=(left, right), operation=operation, head_role=1, order=1)
    clause = Clause(
        ConceptualMeaning.from_description(v),
        composition=root,
        point=v,
        refs=(left.reference, right.reference, -1),
        evidence=(0.5, 0.0),
    )
    closing.prepare(clause)
    ref_kind, row = closing.close(clause, pair=(0.5, 0.0), sentence=True)
    assert ref_kind == RELATION
    pending = cs.pending_relations()
    assert len(pending) == 1
    rel = pending[0]
    assert (rel.antecedent, rel.consequent, rel.row_handle, rel.kind, rel.trust) == (
        a_id, b_id, int(row), "has-a", 0.5
    )
    assert alloc.parts.contains(row)
    assert alloc.parts.references(row) == ((SYMBOL, a_id), (SYMBOL, b_id))

    cs.admit_pending()
    assert cs.pending_relations() == []
    _, sigma, local = store.sigma_of(b_row)
    place = sigma.find(local, store.column_of_row(a_row))
    assert place is not None
    assert float(sigma.w()[place].detach()) >= 0.5


def test_sparse_sigma4_and_pi4_forget_zeroed_preserve_diagonals_and_clear_svd():
    from SigmaPi4 import SparsePi4, SparseSigma4

    sigma = SparseSigma4(4, 2, 4)
    sigma.select([0], torch.tensor([[0, 1, -1, -1]]))
    with torch.no_grad():
        p_diag = sigma.find(0, 0)
        p_off = sigma.find(0, 1)
        sigma.value.data[p_diag] = 0.0
        sigma.value.data[p_off] = 0.0
    sigma.consolidate_svd()
    assert sigma.forget_zeroed() == 1
    assert sigma.find(0, 0) is not None
    assert sigma.find(0, 1) is None
    assert sigma._svd_compact is None and sigma._svd_full is None

    pi = SparsePi4(4, 4, 16)
    pi.add(0, 0, 1.0)
    pi.add(1, 1, 1.0)
    e_off = pi.add(1, 0, 1.5)
    pi.consolidate_svd()
    assert pi._svd_factors is not None
    with torch.no_grad():
        pi.value.data[e_off] = 0.0
    assert pi.forget_zeroed() == 1
    assert pi.find(0, 0) is not None and pi.find(1, 1) is not None
    assert pi.find(1, 0) is None
    assert pi._svd_factors is None


def test_space_consolidation_replays_is_a_and_forgets_zeroed_entries():
    cs, store, a_id, b_id, a_row, b_row = _seed_store_rows()
    from test_cs_sparse_weights import _mint_row

    c_id = cs.new_concept()
    c_row = _mint_row(cs, 1, c_id)
    store.symbol_table.principal(c_row, c_id)
    table = store.symbol_table

    # Queue an is-a definition at trust=0.5: Pi weight relaxes to ~2.0 (2 * 0.5**w ~= 0.5),
    # whereas trust=1.0 relaxes down to 1.0.
    cs.queue_relation(a_id, b_id, row_handle=0, kind="is-a", trust=0.5)
    stats_half = cs.consolidate_pending()
    assert stats_half["admitted"] == 1
    assert stats_half["replayed"] >= 1
    entry_b = table.pi.find(b_row, table.symbol_of[a_id])
    assert entry_b is not None
    w_b = float(table.pi.w(occupied_only=True)[entry_b].detach())
    assert 1.5 <= w_b <= 2.5

    # Repeating the same is-a at already-satisfied trust=0.5 does not duplicate or step again.
    cs.queue_relation(a_id, b_id, row_handle=0, kind="is-a", trust=0.5)
    assert cs.consolidate_pending() == {"replayed": 0, "rejected": 0, "admitted": 0, "forgotten": 0}

    cs.queue_relation(a_id, c_id, row_handle=0, kind="is-a", trust=1.0)
    stats_full = cs.consolidate_pending()
    assert stats_full["admitted"] == 1
    entry_c = table.pi.find(c_row, table.symbol_of[a_id])
    assert abs(float(table.pi.w(occupied_only=True)[entry_c].detach()) - 1.0) <= 1e-4

    # Zeroing off-diagonal Sigma and Pi entries lets the consolidation pass forget both.
    anchor_id = cs.new_concept()
    anchor_row = _mint_row(cs, 0, anchor_id)
    store.symbol_table.principal(anchor_row, anchor_id)
    assert store.state(b_row, store.column_of_row(anchor_row)) is not None
    assert cs.implies(a_id, b_id)
    _, sigma, local = store.sigma_of(b_row)
    p_off = sigma.find(local, store.column_of_row(a_row))
    with torch.no_grad():
        sigma.value.data[p_off] = 0.0
        table.pi.value.data[entry_b] = 0.0
    stats_forget = cs.consolidate_pending()
    assert stats_forget["forgotten"] >= 2
    assert sigma.find(local, store.column_of_row(a_row)) is None
    assert table.pi.find(b_row, table.symbol_of[a_id]) is None


def test_part_closing_has_a_queues_member_first_for_consolidation():
    from ThoughtReferences import with_slots
    from ThoughtStream import write
    from test_item6_2_thinking import world

    model, registry, store, (bicycle, wheel, _) = world()
    owner = model.conceptualSpace
    proposed = registry.form('has-a', bicycle, wheel)
    write(model, with_slots(proposed, (), pair=(0.8, 0.0)), row=0)
    relation, = owner.pending_relations()
    assert (relation.antecedent, relation.consequent, relation.kind) == (wheel[1], bicycle[1], 'has-a')
    assert store.parts.find(wheel[1], bicycle[1]) == relation.row_handle
    assert store.parts.find(bicycle[1], wheel[1]) is None
