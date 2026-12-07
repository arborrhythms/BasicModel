"""Tests for inter-pass hippocampal Consolidation (item 1.35)."""

from pathlib import Path
import sys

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
    w_half = float(pi_half.weights()[slots_half[0]])
    assert 1.0 <= w_half <= 2.0 + 1e-5
    assert 0.5 - 1e-5 <= ratio_half < 1.0

    stats_full = cons.run([PendingRelation(3, 0, row_handle=21, kind="is-a", trust=1.0)], pi_layer=pi_full)
    ratio_full = float(parthood_activity_ratio(pi_full, 3, 0, mode="pi").item())
    slots_full = _matching_slots(pi_full, 0, 3)
    assert stats_full["admitted"] == 1
    assert len(slots_full) == 1
    assert abs(float(pi_full.weights()[slots_full[0]]) - 1.0) <= 1e-5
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
    assert float(rec.abs().max()) <= 1e-6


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
