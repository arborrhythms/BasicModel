"""Canonical prior-tick SymbolSpace peer for aligned concept binding."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn


os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))

from Memory import ShortTermMemory  # noqa: E402
from Language import SymbolSpace  # noqa: E402
from Models import FunctionalPeerSTM  # noqa: E402
from Spaces import ConceptualSpace, WholeSpace  # noqa: E402


class _IndexedRows(nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.rows = nn.Parameter(rows.clone())
        self.calls = []

    def lookup_rows(self, indices, **kwargs):
        self.calls.append(indices.detach().clone())
        return self.rows[indices.long()]


class _Carrier:
    def __init__(self, event):
        self.event = event

    def is_empty(self):
        return self.event is None

    def materialize(self):
        return self.event

    def set_event(self, event):
        self.event = event

    def copy_context(self, _other):
        return None


def _bare_cs(n_locations=8, n_rows=16):
    cs = ConceptualSpace.__new__(ConceptualSpace)
    nn.Module.__init__(cs)
    cs.nWhat = 4
    cs.nWhere = 2
    cs.nWhen = 2
    cs.concept_dim = 8
    cs.inputShape = [n_locations, 8]
    cs.outputShape = [n_locations, 8]
    rows = torch.zeros(n_rows, 8)
    for row in range(n_rows):
        rows[row, :4] = float(row)
        rows[row, 4:] = 999.0  # bands must come from STM, not the codebook
    cs.similarity_codebook = _IndexedRows(rows)
    from Layers import SigmaConceptsFromPercepts
    cs.concept_source_readout = SigmaConceptsFromPercepts(9, 1)
    with torch.no_grad():
        cs.concept_source_readout.input_weights.fill_(.05)
        cs.concept_source_readout.concept_bias.zero_()
    return cs


def _full_stm():
    stm = ShortTermMemory(batch=1, capacity=8, concept_dim=8)
    # Chunks retain allocation positions; the stack is a separate ordering.
    for row in range(1, 9):
        idea = torch.zeros(1, 8)
        idea[:, 4:] = float(100 + row)
        stm.push_step(
            idea, concept_row=torch.tensor([row]),
            concept_activation=torch.tensor([row / 10.0]))
    return stm


def test_full_eight_slot_prior_slab_is_one_indexed_ss_source():
    cs = _bare_cs()
    stm = _full_stm()

    decoded, valid = cs.decode_prior_stm_peer(
        stm, torch.tensor([True]))

    assert decoded.shape == (1, 8, 8)
    assert bool(valid.all())
    assert len(cs.similarity_codebook.calls) == 1
    assert cs.similarity_codebook.calls[0].numel() == 8
    assert cs.similarity_codebook.calls[0].tolist() == [
        [1, 2, 3, 4, 5, 6, 7, 8]]
    for location, row in enumerate(range(1, 9)):
        assert torch.allclose(
            decoded[0, location, :4],
            torch.full((4,), row * (row / 10.0)))
        assert torch.equal(
            decoded[0, location, 4:],
            torch.full((4,), float(100 + row)))


def test_staged_sentence_bank_matches_prior_peer_without_an_inner_lookup():
    """Prior lexical COPY refs resolve from the same pre-gathered word bank."""
    direct_cs = _bare_cs()
    staged_cs = _bare_cs()
    stm = _full_stm()
    bank_rows = torch.arange(1, 9, dtype=torch.long).unsqueeze(0)
    bank_atoms = staged_cs.similarity_codebook.lookup_rows(bank_rows)
    staged_cs.similarity_codebook.calls.clear()

    direct, direct_valid = direct_cs.decode_prior_stm_peer(
        stm, torch.tensor([True]))
    staged, staged_valid = staged_cs.decode_prior_stm_peer(
        stm, torch.tensor([True]), staged_rows=bank_rows,
        staged_atoms=bank_atoms)

    torch.testing.assert_close(staged, direct)
    assert torch.equal(staged_valid, direct_valid)
    assert staged_cs.similarity_codebook.calls == []


def test_ss_is_prior_tick_and_never_sees_a_later_push():
    cs = _bare_cs()
    stm = ShortTermMemory(batch=1, capacity=8, concept_dim=8)
    stm.push_step(
        torch.zeros(1, 8), concept_row=torch.tensor([3]),
        concept_activation=torch.tensor([1.0]))

    prior, prior_valid = cs.decode_prior_stm_peer(
        stm, torch.tensor([True]))
    stm.push_step(
        torch.zeros(1, 8), concept_row=torch.tensor([4]),
        concept_activation=torch.tensor([1.0]))
    following, following_valid = cs.decode_prior_stm_peer(
        stm, torch.tensor([True]))

    assert prior_valid[0, 0] and not bool(prior_valid[0, 1:].any())
    assert torch.equal(prior[0, 0, :4], torch.full((4,), 3.0))
    # The already-decoded prior source is immutable; the new row first appears
    # in the following call/tick at the next allocated chunk.
    assert torch.equal(prior[0, 0, :4], torch.full((4,), 3.0))
    assert following_valid[0, 0] and following_valid[0, 1]
    assert torch.equal(following[0, 0, :4], torch.full((4,), 3.0))
    assert torch.equal(following[0, 1, :4], torch.full((4,), 4.0))


def test_unknown_or_inactive_slots_zero_both_what_and_band():
    cs = _bare_cs()
    stm = ShortTermMemory(batch=2, capacity=8, concept_dim=8)
    stm.push_step_masked(
        torch.ones(2, 8), torch.tensor([[True], [True]]),
        concept_row=torch.tensor([5, 6]),
        concept_activation=torch.tensor([0.5, 0.6]))
    # An unknown identity cannot retain an activation, even if a caller tries.
    stm.push_step_masked(
        torch.full((2, 8), 7.0), torch.tensor([[True], [False]]),
        concept_row=torch.tensor([-1, 9]),
        concept_activation=torch.tensor([42.0, 0.9]))
    assert int(stm._concept_rows[0, 1]) == -1
    assert float(stm._concept_activations[0, 1]) == 0.0

    decoded, valid = cs.decode_prior_stm_peer(
        stm, torch.tensor([True, False]))

    assert not bool(valid[0, 1])
    assert valid[0, 0]
    assert not bool(valid[1].any())
    assert torch.equal(decoded[0, 1], torch.zeros(8))
    assert torch.equal(decoded[1], torch.zeros_like(decoded[1]))


def test_prior_peer_requires_canonical_stm_location_geometry():
    cs = _bare_cs(n_locations=8)
    stm = ShortTermMemory(batch=1, capacity=7, concept_dim=8)
    with pytest.raises(RuntimeError, match="STM capacity 7 != CS locations 8"):
        cs.decode_prior_stm_peer(stm, torch.tensor([True]))


def test_fixed_symbolic_loop_preserves_reference_and_raises_order_each_pass():
    cs = _bare_cs()
    batch, locations = 1, 8
    row = torch.tensor([3])
    activation = torch.linspace(0.1, 0.8, locations).reshape(batch, locations)
    band = torch.arange(
        batch * locations * 4, dtype=torch.float32
    ).reshape(batch, locations, 4)
    atom = cs.similarity_codebook.lookup_rows(
        row.reshape(batch, 1))
    event = torch.cat(
        (activation.unsqueeze(-1) * atom[:, :, :4], band), dim=-1)
    orders = torch.full((batch, locations), 3, dtype=torch.long)
    active = torch.tensor([True])
    staged_rows = row.reshape(batch, 1)
    staged_atoms = atom

    promoted = event
    promoted_orders = orders
    for _ in range(4):
        reference = SymbolSpace.compute_symbolic_reference(
            object(), promoted, row, activation,
            promoted_orders, active, n_what=4)
        promoted, promoted_orders = cs.promote_symbol_reference(
            *reference, prior_event=promoted,
            staged_rows=staged_rows, staged_atoms=staged_atoms)

    torch.testing.assert_close(promoted, event, rtol=0, atol=0)
    torch.testing.assert_close(
        promoted_orders, torch.full_like(orders, 7))


def test_word_push_then_object_reference_replacement_is_cs_owned_and_masked():
    batch, capacity, dim = 2, 3, 5
    from Memory import STMChunks
    stm = ShortTermMemory(batch=batch, capacity=capacity, concept_dim=dim, order_caps=(10, 10, 1, 1))
    stm.begin_forward(batch, dtype=torch.float32)
    initial = stm.state
    gate = torch.tensor([[True], [False]])
    word = torch.arange(batch * dim, dtype=torch.float32).reshape(batch, dim)
    pushed = ShortTermMemory.functional_push_step_masked(
        initial, word, gate,
        torch.tensor([7, 8]), torch.tensor([0, 0]),
        torch.tensor([10, 11]), torch.tensor([0.5, 0.6]))
    object_idea = word + 100.0
    resolved = FunctionalPeerSTM.resolve_top_reference(
        pushed, object_idea,
        torch.tensor([20, 21]), torch.tensor([2, 3]),
        torch.tensor([0.5, 0.6]), gate)

    torch.testing.assert_close(resolved[0][0, 0], object_idea[0])
    assert int(resolved[1][0]) == 1
    assert int(STMChunks.orders(resolved)[0, 0]) == 2
    assert int(resolved[STMChunks.EXPRESSION][0, 0]) == -1
    assert torch.equal(resolved[STMChunks.BLOCK_ENDS], initial[STMChunks.BLOCK_ENDS])
    assert int(resolved[4][0, 0]) == 20
    assert float(resolved[5][0, 0]) == pytest.approx(0.5)
    # The inactive row is unchanged through both the deposit and resolution.
    for got, wanted in zip(resolved, initial):
        torch.testing.assert_close(got[1], wanted[1])


def test_seventh_source_is_location_masked_and_unbind_ignores_ss():
    cs = _bare_cs()
    part = [torch.full((1, 8, 8), float(v)) for v in (1, 2, 3)]
    whole = [torch.full((1, 8, 8), float(v)) for v in (4, 5, 6)]
    symbol = torch.full((1, 8, 8), 999.0)
    symbol[:, 0] = 14.0
    valid = torch.zeros(1, 8, dtype=torch.bool)
    valid[:, 0] = True
    out = _Carrier(torch.zeros(1, 8, 8))

    carrier = cs.bind_fold_streams(
        part, whole, out, part_passes=(0, 1, 2),
        whole_passes=(0, 1, 2), symbol_source=symbol,
        symbol_validity=valid)

    assert carrier.shape == (1, 7, 8, 8)
    torch.testing.assert_close(out.materialize()[:, 0, :4], torch.full((1, 4), 1.75).tanh())
    # No divisor: absent SS contributes nothing to the same Sigma readout.
    torch.testing.assert_close(out.materialize()[:, 1, :4], torch.full((1, 4), 1.05).tanh())
    # The first source's exact band is metadata, not a learned/averaged value.
    torch.testing.assert_close(out.materialize()[..., 4:], part[0][..., 4:])
    assert out._fold_support["source_count"] == 7
    assert out._fold_support["symbol_sources"] == [{
        "kind": "prior_stm",
        "prior_tick": True,
        "location_aligned": True,
    }]
    assert torch.equal(
        out._aligned_source_validity[:, -1], valid)
    support = cs.record_concept_fold_support(1, out._fold_support)['support']
    assert support["source_count"] == 7
    assert support["symbol_sources"][0]["prior_tick"] is True

    recovered_part, recovered_whole = cs.unbind(out)
    assert torch.equal(recovered_part, part[-1])
    assert torch.equal(recovered_whole, whole[-1])
