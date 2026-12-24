"""Exact-parity tests for item 1.3 sentence-loop hotpath optimizations."""
from types import SimpleNamespace

import pytest
import torch

import ChunkJournal
import TreeRead
from Memory import STMChunks


def _ref_fresh_identity(state, records, free_ids, *, trial_base=None, trial_limit=None):
    used = (state[STMChunks.IDENTITY][..., None] == free_ids).any(1)
    used |= (records[..., 2:8, None] == free_ids).any(1).any(1)
    used |= (records[:, :, (12, 24), None] == free_ids).any(1).any(1)
    available = (free_ids >= 0) & ~used
    index = available.long().argmax(-1)
    candidate = free_ids.expand(used.shape[0], -1).gather(1, index[:, None])[:, 0]
    fallback = torch.full_like(candidate, -1)
    if trial_base is not None:
        latest = torch.maximum(
            state[STMChunks.IDENTITY].amax(-1),
            records[:, :, (2, 3, 4, 6, 12, 24)].flatten(1).amax(-1),
        )
        fallback = (latest + 1).clamp_min(trial_base)
        fallback = torch.where(fallback < trial_limit, fallback, -1)
    return torch.where(available.any(-1), candidate, fallback)


def test_fresh_identity_matches_reference_broadcast():
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")

    for dev in devices:
        B, C, J, W = 3, 8, 5, ChunkJournal.RECORD_WIDTH
        state = STMChunks.empty(B, C, 4, device=dev)
        state_ids = state[STMChunks.IDENTITY].clone()
        state_ids[0, :3] = torch.tensor([10, 12, 14], device=dev)
        state_ids[1, :2] = torch.tensor([11, -1], device=dev)
        state = list(state)
        state[STMChunks.IDENTITY] = state_ids
        state = tuple(state)

        records = torch.full((B, J, W), -1, dtype=torch.long, device=dev)
        records[0, 0, 2] = 11
        records[0, 1, 7] = 13
        records[0, 2, 12] = 15
        records[1, 0, 24] = 10
        records[1, 3, 4] = 11  # duplicate entry

        free_1d = torch.tensor([-1, 10, 11, -1, 12, 13, 14, 15, 16, 17], dtype=torch.long, device=dev)
        actual = ChunkJournal.fresh_identity(state, records, free_1d, trial_base=100, trial_limit=120)
        expected = _ref_fresh_identity(state, records, free_1d, trial_base=100, trial_limit=120)
        assert torch.equal(actual, expected)

        # Exhausted pool triggers trial_base fallback and trial_limit guard
        exhausted = torch.tensor([-1, 10, 11, 12, 13, 14, 15], dtype=torch.long, device=dev)
        actual_fb = ChunkJournal.fresh_identity(state, records, exhausted, trial_base=100, trial_limit=105)
        expected_fb = _ref_fresh_identity(state, records, exhausted, trial_base=100, trial_limit=105)
        assert torch.equal(actual_fb, expected_fb)

        # All-negative free_ids & zero-width records
        all_neg = torch.full((4,), -1, dtype=torch.long, device=dev)
        empty_records = records[:, :0, :]
        actual_neg = ChunkJournal.fresh_identity(state, empty_records, all_neg)
        expected_neg = _ref_fresh_identity(state, empty_records, all_neg)
        assert torch.equal(actual_neg, expected_neg)


def test_tree_read_node_rows_caching_and_single_parents(monkeypatch):
    from PartsOfSpeech import PartsOfSpeech

    speech = PartsOfSpeech(arguments=("opA_argin1", "opA_argout", "opB_argin1"))
    speech._operation_symbols = torch.tensor([7, 9], dtype=torch.long)
    speech._value_start = 0
    speech._value_width = 4
    speech._value_arguments = torch.tensor([
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
    ])

    class _DummyLang:
        def __init__(self):
            self.parts_of_speech = speech
            self._right_first_operations = torch.tensor([True, False])

    language = _DummyLang()
    tree = STMChunks.empty(2, 6, 4)
    tree, _ = STMChunks.deposit(tree, torch.tensor([[1., 0., 0., 0.], [0., 0., 1., 0.]]), torch.tensor([True, True]), order=0)
    tree, _ = STMChunks.deposit(tree, torch.tensor([[0., 1., 0., 0.], [0., 0., 0., 1.]]), torch.tensor([True, True]), order=0)

    calls = {"parents": 0}
    orig_parents = STMChunks.parents

    def counting_parents(state):
        calls["parents"] += 1
        return orig_parents(state)

    monkeypatch.setattr(STMChunks, "parents", staticmethod(counting_parents))
    first = TreeRead.node_rows(language, tree)
    assert calls["parents"] == 1
    second = TreeRead.node_rows(language, tree)
    assert calls["parents"] == 2
    for k in first:
        assert torch.equal(first[k], second[k])
    # seat_tables cache returns identical tensors and supports device/dtype args
    t1 = TreeRead.seat_tables(language, device=torch.device("cpu"), dtype=torch.float32)
    t2 = TreeRead.seat_tables(language, device=torch.device("cpu"), dtype=torch.float32)
    assert t1[0] is t2[0] and t1[1] is t2[1] and t1[2] is t2[2]


def test_choose_operation_legality_cache_exact_parity():
    from test_mm_xor import _fresh_model
    model, _, _ = _fresh_model("data/MM_text.xml")
    language = model.attention.control
    B, D = 2, model.conceptualSpace.stm.concept_dim
    stm = STMChunks.empty(B, 8, D)
    language._reference_bank = model._sentence_reference_bank(torch.tensor([True, True]), stm[0][:, 0])
    w0 = torch.randn(B, D)
    w1 = torch.randn(B, D)
    stm, _ = STMChunks.deposit(stm, w0, torch.tensor([True, True]), order=0)
    stm, _ = STMChunks.deposit(stm, w1, torch.tensor([True, True]), order=0)
    from ChunkJournal import empty_scope
    ref_scope = empty_scope(stm[0])
    prev_unary = torch.full((B, stm[0].shape[1]), -1, dtype=torch.long)

    def _uncached(row_gate, closing, rounds_left):
        language.__dict__.pop("_legality_prep_cache", None)
        # Call directly without populating cache by running once with popped cache
        res = language.choose_operation(
            stm, row_gate, slots=1, sample=False, allowance=2,
            rounds_left=rounds_left, reference_scope=ref_scope,
            previous_unary=prev_unary, policy_grad=False, closing=closing, legality=True,
        )
        language.__dict__.pop("_legality_prep_cache", None)
        return res

    for row_gate in (
        torch.tensor([True, True]),
        torch.tensor([True, False]),
        torch.tensor([False, True]),
        torch.tensor([False, False]),
    ):
        for closing in (False, True):
            rl = torch.tensor([4, 1], dtype=torch.long)
            expected = _uncached(row_gate, closing, rl)
            # First call populates cache; second hits cache
            actual_miss = language.choose_operation(
                stm, row_gate, slots=1, sample=False, allowance=2,
                rounds_left=rl, reference_scope=ref_scope,
                previous_unary=prev_unary, policy_grad=False, closing=closing, legality=True,
            )
            assert torch.equal(actual_miss, expected)
            actual_hit = language.choose_operation(
                stm, row_gate, slots=1, sample=False, allowance=2,
                rounds_left=rl, reference_scope=ref_scope,
                previous_unary=prev_unary, policy_grad=False, closing=closing, legality=True,
            )
            assert torch.equal(actual_hit, expected)

    # Mutating STM must invalidate the cache automatically
    stm2, _ = STMChunks.deposit(stm, torch.randn(B, D), torch.tensor([True, True]), order=0)
    expected2 = language.choose_operation(
        stm2, torch.tensor([True, True]), slots=1, sample=False, allowance=2,
        rounds_left=torch.tensor([3, 3]), reference_scope=ref_scope,
        previous_unary=prev_unary, policy_grad=False, closing=False, legality=True,
    )
    language.__dict__.pop("_legality_prep_cache", None)
    fresh2 = language.choose_operation(
        stm2, torch.tensor([True, True]), slots=1, sample=False, allowance=2,
        rounds_left=torch.tensor([3, 3]), reference_scope=ref_scope,
        previous_unary=prev_unary, policy_grad=False, closing=False, legality=True,
    )
    assert torch.equal(expected2, fresh2)
