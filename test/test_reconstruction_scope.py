"""The retained reading modes reconstruct; absent candidates are counted."""
from types import SimpleNamespace

import pytest
import torch

from Models import BasicModel


@pytest.mark.parametrize('synthesis,analysis,grammar,expected', [
    ('meronomy', 'meronomy', True, 'understanding'),
    ('meronomy', 'meronomy', False, 'perception: no grammar'),
])
def test_reconstruction_scope_follows_live_reading_and_grammar(synthesis, analysis, grammar, expected):
    model = SimpleNamespace(word_brackets=True,
        perceptualSpace=SimpleNamespace(_meronomy=synthesis == 'meronomy'),
        wholeSpace=SimpleNamespace(analysis_mode=analysis),
        symbolSpace=SimpleNamespace(languageLayer=SimpleNamespace(
            operation_layer=object() if grammar else None)))
    assert BasicModel._understanding_reconstruction_scope(model) == expected


def test_candidate_coverage_counts_missing_sentences_without_hiding_present_ones():
    isp = SimpleNamespace(
        _word_active_mask=torch.tensor([[True, True, False], [True, False, False]]),
        _ar_concept_lookup_rows=torch.tensor([[1, 2, -1], [1, -1, -1]]),
        _ar_concept_lookup_atoms=torch.ones(2, 3, 4),
        _ar_concept_lookup_sentence_ids=torch.tensor([[0, 0, -1], [0, -1, -1]]),
        _ar_bank_bytes=torch.ones(2, 3, 2, dtype=torch.long),
        _ar_bank_valid=torch.tensor([
            [[True, True], [True, True], [False, False]],
            [[False, False], [False, False], [False, False]],
        ]),
    )
    BasicModel._validate_reconstruction_bank(SimpleNamespace(inputSpace=isp))
    assert isp._reconstruction_sentence_available.tolist() == [[True], [False]]
    assert int(isp._reconstruction_missing_sentence_count) == 1


def test_missing_candidate_cost_is_zero_with_zero_gradient():
    from test_word_store import _surface_snapshot_model
    model = _surface_snapshot_model()
    try:
        isp = model.inputSpace
        reference = isp._ar_word_object_atoms
        ready, bank, values, valid = model._snapshot_tables(reference)
        target_ready, target, mask = model._byte_tables(*reference.shape[:2])
        idea = reference[:, 0].detach().clone().requires_grad_(True)
        cost = model._byte_word_cost(idea, torch.tensor(0), bank, values,
                                    torch.zeros_like(valid), target, mask, ready and target_ready)
        assert torch.equal(cost, torch.zeros_like(cost))
        gradient, = torch.autograd.grad(cost.sum(), idea)
        assert torch.equal(gradient, torch.zeros_like(gradient))
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
def test_reconstruction_report_zeros_missing_targets_without_diluting_the_owned_cost(tmp_path, monkeypatch):
    import util
    from test_packed_reconstruction_parity import build_model
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = build_model(tmp_path, word_capacity=8)
    model.inputSpace.data.has_supervised_outputs = False  # Input/storage probe has no answer target.
    stage = model._stage_snapshot_bytes
    def without_second_sentence():
        stage()
        isp = model.inputSpace
        isp._ar_bank_valid[1] = False
    monkeypatch.setattr(model, '_stage_snapshot_bytes', without_second_sentence)
    prime=model._prime_sentence_symbols
    def without_second_row_candidates(sid):
        from dataclasses import replace
        prime(sid)
        bank=model._sentence_primed_bank
        rows = bank.rows.clone()
        rows[1] = -1
        byte_valid = bank.byte_valid.clone()
        byte_valid[1] = False
        model._sentence_primed_bank=replace(bank,rows=rows,byte_valid=byte_valid)
    monkeypatch.setattr(model,'_prime_sentence_symbols',without_second_row_candidates)
    try:
        model._install_unit_span_fn()
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ['quorp flarn', 'wug blim'])
        raw = model.inputSpace.prepInput(['quorp flarn', 'wug blim'])
        with torch.no_grad():
            model.runBatch(train=False, batchSize=2, split='validation',
                batch_override=(raw, torch.empty(2, 0)))
        assert int(model.inputSpace._reconstruction_missing_sentence_count) == 1
        assert float(model._recon_sentence_costs[1, 0]) == 0.
        entry, = model._sentence_reconstructions
        assert model.inputSpace._reconstruction_sentence_available[:, 0].tolist() == [True, False]
        for column in (1, 2, 4):  # idea cost, byte cost, and per-sentence costs
            assert torch.count_nonzero(entry[column][1]) == 0
            assert not entry[column][0].requires_grad
        torch.testing.assert_close(model._recon_cost[0], model._recon_sentence_costs[0, 0])
        torch.testing.assert_close(model._recon_cost[1], torch.zeros_like(model._recon_cost[1]))
    finally:
        model.End()
        model.symbolSpace.soft_reset()
