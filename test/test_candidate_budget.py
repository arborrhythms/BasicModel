"""Framework constraints and independent cross-modal response checks."""
from types import SimpleNamespace as NS

import torch

from CandidateBudget import project


def check_budget(owner):
    store = owner._concept_allocator.layer(0)
    for sigma in (owner.order_zero, *store.orders):
        w = sigma.candidate_weight.detach()
        if hasattr(sigma, 'source_range'):
            lo, hi = sigma.source_range
            w = torch.cat((w[:, lo:hi], w[:, sigma._bias_column:]), dim=1)
        torch.testing.assert_close(w.abs().sum(1), w.new_ones(len(w)))
    for pi in store.field_pi:
        if hasattr(pi, 'full_start'):
            w = pi.candidate_weight.detach()
            assert (w >= 0).all()
            torch.testing.assert_close(w.sum(1), w.new_ones(len(w)))


def test_fresh_model_and_real_optimizer_enforce_both_budgets(tmp_path):
    from pathlib import Path
    from Models import BaseModel
    from data import Data
    xml = Path('data/MM_early.xml').read_text().replace('<architecture>',
        '<architecture><normalizeCandidates>true</normalizeCandidates>')
    config = tmp_path / 'budget.xml'
    config.write_text(xml)
    model, _ = BaseModel.from_config(str(config), data=Data())
    try:
        owner = model._concept_owner()
        check_budget(owner)
        optimizer = model.getOptimizer()
        store = owner._concept_allocator.layer(0)
        sigma, pi = store.orders[0], store.field_pi[0]
        unchanged = owner.order_zero.candidate_weight.detach().clone()
        optimizer.zero_grad()
        sigma.candidate_weight.grad = torch.ones_like(sigma.candidate_weight)
        pi.candidate_weight.grad = torch.ones_like(pi.candidate_weight)
        optimizer.step()
        check_budget(owner)
        assert torch.equal(unchanged, owner.order_zero.candidate_weight)
    finally:
        model.End()


def test_project_leaves_frozen_heads_and_inaccessible_columns_bit_exact():
    first = NS(full_start=0, candidate_start=0, n_candidates=2,
               candidate_weight=torch.tensor([[2., 1.], [-2., 2.]]))
    upper = NS(full_start=0, candidate_start=2, n_candidates=1,
               candidate_weight=torch.tensor([[2., 2., -3., 4., -2.]]),
               source_range=(0, 2), _bias_column=3)
    pi = NS(full_start=0, candidate_start=0, n_candidates=2,
            candidate_weight=torch.tensor([[1., 2.], [-2., -2.]]))
    store = NS(orders=[upper], field_pi=[pi, NS()])
    owner = NS(order_zero=first, _concept_allocator=NS(layer=lambda _: store), _frozen_rows=lambda: {0})
    project(owner)
    torch.testing.assert_close(first.candidate_weight, torch.tensor([[2., 1.], [-.5, .5]]))
    torch.testing.assert_close(upper.candidate_weight, torch.tensor([[.2, .2, -3., .4, -.2]]))
    torch.testing.assert_close(pi.candidate_weight, torch.tensor([[1., 2.], [.5, .5]]))


def test_cross_modal_comparison_rejects_constant_and_swapped_responses():
    from probe_word_object import compare
    w = torch.eye(4)
    assert compare(w, w)['object_to_word'] == 4
    assert compare(w, w.flip(0))['word_to_object'] == 0
    assert compare(w, torch.ones_like(w))['distinct_objects'] == 1
    assert compare(w, torch.ones_like(w))['distinct_words'] == 4
    for direction in ('word_to_object', 'object_to_word'):
        assert compare(w, torch.ones_like(w))[direction] == 0


def test_open_attention_estimate_precedes_priming_and_survives_later_weight_changes():
    from test_item135_embedding import opening
    from ConceptPlacement import apply_moves
    from IntuitionField import open_field
    from unittest.mock import patch

    owner, table, activity, pi, parent = opening()
    owner.nVectors = len(table)
    owner._observed_knowing = torch.zeros(2, 3, 2)
    model = NS(_concept_owner=lambda: owner, _sentence_training=True, _placement_openings=[])
    before = table.clone()
    with patch('SentenceField.inventory', return_value=torch.arange(3)):
        open_field(model, NS(evidence=activity, when=None))
    assert torch.equal(before, table)
    # Neither later evidence nor changed geometry of membership may
    # reverse a pull that was already determined by the opening.
    parent.candidate_weight.zero_()
    pi.candidate_weight.data[1] = torch.tensor([0., 1.])
    activity.zero_()
    owner._observed_knowing.zero_()
    apply_moves(owner, model._placement_openings)
    assert table[0] @ table[1] > before[0] @ before[1]
    assert torch.equal(before[2], table[2])
