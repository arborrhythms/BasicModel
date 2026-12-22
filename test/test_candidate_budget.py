"""Framework constraints and independent cross-modal response checks."""
from types import SimpleNamespace as NS

import torch

from CandidateBudget import project


def check_budget(owner):
    store = owner._concept_allocator.layer(0)
    tol = 1e-5
    for sigma in (owner.order_zero, *store.orders):
        w = sigma.candidate_weight.detach()
        neg = getattr(sigma, 'candidate_against', None)
        if hasattr(sigma, 'source_range'):
            lo, hi = sigma.source_range
            w = torch.cat((w[:, lo:hi], w[:, sigma._bias_column:]), dim=1)
            if neg is not None:
                neg_d = neg.detach()
                neg_d = torch.cat((neg_d[:, lo:hi], neg_d[:, sigma._bias_column:]), dim=1)
        else:
            neg_d = None if neg is None else neg.detach()
        if neg_d is not None:
            assert (w >= -tol).all() and (neg_d >= -tol).all()
            assert (w.sum(1) + neg_d.sum(1) <= 1. + tol).all()
        else:
            assert (w.abs().sum(1) <= 1. + tol).all()
        if getattr(sigma, 'four_routes', None) is not None and hasattr(sigma, 'table'):
            active = sigma.table >= 0
            if bool(active.any()):
                flat = sigma.four_routes.detach().view(*sigma.table.shape, 4)
                masses = (flat.clamp_min(0.) * active[..., None]).sum((1, 2))
                assert (masses <= 1. + tol).all()
    for pi in store.field_pi:
        if hasattr(pi, 'full_start'):
            w = pi.candidate_weight.detach()
            assert (w >= -tol).all()
            assert (w.sum(1) <= 1. + tol).all()
        if hasattr(pi, 'exponents') and hasattr(pi, 'coordinates'):
            active = pi.coordinates >= 0
            if bool(active.any()):
                w = pi.exponents.detach()
                masses = (w.clamp_min(0.) * active).sum(1)
                assert (masses <= 1. + tol).all()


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
        # The trainer is the local session (4011121613). The same step the
        # gradient of ones asked of the former optimizer, a uniform decrease,
        # is proposed to it and committed.
        session = model.getOptimizer()
        store = owner._concept_allocator.layer(0)
        sigma, pi = store.orders[0], store.field_pi[0]
        unchanged = owner.order_zero.candidate_weight.detach().clone()
        before = sigma.candidate_weight.detach().clone(), pi.candidate_weight.detach().clone()
        session.clear()
        session.reconstruct(sigma.candidate_weight, -torch.ones_like(sigma.candidate_weight))
        session.reconstruct(pi.candidate_weight, -torch.ones_like(pi.candidate_weight))
        session.commit()
        assert not torch.equal(before[0], sigma.candidate_weight)
        assert not torch.equal(before[1], pi.candidate_weight)
        check_budget(owner)
        assert torch.equal(unchanged, owner.order_zero.candidate_weight)
    finally:
        model.End()


def test_project_leaves_frozen_heads_and_inaccessible_columns_bit_exact():
    from CandidateBudget import l1_ball
    # Row 0 frozen, row 1 outside L1 ball -> soft-thresholded, row 2 inside ball -> untouched.
    first = NS(full_start=0, candidate_start=0, n_candidates=3,
               candidate_weight=torch.tensor([[2., 1.], [2., 0.5], [0.2, 0.3]]),
               candidate_against=torch.tensor([[0.5, 0.5], [0.1, 0.2], [0.1, 0.1]]),
               table=torch.tensor([[0, 1], [0, -1]]), nOutput=2,
               four_routes=torch.tensor([[[1., 1., 0., 0.], [0.5, 0., 0., 0.]],
                                         [[2., 1., 0., 0.], [5., 5., 5., 5.]]]).reshape(4, 2, 2))
    upper = NS(full_start=0, candidate_start=3, n_candidates=1,
               candidate_weight=torch.tensor([[2., 1., 9., 4., 0.]]),
               candidate_against=torch.tensor([[0., 0., 7., 0., 2.]]),
               source_range=(0, 2), _bias_column=3)
    pi = NS(full_start=0, candidate_start=0, n_candidates=2, nOutput=2,
            candidate_weight=torch.tensor([[1., 2.], [2., 2.]]),
            coordinates=torch.tensor([[0, 1], [0, -1]]),
            exponents=torch.tensor([[1., 2.], [2., 9.]]))
    store = NS(orders=[upper], _starts=[3], field_pi=[pi, NS()])
    owner = NS(order_zero=first, _concept_allocator=NS(layer=lambda _: store), _frozen_rows=lambda: {0})
    project(owner)
    # Frozen full row 0 untouched; row 1 soft-thresholded onto L1=1; row 2 inside ball untouched.
    torch.testing.assert_close(first.candidate_weight[0], torch.tensor([2., 1.]))
    torch.testing.assert_close(first.candidate_weight[2], torch.tensor([0.2, 0.3]))
    torch.testing.assert_close(first.candidate_against[2], torch.tensor([0.1, 0.1]))
    # For row 1: [2.0, 0.5, 0.1, 0.2] -> Euclidean simplex projection is [1.0, 0., 0., 0.] (sparsifies weak entries!).
    torch.testing.assert_close(first.candidate_weight[1], torch.tensor([1., 0.]))
    torch.testing.assert_close(first.candidate_against[1], torch.tensor([0., 0.]))
    # Indexed row 0 is frozen -> untouched; indexed row 1 active slot projected onto L1=1, inactive slot untouched.
    indexed = first.four_routes.view(2, 2, 4)
    torch.testing.assert_close(indexed[0, 0], torch.tensor([1., 1., 0., 0.]))
    torch.testing.assert_close(indexed[1, 0], torch.tensor([1., 0., 0., 0.]))
    torch.testing.assert_close(indexed[1, 1], torch.tensor([5., 5., 5., 5.]))
    # Inaccessible column 2 on upper untouched; legal columns [2, 1, 4, 0] + [0, 0, 0, 2] -> [0, 0, 1, 0] + [0, 0, 0, 0].
    torch.testing.assert_close(upper.candidate_weight, torch.tensor([[0., 0., 9., 1., 0.]]))
    torch.testing.assert_close(upper.candidate_against, torch.tensor([[0., 0., 7., 0., 0.]]))
    # Pi full & indexed obey the same L1<=1 budget, preserving frozen row 0 and inactive slot.
    torch.testing.assert_close(pi.candidate_weight, torch.tensor([[1., 2.], [.5, .5]]))
    torch.testing.assert_close(pi.exponents[0], torch.tensor([1., 2.]))
    torch.testing.assert_close(pi.exponents[1], torch.tensor([1., 9.]))
    assert torch.equal(l1_ball(torch.tensor([[0.2, -0.3]])), torch.tensor([[0.2, -0.3]]))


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
