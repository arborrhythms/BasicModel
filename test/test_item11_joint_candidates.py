"""Anonymous seats participate in ordinary symbols before any admission."""
from pathlib import Path

import torch

from CandidateField import order_fields
from Models import BaseModel
from data import Data


def student():
    config = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    model, _ = BaseModel.from_config(str(config), data=Data())
    model._tensor_peer_while_eager = True
    return model


def test_each_candidate_has_one_local_seat_and_one_order():
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        optimizer = model.getOptimizer()
        params = {id(p) for group in optimizer.param_groups for p in group['params']}
        for layer in model._active_candidate_layers(owner):
            seats = layer.candidate_seats
            assert len(seats) == len(set(seats.tolist())) == layer.n_candidates
            assert seats.min() >= layer.nOutput
        assert owner.order_zero.candidate_order == 0
        for order, sigma in zip(store._order_of_sigma, store.orders, strict=True):
            assert sigma.candidate_order == order
            assert id(sigma.candidate_columns) in params
            pi = store.field_pi[order - 1]
            assert pi.candidate_order == order - 1
            assert id(pi.anonymous_codes) in params
        before = dict(store._tensor_row_keys)
        x = torch.rand(owner.order_zero.n_candidates, 2, 1, 2, requires_grad=True)
        levels = order_fields(owner, x)
        assert len(levels) == 1 + len(store.orders)
        assert before == store._tensor_row_keys
        for upper in levels[1:]:
            assert torch.isfinite(upper).all() and upper.abs().sum() > 0
        grads = torch.autograd.grad(levels[-1].sum(), (x, store.field_pi[0].candidate_weight,
                                                      store.orders[0].candidate_columns))
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
        # Changing the field of a peer stream must leave this one alone.
        other = x.detach().clone()
        other[:, 1].uniform_()
        torch.testing.assert_close(order_fields(owner, other)[-1][:, 0], levels[-1][:, 0])
    finally:
        model.End()


def test_candidate_pi_geometry_and_sigma_columns_survive_reload(tmp_path):
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        x = torch.rand(owner.order_zero.n_candidates, 1, 1, 2)
        with torch.no_grad():
            store.orders[0].candidate_columns.uniform_()
            store.field_pi[0].anonymous_codes.uniform_()
            expected = order_fields(owner, x)
            model.save_weights(str(tmp_path / 'student.ckpt'))
    finally:
        model.End()
    fresh = student()
    try:
        assert fresh.load_weights(str(tmp_path / 'student.ckpt'), require_match=True)
        actual = order_fields(fresh._concept_owner(), x)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b)
    finally:
        fresh.End()


def test_two_simultaneous_readings_activate_one_pi_in_a_changing_field():
    """The same Pi must see support from either reading in each stream."""
    from Understanding import ConceptualField
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        pi = store.field_pi[0]
        count = owner.order_zero.n_candidates
        # Isolate one ordinary product with two coordinate factors. Vary all
        # other seats independently. This tests routing, not discovery.
        with torch.no_grad():
            pi.anonymous_codes[:, :2].zero_()
            pi.anonymous_codes[:2, :2].copy_(torch.eye(2))
            pi.candidate_weight[0].zero_()
            pi.candidate_weight[0, :2] = 1.
            store.orders[0].candidate_columns.copy_(torch.eye(count))
        readings = torch.rand(count, 3, 2, 2)
        readings[:2].zero_()
        readings[0, :2, 0, 0] = .6
        readings[1, 1:, 1, 0] = .8
        blank = torch.zeros(3, 2, 2, dtype=torch.long)
        field = ConceptualField(torch.full((1,), -1), torch.zeros(1, 3, 2, 2),
                                blank, blank, None)
        levels = order_fields(owner, readings.requires_grad_(), field=field)
        response = levels[1][0, :, 0, 0]
        torch.testing.assert_close(response, torch.tensor([0., .48, 0.]))
        gradient, = torch.autograd.grad(response.sum(), readings)
        assert gradient[0, 1, 0, 0] > 0 and gradient[1, 1, 1, 0] > 0
    finally:
        model.End()
