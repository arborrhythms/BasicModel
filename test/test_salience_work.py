"""Vertical inverse work and gradient parity."""
from types import SimpleNamespace

import pytest
import torch

import Salience
from LookForecast import OccurrenceCredit
from test_item11_joint_candidates import student
from test_open_attend import _read_kind


def test_zero_upper_targets_skip_routes_and_preserve_delay(monkeypatch):
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        assert store.orders and all(hasattr(s, 'full_start') for s in store.orders)

        def unexpected(*args, **kwargs):
            raise AssertionError('empty targets executed a vertical projection')

        for layer in store.orders:
            monkeypatch.setattr(layer, '_full_weights_lanes', unexpected)
            monkeypatch.setattr(layer, 'back_lanes', unexpected)
        monkeypatch.setattr(store.symbol_table.pi, 'back_logs_at', unexpected)
        field = torch.zeros(owner.nVectors, 2, 1, 2)
        field[0] = .5
        field.requires_grad_()
        result, delay = Salience.descend_orders(owner, field, charted=True, return_delayed=True)
        assert torch.equal(result, field) and not delay.any()
        assert torch.equal(torch.autograd.grad(result.sum(), field)[0], torch.ones_like(field))
    finally:
        model.End()


def test_joint_uncharted_readings_match_separate_forecasts(monkeypatch):
    owner, (x, y, upper), _ = _read_kind()
    field = torch.zeros(owner.nVectors, 2, 1, 2)
    field[[x, y, upper], :, :, 0] = .25
    request = torch.full((owner.nVectors, 2, 2), .5, requires_grad=True)
    credit = OccurrenceCredit.__new__(OccurrenceCredit)
    credit.owner, credit.choose_extent = owner, False
    credit.bank = SimpleNamespace(rows=(0, 1), span=torch.zeros(2, 1, 2),
                                  registry=None, place_axes=None, table=None)
    above = Salience.descend_orders
    widths = []

    def reference(owner, values, **kwargs):
        if kwargs.get('queries', 1) == 2:
            sub = dict(kwargs, queries=1)
            return torch.cat([above(owner, part, **sub) for part in values.chunk(2, 1)], 1)
        return above(owner, values, **kwargs)

    def counted(owner, values, **kwargs):
        widths.append((values.size(1), kwargs.get('queries', 1)))
        return above(owner, values, **kwargs)

    def read(fn):
        monkeypatch.setattr(Salience, 'descend_orders', fn)
        out = credit.forecast(request, field)
        return out, torch.autograd.grad(out.sum(), request)[0]

    expected = read(reference)
    actual = read(counted)
    assert widths == [(2, 1), (4, 2)]
    assert actual[1].any()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('readings', [1, 2])
def test_batched_forecast_queries_isolate_placement_and_coincidence(readings, monkeypatch):
    from PerceptField import PerceptField
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        assert hasattr(store, 'field_pi') and hasattr(owner, '_field_pi_columns')
        with torch.no_grad():
            # Each kind reads the products of the order below it and nothing
            # else: a request spread over every column of the inventory
            # would move no one of them by an amount to compare.
            for order, (sigma, pi) in enumerate(zip(store.orders, store.field_pi)):
                first = owner.order_slice(order)[0] + pi.full_start
                products = slice(first, first + pi.n_candidates)
                for name, low, high in (('candidate_weight', .2, .6), ('candidate_against', .1, .3)):
                    weight = getattr(sigma, name, None)
                    if weight is not None:
                        weight.zero_()
                        weight[:, products].uniform_(low, high)
                # A product's exponents share one unit. Each at .4 over every
                # coordinate would leave nothing of the product.
                pi.candidate_weight.uniform_(.2, .6)
                pi.candidate_weight.div_(pi.candidate_weight.sum(-1, keepdim=True))

        V = owner.nVectors
        B = 1
        P = int(owner.basic_percepts.width)
        pf_vals = torch.rand(P, B, readings, 2)
        codes = torch.rand(P, P)
        where = torch.tensor([[[0, 2]] if readings == 1 else [[0, 2], [2, 4]]], dtype=torch.long)
        when_coincident = torch.tensor([[[0, 2]] if readings == 1 else [[0, 2], [1, 3]]], dtype=torch.long)

        def make_pf(when_tensor):
            return PerceptField(
                keys=(), values=pf_vals, events=torch.zeros(P, B, 0, 2),
                spans=torch.zeros(B, 0, 2, dtype=torch.long),
                where=where, when=when_tensor, codes=codes,
            )

        owner._percept_field = make_pf(when_coincident)
        q0 = torch.rand(V, B, readings, 2)
        if readings == 2:
            # Ensure reading 0 carries higher magnitude so coincident [0,2]&[1,3] diverges from disjoint [0,1]&[2,3].
            q0[:, :, 0, :] = q0[:, :, 0, :] * 0.3 + 0.65
            q0[:, :, 1, :] = q0[:, :, 1, :] * 0.25 + 0.05
        q0.requires_grad_()
        q1 = torch.rand(V, B, readings, 2, requires_grad=True)

        sep0 = Salience.descend_orders(owner, q0)
        sep1 = Salience.descend_orders(owner, q1)
        g_sep0, = torch.autograd.grad(sep0.sum(), q0)
        g_sep1, = torch.autograd.grad(sep1.sum(), q1)

        batched = Salience.descend_orders(owner, torch.cat((q0, q1), dim=1), queries=2)
        b0, b1 = batched.chunk(2, dim=1)
        torch.testing.assert_close(b0, sep0, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(b1, sep1, atol=1e-6, rtol=1e-5)

        gb0_q0, gb0_q1 = torch.autograd.grad(b0.sum(), (q0, q1), retain_graph=True, allow_unused=True)
        gb1_q0, gb1_q1 = torch.autograd.grad(b1.sum(), (q0, q1), allow_unused=True)
        torch.testing.assert_close(gb0_q0, g_sep0, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(gb1_q1, g_sep1, atol=1e-6, rtol=1e-5)
        assert gb0_q1 is None or torch.equal(gb0_q1, torch.zeros_like(q1))
        assert gb1_q0 is None or torch.equal(gb1_q0, torch.zeros_like(q0))

        # Preserve coincidence within each multi-reading query (disjoint vs coincident must differ).
        if readings == 2:
            # One kind for each product of order zero, and no request from
            # above: the share asked of a product is then within its range,
            # and its size shows in what reaches its concept.
            with torch.no_grad():
                for order, sigma in enumerate(store.orders):
                    for name in ('candidate_weight', 'candidate_against'):
                        weight = getattr(sigma, name, None)
                        if weight is not None:
                            weight.zero_()
                first = owner.order_slice(0)[0] + store.field_pi[0].full_start
                at = torch.arange(min(store.field_pi[0].n_candidates, store.orders[0].n_candidates))
                store.orders[0].candidate_weight[at, first + at] = .9
            coincident = Salience.descend_orders(owner, q0.detach())
            owner._percept_field = make_pf(torch.tensor([[[0, 1], [2, 3]]], dtype=torch.long))
            disjoint0 = Salience.descend_orders(owner, q0.detach())
            assert (disjoint0 - coincident).abs().max().item() > 1e-6
    finally:
        model.End()


@pytest.mark.parametrize('readings', [1, 2])
def test_forecast_matches_separate_queries_with_placed_readings(monkeypatch, readings):
    from PerceptField import PerceptField

    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        with torch.no_grad():
            for sigma in (*store.orders, *store.field_pi):
                if hasattr(sigma, 'candidate_weight'):
                    sigma.candidate_weight.zero_()
                    sigma.candidate_weight[:, :min(4, sigma.candidate_weight.shape[1])].uniform_(.4, .8)
                if hasattr(sigma, 'candidate_against'):
                    sigma.candidate_against.zero_()
                    sigma.candidate_against[:, :min(4, sigma.candidate_against.shape[1])].uniform_(.1, .3)

        V = owner.nVectors
        B = 1
        P = int(owner.basic_percepts.width)
        where = torch.tensor([[[0, 2]] if readings == 1 else [[0, 2], [2, 4]]], dtype=torch.long)
        when = torch.tensor([[[0, 2]] if readings == 1 else [[0, 2], [1, 3]]], dtype=torch.long)
        owner._percept_field = PerceptField(
            keys=(), values=torch.rand(P, B, readings, 2),
            events=torch.zeros(P, B, 0, 2), spans=torch.zeros(B, 0, 2, dtype=torch.long),
            where=where, when=when, codes=torch.rand(P, P),
        )
        field = torch.rand(V, B, readings, 2)
        request = torch.rand(V, B, 2, requires_grad=True)

        credit = OccurrenceCredit.__new__(OccurrenceCredit)
        credit.owner, credit.choose_extent = owner, False
        credit.bank = SimpleNamespace(
            rows=(0,) if readings == 1 else (0, 1),
            row_ids=torch.arange(readings),
            span=torch.zeros(B, readings, 2),
            registry=None, place_axes=None, table=None,
        )

        above_orig = Salience.descend_orders

        def separate_above(owner_arg, values, *, queries=1, **kwargs):
            if queries > 1:
                sub = dict(kwargs, queries=1)
                return torch.cat([above_orig(owner_arg, p, **sub) for p in values.chunk(queries, dim=1)], dim=1)
            return above_orig(owner_arg, values, **kwargs)

        actual = credit.forecast(request, field)
        actual_grad, = torch.autograd.grad(actual.sum(), request, retain_graph=True)

        monkeypatch.setattr(Salience, 'descend_orders', separate_above)
        expected = credit.forecast(request, field)
        expected_grad, = torch.autograd.grad(expected.sum(), request)

        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-5)
    finally:
        model.End()


def test_vertical_return_shares_gate_and_gradients(monkeypatch):
    model = student()
    try:
        owner = model._concept_owner()
        layers = list(owner._concept_allocator.layer(0).orders)
        assert layers and all(hasattr(s, 'source_range') for s in layers)
        counters = []
        for sigma in layers:
            original = sigma._full_weights_lanes

            def count(*args, fn=original, **kwargs):
                counters.append(1)
                return fn(*args, **kwargs)

            monkeypatch.setattr(sigma, '_full_weights_lanes', count)

        value = torch.rand(owner.nVectors, 1, 1, 2, requires_grad=True)
        error = torch.randn_like(value)
        params = [value] + [p for s in layers for p in (s.candidate_weight, s.candidate_against)]
        # The model comes with its parameters out of autograd, the local
        # session's rule (4011121613). The two descents are compared in
        # their derivatives as well as their values, so the candidate
        # weights are recorded here for this measurement alone.
        assert not any(p.requires_grad for p in params[1:])
        for p in params[1:]:
            p.requires_grad_(True)

        def read(reuse):
            for layer in layers:
                if not reuse:
                    monkeypatch.setattr(layer, "sums_with_routes", None)
            counters.clear()
            result = Salience.descend_orders(owner, value)
            gradients = torch.autograd.grad(result, params, error)
            return result.detach(), gradients, len(counters)

        baseline, expected, before = read(True)
        actual, gradients, after = read(False)
        assert after == 2 * before and before == len(layers)
        assert torch.equal(actual, baseline)
        assert all(g.ne(0).any() for g in expected)
        torch.testing.assert_close(gradients, expected)
    finally:
        model.End()


def test_compiled_orders_follow_live_targets_and_preserve_gradients():
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        assert store.orders
        field = torch.rand(owner.nVectors, 2, 1, 2)
        # 9c9ec6de75 bounds the compiled code chart: a lower order may light
        # at most a power of two <= 2**20 // width rows (an overfull chart invalidates the
        # brick). Light every other row, within that bound in every order.
        field[1::2] = 0
        error = torch.randn_like(field)

        def read(x):
            return Salience.descend_orders(owner, x, charted=True, return_delayed=True)

        def run(fn, x):
            x = x.detach().requires_grad_()
            values, delay = fn(x)
            grad, = torch.autograd.grad(((values + delay) * error).sum(), x)
            return values, delay, grad

        expected = run(read, field)
        compiled = torch.compile(read, fullgraph=True, backend='aot_eager')
        torch.testing.assert_close(run(compiled, field), expected)
        empty = torch.zeros_like(field)
        torch.testing.assert_close(run(compiled, empty), run(read, empty))
    finally:
        model.End()


@torch.no_grad()
def test_a_near_absent_factor_rises_no_further_than_the_request():
    """A product read near zero and asked to rise has a ratio without bound.
    Its factors stop at what was asked, and a well-read product is exact."""
    from Salience import inverse_logs, updated_lanes
    own = torch.tensor([0., 1e-6, .1, .9]).reshape(4, 1, 1, 1).expand(4, 1, 1, 2)
    for wanted in (.5, 1.45):
        ceiling = torch.full((1, 1, 1, 2), max(wanted, 1.))
        for held in (0., 1e-9, 1e-7, 1e-5, 1e-3, .1):
            product = torch.full((1, 1, 1, 2), held)
            routed = inverse_logs(product, wanted - product, torch.ones_like(product, dtype=torch.bool),
                                  torch.float32, 1e-8)
            moved = updated_lanes(own, routed.expand(4, -1, -1, -1), torch.float32, 1e-8, ceiling)
            assert (moved >= own).all() and (moved <= ceiling).all(), (wanted, held, moved)
        product = own[3:]
        routed = inverse_logs(product, wanted - product, torch.ones_like(product, dtype=torch.bool),
                              torch.float32, 1e-8)
        exact = updated_lanes(product, routed, torch.float32, 1e-8, ceiling)
        torch.testing.assert_close(exact, torch.full_like(exact, wanted))
