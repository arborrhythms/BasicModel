"""Vertical inverse work and gradient parity."""
from types import SimpleNamespace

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
        result, delay = Salience.above(owner, field, charted=True, return_delayed=True)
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
    above = Salience.above
    widths = []

    def reference(owner, values, **kwargs):
        if values.size(2) == 2:
            return torch.cat([above(owner, part, **kwargs) for part in values.chunk(2, 2)], 2)
        return above(owner, values, **kwargs)

    def counted(owner, values, **kwargs):
        widths.append(values.size(2))
        return above(owner, values, **kwargs)

    def read(fn):
        monkeypatch.setattr(Salience, 'above', fn)
        out = credit.forecast(request, field)
        return out, torch.autograd.grad(out.sum(), request)[0]

    expected = read(reference)
    actual = read(counted)
    assert widths == [1, 2]
    assert actual[1].any()
    torch.testing.assert_close(actual, expected)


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

        def read(reuse):
            for layer in layers:
                if not reuse:
                    monkeypatch.setattr(layer, "sums_with_routes", None)
            counters.clear()
            result = Salience.above(owner, value)
            gradients = torch.autograd.grad(result, params, error)
            return result.detach(), gradients, len(counters)

        baseline, expected, before = read(True)
        actual, gradients, after = read(False)
        assert after == 2 * before and before == len(layers)
        assert torch.equal(actual, baseline)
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
        error = torch.randn_like(field)

        def read(x):
            return Salience.above(owner, x, charted=True, return_delayed=True)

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
