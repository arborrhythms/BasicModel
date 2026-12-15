"""Compare the compact Pi descent to the full symbol-column implementation."""
import pytest
import torch

import Salience
from test_item11_joint_candidates import student


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pi_descent_matches_full_columns_and_gradients(monkeypatch, linked, dtype):
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        table = store.symbol_table
        pi = table.pi
        assert not table.covered
        rows = table.made()
        if linked:
            table.admit(rows[0], table.brought[rows[1]], .5, lanes=(1, 0))
            table.admit(rows[2], table.brought[rows[1]], .25)
        values = torch.rand(owner.nVectors, 2, 2, 2, requires_grad=True)
        previous = torch.rand(owner.nVectors, 2, 2, requires_grad=True)
        params = [values, previous, pi.value] + [
            p for s in store.orders for p in (s.candidate_weight, s.candidate_against)]
        error = torch.randn_like(values)

        def run():
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                result = Salience.above(owner, values, charted=True, previous=previous, return_delayed=True)
            return result, torch.autograd.grad(result, params, (error, error), allow_unused=True)

        calls = []
        orig = pi._slot_d

        def count(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        monkeypatch.setattr(pi, '_slot_d', count)
        actual = run()
        assert len(calls) == 1
        for layer in store.orders:
            monkeypatch.setattr(layer, 'returns_all_columns', lambda: False)
        expected = run()
        assert len(calls) > 1
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1])
        assert expected[1][2].abs().sum() > 0
    finally:
        model.End()


def test_empty_and_partial_pi_returns_only_touch_live_products():
    model = student()
    try:
        store = model._concept_owner()._concept_allocator.layer(0)
        pi = store.symbol_table.pi
        plan = store.product_plan(torch.float32, pi.value.device)
        outputs, inputs, _, factors, _ = plan
        assert factors is None and outputs.numel() > 1
        changes = torch.zeros(store.nInput, 2, 1, 2)
        held = torch.full((outputs.numel(), 2, 1, 2), .25)
        ids, moved = pi.back_products(plan, held, changes)
        assert ids.numel() == moved.numel() == 0
        changes[outputs[0], 1, 0, 1] = .25
        ids, moved = pi.back_products(plan, held, changes)
        assert torch.equal(ids, inputs[:1])
        assert torch.count_nonzero(moved - held[:1]) == 1
    finally:
        model.End()


def test_linked_pi_fullgraph_and_empty_residual():
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        table = store.symbol_table
        a, b = table.made()[:2]
        table.admit(a, table.brought[b], .5, lanes=(1, 0))
        pi = table.pi
        field = torch.rand(owner.nVectors, 2, 1, 2, requires_grad=True)
        error = torch.randn_like(field)

        def read(x):
            return Salience.above(owner, x)

        def run(fn):
            result = fn(field)
            return result, torch.autograd.grad(result, (field, pi.value), error)

        expected = run(read)
        torch.testing.assert_close(run(torch.compile(read, backend='aot_eager', fullgraph=True)), expected)
        plan = store.product_plan(field.dtype, field.device)
        held = field.index_select(0, plan.outputs)
        rows, _ = pi.back_products(plan, held, field.new_zeros(store.nInput, 2, 1, 2))
        assert not rows.numel()
    finally:
        model.End()


@pytest.mark.parametrize('linked', [False, True])
def test_occupied_upward_products_match_all_columns(linked):
    model = student()
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        table = store.symbol_table
        a, b = table.made()[:2]
        if linked:
            table.admit(a, table.brought[b], .5, lanes=(1, 0))
        addresses = torch.tensor([[a, b], [b, a], [a, -1], [-1, -1]])
        field = torch.rand(4, 2, 2, 2, requires_grad=True)
        previous = torch.rand(owner.nVectors, 2, 2, requires_grad=True)
        params = (field, previous, table.pi.value)
        target = store.column_lanes_at(torch.arange(store.nInput), field, addresses, previous)
        error = torch.randn_like(target)
        expected = torch.autograd.grad(target, params, error, allow_unused=True)
        for read in (store.full_column_lanes_at,
                     torch.compile(store.full_column_lanes_at, backend='aot_eager', fullgraph=True)):
            actual = read(field, addresses, previous)
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
            grads = torch.autograd.grad(actual, params, error, allow_unused=True)
            torch.testing.assert_close(grads, expected)
    finally:
        model.End()
