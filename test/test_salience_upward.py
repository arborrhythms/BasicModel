"""Upward occupied-product parity and post-integration regression checks."""
from types import SimpleNamespace

import pytest
import torch

from test_item11_joint_candidates import student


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


def test_sentence_attends_lower_and_with_own_accept_none():
    from CognitiveState import CognitiveState
    from SentenceAttends import LookInputs, lower

    bank = SimpleNamespace(token=torch.tensor([[0, 1]]))
    assert lower(None, bank, torch.tensor([0]), torch.tensor([True])) is None
    state = CognitiveState(
        symbols=torch.zeros(1, 2, 2),
        primed=torch.zeros(1, 2, 2),
        observed=torch.zeros(1, 2, 2),
        previous=torch.zeros(1, 2, 2),
        opened=torch.zeros(1, 2, 2),
    )
    inputs = LookInputs(state=state, where=torch.zeros(1, 2), observations=None, history=None)
    assert inputs.with_own(None) is inputs
    assert LookInputs.of(None, None, None, state.symbols, None, None, None, None).own is None
    empty_bank_inputs = LookInputs.of(torch.zeros(1, 0), state.primed, None, state.symbols,
                                      torch.zeros(1, 2), None, None, None)
    assert empty_bank_inputs.own is not None and empty_bank_inputs.own.shape == (1, 0)
