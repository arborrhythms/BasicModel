"""Binding from STM conditions only the order-zero symbol forecast."""
from types import SimpleNamespace

import torch

from Layers import SymbolExpectation
from Memory import STMChunks as Tree
from OperatorStores import OperatorStores, BINARY
from SymbolField import SymbolField


def test_bound_roles_drive_forecast_even_with_identical_pooled_field():
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        owner = SymbolExpectation(4, 4, 4, hidden_dim=16)
    owner.set_symbol_bank(torch.eye(4), orders=torch.tensor([0, 0, 1, 1]))
    speech = SimpleNamespace(operations=['change'], _operation_symbols=torch.tensor([9]))
    language = SimpleNamespace(parts_of_speech=speech)
    tree = Tree.empty(4, 4, 4, percepts=1)
    rows = torch.ones(4, dtype=torch.bool)
    # All streams observe both lamps and both processes. Apply the ordinary
    # binary writer to the most recent subject and VP of each stream.
    stimuli = torch.tensor([[1, 3, 0, 2], [1, 2, 0, 3], [0, 3, 1, 2], [0, 2, 1, 3]])
    for value in torch.eye(4)[stimuli].unbind(1):
        tree, _ = Tree.deposit(tree, value, rows, order=0)
    stores = OperatorStores()
    stores.open(tree)
    stores.write(torch.ones(4, 4), BINARY, present=rows, operator=torch.full((4,), 9))
    tree = list(stores.close())
    root = Tree.at(tree)
    predictor = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    predictor.anticipate(tree)
    neutral = predictor.pending[1].detach()
    predictor.anticipate(tree, language=language)
    logits = predictor.pending[1]
    torch.testing.assert_close(neutral, neutral[:1].expand_as(neutral))
    torch.testing.assert_close(logits[:, 2:], neutral[:, 2:])
    for swap in (1, 2):
        assert (logits[0, :2] - logits[swap, :2]).abs().max() > 1e-6
    logits[:, :2].sum().backward()
    assert owner.word_predictor.context[0].weight.grad.abs().sum() > 0
    # Losing an operand reverts only that stream to its ordinary forecast.
    tree[Tree.CHILDREN][0, root[0], 0] = -1
    predictor.anticipate(tree, language=language)
    torch.testing.assert_close(predictor.pending[1][0], neutral[0])
    torch.testing.assert_close(predictor.pending[1][1:], logits[1:])
