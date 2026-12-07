"""Binding from STM conditions only the order-zero symbol forecast."""
from types import SimpleNamespace

import torch

from Layers import SymbolExpectation
from Memory import STMChunks as Tree
from OperatorStores import OperatorStores, BINARY
from SymbolField import SymbolField


def test_bound_roles_drive_forecast_even_with_identical_pooled_field(monkeypatch):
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
    # Release the VP cue after its own round. Keeping its selected units is
    # sufficient to forecast from the noun, and a later noun still matters.
    focus = predictor.focus_process(tree, language)
    subject, verb = tree[Tree.CHILDREN][torch.arange(len(root)), root].unbind(-1)
    released = list(tree)
    released[Tree.BUFFER] = tree[Tree.BUFFER].clone()
    released[Tree.BUFFER][torch.arange(len(root)), verb] = 0.
    predictor.process_state = focus
    with monkeypatch.context() as patch:
        def duplicate(_):
            raise AssertionError('reading an unchanged focus projected the verb twice')
        patch.setattr(owner.word_predictor, 'illuminate', duplicate)
        predictor.anticipate(released, language=language)
    torch.testing.assert_close(predictor.pending[1][:, :2], logits[:, :2])
    released[Tree.BUFFER][torch.arange(len(root)), subject] = torch.eye(4)[1]
    predictor.anticipate(released, language=language)
    assert (predictor.pending[1][0, :2] - logits[0, :2]).abs().max() > 1e-6
    logits[:, :2].sum().backward()
    assert owner.word_predictor.context[0].weight.grad.abs().sum() > 0
    # A rewrite can reuse the same addresses. Refresh just the written stream.
    written = torch.arange(len(root)) == 0
    updated = predictor.focus_process(released, language, previous=focus, written=written)
    fresh = predictor.focus_process(released, language)
    torch.testing.assert_close(updated.units[0], fresh.units[0])
    torch.testing.assert_close(updated.units[1:], focus.units[1:])
    # Losing an operand reverts only that stream to its ordinary forecast.
    tree[Tree.CHILDREN][0, root[0], 0] = -1
    predictor.anticipate(tree, language=language)
    torch.testing.assert_close(predictor.pending[1][0], neutral[0])
    torch.testing.assert_close(predictor.pending[1][1:], logits[1:])


def test_learned_lamp_change_reads_the_bound_noun_after_the_verb(monkeypatch):
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(6, 6, 6, hidden_dim=24)
    # Include the verb keys, so clearing the gate will expose any leak
    # from the still-recognizable verb through the ordinary symbol bank.
    owner.set_symbol_bank(torch.eye(6))
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=['change'], _operation_symbols=torch.tensor([9])))

    def examples(bindings, levels):
        rows = [(verb, lamp, level) for verb, lamp in bindings for level in levels]
        verbs, lamps, before = map(torch.tensor, zip(*rows))
        noun = torch.zeros(len(rows), 6)
        noun[:, 0], noun[:, 1], noun[:, 2], noun[:, 3] = before, 1 - before, lamps, 1.
        cue = torch.eye(6)[4 + verbs]
        active = torch.ones(len(rows), dtype=torch.bool)
        tree = Tree.empty(len(rows), 4, 6, percepts=1)
        for word in (noun, cue):
            tree, _ = Tree.deposit(tree, word, active, order=0)
        stores = OperatorStores()
        stores.open(tree)
        stores.write(torch.zeros_like(noun), BINARY, present=active, operator=torch.full((len(rows),), 9))
        after = before + .2 - .4 * verbs
        targets = torch.stack((after, lamps), -1)
        return stores.close(), torch.stack((targets, 1 - targets), -1)

    def predict(tree):
        field.anticipate(tree, language=language)
        return field.pending[1][:, :2].sigmoid()

    train, observed = examples([(0, .25), (0, .5), (0, .75), (1, .25), (1, .75)], [.3, .5, .7])
    held, expected = examples([(1, .5), (0, .5)], [.35, .45, .65])
    optimizer = torch.optim.Adam(owner.parameters(), lr=.01)
    for _ in range(450):
        optimizer.zero_grad()
        (predict(train) - observed).square().mean().backward()
        optimizer.step()
    with torch.no_grad():
        result = predict(held)
        field.process_state = field.focus_process(held, language)
        released = list(held)
        released[Tree.BUFFER] = held[Tree.BUFFER].clone()
        streams = torch.arange(len(result))
        released[Tree.BUFFER][streams, field.process_state.verb] = 0.
        torch.testing.assert_close(predict(released), result)
        field.process_state = ()
        assert (result - expected).abs().mean((0, 2)).max() < .05
        assert (result[3:, 0, 0] - result[:3, 0, 0]).mean() > .3
        for constant in (0., 1.):
            monkeypatch.setattr(owner.word_predictor, 'illuminate',
                                lambda verb: verb.new_full((len(verb), 24), constant))
            fixed = predict(held)
            torch.testing.assert_close(fixed[3:], fixed[:3])


def test_pending_gate_survives_operand_arrival_and_phrase_closure():
    from OperatorStores import UNARY
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(4, 4, 4, hidden_dim=8)
    owner.set_symbol_bank(torch.eye(4))
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=['pending', 'compound'], _operation_symbols=torch.tensor([9, 10])))
    active = torch.tensor([True])
    tree = Tree.empty(1, 5, 4, percepts=1)
    tree, _ = Tree.deposit(tree, torch.eye(4)[:1], active, order=0)
    stores = OperatorStores()
    stores.open(tree)
    stores.write(torch.eye(4)[:1], UNARY, present=active, operator=torch.tensor([9]), arity=1)
    tree = stores.close()
    opening = field.focus_process(tree, language)
    assert not opening.bound.any() and opening.root.item() >= 0
    tree, _ = Tree.deposit(tree, torch.eye(4)[1:2], active, order=0)
    # The slot can release the presented word. Only the earlier gate survives.
    tree[Tree.BUFFER][0, opening.verb.item()] = 0
    binding = field.focus_process(tree, language, previous=opening, written=active)
    assert binding.bound.all() and binding.addressed.all()
    assert binding.units is opening.units
    stores.open(tree)
    stores.write(torch.zeros(1, 4), BINARY, present=active, operator=torch.tensor([10]))
    kept = field.focus_process(stores.close(), language, previous=binding)
    assert kept.bound.all() and kept.units is opening.units
    torch.testing.assert_close(kept.subject, binding.subject)
