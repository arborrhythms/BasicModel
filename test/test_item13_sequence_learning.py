import torch

from Layers import SymbolExpectation
from SymbolField import replay_transitions
from architecture import WHEN_WIRES, WHERE_WIRES
from part_fixtures import native_store


def test_linked_m0_extensions_train_both_lanes_with_one_predictor():
    width = WHERE_WIRES + WHEN_WIRES + 4
    store, symbols = native_store(width=width, percept_width=width,
                                  points=torch.eye(width)[:3], capacity=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        predictor = SymbolExpectation(3, 4, width, hidden_dim=12)
    predictor.set_symbol_bank(torch.eye(width)[:3], identities=torch.tensor(symbols))
    left, right, distractor = [
        store.append_idea(point, trust=truth, referent=('sym', symbol))
        for point, symbol, truth in zip(torch.eye(width), symbols, (1., -.8, 1.))]
    assert replay_transitions(predictor, store, 3) is None
    before, after = (store.row_name(i) for i in (left, right))
    store.parts.add_transition(before, after)
    optimizer = torch.optim.Adam(predictor.parameters(), lr=.04)
    initial = float(replay_transitions(predictor, store, 3).detach())
    for _ in range(60):
        loss = replay_transitions(predictor, store, 3)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert float(loss.detach()) < .05 * initial
    # The unlinked neighbor never supplied a training target. Teaching it
    # as another successor introduces additional error under the same fit.
    store.parts.add_transition(before, store.row_name(distractor))
    assert float(replay_transitions(predictor, store, 3).detach()) > .08


def test_recalled_sequence_runs_two_transitions_from_the_first_symbol():
    width = WHERE_WIRES + WHEN_WIRES + 4
    keys = torch.eye(width)[:3]
    store, symbols = native_store(width=width, percept_width=width, points=keys, capacity=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        predictor = SymbolExpectation(3, 4, width, hidden_dim=16)
    predictor.set_symbol_bank(keys, identities=torch.tensor(symbols))
    names = [store.row_name(store.append_idea(key, trust=sign, referent=('sym', symbol)))
             for key, sign, symbol in zip(keys, (1., -1., 1.), symbols)]
    for first, second in zip(names, names[1:]):
        store.parts.add_transition(first, second)
    optimizer = torch.optim.Adam(predictor.parameters(), lr=.015)
    for _ in range(180):
        optimizer.zero_grad()
        replay_transitions(predictor, store, 2).backward()
        optimizer.step()
    seed = keys.new_zeros(1, 3, 2)
    seed[0, 0, 0] = 1.
    # No second observation, M1 index or teacher-forced symbol is supplied.
    forecast = predictor.predict_sequence(seed, 2)
    expected = torch.zeros_like(forecast)
    expected[0, 0, 1, 1] = expected[0, 1, 2, 0] = 1.
    torch.testing.assert_close(forecast, expected, atol=.15, rtol=0)
