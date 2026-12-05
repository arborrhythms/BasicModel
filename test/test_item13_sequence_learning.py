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
