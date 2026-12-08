import pytest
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


@pytest.mark.parametrize(("path", "signs"), [
    ((0, 1, 2), (1., -1., 1.)),
    ((0, 1, 2, 3), (1., -1., 1., -1.)),
    ((0, 1, 2, 3), (1., 1., 1., 1.)),
    ((0, 1, 0, 2), (1., 1., 1., 1.)),
    (tuple(range(12)), (1., -1.) * 6),
    ((0, 1, 2, 3, 1, 4, 5, 6), (1.,) * 8),
])
def test_recalled_sequence_runs_from_the_first_symbol(path, signs):
    length = len(path)
    links = length - 1
    width = WHERE_WIRES + WHEN_WIRES + 4
    keys = torch.eye(width)[:length]
    store, symbols = native_store(width=width, percept_width=width, points=keys, capacity=length)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        predictor = SymbolExpectation(length, 4, width, hidden_dim=max(16, 4 * length))
    predictor.set_symbol_bank(keys, identities=torch.tensor(symbols))
    for i, sign in zip(path, signs):
        before = store.row_names[:len(store)].clone()
        store.append_idea(keys[i], trust=sign, referent=('sym', symbols[i]))
        store.keep_transitions(0, before)
    store.end_transitions(0)
    assert len(store.parts.transition_rows()) == links
    optimizer = torch.optim.Adam(predictor.parameters(), lr=.015)
    for _ in range(max(180, 40 * links)):
        optimizer.zero_grad()
        replay_transitions(predictor, store, links).backward()
        optimizer.step()
    seed = keys.new_zeros(1, length, 2)
    seed[0, 0, 0] = 1.
    # No second observation, M1 index or teacher-forced symbol is supplied.
    forecast = predictor.predict_sequence(seed, links)
    expected = torch.zeros_like(forecast)
    for step, (i, sign) in enumerate(zip(path[1:], signs[1:])):
        expected[0, step, i, int(sign < 0)] = 1.
    torch.testing.assert_close(forecast, expected, atol=.15, rtol=0)


def test_opening_prediction_uses_inventory_addresses_and_ignores_reset_streams():
    from SymbolField import opening_transition_loss

    width = WHERE_WIRES + WHEN_WIRES + 4
    predictor = SymbolExpectation(3, 4, width, hidden_dim=16)
    seats = torch.tensor([4, 2, 7])
    predictor.set_symbol_bank(torch.eye(width)[:3], identities=torch.tensor([91, 156, 92]), addresses=seats)
    previous = torch.zeros(8, 4, 2)
    current = torch.zeros_like(previous)
    previous[4, (0, 2, 3), 0] = 1
    current[2, (0, 1, 2), 1] = .8
    present = torch.tensor([True, True, False, True])
    loss, active = opening_transition_loss(predictor, previous, current, present)
    assert active.tolist() == [True, False, False, False]
    expected = predictor.predict_sequence(previous[seats].transpose(0, 1), 1)[:, 0]
    torch.testing.assert_close(loss[0], torch.nn.functional.binary_cross_entropy(expected[0], current[seats, 0]))
    loss[active].mean().backward()
    assert any(p.grad is not None and p.grad.ne(0).any() for p in predictor.word_predictor.parameters())


def test_two_recalled_sequences_choose_different_exits_from_the_same_symbol():
    width = WHERE_WIRES + WHEN_WIRES + 4
    keys = torch.eye(width)[:5]
    store, symbols = native_store(width=width, percept_width=width, points=keys, capacity=8)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        predictor = SymbolExpectation(5, 4, width, hidden_dim=16)
    predictor.set_symbol_bank(keys, identities=torch.tensor(symbols))
    # Interleave storage of A-X-B and C-X-D. Only M1 links give the order.
    occurrences = [store.row_name(store.append_idea(keys[i], trust=1., referent=('sym', symbols[i])))
                   for i in (0, 2, 1, 1, 3, 4)]
    for start, end in ((0, 2), (2, 4), (1, 3), (3, 5)):
        store.parts.add_transition(occurrences[start], occurrences[end])
    optimizer = torch.optim.Adam(predictor.parameters(), lr=.015)
    for _ in range(240):
        optimizer.zero_grad()
        replay_transitions(predictor, store, 4).backward()
        optimizer.step()
    cues = keys.new_zeros(2, 5, 2)
    cues[0, 0, 0] = cues[1, 2, 0] = 1.
    with torch.no_grad():
        forecast = predictor.predict_sequence(cues, 2)
    expected = torch.zeros_like(forecast)
    expected[:, 0, 1, 0] = 1.
    expected[0, 1, 3, 0] = expected[1, 1, 4, 0] = 1.
    torch.testing.assert_close(forecast, expected, atol=.15, rtol=0)


@torch.random.fork_rng(devices=[])
def test_consecutive_ltm_openings_teach_simultaneous_successors_after_reset():
    torch.manual_seed(27)
    width = WHERE_WIRES + WHEN_WIRES + 4
    keys = torch.eye(width)[:3]
    store, symbols = native_store(width, 4, points=keys, percept_width=width, episodic_concepts=2)
    predictor = SymbolExpectation(3, 4, width, hidden_dim=12)
    predictor.set_symbol_bank(keys, identities=torch.tensor(symbols))
    before = store.row_names[:len(store)].clone()
    store.append_idea(keys[0], trust=1., referent=('sym', symbols[0]))
    store.keep_transitions(0, before)
    before = store.row_names[:len(store)].clone()
    store.append_idea(keys[1], trust=1., referent=('sym', symbols[1]),
                      entry=(torch.tensor(symbols[1:]), torch.tensor([1., -.8])))
    store.keep_transitions(0, before)
    store.end_transitions(0)
    optimizer = torch.optim.Adam(predictor.parameters(), lr=.02)
    for _ in range(120):
        optimizer.zero_grad()
        replay_transitions(predictor, store, 1).backward()
        optimizer.step()
    seed = keys.new_zeros(1, 3, 2)
    seed[0, 0, 0] = 1.
    with torch.no_grad():
        forecast = predictor.predict_sequence(seed, 1)
    torch.testing.assert_close(forecast[0, 0], torch.tensor([[0., 0.], [1., 0.], [0., .8]]),
                               rtol=0, atol=.12)


@torch.random.fork_rng(devices=[])
def test_consolidated_order_zero_context_changes_the_exit_at_a_shared_symbol():
    """Supply two sequence units as 1.35 would, then remove their evidence."""
    torch.manual_seed(13)
    width = WHERE_WIRES + WHEN_WIRES + 4
    keys = torch.eye(width)[:6]
    store, symbols = native_store(width, 8, points=keys, percept_width=width, episodic_concepts=1)
    predictor = SymbolExpectation(6, 4, width, hidden_dim=24)
    predictor.set_symbol_bank(keys, identities=torch.tensor(symbols))
    # Each B, A, exit stream keeps a different order-zero unit alongside A.
    # The units stand for previously consolidated prefixes PB and QB.
    for stream, (unit, exit_symbol) in enumerate(((4, 2), (5, 3))):
        for symbol in (0, 1, exit_symbol):
            before = store.row_names[:len(store)].clone()
            entry = (torch.tensor([symbols[unit]]), torch.ones(1)) if symbol == 1 else None
            store.append_idea(keys[symbol], trust=1., referent=('sym', symbols[symbol]), entry=entry)
            store.keep_transitions(stream, before)
        store.end_transitions(stream)
    optimizer = torch.optim.Adam(predictor.parameters(), lr=.015)
    for _ in range(200):
        optimizer.zero_grad()
        replay_transitions(predictor, store, 4).backward()
        optimizer.step()
    at_a = keys.new_zeros(2, 6, 2)
    at_a[:, 1, 0] = 1
    at_a[0, 4, 0] = at_a[1, 5, 0] = 1
    prior = torch.zeros_like(at_a)
    prior[:, 0, 0] = 1
    with torch.no_grad():
        intact = predictor.predict_sequence(at_a, 1, previous=prior)[:, 0, 2:4, 0]
        torch.testing.assert_close(intact, torch.eye(2), atol=.15, rtol=0)
        at_a[:, 4:, :] = 0
        masked = predictor.predict_sequence(at_a, 1, previous=prior)
        torch.testing.assert_close(masked[0], masked[1], atol=0, rtol=0)


def test_replay_targets_respect_stored_trust_across_sentences():
    width = WHERE_WIRES + WHEN_WIRES + 4
    keys = torch.eye(width)[:4]
    store, symbols = native_store(width, 8, points=keys, percept_width=width, episodic_concepts=1)
    predictor = SymbolExpectation(4, 4, width, hidden_dim=12)
    predictor.set_symbol_bank(keys, identities=torch.tensor(symbols))
    # Three linked sentence endpoints on CPU. The second records a strong
    # extension under weak trust. The third has a point but no observed target.
    for i, trust in enumerate((1., .25, 0.)):
        before = store.row_names[:len(store)].clone()
        store.append_idea(keys[i], trust=trust,
                          referent=('sym', symbols[i]) if i < 2 else None,
                          entry=(torch.tensor([symbols[3]]), torch.tensor([-.9])) if i == 1 else None)
        store.keep_transitions(0, before)
    store.end_transitions(0)
    stored = store.trust.clone()
    target = keys.new_zeros(1, len(keys), 2)
    target[0, 1, 0] = .25
    target[0, 3, 1] = .25
    source = torch.zeros_like(target)
    source[0, 0, 0] = 1.
    for _ in range(3):
        expected = predictor.predict_sequence(source, 1, stamp=store.time[:1],
                                              previous=torch.zeros_like(source))[:, 0]
        loss = replay_transitions(predictor, store, 2)
        torch.testing.assert_close(loss, (expected - target).square().mean())
        loss.backward()
        torch.testing.assert_close(store.trust, stored, atol=0, rtol=0)
