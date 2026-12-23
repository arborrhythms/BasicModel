import pytest
import torch

from Layers import SymbolExpectation
from SymbolField import replay_transitions
from architecture import WHEN_WIRES, WHERE_WIRES
from part_fixtures import native_store
from training_fixtures import BudgetedAdam, train_to_plateau


def _replay(predictor, store, links, optimizer):
    """One step of training on the store's recalled transitions."""
    def step():
        optimizer.zero_grad()
        loss = replay_transitions(predictor, store, links)
        loss.backward()
        optimizer.step()
        return loss.detach()
    return step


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
    train_to_plateau(_replay(predictor, store, 3, optimizer), predictor)
    assert float(replay_transitions(predictor, store, 3).detach()) < .05 * initial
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
    # The predictor's products are budgeted: their exponents step on the
    # budget, not by Adam's fixed step an exponent (Alec, 2026-12-22).
    optimizer = BudgetedAdam(predictor, lr=.015)
    train_to_plateau(_replay(predictor, store, links, optimizer), predictor)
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
    train_to_plateau(_replay(predictor, store, 4, optimizer), predictor)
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
    train_to_plateau(_replay(predictor, store, 1, optimizer), predictor)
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
    train_to_plateau(_replay(predictor, store, 4, optimizer), predictor)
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
        expected = predictor.predict_sequence(source, 1, previous=torch.zeros_like(source))[:, 0]
        loss = replay_transitions(predictor, store, 2)
        torch.testing.assert_close(loss, (expected - target).square().mean())
        loss.backward()
        torch.testing.assert_close(store.trust, stored, atol=0, rtol=0)


def test_long_recursive_sequences_disambiguate_shared_suffix_through_sleep():
    """Offline Sleep rehearsal separates P->B->A->C from Q->B->A->D and collapses when distinguishing cue is suppressed."""
    from Sleep import _rehearse_transitions

    width = WHERE_WIRES + WHEN_WIRES + 8
    # Symbols: 0=P, 1=B, 2=A, 3=C, 4=Q, 5=D, 6=ctx_PB, 7=ctx_QB
    keys = torch.eye(width)[:8]
    store, symbols = native_store(width, 16, points=keys, percept_width=width, episodic_concepts=1)
    predictor = SymbolExpectation(8, 8, width, hidden_dim=32)
    predictor.set_symbol_bank(keys, identities=torch.tensor(symbols))

    # Stream 0: P(0) -> B(1) -> A(2)[+ctx_PB(6)] -> C(3)
    # Stream 1: Q(4) -> B(1) -> A(2)[+ctx_QB(7)] -> D(5)
    for stream, seq, ctx_idx in ((0, (0, 1, 2, 3), 6), (1, (4, 1, 2, 5), 7)):
        for sym in seq:
            before = store.row_names[:len(store)].clone()
            entry = (torch.tensor([symbols[ctx_idx]]), torch.ones(1)) if sym == 2 else None
            store.append_idea(keys[sym], trust=1., referent=('sym', symbols[sym]), entry=entry)
            store.keep_transitions(stream, before)
        store.end_transitions(stream)

    trust_before = store.trust.clone()
    opt = torch.optim.Adam(predictor.parameters(), lr=0.02)
    replayed = []

    def rehearse():
        with torch.no_grad():
            loss = replay_transitions(predictor, store, 8)
        replayed.append(_rehearse_transitions(predictor, store, steps=1, batch_size=8, optimizer=opt))
        return loss

    assert train_to_plateau(rehearse, predictor) == sum(replayed)
    torch.testing.assert_close(store.trust, trust_before, atol=0.0, rtol=0.0)

    # Probe at A with prior=B and distinguishing consolidated cue ctx_PB vs ctx_QB.
    at_a = keys.new_zeros(2, 8, 2)
    at_a[:, 2, 0] = 1.0
    at_a[0, 6, 0] = 1.0
    at_a[1, 7, 0] = 1.0
    prior_b = keys.new_zeros(2, 8, 2)
    prior_b[:, 1, 0] = 1.0
    with torch.no_grad():
        exits = predictor.predict_sequence(at_a, 1, previous=prior_b)[:, 0, :, 0]
        assert float(exits[0, 3]) > 0.75 and float(exits[0, 5]) < 0.25
        assert float(exits[1, 5]) > 0.75 and float(exits[1, 3]) < 0.25

        # Suppressing the distinguishing context collapses both streams' predictions onto identical outputs.
        suppressed = at_a.clone()
        suppressed[:, 6:, :] = 0.0
        collapsed = predictor.predict_sequence(suppressed, 1, previous=prior_b)
        torch.testing.assert_close(collapsed[0], collapsed[1], atol=0.0, rtol=0.0)
