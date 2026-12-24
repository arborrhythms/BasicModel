"""Certificates of item 1.8 §60: one causal loop of looks."""
from pathlib import Path
from dataclasses import fields
import torch
import pytest
from chooser_steering import stand_in


def test_7_incremental_word_forecast_follows_arrival_order(monkeypatch):
    from WordExpectation import WordArrivals, word_distribution
    from Layers import SymbolExpectation
    owner = SymbolExpectation(n_symbols=4, max_depth=4, n_dim=4, concept_dim=4)
    if owner.expectation_predictor.use_sigma_pi:
        # The Sigma/Pi key head starts at zero: every forecast is even until
        # it is taught. A random head lets the forecast read its history.
        from chooser_fixtures import randomize_head
        randomize_head(owner.expectation_predictor.local)
    bank = torch.eye(4)[None]
    owner.set_symbol_bank(bank[0])
    valid = torch.ones(1, 4, dtype=torch.bool)
    order = torch.tensor([[2, 0, 3]])
    sequence = bank[:, order[0]]
    expected = word_distribution(owner, sequence, bank, valid, order)
    reader = WordArrivals(owner, bank, valid)
    other = WordArrivals(owner, bank, valid)
    # The opening owns its initial STM context. No later arrival rereads it.
    monkeypatch.setattr(owner, '_read_context', lambda *a: (_ for _ in ()).throw(
        AssertionError('word arrivals reopened their initial context')))
    readings = [reader.step(sequence[:, i], order[:, i]) for i in range(3)]
    for field in fields(expected):
        actual = torch.cat([getattr(reading, field.name) for reading in readings], 1)
        torch.testing.assert_close(actual, getattr(expected, field.name), rtol=0, atol=0)
    # A tensor loop can carry the same prefix without mutating the shared reader.
    def arrival(turn, costs, *prefix):
        at = turn.reshape(1)
        current, after, _ = other.read(prefix, sequence.index_select(1, at)[:, 0],
                                        order.index_select(1, at)[:, 0])
        return turn + 1, costs.index_copy(1, at, current.loss), *after

    with torch.no_grad():
        count, costs, *_ = torch.while_loop(lambda turn, *_: turn < sequence.shape[1], arrival,
            (order.new_zeros(()), torch.zeros_like(expected.loss), *other.prefix))
    assert int(count) == sequence.shape[1]
    torch.testing.assert_close(costs, expected.loss, rtol=0, atol=0)
    first = other.step(bank[:, 1], torch.tensor([1]))
    # A different first arrival changes no forecast before that arrival.
    torch.testing.assert_close(first.activation, readings[0].activation, rtol=0, atol=0)
    second = other.step(bank[:, 0], torch.tensor([0]))
    assert not torch.equal(second.activation, readings[1].activation)


def test_4_verbal_xor_declares_interpret_as_a_compose_rule_alone():
    from test_mm_xor import _fresh_model
    model, _, _ = _fresh_model('data/XOR_grammar.xml')
    try:
        # ``interpret`` is a unary rule column of the round's one menu.
        language = model.attention.control
        assert 'interpret' in [rule.method_name for rule in language._compose_unary_rules]
        # Lexical naming is performed with the word bank at a terminal.
        # A grammar's implicit inverse menu obeys the same contract as an
        # explicitly declared generate section.
        names = model.attention.control._generate_unary_names
        assert 'interpret' not in names
        assert {'conjunction', 'disjunction'} <= set(model.attention.control._generate_binary_names)
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
def test_5_a_read_with_no_sentence_admits_no_word(tmp_path, monkeypatch, eager_reading):
    """Outside a sentence nothing is admitted, and so nothing is said.

    A word reaches the tree only by a round of a sentence's loop. A read
    with no sentence (a stem read, as the word evaluator makes) takes no
    round and admits no word. Alec, 2026-11-19 (1.8 §68.89): "we will just output nothing
    for non-WFF parses."
    """
    from test_packed_reconstruction_parity import build_model
    from reading_fixtures import read_in_source_order
    model = build_model(tmp_path, word_capacity=8)
    read_in_source_order(model, monkeypatch)
    # The model's debug file records each round's choice: the chooser is not patched to count them.
    import DebugTrace
    debug = tmp_path / 'debug.jsonl'
    DebugTrace.configure(debug)
    raw = model.inputSpace.prepInput(['first second last'])
    try:
        with torch.no_grad():
            model._lex_embed_stem(raw)
        calls = DebugTrace.read(debug, 'choose')
    finally:
        DebugTrace.close()
    reading = model._attention_words
    spans = model._attention_spans  # a delimiter is read, with its extent
    live = spans[..., 1] > spans[..., 0]
    assert int(live.sum()) == 5
    assert calls == []
    assert not reading.accepted.any()
    assert not model.inputSpace._ar_grammar_leaf_mask.bool().any()
    assert int(reading.looks.sum()) == 0


def test_the_path_keeps_its_forecast_field_and_look_cost_gradient():
    from types import SimpleNamespace
    from LookForecast import ForecastTrial
    from Environment import Clock
    from Memory import ModelState

    streams, concepts = 2, 3
    active = torch.ones(streams, dtype=torch.bool)
    owner = SimpleNamespace(_expected_knowing=torch.zeros(streams, concepts, 2))
    stm = ModelState(Clock())
    model = SimpleNamespace(conceptualSpace=SimpleNamespace(stm=SimpleNamespace(model_state=stm)))
    trial = object.__new__(ForecastTrial)
    trial.owner = owner
    trial.expected = torch.rand_like(owner._expected_knowing)
    loss = torch.rand(2, streams, requires_grad=True)
    trial.costs = loss, active
    trial.keep(model, streams)
    torch.testing.assert_close(owner._expected_knowing, trial.expected, rtol=0, atol=0)
    cost, seen = stm.look_costs
    assert seen.all()
    torch.testing.assert_close(cost, loss)
    cost.sum().backward()
    torch.testing.assert_close(loss.grad, torch.ones(2, streams))
