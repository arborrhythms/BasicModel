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


@pytest.mark.usefixtures('eager_reading', 'taught_models')
@pytest.mark.parametrize('leave_first', [False, True])
def test_1_2_3_words_join_before_the_walk_finishes(leave_first, monkeypatch):
    import Attention
    import ModelAttention
    import SentenceAttends
    from SentenceAttention import SentenceField
    from Models import BaseModel
    from data import TheData
    from Corpus import admit_training_forms
    text = 'red cat sleeps'
    TheData.processLM({split: dict(text=[text] if split=='train' else [], label=[])
                      for split in ('train','validation','test')})
    model = BaseModel.from_config(
        str(Path(__file__).resolve().parents[1] / 'data/MM_corpus_explore_fixture.xml'),data=TheData)[0]
    admit_training_forms(model,[text])
    # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
    from nomination_fixtures import nominated_sentences; nominated_sentences(model, [text])
    model.eval()
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look
    from reading_fixtures import SourceOrder, push_action, pushing
    model._attention_supplied_reading = SourceOrder()
    # The subject is the looks and their words: each round is supplied, a
    # look while a word is left and the push of the unit it took at the
    # round after it, and takes no rule. ``leave_first``: the first push
    # offered is not taken, and the row looks again.
    events, extents = [], []
    declined = False

    def optional(key, can_attend, **options):
        nonlocal declined
        push = pushing(chooser, options, can_attend)
        if leave_first and not declined and bool(push.any()):
            push = torch.zeros_like(push)
            declined = True
        options['replay_action'] = torch.where(push, push_action(chooser, options),
                                               torch.where(can_attend, 0, 1))
        return choose_look(key, can_attend, **options)

    # Each round of the loop hands its word to the grammar
    # (``Attends.compose_state``), which perceives it (``packed_percept``).
    observe = ModelAttention.packed_percept
    def brick(expectation,state,forecast,payload,native,index,rows):
        if bool(rows.any()):
            events.append(('brick',int(index[rows][0])))
        return observe(expectation,state,forecast,payload,native,index,rows)

    run = SentenceAttends.Attends.run
    def watched_run(path, stack=None):
        if path.compose_state is not None:
            opened, packed, closed, record, *rounds = path.compose_state
            def word_step(word,rows,*rest):
                if bool(rows.any()):
                    events.append(('word',int(word[rows][0])))
                return packed(word,rows,*rest)
            path.compose_state = opened, word_step, closed, record, *rounds
        result = run(path, stack)
        walked.append(path)
        return result

    walked = []
    look = SentenceAttends.mapped_look
    def counted(*args, **kwargs):
        result = look(*args, **kwargs)
        if not kwargs.get('open', False):
            events.append(('look',len(events)))
            extents.append(result[1].detach().clone())
        return result

    monkeypatch.setattr(chooser,'choose_look',optional)
    monkeypatch.setattr(ModelAttention,'packed_percept',brick)
    monkeypatch.setattr(SentenceAttends.Attends,'run',watched_run)
    monkeypatch.setattr(SentenceAttends,'mapped_look',counted)
    try:
        with torch.no_grad():
            model.understand(model.inputSpace.prepInput([text]))
        calls = [i for i,event in enumerate(events) if event[0]=='look']
        words = [event[1] for event in events if event[0]=='word']
        bricks = [event[1] for event in events if event[0]=='brick']
        assert bricks == words and len(set(words)) == len(words)
        # A word looked at and not pushed is asked for again at the next look.
        assert words == [0,2,4]
        # The two delimiters are read as any unit is, each at its own look.
        # The looks are the rounds that took attend; a word's push is the
        # round after its look, and makes no look.
        path, = walked
        history = path._compose_rounds.history
        taken = history.action[:path._round_count, 0].tolist()
        pushes = history.push[:path._round_count, 0].tolist()
        looks = taken.count(0)
        # The look runs only at a round that attends: the push and the
        # rule rounds between them do not evaluate it.
        assert len(calls) == looks
        assert looks == len(words) + 2 + (1 if leave_first else 0)
        assert sum(pushes) == len(words)
        assert all(taken[turn - 1] == 0 for turn, push in enumerate(pushes) if push)
        assert path.source_orders() == ([0, 2, 4],)
        assert next(i for i,event in enumerate(events) if event[0]=='word') < calls[-1]
        readings = model._sentence_look_fields[0][0]
        # One entry for the open look and one for each round of the turn.
        assert len(readings) == len(taken)
        placed = model._last_sentence_field['trials'][0]['admission'].bool()
        assert int(placed.sum()) == len(words)
    finally:
        model.End()


def test_4_verbal_xor_declares_interpret_as_a_compose_rule_alone():
    from test_mm_xor import _fresh_model
    model, _, _ = _fresh_model('data/XOR_grammar.xml')
    try:
        # ``interpret`` is a unary rule column of the round's one menu.
        language = model.languageSpace
        assert 'interpret' in [rule.method_name for rule in language._compose_unary_rules]
        # Lexical naming is performed with the word bank at a terminal.
        # A grammar's implicit inverse menu obeys the same contract as an
        # explicitly declared generate section.
        names = model.languageSpace._generate_unary_names
        assert 'interpret' not in names
        assert {'conjunction', 'disjunction'} <= set(model.languageSpace._generate_binary_names)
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
    calls = []
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look
    def observed(*args, **kwargs):
        calls.append(None)
        return choose_look(*args, **kwargs)
    monkeypatch.setattr(chooser, 'choose_look', observed)
    raw = model.inputSpace.prepInput(['first second last'])
    with torch.no_grad():
        model._lex_embed_stem(raw)
    reading = model._attention_words
    spans = model._attention_spans  # a delimiter is read, with its extent
    live = spans[..., 1] > spans[..., 0]
    assert int(live.sum()) == 5
    assert calls == []
    assert not reading.accepted.any()
    assert not model.inputSpace._ar_grammar_leaf_mask.bool().any()
    assert int(reading.looks.sum()) == 0


def test_explorations_keep_the_winning_fields_and_both_forecast_gradients():
    from types import SimpleNamespace
    from LookForecast import ForecastTrial
    from Memory import ModelState

    streams, concepts = 2, 3
    active = torch.ones(streams, dtype=torch.bool)
    owner = SimpleNamespace(_expected_knowing=torch.zeros(streams, concepts, 2))
    stm = ModelState()
    model = SimpleNamespace(conceptualSpace=SimpleNamespace(stm=SimpleNamespace(model_state=stm)))
    trials, losses = [], []
    for _ in range(3):
        trial = object.__new__(ForecastTrial)
        trial.owner = owner
        trial.expected = torch.rand_like(owner._expected_knowing)
        loss = torch.rand(2, streams, requires_grad=True)
        trial.costs = loss, active
        trials.append(trial)
        losses.append(loss)
    winners = torch.tensor([2, 0])
    ForecastTrial.keep_forecasts(model, trials, winners)
    expected = torch.stack((trials[2].expected[0], trials[0].expected[1]))
    torch.testing.assert_close(owner._expected_knowing, expected, rtol=0, atol=0)
    cost, seen = stm.look_costs
    assert seen.all()
    torch.testing.assert_close(cost, torch.stack((losses[2][:, 0], losses[0][:, 1]), 1))
    cost.sum().backward()
    assert losses[1].grad is None
    torch.testing.assert_close(losses[2].grad, torch.tensor([[1., 0.], [1., 0.]]))
    torch.testing.assert_close(losses[0].grad, torch.tensor([[0., 1.], [0., 1.]]))
