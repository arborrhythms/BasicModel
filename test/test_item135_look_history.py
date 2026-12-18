"""The occurrence history used by the compose reader can be a tensor loop carry."""
import pytest
import torch

from Attention import LookHistory


def test_history_carries_choices_and_policy_credit_under_while_loop():
    words = torch.tensor([[2, 1, 0], [0, -1, -1]])
    probability = torch.rand(2, 3)
    initial = LookHistory(torch.zeros((), dtype=torch.long), torch.full_like(words, -1),
                          torch.zeros_like(words, dtype=torch.bool),
                          torch.zeros_like(probability))

    def step(turn, actions, alternatives, probabilities):
        col = turn.reshape(1)
        word = words.index_select(1, col).squeeze(1)
        history = LookHistory(turn, actions, alternatives, probabilities)
        return tuple(history.append(word, word >= 0, probability.index_select(1, col).squeeze(1)))

    result = torch.while_loop(lambda turn, *rest: turn < words.shape[1], step, tuple(initial))
    assert result[0].item() == 3
    assert torch.equal(result[1], words)
    assert torch.equal(result[2], words >= 0)
    assert torch.equal(result[3], probability)
    assert initial.actions.eq(-1).all()
    p = probability[:, 0].detach().requires_grad_()
    first = initial.append(words[:, 0], words[:, 0] >= 0, p)
    saved_cost = first.probabilities.square().sum()
    second = first.append(words[:, 1], words[:, 1] >= 0, p)
    (saved_cost + second.probabilities.sum()).backward()
    torch.testing.assert_close(p.grad, 2 * p + 2)


def test_lesson_order_remains_fixed_as_streams_finish_at_different_rounds():
    from types import SimpleNamespace
    from AttentionLesson import ReadingLesson
    from SentenceAttends import Attends

    spans = torch.tensor([[[0, 3], [3, 4], [4, 7]], [[0, 1], [1, 2], [2, 2]]])
    delimiters = torch.tensor([[False, True, False], [False, True, False]])
    state = SimpleNamespace(spans=spans, delimiters=delimiters, accepted=torch.zeros_like(delimiters))
    lesson = ReadingLesson((((b'cat', 1), (b'cat', 0)), (b'a',)))
    model = SimpleNamespace(_attention_forms=([['cat', ' ', 'cat'], ['a', '.']],))
    path = Attends(model, state, 0, torch.ones(2, dtype=torch.bool))
    path.supplied = lesson
    path._walk_state = SimpleNamespace(supplied_order=path._supplied_order(state))
    assert path._supplied(state).tolist() == [2, 0]
    state.accepted[0, 2] = state.accepted[1, 0] = True
    assert path._supplied(state).tolist() == [0, -1]
    state.accepted[0, 0] = True
    assert path._supplied(state).tolist() == [-1, -1]


def test_compose_round_history_records_the_grammar_choice_through_done():
    from Attention import ComposeRounds, RoundHistory
    from Language import OperationSelectionLayer

    chooser = OperationSelectionLayer(d_model=4, fragments=(('nounFragment', 'noun'),))
    keys = torch.randn(2, chooser.d_model)
    # The round's scores are Attention's: here one layer over the keys.
    weight = torch.nn.Parameter(torch.randn(int(chooser._menu_rows.shape[0]), chooser.d_model))
    scores = lambda: keys @ weight.T
    rounds = ComposeRounds.empty(keys, 2, 3)
    history = rounds.history
    # The second row closes immediately. The first takes a fragment, then
    # attends, then runs out of budget and can only close.
    replay = torch.tensor([[2, 1], [0, 1], [1, 1]])
    initial = (rounds.turn, rounds.closed, *history)
    seats = rounds.seats

    def step(turn, closed, *columns):
        rounds = ComposeRounds(turn, closed, RoundHistory(*columns), seats)
        after, *_ = rounds.choose(chooser, scores(), ~closed & (turn < 2),
                                  replay_action=replay.index_select(0, turn.reshape(1))[0])
        return after.turn, after.closed, *after.history

    def running(turn, closed, *columns):
        return ~closed.all() & (turn < replay.shape[0])

    with torch.no_grad():
        count, closed, *columns = torch.while_loop(running, step, initial)
    assert int(count) == 3 and closed.all()
    saved = RoundHistory(*columns)
    assert torch.equal(saved.action, replay)
    assert saved.choice(0)['fragment'].tolist() == [0, -1]
    assert saved.choice(1)['look'].tolist() == [True, False]
    assert saved.choice(2)['looks'].tolist() == [False, False]
    assert saved.eligible.tolist() == [[True, True], [True, False], [False, False]]
    for t in range(3):
        expected = chooser.choose_look(scores(), saved.action[:t].ne(1).all(0) & (t < 2),
                                       replay_action=replay[t])
        # The history keeps each round's own columns; what a choice derives
        # from them (a rule's kind and its place in its kind) is not kept.
        for name, value in saved.choice(t).items():
            if name == 'failed':        # the loop's own mark, not the chooser's
                assert not bool(value.any())
                continue
            torch.testing.assert_close(value, expected[name])
    # A loss on round zero reaches the scorer after the terminal round.
    from Models import _carries_with_grad
    trained = torch.while_loop(running, step, _carries_with_grad(initial))
    first = chooser.choose_look(scores(), ~rounds.closed, replay_action=replay[0])
    actual, = torch.autograd.grad(RoundHistory(*trained[2:]).probability[0].sum(), weight)
    direct, = torch.autograd.grad(first['probability'].sum(), weight)
    assert direct.abs().sum() > 0
    torch.testing.assert_close(actual, direct)


def test_a_round_draws_its_choice_at_the_compose_temperature_in_training():
    from Language import OperationSelectionLayer

    chooser = OperationSelectionLayer(d_model=4, fragments=(('nounFragment', 'noun'),))
    rows = 256
    keys = torch.randn(1, chooser.d_model).expand(rows, -1)
    can = torch.ones(rows, dtype=torch.bool)
    with torch.no_grad():
        for temperature in (1., 2.):
            chooser.temperature = temperature
            chooser.train()
            choice = chooser.choose_look(keys, can, draw=True)
            # Equal rows have one policy, and its draws are not all the same.
            assert len(set(choice['action'].tolist())) > 1
            drawn = (choice['logits'] / temperature).softmax(-1).gather(1, choice['action'][:, None])[:, 0]
            torch.testing.assert_close(choice['proposal'], drawn.reciprocal())
            if temperature == 1.:
                torch.testing.assert_close(choice['proposal'], choice['probability'].reciprocal())
            # A supplied choice was not drawn.
            supplied = chooser.choose_look(keys, can, draw=True, replay_action=torch.zeros(rows, dtype=torch.long))
            assert not bool(supplied['proposal'].any()) and not bool(supplied['action'].any())
            # Evaluation takes the greatest and draws nothing.
            chooser.eval()
            greatest = chooser.choose_look(keys, can, draw=True)
            # A caller that is not a round of the loop draws nothing.
            other = chooser.train().choose_look(keys, can)
            assert torch.equal(other['action'], other['logits'].argmax(-1)) and not bool(other['proposal'].any())
            chooser.eval()
            assert torch.equal(greatest['action'], greatest['logits'].argmax(-1))
            assert not bool(greatest['proposal'].any())
        # At temperature zero training takes the greatest too.
        chooser.temperature = 0.
        chooser.train()
        greatest = chooser.choose_look(keys, can, draw=True)
        assert torch.equal(greatest['action'], greatest['logits'].argmax(-1))
        assert not bool(greatest['proposal'].any())


def test_a_tensor_loop_reads_two_fixations_at_their_own_concept_rows(tmp_path, monkeypatch):
    from LookNetwork import at_rows
    from SentenceAttends import read_look
    from test_item14_unmuxed_read import model_with, opened_bank

    model = model_with(tmp_path, monkeypatch, ('cat', 'dog', 'cat dog'))
    try:
        bank = opened_bank(model, monkeypatch, 'cat dog')
        owner = model._concept_owner()
        owner._prepare_closure_plan_host(bank.activity.device)
        with torch.no_grad():
            fixations = torch.stack((bank.span[..., 0].argmin(1),
                                     bank.span[..., 1].argmax(1)))
            width = int(owner.nVectors)
            expected = []
            for index in fixations:
                zero = owner.cs_read_bank(bank, bank.activity, keep=False, fixation=index)
                evidence = owner.cs_forward_content(zero)
                from Understanding import ConceptualField
                field = ConceptualField(owner._cs_field_concept_ids, evidence, owner._cs_field_where,
                                        owner._cs_field_when, None)
                expected.append(at_rows(owner._cs_field_rows, field, width, len(index)))

            def step(turn, history):
                slot = turn.reshape(1)
                index = fixations.index_select(0, slot)[0]
                field, _, binding, _, _, _ = read_look(owner, bank.activity, bank, index)
                lanes = at_rows(binding[1], field, width, len(index))
                return turn + 1, history.index_copy(0, slot, lanes[None])

            expected = torch.stack(expected)
            count, history = torch.while_loop(lambda turn, history: turn < 2, step,
                (fixations.new_zeros(()), torch.zeros_like(expected)))
        assert int(count) == 2
        assert expected.any()
        torch.testing.assert_close(history, expected)
    finally:
        model.End()


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_memory_reader_commits_the_words_selected_inside_the_tensor_loop(tmp_path, monkeypatch, taught_models,
                                                                         sigma_pi):
    import math
    import Models
    import ReadingMemory
    from test_item17_one_reconstruction import _grammar_free_text_model
    from test_item17_places import nominate
    from test_item18_expect import read
    from test_reading_pretraining import request_credit

    from reading_fixtures import use_eager_reading
    native_loop = torch.while_loop
    use_eager_reading(monkeypatch)
    model = _grammar_free_text_model(tmp_path, monkeypatch, architecture_overrides={'sigmaPiPredictors': sigma_pi})
    try:
        nominate(model, ('cat', 'dog', 'cat dog'))
        assert model.wholeSpace.unit_spans_of_bytes(b'cat dog') == [(0, 3), (3, 4), (4, 7)]
        captured = []
        scan = ReadingMemory._memory_looks

        def capture(*args):
            from dataclasses import replace
            span_len = args[1].span[..., 1] - args[1].span[..., 0]
            whole_span = span_len >= span_len.amax(-1, keepdim=True)
            sub_bank = replace(args[1], activity=args[1].activity.masked_fill(whole_span, 0.0))

            chooser = model._stm_reducer()
            orig_choose = chooser.choose_look

            def keep_looking(key, can, **kwargs):
                return orig_choose(key, can, replay_action=torch.where(can, 0, 1), **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(Models, '_reconstruction_while_loop', native_loop)
                patch.setattr(chooser, 'choose_look', keep_looking)
                result = scan(args[0], sub_bank, *args[2:])
            # The credit is made on every read since c85a380887; its
            # gradient exists where the read keeps one.
            if args[-1] is not None and torch.is_grad_enabled():
                errors = result[1][5]
                first = errors[0].sum()
                # The sought head's weights, or what reaches its Sigma/Pi
                # stages' local learners.
                sought = request_credit(model.inputSpace.look_network, first)[0]
                assert math.isfinite(sought) and sought > 0
            captured.append((result, args[3].detach().clone()))
            return result

        monkeypatch.setattr(ReadingMemory, '_memory_looks', capture)
        with torch.no_grad():
            read(model, 'cat dog')
        assert len(captured) == 1
        (count, history), content = captured[0]
        assert count >= 2 and (history[0][:count] >= 0).all()
        head, = model._reading_heads
        store = model.symbolSpace.ltm_store
        selected = history[0][:count, 0].clamp_min(0)
        expected_leaves = int(content[0, selected].sum())
        assert expected_leaves >= 2
        assert len(tuple(store.parts.leaves(head))) == expected_leaves
        read(model, 'cat dog', training=True)
        assert len(captured) >= 2 and len(captured[-1][0][1]) == 8
    finally:
        model.End()


def test_packed_word_arrivals_carry_their_own_places_and_stack_support(monkeypatch):
    from types import SimpleNamespace

    import Language
    from SentenceAttention import Arrivals, SentenceField
    from WhereRegistry import WhereRegistry

    batch, width = 2, 5
    active = torch.ones(batch, width, dtype=torch.bool)
    sentence = torch.tensor([[0, 0, 0, 1, 1]]).expand_as(active)
    registry = WhereRegistry([('text', width)])
    positions = torch.arange(width).expand(batch, -1)
    poles = torch.rand(batch, width, 2)
    source = SimpleNamespace(_ar_word_symbol_where=registry.encode('text', positions),
                             _ar_word_symbol_when=torch.zeros(batch, width, 4),
                             _ar_embedded_N=torch.zeros(batch, width, 2), _word_active_mask=active)
    model = SimpleNamespace(inputSpace=source, conceptualSpace=SimpleNamespace(stm=SimpleNamespace(capacity=2)),
                            where_registry=registry, when_encoding=registry.encoding,
                            _attention_words=SimpleNamespace(poles=poles), het_tolerance=1.)
    field = SentenceField(model, active, sentence, 1)
    words = torch.tensor([[4, 3], [3, 4]])
    live = torch.tensor([[True, True], [True, False]])
    rules = torch.zeros(batch, 3 * width, dtype=torch.long)
    language = (None, rules, rules, rules.bool())
    initial = Arrivals(*(getattr(field, name) for name in Arrivals._fields))

    def step(turn, window, *columns):
        word = words.index_select(0, turn.reshape(1))[0]
        rows = live.index_select(0, turn.reshape(1))[0]
        identity = word + 100
        evidence = field.arrival_evidence(word, (None, None, identity, None, identity), (), rows)
        state = Arrivals(*columns).record(*evidence, rows)
        return (turn + 1, field.move_support(window, word, rows, language, arrives=True), *state)

    count, window, *columns = torch.while_loop(lambda turn, *rest: turn < 2, step,
        (words.new_zeros(()), field.support_window, *initial))
    placed = Arrivals(*columns)
    assert int(count) == 2
    assert placed.iterations.tolist() == [2, 1]
    # 920a08fcba keeps the whole admitted word axis: the columns outside
    # the sentence (0..2) are masked, with no turn, place, word or support.
    assert placed.arrival_turn.tolist() == [[-1, -1, -1, 1, 0], [-1, -1, -1, 0, -1]]
    field.arrival_turn = placed.arrival_turn
    assert field.source_columns()[:, :2].tolist() == [[4, 3], [3, -1]]
    assert (field.source_columns()[:, 2:] == -1).all()
    assert placed.where[:, 3:].tolist() == [[[3, 4], [4, 5]], [[3, 4], [0, 0]]]
    assert placed.identities[:, 3:].tolist() == [[103, 104], [103, -1]]
    assert not placed.where[:, :3].any() and (placed.identities[:, :3] == -1).all()
    assert not placed.support[:, :3].any()
    assert window[..., 3:].tolist() == [[[1, 0], [0, 1]], [[1, 0], [0, 0]]]
    assert not window[..., :3].any()
    torch.testing.assert_close(placed.support[0, 3:, 0], poles[0, 3:])
    torch.testing.assert_close(placed.support[1, 3, 0], poles[1, 3])

    # A rule the loop took is followed at its round's column, each row's own.
    rules = [SimpleNamespace(method_name=name) for name in ('compose', 'swap')]
    monkeypatch.setattr(Language, 'TheGrammar', SimpleNamespace(rules=rules))
    columns = torch.zeros(batch, 8, dtype=torch.long)
    actions = torch.zeros_like(columns)
    actions[0, 5] = actions[1, 7] = 2
    columns[1, 7] = 1
    import Models
    monkeypatch.setattr(Models, '_reconstruction_while_loop', torch.while_loop)
    closed = field.move_support(window, words[0], live[0], (None, columns, actions, actions.bool()),
                                column=torch.tensor([5, 7]))
    assert closed[..., 3:].tolist() == [[[1, 1], [0, 0]], [[0, 0], [1, 0]]]
    assert not closed[..., :3].any()


def test_stm_keeps_each_look_and_its_training_credit_inside_a_tensor_loop():
    from types import SimpleNamespace
    from Proprioception import CarriedState

    spans = torch.tensor([[[0, 1]], [[2, 3]]])
    live = torch.tensor([True, True])
    stm = CarriedState()
    budget = 3
    cells = torch.zeros(len(live), budget)
    stm.begin_looks(spans, live, LookHistory(torch.tensor(0), cells.long() - 1,
                                            cells.bool(), cells.clone()), like=cells)
    weight = torch.rand(2, requires_grad=True)
    ids = torch.tensor([[7, 8], [3, 9]])
    evidence = torch.rand(2, 2, 1, 2)
    field = SimpleNamespace(concept_ids=ids, evidence=evidence)

    def write(turn, history):
        active = live & ((turn == 0) | (ids[0] == 7))
        probability = weight * (turn + 1)
        selected = torch.where(active, ids[0], -1)
        occurrences = history.occurrences.append(selected, active, probability)
        return history._replace(occurrences=occurrences).record(turn, budget, field, active[:, None], active, None,
                              dict(probability=probability),
                              (probability * active, (probability * active).square()))

    # The first real look establishes the column shapes. Subsequent turns
    # carry just the tensors and the loop counter.
    zero = torch.tensor(0)
    initial = write(zero, stm.look_history)

    def step(turn, *columns):
        after = write(turn, type(initial)(*columns))
        return (turn + 1, *after)

    count, *columns = torch.while_loop(lambda turn, *_: turn < budget, step, (zero + 1, *initial))
    retained = type(initial)(*columns)
    assert count == budget
    assert retained.occurrences.actions.tolist() == [[7, 7, 7], [8, -1, -1]]
    torch.testing.assert_close(retained.observations['extent'][:, :, 0],
                               torch.tensor([[True, True], [True, False], [True, False]]))
    torch.testing.assert_close(retained.errors[0], weight * weight.new_tensor([6., 1.]))
    torch.testing.assert_close(retained.errors[1], weight.square() * weight.new_tensor([14., 1.]))
    from SentenceAttends import LookFields
    reported = LookFields(None, retained, budget, spans, spans, None)
    for turn in range(budget):
        result = reported[turn + 1]['field']
        torch.testing.assert_close(result.concept_ids, ids)
        torch.testing.assert_close(result.evidence, evidence)
    gradient, = torch.autograd.grad(retained.errors[0].sum() + retained.decisions['probability'][0].sum(), weight)
    torch.testing.assert_close(gradient, weight.new_tensor([7., 2.]))


def test_stm_reports_each_fields_original_concept_seats():
    from Memory import STMAttendHistory
    from SentenceAttends import LookFields
    from Understanding import ConceptualField

    active = torch.tensor([True, True])
    spans = torch.tensor([[[0, 1]], [[2, 3]]])
    history = STMAttendHistory.empty(torch.empty(0), active)
    names = (torch.tensor([13]), torch.tensor([[8, 9], [13, -1]]), torch.tensor([8]))
    fields = []
    for turn, ids in enumerate(names):
        evidence = torch.rand(len(ids), 2, 1, 2)
        field = ConceptualField(ids, evidence, spans, spans, None)
        fields.append(field)
        history = history.record(torch.tensor(turn), len(names), field, active[:, None], active,
                                 None, None, None)
    report = LookFields(None, history, len(names), spans, spans, None)
    for expected, actual in zip(fields, report[1:], strict=True):
        torch.testing.assert_close(actual['field'].concept_ids, expected.concept_ids)
        torch.testing.assert_close(actual['field'].evidence, expected.evidence)


def test_proprioception_reads_the_last_round_from_the_loops_own_history():
    """The record of the last round: the row of the operator that was drawn
    is lit and no other operator's; a choice that could not run lights the
    did-not-run row beside it; the loop's rows match their sources; the now
    is the clock's own code on every row; before the first round no
    operator's row is lit; reading twice gives the same."""
    from Attention import ComposeRounds
    from Language import OperationSelectionLayer
    from Proprioception import last_round, rows, width
    chooser = OperationSelectionLayer(d_model=4, fragments=(('nounFragment', 'noun'),))
    keys = torch.randn(2, chooser.d_model)
    rounds = ComposeRounds.empty(keys, 2, 3)
    place = rows(3)
    state = dict(words_left=torch.tensor([True, False]), unit_pending=torch.tensor([False, True]),
                 motor_room=torch.tensor([True, True]))
    from Environment import Clock
    from Memory import ModelState
    now = ModelState(Clock()).when_code.cpu()
    first = last_round(rounds, now=now, **state)
    assert first.shape == (2, width(3)) and not first.requires_grad
    assert torch.equal(first[:, place['now']], now.expand(2, -1))
    assert not bool(first[:, place['operators']].any()) and not bool(first[:, place['did_not_run']].any())
    for name, value in state.items():
        assert first[:, place[name]].bool().tolist() == value.tolist()
    # Row zero takes the fragment (operator 2); row one takes done (1).
    replay = torch.tensor([2, 1])
    scores = torch.randn(2, int(chooser._menu_rows.shape[0]))
    after, choice, *_ = rounds.choose(chooser, scores, torch.tensor([True, True]), replay_action=replay)
    second = last_round(after, now=now, **state)
    assert torch.equal(second, last_round(after, now=now, **state))
    assert second[:, place['operators']].tolist() == [[0., 0., 1.], [0., 1., 0.]]
    assert second[:, place['did_not_run']].tolist() == choice['failed'].float().tolist()
    # Under learned legality a look with no word left cannot run: its own
    # row is lit, and the did-not-run row beside it.
    failing, choice, *_ = rounds.choose(chooser, scores, torch.tensor([False, True]), learned_legality=True,
                                        replay_action=torch.tensor([0, 0]))
    assert choice['failed'].tolist() == [True, False]
    third = last_round(failing, now=now, **state)
    assert third[:, place['operators']].tolist() == [[1., 0., 0.], [1., 0., 0.]]
    assert third[:, place['did_not_run']].tolist() == [1., 0.]
