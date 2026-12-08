"""Compose-loop tree controls and motor output: ``enqueue`` puts the
attended unit in STM, ``dequeue`` takes the oldest STM entry into the output
buffer, ``act`` emits that buffer (Alec, 2026-12-07)."""
import pytest
import torch

from Memory import STMChunks as C


#: What each path's output was painted from, as its looks ended.
painted = []


def supplied(model, monkeypatch, after):
    """Supply each round's operator: ``attend`` while a word is left, the
    ``enqueue`` of each unit at the round after it, then the tree operators
    named in ``after`` one a round, then ``done``. Returns the tree as each
    round's choice read it."""
    from SentenceLooks import Looks
    from reading_fixtures import push_action, pushing
    chooser = model._stm_reducer()
    choose_look, choose_round = chooser.choose_look, Looks._choose_round
    left, trees = list(after), []
    painted.clear()
    names = model.languageSpace.TREE_OPERATORS

    def round_choice(key, can_attend, **options):
        push = pushing(chooser, options, can_attend)
        action = torch.where(push, push_action(chooser, options), torch.where(can_attend, 0, 1))
        if not bool(push.any() | can_attend.any()) and left:
            name = left.pop(0)
            assert bool(options['tree_open'][:, names.index(name)].all()), name
            action = torch.full_like(action, push_action(chooser, options) + 1 + names.index(name))
        options['replay_action'] = action
        return choose_look(key, can_attend, **options)

    def recorded(self, state, rounds, inputs, held_stack, *args, **kwargs):
        trees.append(held_stack)
        return choose_round(self, state, rounds, inputs, held_stack, *args, **kwargs)
    end = Looks.end

    def ended(self):
        result = end(self)
        painted.append(self.output_readings())
        return result
    monkeypatch.setattr(chooser, 'choose_look', round_choice)
    monkeypatch.setattr(Looks, '_choose_round', recorded)
    monkeypatch.setattr(Looks, 'end', ended)
    return trees


def read(tmp_path, monkeypatch, after):
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson, read
    # The taught cut: each word of the sentence is a unit of its own.
    cut = taught_cut()
    model = install(lesson(tmp_path, monkeypatch, 'attend done enqueue next act dequeue'), cut)
    try:
        # Each word is known before the sentence is read: a leaf holds its
        # word's percepts.
        from test_item17_places import nominate
        nominate(model, ('alpha', 'gamma', 'beta', 'alpha gamma beta'))
        trees = supplied(model, monkeypatch, after)
        with torch.no_grad():
            read(model, 'alpha gamma beta')
        return trees
    finally:
        model.End()


def leaves(tree):
    """The slots of row 0's leaves in the vine's order."""
    return [slot for slot in C.leaf_order(tree)[0].tolist() if slot >= 0]


def test_next_taken_by_a_round_puts_the_root_at_the_end(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['next'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    assert len(order) == 3
    assert leaves(after) == order[1:] + order[:1]
    assert int(C.root(after)[0]) == order[1]


def filled(readings):
    """Row 0's painted readings: the percept rows of each filled column."""
    percepts = readings[0][0]
    return [tuple(column.tolist()) for column in percepts if bool((column >= 0).any())]


def of(tree, slot):
    return tuple(tree[C.PERCEPTS][0, slot].tolist())


def test_done_without_act_leaves_motor_output_empty(tmp_path, monkeypatch):
    read(tmp_path, monkeypatch, [])
    assert filled(painted[-1]) == []


def test_dequeue_takes_the_oldest_entry_off_the_tree(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['dequeue'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    assert len(order) == 3
    assert leaves(after) == order[1:]
    assert int(C.root(after)[0]) == order[1]
    # The entry stands in the output buffer; nothing is emitted without act.
    assert filled(painted[-1]) == []


def generated(monkeypatch):
    """Record what each dequeue generated: what the entry held and what the
    way back gave, row 0's filled columns."""
    from SentenceLooks import Looks
    original, record = Looks._generate, []

    def generate(self, readings):
        record.append(None)                      # generating: the way back is this entry's
        result = original(self, readings)
        record[-1] = (filled((readings[0],)), filled((result[0],)))
        return result
    monkeypatch.setattr(Looks, '_generate', generate)
    return record


def test_act_emits_what_a_dequeue_generated(tmp_path, monkeypatch):
    record = generated(monkeypatch)
    trees = read(tmp_path, monkeypatch, ['dequeue', 'act'])
    before = trees[-3]
    (held, made), = record
    assert held == [of(before, leaves(before)[0])]
    assert made and filled(painted[-1]) == made


def test_a_dequeued_entry_is_generated_by_the_way_back_to_the_basic_percepts(tmp_path, monkeypatch):
    import Salience
    from SentenceLooks import strongest
    reverse, calls = Salience.reverse, []

    def recorded(owner, concepts, rows, **kwargs):
        values = reverse(owner, concepts, rows, **kwargs)
        if record and record[-1] is None:
            calls.append((kwargs, concepts, len(rows), values))
        return values
    monkeypatch.setattr(Salience, 'reverse', recorded)
    record = generated(monkeypatch)
    read(tmp_path, monkeypatch, ['dequeue'])
    (kwargs, concepts, count, values), = calls
    assert kwargs == {'charted': True}
    # Every basic percept is asked, of concepts the entry's percepts lit.
    assert values.shape[0] == count and bool((concepts > 0).any())
    column = values[:, 0].amax(-1)
    ids, _ = strongest(range(count), column[:, None])
    assert record[0][1] == [tuple(ids[0].tolist())]


def test_entries_are_emitted_oldest_first(tmp_path, monkeypatch):
    record = generated(monkeypatch)
    trees = read(tmp_path, monkeypatch, ['dequeue', 'act', 'dequeue', 'act', 'dequeue', 'act'])
    before = trees[-7]
    assert [held for held, _ in record] == [[of(before, slot)] for slot in leaves(before)]
    assert filled(painted[-1]) == [column for _, made in record for column in made]
    assert leaves(trees[-1]) == []


def test_next_changes_which_entry_a_dequeue_takes(tmp_path, monkeypatch):
    record = generated(monkeypatch)
    trees = read(tmp_path, monkeypatch, ['next', 'dequeue', 'act'])
    before = trees[-4]
    assert record[0][0] == [of(before, leaves(before)[1])]
    assert filled(painted[-1]) == record[0][1]


def test_act_is_not_offered_while_the_output_buffer_is_empty(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match='act'):
        read(tmp_path, monkeypatch, ['act'])


def test_dequeue_is_not_offered_on_an_empty_tree(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match='dequeue'):
        read(tmp_path, monkeypatch, ['dequeue', 'dequeue', 'dequeue', 'dequeue'])


def test_the_loop_holds_no_retain_drop_or_push(tmp_path, monkeypatch):
    from Language import LanguageSpace
    assert LanguageSpace.TREE_OPERATORS == ('next', 'act', 'dequeue')
    assert LanguageSpace.ENQUEUE_OPERATOR == 'enqueue'
    from test_item18_expect import lesson
    for gone in ('retain', 'drop', 'push'):
        with pytest.raises(ValueError, match='rulesAvailable'):
            lesson(tmp_path, monkeypatch, f'attend done {gone}').End()


def test_full_grammar_returns_the_motor_emission_after_another_read(tmp_path, monkeypatch, eager_reading):
    from Output import single_output
    from What import What
    from test_item17_places import nominate
    from test_item18_expect import lesson
    from taught_cut import install, taught_cut

    model = install(lesson(tmp_path, monkeypatch, '* done enqueue act dequeue'), taught_cut())
    try:
        assert not model.languageSpace.answers_once()
        nominate(model, ('alpha',))
        supplied(model, monkeypatch, ['dequeue', 'act'])
        with torch.no_grad():
            heard = model.understand(model.inputSpace.prepInput(['alpha']))
            question = What.inference(0)
            answer = model.resolveAnswer(heard, question)
            assert filled(painted[-1])
            expected = single_output(model, answer, heard.motor_field)
            assert expected.texts[0]
            model.End()
            # The supplied actions are exhausted. This row never acts.
            quiet = model.understand(model.inputSpace.prepInput(['alpha']))
            silent = model.reverseOutput(quiet, model.resolveAnswer(quiet, question))
            assert silent.texts == ('',)
            import Salience
            def second_inverse(*args, **kwargs):
                pytest.fail("act already supplied basic percepts")
            monkeypatch.setattr(Salience, 'reverse', second_inverse)
            actual = model.reverseOutput(heard, answer)
            assert actual.texts == expected.texts
            torch.testing.assert_close(actual.actual, expected.actual)
    finally:
        model.End()


def test_motor_fields_retain_each_streams_emitted_percepts_and_gradients():
    from SentenceField import select_fields
    from Understanding import MotorField
    def field(activity):
        rows, batch, width = activity.shape
        where = torch.zeros(batch, width, 2, dtype=torch.long)
        return MotorField(torch.arange(1), torch.zeros(1, batch, width, 2),
                          where, where, None, motor_activity=activity)

    first = torch.rand(2, 2, 1, requires_grad=True)
    second = torch.rand(3, 2, 2, requires_grad=True)
    selected = select_fields([field(first), field(second)], torch.tensor([1, 0]))
    torch.testing.assert_close(selected.motor_activity[:, 0], second[:, 0])
    torch.testing.assert_close(selected.motor_activity[:2, 1, :1], first[:, 1])
    assert not selected.motor_activity[:, 1, 1].count_nonzero()
    selected.motor_activity.sum().backward()
    assert first.grad[:, 1].all() and second.grad[:, 0].all()
    assert not first.grad[:, 0].any() and not second.grad[:, 1].any()


@pytest.mark.parametrize("rules", ["attend enqueue done", "* -act done enqueue"])
def test_reading_a_known_word_cannot_speak_without_act(tmp_path, monkeypatch, eager_reading, rules):
    from What import What
    from test_item17_places import nominate
    from test_item18_expect import lesson
    from taught_cut import install, taught_cut

    model = install(lesson(tmp_path, monkeypatch, rules), taught_cut())
    try:
        nominate(model, ('alpha',))
        trees = supplied(model, monkeypatch, [])
        with torch.no_grad():
            reading = model.understand(model.inputSpace.prepInput(['alpha']))
            assert leaves(trees[-1]), 'the word reached STM'
            assert not model.languageSpace.runs('act')
            answer = model.reverseOutput(reading, model.resolveAnswer(reading, What.inference(0)))
            assert answer.texts == ('',)
            assert not answer.actual.count_nonzero()
            from Assessment import _text_row
            from AgeChart import Question
            score = _text_row(model, [Question('alpha', 'alpha')])
            assert score['cases'][0]['returned'] == '' and score['passed'] == 0
    finally:
        model.End()
