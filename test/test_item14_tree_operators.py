"""Compose-loop tree controls and motor output: ``enqueue`` puts the
attended unit in STM, and the oldest STM entry leaves it by one of three
operators: ``act`` takes it down the way back to the motor field and emits
it, ``think`` presents it to cognition, ``dequeue`` drops it unused (Alec,
2026-12-08: "we have think() operation, which is an apply of the last
element in the queue to cognition, and an act(), which is an apply of that
same element to the motor cortex. We can also dequeue(), which is a drop().
But those are the three options for elements leaving stm, and enqueue is the
one way in from sensory cortex."). ``imagine`` lights the attended buffer
with an STM entry taken down the way back and leaves it (Alec,
2026-12-07)."""
import pytest
import torch

from Memory import STMChunks as C


#: What each path's output was painted from, as its looks ended.
painted = []
#: The look's buffer as each round's choice read it.
buffers = []
#: Each path's answer as its cost reads it: the columns painted, of how many.
answers = []


def supplied(model, monkeypatch, after):
    """Supply each round's operator: ``attend`` while a word is left, the
    ``enqueue`` of each unit at the round after it, then the tree operators
    named in ``after`` one a round, then ``done``. Returns the tree as each
    round's choice read it."""
    from SentenceAttends import Attends
    from reading_fixtures import push_action, pushing
    chooser = model._stm_reducer()
    choose_look, choose_round = chooser.choose_look, Attends._choose_round
    left, trees = list(after), []
    painted.clear()
    buffers.clear()
    answers.clear()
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
        buffers.append(args[-1])
        return choose_round(self, state, rounds, inputs, held_stack, *args, **kwargs)
    end = Attends.end

    def ended(self):
        result = end(self)
        painted.append(self.output_readings())
        return result
    operators = Attends.operators

    def counted(self):
        result = operators(self)
        answers.append(result.answer)
        return result
    monkeypatch.setattr(Attends, 'operators', counted)
    monkeypatch.setattr(chooser, 'choose_look', round_choice)
    monkeypatch.setattr(Attends, '_choose_round', recorded)
    monkeypatch.setattr(Attends, 'end', ended)
    return trees


def read(tmp_path, monkeypatch, after):
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson, read
    # The taught cut: each word of the sentence is a unit of its own.
    cut = taught_cut()
    model = install(lesson(tmp_path, monkeypatch, 'attend done enqueue act dequeue apply conceptualize visualize parts wholes cognize nothing everything imagine noun verb'), cut)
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


def test_nothing_and_everything_darken_and_illuminate_field(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from SentenceAttends import Attends, LookInputs
    from test_cs_sparse_weights import _cs
    owner = _cs(nS=16, order=1)
    field = torch.full((2, owner.nVectors, 2), 0.4)
    inputs = LookInputs(None, None, None, field, None, None, None, None, None)
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))
    sel = torch.tensor([True, False])
    darkened, _ = Attends._field_step(looks, 'nothing', sel, None, inputs, None)
    assert float(darkened.current[0].abs().sum()) == 0.0
    torch.testing.assert_close(darkened.current[1], field[1])
    lit, _ = Attends._field_step(looks, 'everything', sel, None, inputs, None)
    torch.testing.assert_close(lit.current[0, :, 0], torch.ones(owner.nVectors))
    torch.testing.assert_close(lit.current[0, :, 1], torch.zeros(owner.nVectors))
    torch.testing.assert_close(lit.current[1], field[1])


def filled(readings):
    """Row 0's painted readings: the percept rows of each filled column."""
    percepts = readings[0][0]
    return [tuple(column.tolist()) for column in percepts if bool((column >= 0).any())]


def of(tree, slot):
    return tuple(tree[C.PERCEPTS][0, slot].tolist())


def test_done_without_act_leaves_motor_output_empty(tmp_path, monkeypatch):
    read(tmp_path, monkeypatch, [])
    assert filled(painted[-1]) == []
    # An answer of nothing: its length is zero of the painted columns.
    length, capacity = answers[-1]
    assert int(length[0]) == 0 and capacity == painted[-1][0].shape[1] > 0


def test_dequeue_drops_the_oldest_entry_and_uses_it_for_nothing(tmp_path, monkeypatch):
    record = generated(monkeypatch)
    trees = read(tmp_path, monkeypatch, ['dequeue'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    assert len(order) == 3
    assert leaves(after) == order[1:]
    assert int(C.root(after)[0]) == order[1]
    # Drop does not use the entry (Alec, 2026-12-08: "Drop will not use
    # it"): nothing is generated and nothing is emitted.
    assert record == []
    assert filled(painted[-1]) == []
    length, _ = answers[-1]
    assert int(length[0]) == 0


def generated(monkeypatch):
    """Record what each act generated: what the entry held and what the
    way back gave, row 0's filled columns."""
    from SentenceAttends import Attends
    original, record = Attends._generate, []

    def generate(self, readings):
        record.append(None)                      # generating: the way back is this entry's
        result = original(self, readings)
        record[-1] = (filled((readings[0],)), filled((result[0],)))
        return result
    monkeypatch.setattr(Attends, '_generate', generate)
    return record


def test_act_speaks_the_oldest_entry_and_removes_it(tmp_path, monkeypatch):
    record = generated(monkeypatch)
    trees = read(tmp_path, monkeypatch, ['act'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    (held, made), = record
    # The oldest entry, the root with what is under it, is taken down the
    # way back to the motor field and emitted (Alec, 2026-12-08: "act() maps
    # through motor cortex and is routed to text or intensity outputs from
    # there").
    assert held == [of(before, order[0])]
    assert made and filled(painted[-1]) == made
    # ... and it leaves STM (Alec, 2026-12-08: "yes, and both use it").
    assert leaves(after) == order[1:]
    assert int(C.root(after)[0]) == order[1]
    # The answer's length, as the path's cost reads it, is the columns act
    # painted, of every column the output can be painted in.
    length, capacity = answers[-1]
    assert int(length[0]) == len(made) and capacity == painted[-1][0].shape[1]


def test_an_acted_entry_is_generated_by_the_way_back_to_the_basic_percepts(tmp_path, monkeypatch):
    import Salience
    from SentenceAttends import strongest
    reverse, calls = Salience.reverse, []

    def recorded(owner, concepts, rows, **kwargs):
        values = reverse(owner, concepts, rows, **kwargs)
        if record and record[-1] is None:
            calls.append((kwargs, concepts, len(rows), values))
        return values
    monkeypatch.setattr(Salience, 'reverse', recorded)
    record = generated(monkeypatch)
    read(tmp_path, monkeypatch, ['act'])
    (kwargs, concepts, count, values), = calls
    assert kwargs == {'charted': True}
    # Every basic percept is asked, of concepts the entry's percepts lit.
    assert values.shape[0] == count and bool((concepts > 0).any())
    column = values[:, 0].amax(-1)
    ids, _ = strongest(range(count), column[:, None])
    assert record[0][1] == [tuple(ids[0].tolist())]


def test_two_acts_speak_two_entries_oldest_first(tmp_path, monkeypatch):
    record = generated(monkeypatch)
    trees = read(tmp_path, monkeypatch, ['act', 'act'])
    before = trees[-3]
    order = leaves(before)
    assert [held for held, _ in record] == [[of(before, slot)] for slot in order[:2]]
    assert filled(painted[-1]) == [column for _, made in record for column in made]
    assert leaves(trees[-1]) == order[2:]


def test_entries_are_emitted_oldest_first(tmp_path, monkeypatch):
    record = generated(monkeypatch)
    trees = read(tmp_path, monkeypatch, ['act', 'act', 'act'])
    before = trees[-4]
    assert [held for held, _ in record] == [[of(before, slot)] for slot in leaves(before)]
    assert filled(painted[-1]) == [column for _, made in record for column in made]
    assert leaves(trees[-1]) == []


def test_two_dequeues_compile_in_order(tmp_path, monkeypatch):
    record = generated(monkeypatch)
    trees = read(tmp_path, monkeypatch, ['dequeue', 'act'])
    before = trees[-3]
    assert record[0][0] == [of(before, leaves(before)[1])]
    assert filled(painted[-1]) == record[0][1]


def test_act_is_not_offered_on_an_empty_tree(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match='act'):
        read(tmp_path, monkeypatch, ['act', 'act', 'act', 'act'])


def test_dequeue_is_not_offered_on_an_empty_tree(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match='dequeue'):
        read(tmp_path, monkeypatch, ['dequeue', 'dequeue', 'dequeue', 'dequeue'])


def test_apply_presents_the_oldest_entry_and_removes_it(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    step, presented = Attends._field_step, []

    def recorded(self, name, selected, stm, inputs, buffer):
        if name == 'apply' and bool(selected.any()):
            presented.append(int(C.root(stm)[0]))
            result = step(self, name, selected, stm, inputs, buffer)
            presented.append(not torch.equal(result[0].current[0], inputs.current[0]))
            return result
        return step(self, name, selected, stm, inputs, buffer)
    monkeypatch.setattr(Attends, '_field_step', recorded)
    trees = read(tmp_path, monkeypatch, ['apply'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    # The root, the oldest entry, is what is presented to cognition ...
    assert presented == [order[0], True]
    # ... and then it leaves STM; nothing is emitted.
    assert leaves(after) == order[1:]
    assert filled(painted[-1]) == []


def attended(buffer):
    """Row 0's attended buffer: its percept rows and their activity."""
    return buffer.percepts[0].tolist(), buffer.activity[0]


def test_visualize_lights_the_attended_buffer_and_leaves_the_tree(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['visualize'])
    # The entry stays where it was: visualizing does not consume the thought.
    assert leaves(trees[-1]) == leaves(trees[-2]) and len(leaves(trees[-1])) == 3
    for field in (C.PERCEPTS, C.STACK, C.DEPTH):
        assert torch.equal(trees[-1][field], trees[-2][field])
    rows, activity = attended(buffers[-1])
    # The sensory field holds what the way back lit, and no unit to enqueue.
    assert any(row >= 0 for row in rows) and float(activity.sum()) > 0
    assert int(buffers[-1].unit[0]) == -1
    assert filled(painted[-1]) == []


def test_visualize_is_the_way_back_from_the_root_to_every_basic_percept(tmp_path, monkeypatch):
    import Salience
    from SentenceAttends import Attends, strongest
    reverse, viz, calls, inside = Salience.reverse, Attends._visualize_entry, [], []

    def recorded(owner, concepts, rows, **kwargs):
        values = reverse(owner, concepts, rows, **kwargs)
        if inside and inside[-1] is not None:
            calls.append((kwargs, concepts, len(rows), values))
        return values

    def visualizing(self, readings):
        inside.append(filled((readings[0],)))
        try:
            return viz(self, readings)
        finally:
            inside.append(None)
    monkeypatch.setattr(Salience, 'reverse', recorded)
    monkeypatch.setattr(Attends, '_visualize_entry', visualizing)
    trees = read(tmp_path, monkeypatch, ['visualize'])
    before = trees[-2]
    # What is visualized is the root, the oldest entry, with what is under it.
    assert inside[0] == [of(before, leaves(before)[0])]
    (kwargs, concepts, count, values), = calls
    assert kwargs == {'charted': True}
    assert values.shape[0] == count and bool((concepts > 0).any())
    # One field: each basic percept at the most any of the entry's leaves
    # gave it, and the strongest of them attended.
    ids, strength = strongest(range(count), values[:, 0].amax(-1)[:, None])
    rows, activity = attended(buffers[-1])
    assert rows == ids[0].tolist()
    torch.testing.assert_close(activity, strength[0].to(activity))


def test_dequeue_advances_which_entry_is_visualized(tmp_path, monkeypatch):
    read(tmp_path, monkeypatch, ['visualize'])
    first = attended(buffers[-1])[0]
    read(tmp_path, monkeypatch, ['dequeue', 'visualize'])
    assert attended(buffers[-1])[0] != first


def test_the_loop_holds_no_retain_drop_push_think_or_next(tmp_path, monkeypatch):
    from Language import LanguageSpace
    assert LanguageSpace.TREE_OPERATORS == (
        'act', 'dequeue', 'apply', 'conceptualize', 'visualize',
        'parts', 'wholes', 'cognize', 'nothing', 'everything', 'remember',
        'imagine', 'noun', 'verb',
    )
    assert LanguageSpace.ENQUEUE_OPERATOR == 'enqueue'
    from test_item18_expect import lesson
    for gone in ('retain', 'drop', 'push', 'think', 'next'):
        with pytest.raises(ValueError, match='rulesAvailable'):
            lesson(tmp_path, monkeypatch, f'attend done {gone}').End()


def test_full_grammar_returns_the_motor_emission_after_another_read(tmp_path, monkeypatch, eager_reading):
    from Output import single_output
    from What import What
    from test_item17_places import nominate
    from test_item18_expect import lesson
    from taught_cut import install, taught_cut

    model = install(lesson(tmp_path, monkeypatch, '* done enqueue act'), taught_cut())
    try:
        assert not model.languageSpace.answers_once()
        nominate(model, ('alpha',))
        supplied(model, monkeypatch, ['act'])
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
            length, capacity = answers[-1]
            assert capacity > 0 and not length.any()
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

@pytest.mark.parametrize('operation', ['conceptualize', 'visualize', 'parts', 'wholes', 'cognize', 'nothing', 'everything',
                                       'imagine', 'noun', 'verb'])
def test_field_operator_runs_a_sentence_round(tmp_path, monkeypatch, operation):
    trees = read(tmp_path, monkeypatch, ['visualize', operation])
    before, after = trees[-2:]
    assert torch.equal(before[C.STACK], after[C.STACK])
    assert filled(painted[-1]) == []
    if operation in ('visualize', 'imagine'):
        assert int(buffers[-1].unit[0]) == -1
    else:
        torch.testing.assert_close(buffers[-1].activity, buffers[-2].activity)

def test_field_directions_and_one_pump_delay(monkeypatch):
    from types import SimpleNamespace
    from SentenceAttends import Attends, LookInputs
    from symbol_fixtures import only_stated, weigh
    from test_item14_unit_delay import _two_orders

    owner, store, rows = _two_orders(monkeypatch)
    x, parent, delayed = (rows[k] for k in ('x', 'gained', 'before'))
    weigh(owner, owner.add_concept_edge(parent, x), 1.)
    weigh(owner, owner.link_delayed_concept(delayed, x), 1.)
    only_stated(store, parent, delayed)
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))
    selected = torch.tensor([True, False])
    def project(name, field):
        inputs = LookInputs(None, None, None, field, None, None, None, None, None)
        result, _ = Attends._field_step(looks, name, selected, None, inputs, None)
        torch.testing.assert_close(result.current[1], field[1])
        return result.current

    seed = torch.zeros(2, owner.nVectors, 2)
    seed[:, x, 0] = .7
    upper = project('wholes', seed)
    assert upper[0, parent, 0] > .4 and upper[0, delayed, 0] == 0
    pump = project('cognize', seed)
    assert pump[0, delayed, 0] > .4
    seed.zero_()
    seed[:, parent, 0] = .7
    lower = project('parts', seed)
    assert lower[0, x, 0] > .4


def test_conceptualize_then_visualize_uses_one_sigma_and_preserves_other_rows(monkeypatch):
    from types import SimpleNamespace
    from SentenceAttends import Attends, AttendBuffer, LookInputs
    from basic_fixtures import feature
    from test_cs_sparse_weights import _cs, _mint_row
    from test_item14_unit_delay import _keyed

    _keyed(monkeypatch, on=False)
    owner = _cs(nS=64, order=2)
    seat = _mint_row(owner, 0, 9001)
    feature(owner, seat, 'ps', 123, size=1.)
    sigma = owner.order_zero
    percept, = [p for p, _ in sigma.entries(seat) if p < len(owner.basic_percepts.index)]
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))
    current = torch.full((2, owner.nVectors, 2), .25)
    inputs = LookInputs(None, None, None, current, None, None, None, None, None)
    selected = torch.tensor([True, False])
    from BasicPercepts import attended_capacity
    ids = torch.full((2, attended_capacity()), -1, dtype=torch.long)
    ids[:, 0] = percept
    activity = (ids >= 0).float().requires_grad_()
    buf = AttendBuffer(torch.tensor([17, 18]), ids, activity, None)
    result, kept = Attends._field_step(looks, 'conceptualize', selected, None, inputs, buf)
    assert kept is buf
    assert result.current[0, seat, 0] > .4
    assert not result.current[0, sigma.nOutput:].count_nonzero()
    torch.testing.assert_close(result.current[1], current[1])
    derivative, = torch.autograd.grad(result.current[0, seat, 0], activity)
    assert derivative[0, 0] > 0 and not derivative[1].count_nonzero()
    same, seen = Attends._field_step(looks, 'visualize', selected, None, result, buf)
    assert same is result
    assert seen.unit.tolist() == [-1, 18]
    assert seen.activity[0, seen.percepts[0] == percept].sum() > 0
    torch.testing.assert_close(seen.percepts[1], ids[1])
    torch.testing.assert_close(seen.activity[1], activity[1])

def test_cognize_rebuilds_from_held_percepts_and_one_round_of_symbol_activity(monkeypatch):
    from types import SimpleNamespace
    from SentenceAttends import Attends, AttendBuffer, LookInputs
    from basic_fixtures import feature
    from symbol_fixtures import only_stated, weigh
    from test_item14_unit_delay import _two_orders

    owner, store, rows = _two_orders(monkeypatch)
    x, delayed = rows['x'], rows['before']
    feature(owner, x, 'ps', 123, size=1.)
    percept, = [p for p, _ in owner.order_zero.entries(x) if p < len(owner.basic_percepts.index)]
    weigh(owner, owner.link_delayed_concept(delayed, x), 1.)
    only_stated(store, delayed)
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))
    chosen = torch.tensor([True, False])
    unit = torch.tensor([7, 8])
    ids = torch.full((2, 1), percept)
    activity = torch.ones(2, 1)
    buf = AttendBuffer(unit.clone(), ids.clone(), activity.clone(), None)
    initial = torch.zeros(2, owner.nVectors, 2)
    inputs = LookInputs(None, None, None, initial, None, None, None, None, None)

    def pump(state):
        result, kept = Attends._field_step(looks, 'cognize', chosen, None, state, buf)
        assert kept is buf
        for actual, expected in zip(kept[:3], (unit, ids, activity)):
            assert torch.equal(actual, expected)
        assert torch.equal(result.current[1], state.current[1])
        return result

    first = pump(inputs)
    assert first.current[0, x, 0] > 0
    assert first.current[0, delayed, 0] == 0
    assert pump(first).current[0, delayed, 0] > 0
    # Same observation and weights, different activation at x's pass-through seat.
    primed = initial.clone()
    primed[0, x, 0] = .8
    assert pump(inputs._replace(current=primed)).current[0, delayed, 0] > 0


def test_apply_presents_a_named_root_with_its_two_evidence_lanes():
    from types import SimpleNamespace
    from SentenceAttends import Attends, LookInputs
    from test_cs_sparse_weights import _cs, _mint_row
    owner = _cs(nS=64, order=2)
    row = _mint_row(owner, 0, 9101)
    field = torch.zeros(1, owner.nVectors, 2)
    opened = LookInputs(None, None, None, field, None, None, None, None, None)
    gate = torch.tensor([True])
    value = owner.similarity_codebook.lookup_rows([row])
    tree, _ = C.deposit(C.empty(1, 2, value.shape[-1]), value, gate, order=0,
                        row=row, named=True, truth=torch.tensor([.6, .4]))
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))
    result, _ = Attends._field_step(looks, 'apply', gate, tree, opened, None)
    expected = field.clone()
    expected[0, row] = torch.tensor([.6, .4])
    torch.testing.assert_close(result.current, expected)


# ``act`` on an entry that holds a value and no percepts: a part a reverse
# rule left (``STMChunks.split``). Alec, 2026-12-08: "Raw values are allowed
# at intermediate notes, but not at leaf nodes, because we share the langauge
# corpus." Such a leaf is spoken as the known word nearest its value.

def acting(tmp_path, monkeypatch):
    """A model that has read 'alpha gamma beta' with each word known, the
    path's looks and the tree as its last round read it. The caller ends
    the model."""
    from SentenceAttends import Attends
    from taught_cut import install, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import lesson, read
    model = install(lesson(tmp_path, monkeypatch, 'attend done enqueue act dequeue apply visualize'), taught_cut())
    nominate(model, ('alpha', 'gamma', 'beta', 'alpha gamma beta'))
    trees, seen = supplied(model, monkeypatch, []), []
    end = Attends.end

    def ended(self):
        seen.append(self)
        return end(self)
    monkeypatch.setattr(Attends, 'end', ended)
    with torch.no_grad():
        read(model, 'alpha gamma beta')
    return model, seen[-1], trees[-1]


def vocabulary(looks):
    """The rows of the known words, the shared language's, and each word's
    code as the lexical retrieval reads it, ``[rows, D]``."""
    owner = looks._walk_state.owner
    rows = sorted({row for cid in owner.interpret.lexical_identities()
                   if (row := owner._concept_row_of(cid)) is not None and owner.word_surface_for_row(row)})
    ids = torch.tensor(rows)[None]
    codes = owner.interpret.lexical_atoms(ids, owner.similarity_codebook.lookup_rows(ids, streams=True).detach())
    return rows, codes[0]


def said(looks, row):
    """What a word says: its concept alone taken down the way back to the
    basic percepts, the strongest of them."""
    import Salience
    from SentenceAttends import strongest
    owner = looks._walk_state.owner
    concepts = torch.zeros(int(owner.nVectors), 1, 1, 2)
    concepts[row, 0, 0, 0] = 1.
    rows = range(len(owner.basic_percepts.index))
    with torch.no_grad():
        ids, _ = strongest(rows, Salience.reverse(owner, concepts, rows, charted=True).reshape(len(rows), 1))
    return tuple(ids[0].tolist())


def valued(*values):
    """A tree of one row whose entries hold ``values`` and no percepts."""
    gate = torch.tensor([True])
    tree = C.empty(1, 8, values[0].shape[-1])
    for value in values:
        tree = C.deposit(tree, value[None], gate)[0]
    return tree


def unpainted(tree):
    return (*C.held_percepts(tree, torch.zeros_like(C.held(tree))), torch.zeros_like(tree[C.DEPTH]))


def test_a_leaf_with_a_value_near_a_taught_word_speaks_that_word(tmp_path, monkeypatch):
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        gate = torch.tensor([True])
        rows, codes = vocabulary(looks)
        assert len(rows) == 3
        for row, code in zip(rows, codes):
            value = code + .01 * torch.rand_like(code)
            entry = valued(value)
            assert C.unspoken(entry, gate)[2].tolist() == [[True] + [False] * (C.unspoken(entry, gate)[2].shape[1] - 1)]
            painted = looks._act(entry, gate, unpainted(entry))
            assert filled(painted) == [said(looks, row)]
            assert int(painted[3][0]) == 1
    finally:
        model.End()


def test_a_leaf_between_two_words_speaks_one_known_word_and_no_blend(tmp_path, monkeypatch):
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        rows, codes = vocabulary(looks)
        words = {said(looks, row) for row in rows}
        assert len(words) == len(rows), 'each word says something of its own'
        blend = .5 * (codes[0] + codes[1])
        entry = valued(blend)
        painted = looks._act(entry, torch.tensor([True]), unpainted(entry))
        spoken = filled(painted)
        assert len(spoken) == 1 and spoken[0] in words
    finally:
        model.End()


def test_an_entry_with_kept_percepts_is_spoken_from_them_alone(tmp_path, monkeypatch):
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        gate = torch.tensor([True])
        assert not bool(C.unspoken(tree, gate)[2].any())
        with torch.no_grad():
            expected = C.paint(unpainted(tree), looks._generate(C.act(tree, gate)))
            painted = looks._act(tree, gate, unpainted(tree))
        for got, want in zip(painted, expected):
            assert torch.equal(got, want)
    finally:
        model.End()


def test_a_split_entry_is_spoken_as_two_known_words_in_order(tmp_path, monkeypatch):
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        gate = torch.tensor([True])
        rows, codes = vocabulary(looks)
        # The second word first: the order said is the split's, not the
        # vocabulary's.
        rows = [rows[1], rows[0]]
        entry = valued(torch.full_like(codes[0], .5), codes[2])
        entry = C.split(entry, gate, codes[1:2], codes[0:1], gate)
        painted = unpainted(entry)
        capacity = painted[0].shape[1]
        for _ in range(2):
            painted = looks._act(entry, gate, painted)
            entry = C.dequeue(entry, gate)
        assert filled(painted) == [said(looks, row) for row in rows]
        # The answer's length is the two columns painted, of the same
        # columns as before.
        assert int(painted[3][0]) == 2 and painted[0].shape[1] == capacity
        # The entry that stood after the split entry is next.
        assert int(entry[C.DEPTH][0]) == 1
    finally:
        model.End()


def test_a_spoken_leaf_keeps_a_gradient_to_its_value(tmp_path, monkeypatch):
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        gate = torch.tensor([True])
        # Near the word, not on it: at the word its readback score is at
        # its greatest and has no slope.
        code = vocabulary(looks)[1][0]
        value = (code + .05 * torch.rand_like(code)).requires_grad_(True)
        entry = valued(value)
        painted = looks._act(entry, gate, unpainted(entry))
        assert painted[1].requires_grad
        painted[1].sum().backward()
        assert value.grad is not None and bool(value.grad.ne(0).any())
    finally:
        model.End()


def kept(entry, tree, slot, gate):
    """``entry`` with a leaf pushed that holds what ``tree``'s ``slot`` holds:
    its value, its ``.where`` and the percepts a look kept in it."""
    entry, at = C.deposit(entry, tree[C.BUFFER][:, slot], gate, where=tree[C.WHERE][:, slot])
    return C.hold(entry, tree[C.PERCEPTS][:, slot], tree[C.PERCEPT_ACTIVITY][:, slot], gate, at)[0]


def joined(entry, gate):
    """The two newest entries of ``entry`` composed into one node."""
    from types import SimpleNamespace
    newest, older = C.at(entry), C.at(entry, 1)
    batch = torch.arange(len(gate))
    candidate = .5 * (entry[C.BUFFER][batch, newest] + entry[C.BUFFER][batch, older])
    one = torch.ones(len(gate), dtype=torch.long)
    choice = SimpleNamespace(applied=gate, kind=one, position=torch.zeros_like(one), candidate=candidate,
                             order=None, head_role=None, stack_arity=2 * one, identity=None, chunk=None)
    return C.apply_choice(entry, choice)


def test_a_value_leaf_between_two_word_leaves_is_spoken_in_the_trees_order(tmp_path, monkeypatch):
    """One entry whose leaves are, in the tree's order, a word that kept its
    percepts, a leaf that holds a value alone, and another word that kept its
    percepts: ``act`` speaks the three in that order, each as it speaks alone."""
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        gate = torch.tensor([True])
        rows, codes = vocabulary(looks)
        first, last = leaves(tree)[0], leaves(tree)[2]
        width = tree[C.BUFFER].shape[-1]
        # Pushed in the tree's order: first, the value, last; the two newest
        # joined, then that node with the first.
        entry = kept(C.empty(1, 8, width), tree, first, gate)
        entry = C.deposit(entry, codes[1][None], gate)[0]
        entry = joined(joined(kept(entry, tree, last, gate), gate), gate)
        assert int(entry[C.DEPTH][0]) == 1
        alone = []
        for single in (kept(C.empty(1, 8, width), tree, first, gate), valued(codes[1]),
                       kept(C.empty(1, 8, width), tree, last, gate)):
            with torch.no_grad():
                alone += filled(looks._act(single, gate, unpainted(single)))
        assert len(alone) == 3 and alone[1] == said(looks, rows[1])
        with torch.no_grad():
            painted = looks._act(entry, gate, unpainted(entry))
        assert filled(painted) == alone
        assert int(painted[3][0]) == 3
    finally:
        model.End()


def test_staged_act_speaks_value_leaves_without_lexical_candidates(tmp_path, monkeypatch):
    """Staged vocabulary allows ``_act`` to speak value-only leaves without
    calling ``Generative.lexical_candidates`` and under compile simulation."""
    import Generative
    model, looks, _tree = acting(tmp_path, monkeypatch)
    try:
        gate = torch.tensor([True])
        rows, codes = vocabulary(looks)
        assert looks._walk_state.lex_rows.numel() == len(rows)

        def fail_lexical(*args, **kwargs):
            raise AssertionError("Generative.lexical_candidates should not be called with staged vocab")

        monkeypatch.setattr(Generative, 'lexical_candidates', fail_lexical)
        value = codes[1] + 0.02 * torch.rand_like(codes[1])
        entry = valued(value)
        painted = looks._act(entry, gate, unpainted(entry))
        assert filled(painted) == [said(looks, rows[1])]
        assert int(painted[3][0]) == 1

        monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
        painted_compiled = looks._act(entry, gate, unpainted(entry))
        assert filled(painted_compiled) == filled(painted)
    finally:
        model.End()


def test_wholes_and_parts_cross_every_order_and_one_level_stops_at_the_next(monkeypatch):
    """``wholes`` and ``parts`` run the whole and the part function over all
    the orders in one choice: from an order-zero concept ``wholes`` lights the
    whole of its whole, and from that ``parts`` lights the concept again. One
    rung alone (``_concept_rung_presence``, as ``conceptualize`` runs it at a
    level) lights the next order and nothing above it."""
    import Spaces
    from types import SimpleNamespace
    from SentenceAttends import Attends, LookInputs
    from symbol_fixtures import only_stated, readable, weigh
    from test_cs_sparse_weights import _cs, _mint_row
    from test_item14_unit_delay import _keyed

    _keyed(monkeypatch)
    owner = _cs(nS=64, order=3)
    x = _mint_row(owner, 0, 9001)
    mid = _mint_row(owner, 1, 9101)
    top = _mint_row(owner, 2, 9201)
    readable(owner, x)
    weigh(owner, owner.add_concept_edge(mid, x), 1.)
    weigh(owner, owner.add_concept_edge(top, mid), 1.)
    only_stated(Spaces._concept_alloc_of(owner).layer(0), mid, top)
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))
    selected = torch.tensor([True, False])

    def project(name, field):
        inputs = LookInputs(None, None, None, field, None, None, None, None, None)
        result, _ = Attends._field_step(looks, name, selected, None, inputs, None)
        torch.testing.assert_close(result.current[1], field[1])
        return result.current

    seed = torch.zeros(2, owner.nVectors, 2)
    seed[:, x, 0] = .7
    risen = project('wholes', seed)
    assert risen[0, mid, 0] > .4 and risen[0, top, 0] > .4
    field = seed.transpose(0, 1)[:, :, None]
    start, end = owner.order_slice(1)
    rung = owner._concept_rung_presence(field, start, end, inventory_rows=torch.arange(owner.nVectors),
                                        target_order=1, previous=None)
    assert rung.shape[0] == end - start and rung[mid - start].amax() > .4
    seed.zero_()
    seed[:, top, 0] = .7
    fallen = project('parts', seed)
    assert fallen[0, mid, 0] > .4 and fallen[0, x, 0] > .4


def test_imagine_falls_through_every_order_and_fills_the_sensory_buffer(monkeypatch):
    """``imagine`` is the general top-down operation: from a concept two
    orders up, activity falls to the order-zero concept under it, and that
    concept's percept is what the attended buffer then holds. The unselected
    row keeps its field and its buffer."""
    import Spaces
    from types import SimpleNamespace
    from BasicPercepts import attended_capacity
    from SentenceAttends import Attends, AttendBuffer, LookInputs
    from basic_fixtures import feature
    from symbol_fixtures import only_stated, weigh
    from test_cs_sparse_weights import _cs, _mint_row
    from test_item14_unit_delay import _keyed

    _keyed(monkeypatch, on=False)
    owner = _cs(nS=64, order=3)
    x = _mint_row(owner, 0, 9001)
    mid = _mint_row(owner, 1, 9101)
    top = _mint_row(owner, 2, 9201)
    feature(owner, x, 'ps', 123, size=1.)
    percept, = [p for p, _ in owner.order_zero.entries(x) if p < len(owner.basic_percepts.index)]
    weigh(owner, owner.add_concept_edge(mid, x), 1.)
    weigh(owner, owner.add_concept_edge(top, mid), 1.)
    only_stated(Spaces._concept_alloc_of(owner).layer(0), mid, top)
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))
    selected = torch.tensor([True, False])
    seed = torch.zeros(2, owner.nVectors, 2)
    seed[:, top, 0] = .7
    inputs = LookInputs(None, None, None, seed, None, None, None, None, None)
    ids = torch.full((2, attended_capacity()), -1, dtype=torch.long)
    activity = torch.zeros(2, attended_capacity())
    buf = AttendBuffer(torch.tensor([17, 18]), ids, activity, None)
    result, seen = Attends._field_step(looks, 'imagine', selected, None, inputs, buf)
    assert result.current[0, mid, 0] > .4 and result.current[0, x, 0] > .4
    torch.testing.assert_close(result.current[1], seed[1])
    assert seen.unit.tolist() == [-1, 18]
    assert seen.activity[0, seen.percepts[0] == percept].sum() > 0
    torch.testing.assert_close(seen.percepts[1], ids[1])
    torch.testing.assert_close(seen.activity[1], activity[1])
