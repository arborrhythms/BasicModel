"""Compose-loop tree controls and motor output: ``enqueue`` puts the attended
unit in STM, ``apply``/``dequeue``/``remember`` act on the STM root, and ``act``
is a client of live symbols (:class:`CognitiveState`) whose learned
:class:`MotorCortex.MotorNetwork` paints brush strokes into the accumulating
:class:`Understanding.MotorCortex` buffer until sentence close."""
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
    """Supply each round's operator: ``look`` while a word is left, the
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

    def round_choice(key, can_look, **options):
        push = pushing(chooser, options, can_look)
        action = torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))
        open_rows = options['open_rows']
        if bool(open_rows.any()) and not bool(push.any() | can_look.any()) and left:
            name = left.pop(0)
            legal = options['tree_open'][:, names.index(name)]
            assert bool(legal[open_rows].all()), name
            action = torch.where(open_rows, push_action(chooser, options) + 1 + names.index(name), action)
        options['replay_action'] = action
        return choose_look(key, can_look, **options)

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


# The serial loop: one operator a round, with ``act`` a choice of the menu and
# each stroke the dense ``MotorNetwork``'s. The single pump has neither: there
# ``act`` is a continuous drive and the strokes are ``SparseMotor``'s.
SERIAL = {'singlePump': False, 'synchronousRounds': False, 'sparseGraph': False}


def read(tmp_path, monkeypatch, after, architecture=None):
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson, read
    # The taught cut: each word of the sentence is a unit of its own.
    cut = taught_cut()
    model = install(lesson(tmp_path, monkeypatch, 'look done enqueue act dequeue apply conceptualize visualize parts wholes cognize nothing everything imagine noun verb',
                           architecture), cut)
    try:
        # Each word is known before the sentence is read: a leaf holds its
        # word's percepts.
        from test_item17_places import nominate
        nominate(model, ('alpha', 'gamma', 'beta', 'alpha gamma beta'))
        trees = supplied(model, monkeypatch, after)
        # Reading order is taught, and this model is not: the reading is
        # shown, each word in its turn.
        from AttentionLesson import supplied_reading
        shown = [('alpha', 0), ('gamma', 0), ('beta', 0)]
        with torch.no_grad(), supplied_reading(model, [shown]):
            read(model, 'alpha gamma beta')
        return trees
    finally:
        model.End()


# The units 'alpha gamma beta' leaves in STM: its three words, each a unit
# of its own. A shown reading names the words and not the spaces between.
UNITS = 3


def leaves(tree):
    """The slots of row 0's leaves in the vine's order."""
    return [slot for slot in C.leaf_order(tree)[0].tolist() if slot >= 0]


def test_nothing_and_everything_darken_and_illuminate_field(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from SentenceAttends import Attends, LookInputs
    from test_cs_sparse_weights import _cs
    owner = _cs(nS=16, order=1)
    field = torch.full((2, owner.nVectors, 2), 0.4)
    inputs = LookInputs.of(None, None, None, field, None, None, None, None)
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
    trees = read(tmp_path, monkeypatch, ['dequeue'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    assert len(order) == UNITS
    assert leaves(after) == order[1:]
    assert int(C.root(after)[0]) == order[1]
    # Drop does not use the entry (Alec, 2026-12-08: "Drop will not use
    # it"): nothing is emitted to MotorCortex.
    assert filled(painted[-1]) == []
    length, _ = answers[-1]
    assert int(length[0]) == 0


def test_act_reads_live_symbols_without_popping_stm(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    from CognitiveState import CognitiveState

    seen_cog = []
    orig_act = Attends._act

    def wrapped_act(self, inputs, acting, painted_buf, *, pool_tail=None, encoded=None, cur_live=None):
        s = self._walk_state
        tail_active = pool_tail is not None and s.bind_slots > 0
        cog = inputs if isinstance(inputs, CognitiveState) else inputs.cognitive_state(
            s.held,
            tail_seats=pool_tail if tail_active else None,
            bind_slots=s.bind_slots if tail_active else 0,
        )
        seen_cog.append(cog.symbols.detach().clone())
        return orig_act(self, inputs, acting, painted_buf, pool_tail=pool_tail, encoded=encoded, cur_live=cur_live)

    monkeypatch.setattr(Attends, '_act', wrapped_act)
    trees = read(tmp_path, monkeypatch, ['act'], SERIAL)
    before, after = trees[-2], trees[-1]
    assert seen_cog and bool((seen_cog[0] > 0).any())
    assert filled(painted[-1])
    # Live-symbol act() paints MotorCortex and leaves STM intact.
    assert leaves(after) == leaves(before)
    assert int(C.root(after)[0]) == int(C.root(before)[0])
    length, capacity = answers[-1]
    assert int(length[0]) == 1 and capacity == painted[-1][0].shape[1]


def _way_back_halves(monkeypatch, calls, *, when):
    """Record each pass down the way back while ``when()`` holds: its
    descent (Salience.imagine) of the concepts asked and its finish
    (Salience.visualize) at the rows, as ``(owner, concepts, count, values,
    imagine's keywords, the way back read at that moment by
    Salience.reverse)``, the signed finish's own keywords checked here."""
    import Salience
    imagine, visualize, asked = Salience.imagine, Salience.visualize, []

    def imagined(owner, requests, **kwargs):
        down = imagine(owner, requests, **kwargs)
        if when() and len(requests) == 1:
            asked.append((kwargs, requests[0].detach(), down[0]))
        return down

    def visualized(owner, down, rows, **kwargs):
        values = visualize(owner, down, rows, **kwargs)
        if when() and asked and asked[-1][2] is down:
            imagined_kwargs, concepts, _ = asked.pop()
            assert kwargs == dict(signed=True, **({'present_only': True}
                                                  if imagined_kwargs.get('present_only') else {}))
            present = {k: v[0] for k, v in imagined_kwargs.items()}
            with torch.no_grad():
                way_back = Salience.reverse(owner, concepts, rows, charted=True, **present)
            calls.append((owner, concepts, len(rows), values.detach(), present, way_back))
        return values

    monkeypatch.setattr(Salience, 'imagine', imagined)
    monkeypatch.setattr(Salience, 'visualize', visualized)


def test_motor_network_maps_live_symbols_via_way_back_to_basic_percepts(tmp_path, monkeypatch):
    import Salience
    from MotorCortex import MotorNetwork
    from SentenceAttends import strongest

    orig_proj, calls = MotorNetwork.project_concepts, []
    last_concepts = []

    def projected(self, cognitive_state, **kwargs):
        # The stroke's concepts come first; what follows them is passed on.
        motor_concepts, *rest = orig_proj(self, cognitive_state, **kwargs)
        last_concepts.append(motor_concepts.detach().clone())
        return (motor_concepts, *rest)

    monkeypatch.setattr(MotorNetwork, 'project_concepts', projected)
    # The stroke goes down the way back in two halves, the descent
    # (Salience.imagine) and the finish at the rows (Salience.visualize),
    # since 5b1d7dce73.
    _way_back_halves(monkeypatch, calls, when=lambda: bool(last_concepts))
    read(tmp_path, monkeypatch, ['act'], SERIAL)
    assert last_concepts and calls
    _owner, concepts, count, values, kwargs, way_back = calls[-1]
    assert kwargs == {'present_only': True}
    assert values.shape[0] == count and bool((concepts > 0).any())
    # Together they are the model's way back from the stroke's concepts.
    torch.testing.assert_close(values, way_back)
    ids, _ = strongest(range(count), values[:, 0].amax(-1)[:, None])
    assert filled(painted[-1]) == [tuple(ids[0].tolist())]


def test_two_acts_accumulate_two_brush_strokes_leaving_stm(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['act', 'act'], SERIAL)
    before, after = trees[-3], trees[-1]
    assert leaves(after) == leaves(before)
    assert len(filled(painted[-1])) == 2
    length, capacity = answers[-1]
    assert int(length[0]) == 2 and capacity == painted[-1][0].shape[1]


def test_multiple_acts_accumulate_across_rounds_even_after_stm_emptied(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['dequeue'] * UNITS + ['act', 'act'], SERIAL)
    assert leaves(trees[-1]) == []
    assert len(filled(painted[-1])) == 2
    length, _ = answers[-1]
    assert int(length[0]) == 2


def test_act_is_offered_on_empty_stm_while_motor_cortex_has_room(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['dequeue'] * UNITS + ['act'], SERIAL)
    assert leaves(trees[-1]) == []
    assert len(filled(painted[-1])) == 1


def test_act_is_not_offered_when_motor_cortex_canvas_is_full(tmp_path, monkeypatch):
    # Canvas width matches STMChunks.nodes(entries) = 16; the 17th act has no room.
    with pytest.raises(AssertionError, match='act'):
        read(tmp_path, monkeypatch, ['act'] * 17, SERIAL)


def test_dequeue_is_not_offered_on_an_empty_tree(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match='dequeue'):
        read(tmp_path, monkeypatch, ['dequeue'] * (UNITS + 1))


def test_apply_presents_the_oldest_entry_and_removes_it(tmp_path, monkeypatch):
    from SentenceAttends import Attends
    step, presented = Attends._field_step, []

    def recorded(self, name, selected, stm, inputs, buffer, **options):
        if name == 'apply' and bool(selected.any()):
            presented.append(int(C.root(stm)[0]))
            result = step(self, name, selected, stm, inputs, buffer, **options)
            presented.append(not torch.equal(result[0].current[0], inputs.current[0]))
            return result
        return step(self, name, selected, stm, inputs, buffer, **options)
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
    assert leaves(trees[-1]) == leaves(trees[-2]) and len(leaves(trees[-1])) == UNITS
    for field in (C.PERCEPTS, C.ROOTS, C.DEPTH):
        assert torch.equal(trees[-1][field], trees[-2][field])
    rows, activity = attended(buffers[-1])
    # The sensory field holds what the way back lit, and no unit to enqueue.
    assert any(row >= 0 for row in rows) and float(activity.sum()) > 0
    assert int(buffers[-1].unit[0]) == -1
    assert filled(painted[-1]) == []


def test_visualize_is_the_way_back_from_the_root_to_the_percepts_it_holds(tmp_path, monkeypatch):
    import Salience
    from SentenceAttends import Attends, strongest
    viz, calls, inside = Attends._visualize_entry, [], []

    def visualizing(self, readings):
        inside.append(filled((readings[0],)))
        try:
            return viz(self, readings)
        finally:
            inside.append(None)
    _way_back_halves(monkeypatch, calls, when=lambda: bool(inside) and inside[-1] is not None)
    monkeypatch.setattr(Attends, '_visualize_entry', visualizing)
    trees = read(tmp_path, monkeypatch, ['visualize'])
    before = trees[-2]
    # What is visualized is the root, the oldest entry, with what is under it.
    assert inside[0] == [of(before, leaves(before)[0])]
    (_owner, concepts, count, values, kwargs, way_back), = calls
    # A kept entry is a complete observation, with no column of the live
    # sentence on its unit delay.
    assert kwargs == {'present_only': True}
    assert values.shape[0] == count and bool((concepts > 0).any())
    # The two halves are the model's way back from the entry's concepts.
    torch.testing.assert_close(values, way_back)
    # One field: each basic percept the entry holds at the most any of its
    # leaves gave it, and the strongest of them attended. A percept outside
    # the entry is none of its operands, whatever the way back gives it.
    held = torch.zeros(count, dtype=torch.bool)
    held[[row for column in inside[0] for row in column if row >= 0]] = True
    assert bool(held.any()) and not bool(held.all())
    presence = values[:, 0].amax(-1).clamp(0., 1.).masked_fill(~held, 0.)
    ids, strength = strongest(range(count), presence[:, None])
    rows, activity = attended(buffers[-1])
    assert rows == ids[0].tolist()
    torch.testing.assert_close(activity, strength[0].to(activity))


def test_dequeue_advances_which_entry_is_visualized(tmp_path, monkeypatch):
    # Both entries belong to one sentence. An untrained model chooses its own
    # reading order, so another model's first entry may be this one's second.
    trees = read(tmp_path, monkeypatch, ['visualize', 'dequeue', 'visualize'])
    # ``trees[i]`` and ``buffers[i]`` are what round i's choice read; the
    # last four rounds chose visualize, dequeue, visualize and done.
    before, held, advanced, after = trees[-4:]
    order = leaves(before)
    assert leaves(held) == order and leaves(advanced) == leaves(after) == order[1:]
    assert [int(C.root(tree)[0]) for tree in (before, advanced)] == order[:2]
    for tree, buffer in ((before, buffers[-3]), (advanced, buffers[-1])):
        rows, _ = attended(buffer)
        entry = {row for row in of(tree, int(C.root(tree)[0])) if row >= 0}
        assert entry and {row for row in rows if row >= 0} == entry


def test_the_loop_holds_no_retain_drop_push_think_or_next(tmp_path, monkeypatch):
    from Language import LanguageSpace
    assert LanguageSpace.TREE_OPERATORS == (
        'act', 'dequeue', 'apply', 'conceptualize', 'visualize',
        'parts', 'wholes', 'cognize', 'extend', 'intend',
        'intersection', 'union', 'nothing', 'everything', 'remember',
        'imagine', 'noun', 'verb',
    )
    assert LanguageSpace.ENQUEUE_OPERATOR == 'enqueue'
    from test_item18_expect import lesson
    for gone in ('retain', 'drop', 'push', 'think', 'next'):
        with pytest.raises(ValueError, match='rulesAvailable'):
            lesson(tmp_path, monkeypatch, f'look done {gone}').End()


def test_full_grammar_returns_the_motor_emission_after_another_read(tmp_path, monkeypatch, eager_reading):
    import FieldReverse
    from Output import single_output
    from What import What
    from test_item17_places import nominate
    from test_item18_expect import lesson
    from taught_cut import install, taught_cut

    model = install(lesson(tmp_path, monkeypatch, '* done enqueue act', SERIAL), taught_cut())
    try:
        assert not model.languageSpace.answers_once()
        nominate(model, ('alpha',))
        supplied(model, monkeypatch, ['act'])
        with torch.no_grad():
            heard = model.understand(model.inputSpace.prepInput(['alpha']))
            question = What.inference(0)
            answer = model.resolveAnswer(heard, question)
            assert filled(painted[-1])
            # Percepts of equal strength are spelled by a draw. The act is
            # what is kept, so the second realization is given the first's.
            draws, held = [], heard.motor_cortex.motor_activity.clone()
            drawn = FieldReverse.drawn

            def first_draw(score, *, noise=None):
                draws.append(torch.rand_like(score) if noise is None else noise)
                return drawn(score, noise=draws[-1])
            with monkeypatch.context() as patch:
                patch.setattr(FieldReverse, 'drawn', first_draw)
                expected = single_output(model, answer, heard.motor_cortex)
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
            assert torch.equal(heard.motor_cortex.motor_activity, held)
            same_draw = iter(draws)
            monkeypatch.setattr(FieldReverse, 'drawn',
                                lambda score, *, noise=None: drawn(score, noise=next(same_draw)))
            actual = model.reverseOutput(heard, answer)
            assert next(same_draw, None) is None
            assert actual.texts == expected.texts
            torch.testing.assert_close(actual.actual, expected.actual)
    finally:
        model.End()


def test_motor_cortex_retains_each_streams_emitted_percepts_and_gradients():
    from SentenceField import select_fields
    from Understanding import MotorCortex
    def field(activity):
        rows, batch, width = activity.shape
        where = torch.zeros(batch, width, 2, dtype=torch.long)
        return MotorCortex(torch.arange(1), torch.zeros(1, batch, width, 2),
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


@pytest.mark.parametrize("rules", ["look enqueue done", "* -act done enqueue"])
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
    assert torch.equal(C.positions(before), C.positions(after))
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
        inputs = LookInputs.of(None, None, None, field, None, None, None, None)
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
    inputs = LookInputs.of(None, None, None, current, None, None, None, None)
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
    inputs = LookInputs.of(None, None, None, initial, None, None, None, None)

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
    assert pump(inputs.with_cognitive(inputs.state.with_symbols(primed))).current[0, delayed, 0] > 0


def test_apply_presents_a_named_root_with_its_two_evidence_lanes():
    from types import SimpleNamespace
    from SentenceAttends import Attends, LookInputs
    from test_cs_sparse_weights import _cs, _mint_row
    owner = _cs(nS=64, order=2)
    row = _mint_row(owner, 0, 9101)
    field = torch.zeros(1, owner.nVectors, 2)
    opened = LookInputs.of(None, None, None, field, None, None, None, None)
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
    model = install(lesson(tmp_path, monkeypatch, 'look done enqueue act dequeue apply visualize', SERIAL),
                    taught_cut())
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
    """The rows of the known words and their one-hot symbol activations."""
    owner = looks._walk_state.owner
    rows = sorted({row for cid in owner.interpret.lexical_identities()
                   if (row := owner._concept_row_of(cid)) is not None and owner.word_surface_for_row(row)})
    return rows


def cognitive_with_row(looks, row, *, strength=1.0, requires_grad=False):
    from CognitiveState import CognitiveState

    owner = looks._walk_state.owner
    V = int(owner.nVectors)
    opened = torch.zeros(1, V, 2)
    if requires_grad:
        opened = opened.detach().clone()
        mask = torch.zeros(1, V, 2)
        mask[0, row, 0] = strength
        base = torch.zeros(1, V, 2, requires_grad=True)
        symbols = base + mask
        return CognitiveState(symbols=symbols, primed=symbols, observed=symbols, previous=None, opened=opened), base
    opened[0, row, 0] = strength
    return CognitiveState.from_open(opened), None


def unpainted(tree):
    return (*C.held_percepts(tree, torch.zeros_like(C.held(tree))), torch.zeros_like(tree[C.DEPTH]))


def test_direct_act_maps_live_cognitive_symbols_via_motor_network(tmp_path, monkeypatch):
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        gate = torch.tensor([True])
        rows = vocabulary(looks)
        assert len(rows) == 3          # the three nominated words
        assert looks._walk_state.motor_network is model.outputSpace.motor_network
        cog, _ = cognitive_with_row(looks, rows[1])
        # A live word competes with the network's own proposals. Check
        # the winning concept and the entire rendered stroke, including
        # the lower-ranked percepts contributed by those proposals.
        import Salience
        from SentenceAttends import strongest
        owner = looks._walk_state.owner
        calls = []
        with model.outputSpace.motor_network.register_forward_hook(lambda net, args, out: calls.append(out)):
            painted_out = looks._act(cog, gate, unpainted(tree), encoded=model.shared_encoding(cog))
        (out,) = calls
        concepts, where = out[:2]
        pressure = out[2] if len(out) > 2 else 1.0
        assert concepts[0, :, 0, 0].argmax().item() == rows[1]
        basic = range(len(owner.basic_percepts.index))
        lit = Salience.reverse(owner, concepts.transpose(0, 1), basic, charted=True, present_only=True)
        ids, strength = strongest(basic, lit.amax(2))
        assert filled(painted_out) == [tuple(ids[0].tolist())]
        assert torch.equal(painted_out[1][:, 0], strength * (pressure.to(strength) if torch.is_tensor(pressure) else pressure))
        assert torch.equal(painted_out[2][:, 0], where)
        assert int(painted_out[3][0]) == 1
    finally:
        model.End()


def test_direct_act_accumulates_sequential_strokes_and_keeps_gradients(tmp_path, monkeypatch):
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        gate = torch.tensor([True])
        rows = vocabulary(looks)
        assert model.outputSpace.motor_network is not None
        cog, sym_leaf = cognitive_with_row(looks, rows[0], requires_grad=True)
        canvas = unpainted(tree)
        capacity = canvas[0].shape[1]
        encoded = model.shared_encoding(cog)
        canvas = looks._act(cog, gate, canvas, encoded=encoded)
        canvas = looks._act(cog, gate, canvas, encoded=encoded)
        assert int(canvas[3][0]) == 2 and canvas[0].shape[1] == capacity
        assert len(filled(canvas)) == 2
        canvas[1].sum().backward()
        assert sym_leaf.grad is not None and bool(sym_leaf.grad.ne(0).any())
        # The motor network's first stage learns: through the optimizer
        # (its ``pi.raw`` gradient) or, once ``getOptimizer`` has started
        # the inverse session (``read`` reads through one), locally, by
        # the output error its inverse receipt takes. A local learner takes
        # its error only in training; the words were read in eval.
        from chooser_fixtures import learned_credit
        from test_motor_cortex import _stage_learns
        motor = model.outputSpace.motor_network
        model.train()
        cost = looks._act(cog, gate, unpainted(tree), encoded=model.shared_encoding(cog))[1].sum()
        credit = learned_credit(motor, cost)
        cost.backward()
        assert _stage_learns(credit, 'stages.0', motor.stages[0])
    finally:
        model.End()


def test_direct_act_respects_inactive_stream_mask(tmp_path, monkeypatch):
    model, looks, tree = acting(tmp_path, monkeypatch)
    try:
        rows = vocabulary(looks)
        cog, _ = cognitive_with_row(looks, rows[0])
        canvas = looks._act(cog, torch.tensor([False]), unpainted(tree), encoded=model.shared_encoding(cog))
        assert filled(canvas) == []
        assert int(canvas[3][0]) == 0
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
        inputs = LookInputs.of(None, None, None, field, None, None, None, None)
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
    inputs = LookInputs.of(None, None, None, seed, None, None, None, None)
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
