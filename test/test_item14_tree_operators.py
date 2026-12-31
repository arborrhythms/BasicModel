"""Compose-loop tree controls and motor output: ``enqueue`` puts the attended
unit in STM, ``apply``/``dequeue``/``remember`` act on the STM root, and ``act``
says the leaf the tree holds (``GraphPump.act``, at the tree's native
addresses: ``MotorCortex.MotorNetwork.junctions``), each stroke accumulated
in the :class:`Understanding.MotorCortex` buffer until sentence close."""
import pytest
import torch

from Memory import STMChunks as C


#: What each path's output was painted from, as its looks ended.
painted = []
#: The look's buffer as each round's choice read it.
buffers = []
#: Each path's answer as its cost reads it: the columns painted, of how many.
answers = []
#: The tree as each round's choice read it, kept where a reading is refused.
held = []


def supplied(model, monkeypatch, after):
    """Supply each round's operator: ``look`` while a word is left, the
    ``enqueue`` of each unit at the round after it, then the tree operators
    named in ``after`` one a round (a name ending in ``*``: round after round
    while it is offered; a function of the round's tree: the operator it
    names, round after round until it names none), then ``done``. Returns
    the tree as each round's choice read it."""
    from Attention import ComposeRounds
    from SentenceAttends import Attends
    from reading_fixtures import push_action, pushing
    chooser = model._stm_reducer()
    choose_look, choose_round = chooser.choose_look, Attends._choose_round
    choose_op = ComposeRounds.choose
    left, trees = list(after), []
    painted.clear()
    buffers.clear()
    answers.clear()
    held.clear()
    names = model.attention.control.TREE_OPERATORS
    has_push_col = bool(chooser._push_menu_column.numel())

    def round_op(self, chooser_, key, can_look, **options):
        push = pushing(chooser_, options, can_look)
        open_rows = options['open_rows']
        resting = bool(open_rows.any()) and not bool(push.any() | can_look.any())
        if not resting and not has_push_col and options.get('tree_open') is not None:
            # Implicit enqueue advances intake automatically while words remain;
            # keep tree operators idle until the test's post-intake script runs.
            options['tree_open'] = torch.zeros_like(options['tree_open'])
        return choose_op(self, chooser_, key, can_look, **options)

    def round_choice(key, can_look, **options):
        push = pushing(chooser, options, can_look)
        tree_base = push_action(chooser, options) + (1 if has_push_col else 0)
        action = torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))
        open_rows = options['open_rows']
        def offered(name):
            return bool(options['tree_open'][:, names.index(name)][open_rows].all())
        resting = bool(open_rows.any()) and not bool(push.any() | can_look.any())
        name = None
        while resting and left and name is None:
            step = left[0]
            if callable(step):
                name = step(held[-1])
            elif step.endswith('*'):
                name = step[:-1] if offered(step[:-1]) else None
            else:
                name = step
            if name is None or name == step:
                left.pop(0)
        if name is not None:
            legal = options['tree_open'][:, names.index(name)]
            assert bool(legal[open_rows].all()), name
            action = torch.where(open_rows, tree_base + names.index(name), action)
        options['replay_action'] = action
        return choose_look(key, can_look, **options)

    def recorded(self, state, rounds, inputs, held_stack, *args, **kwargs):
        trees.append(held_stack)
        held.append(held_stack)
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
    monkeypatch.setattr(ComposeRounds, 'choose', round_op)
    monkeypatch.setattr(chooser, 'choose_look', round_choice)
    monkeypatch.setattr(Attends, '_choose_round', recorded)
    monkeypatch.setattr(Attends, 'end', ended)
    return trees


def speaking(model, monkeypatch):
    """Supply a motor destination for the current internal point."""
    with torch.no_grad():
        model.outputSpace.motor_network.temporal_selection[:, 0].fill_(4.)
    if model.attention.network.cortex is not None:
        heads = model.attention.network.downward
        read = heads.read
        def addressed(hidden, current, basis, **kw):
            previous = kw['previous'].view(len(hidden), heads.heads, -1)
            ideas, orders = previous.split((heads.dim, 1), -1)
            points = ideas * 2. - 1.
            from MotorCortex import address
            where = address(model._concept_owner(), points)
            reg = model.where_registry
            at = reg.decode(where) - reg.slices['text'][0]
            where.copy_(reg.encode('motor', at.clamp(0, reg.slices['motor'][1]-reg.slices['motor'][0]-1)))
            with monkeypatch.context() as command:
                command.setattr(heads, 'emit', lambda x: (points, orders.squeeze(-1) * max(1, heads.orders-1)))
                return read(hidden, current, basis, **kw)
        monkeypatch.setattr(heads, 'read', addressed)
        return read


def read(tmp_path, monkeypatch, after, architecture=None, *, speak=False, own_rows=False, forms=None):
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson, read
    # The taught cut: each word of the sentence is a unit of its own.
    cut = taught_cut()
    model = install(lesson(tmp_path, monkeypatch, 'look done act dequeue apply conceptualize visualize parts wholes cognize nothing everything imagine noun verb',
                           architecture), cut)
    try:
        # Each word is known before the sentence is read: a leaf holds its
        # word's percepts.
        from test_item17_places import nominate
        nominate(model, ('alpha', 'gamma', 'beta', 'alpha gamma beta'))
        if own_rows:
            # The way back of each entry reaches the percept that brought it:
            # the model begins that weight at random, and at or under zero
            # the entry's own row stays dark.
            from symbol_fixtures import brought_at_one
            brought_at_one(model._concept_owner())
        trees = supplied(model, monkeypatch, after(model) if callable(after) else after)
        if speak:
            speaking(model, monkeypatch)
        else:
            # The operators are read apart from speech: the motor's own lane
            # is held at indifference, where it says nothing.
            from reading_fixtures import say_nothing
            say_nothing(model)
        with torch.no_grad():
            read(model, 'alpha gamma beta')
            if forms is not None:
                from FieldReverse import spelling
                owner = model._concept_owner()
                from MotorCortex import vocabulary
                bank = vocabulary(owner, owner.similarity_codebook.W)
                for row in range(len(bank)):
                    raw = spelling(owner.basic_percepts, row)
                    if raw is not None:
                        forms[bytes(raw)] = bank[[row]]
        return trees
    finally:
        model.End()


# The units of 'alpha gamma beta': its three words and the two spaces between
# them. The pump takes an extent a round; which extents is the graph's draw,
# a word whole or letter by letter (an untaught model is shown no reading),
# so no fewer than one a unit.
UNITS = 5


#: The rounds before the first leaf is taken: the first whole rises alone
#: (``intake_ready`` of ``Attention.step``, 1faa01bbf2), and no unit is taken.
RISING = 1


def kept(trees, rounds):
    """How many leaves STM holds once the reading is taken, ``rounds`` the
    supplied rounds that follow it: one for each round before them but the
    rising one, a full STM keeping its newest."""
    took = len(trees) - rounds - RISING
    assert took >= UNITS
    return min(took, trees[0][C.ROOTS].shape[1])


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
    """The whole points at occupied motor locations, in issue order."""
    return [value for value, gain in zip(readings[0][0], readings[1][0]) if gain.any()]


def of(tree, slot):
    return tuple(tree[C.PERCEPTS][0, slot].tolist())


def test_done_without_act_leaves_motor_output_empty(tmp_path, monkeypatch):
    read(tmp_path, monkeypatch, [])
    assert filled(painted[-1]) == []
    # An answer of nothing: its length is zero of the painted columns.
    length, capacity = answers[-1]
    assert int(length[0]) == 0 and capacity == painted[-1][0].shape[1] > 0


def test_activate_preserves_syntax_and_does_not_emit(tmp_path, monkeypatch):
    trees = read(tmp_path, monkeypatch, ['activate'])
    before, after = trees[-2], trees[-1]
    order = leaves(before)
    # The paired ring moves independently of the grammar frontier.
    assert len(order) == kept(trees, 2)
    assert leaves(after) == order
    assert int(C.root(after)[0]) == order[0]
    assert torch.equal(after[C.RECENCY], before[C.RECENCY])
    # Activation does not emit to MotorCortex.
    assert filled(painted[-1]) == []
    length, _ = answers[-1]
    assert int(length[0]) == 0


def test_act_says_each_leaf_the_tree_takes_and_leaves_stm(tmp_path, monkeypatch):
    forms = {}
    trees = read(tmp_path, monkeypatch, [], speak=True, forms=forms)
    # Every round but the rising one and the last takes one leaf, and no
    # stroke pops one: the tree grows by a leaf a round until it is full.
    entries = trees[0][C.ROOTS].shape[1]
    assert [len(leaves(tree)) for tree in trees] == [min(max(0, turn - RISING), entries) for turn in range(len(trees))]
    taken = [tuple(row for row in of(tree, leaves(tree)[-1]) if row >= 0) for tree in trees[1 + RISING:]]
    assert len(taken) >= UNITS and all(taken)
    # The round that reads a leaf on the tree says it, as the next is taken:
    # one stroke a round, each the leaf's own percepts, kept in their order.
    # The last leaf is read by the round that chooses done, and the Summit's
    # pressure is no column of that choice: done withholds the next request
    # and not the stroke being made.
    assert [int(buffer.painted[3][0]) for buffer in buffers] == [
        max(0, turn - 1 - RISING) for turn in range(len(trees))]
    from MotorCortex import motor_root
    expected = []
    for tree in trees[1 + RISING:]:
        slot = C.at(tree)
        start, end = C.gather(tree[C.REGION], slot)[0].tolist()
        word = b'alpha gamma beta'[start:end]
        # Include native separators alongside named forms in the motor inventory.
        expected.append(forms.get(word, motor_root(tree, slot)))
    expected = torch.cat(expected)
    torch.testing.assert_close(torch.stack(filled(painted[-1])), expected, rtol=0, atol=0)
    length, capacity = answers[-1]
    assert int(length[0]) == len(taken) and capacity == painted[-1][0].shape[1]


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


def test_act_is_offered_on_empty_stm_while_motor_cortex_has_room(tmp_path, monkeypatch):
    # ``act`` is offered by the canvas's room alone (``supplied`` checks the
    # offer). The pump's motor says the leaf the tree holds, and an emptied
    # tree holds none: the act is taken and nothing is painted. The Summit's
    # stroke stands beside the grammar's choice and takes no round of it.
    trees = read(tmp_path, monkeypatch, ['apply*', 'act'])
    assert leaves(trees[-1]) == []
    assert max(len(leaves(tree)) for tree in trees) >= UNITS
    assert int(buffers[-1].painted[3][0]) < buffers[-1].painted[0].shape[1]
    assert filled(painted[-1]) == []
    length, _ = answers[-1]
    assert int(length[0]) == 0


def test_act_is_not_offered_when_motor_cortex_canvas_is_full(tmp_path, monkeypatch):
    # Each round's stroke takes a column of its own; with every column
    # painted the next act has no room. The legacy reader's act is a round of
    # the grammar; the Summit's stroke moves on only with a new source, so
    # repeating one leaf never fills its canvas (``MotorNetwork.junctions``).
    with pytest.raises(AssertionError, match='act'):
        read(tmp_path, monkeypatch, ['act'] * 17, {'fourCortices': 'false'}, speak=True)
    count, columns = buffers[-1].painted[3], buffers[-1].painted[0].shape[1]
    assert int(count[0]) == columns == 16
    counts = [int(buffer.painted[3][0]) for buffer in buffers]
    first_paint = counts.index(1)
    assert counts[:first_paint] == [0] * first_paint
    assert counts[first_paint:] == list(range(1, columns + 1))


def test_activate_can_use_cached_history_after_parser_empties(tmp_path, monkeypatch):
    # The grammar has consumed its operands. The eight-round history
    # still contains the last occurrence and can refresh it.
    trees = read(tmp_path, monkeypatch, ['apply*', 'activate'])
    assert not leaves(trees[-1])
    counts = [len(leaves(tree)) for tree in trees]
    counts = counts[:counts.index(0, counts.index(max(counts))) + 1]
    emptied = counts[len(counts) - 1 - counts[::-1].index(max(counts)):]
    assert emptied == list(range(max(counts), -1, -1)) and max(counts) >= UNITS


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
    words = set()

    def a_known_word_at_the_root(model):
        # The entry visualized is a known word's: the way back starts from an
        # entry's concepts, and a letter the draw took alone brought none.
        from Spaces import _concept_alloc_of
        words.update(int(percept) for percept in _concept_alloc_of(model._concept_owner()).brought)
        return [lambda tree: None if leaves(tree) and of(tree, leaves(tree)[0])[0] in words else 'apply', 'visualize']
    trees = read(tmp_path, monkeypatch, a_known_word_at_the_root, own_rows=True)
    # The entry stays where it was: visualizing does not consume the thought.
    assert leaves(trees[-1]) == leaves(trees[-2]) and leaves(trees[-1])
    assert of(trees[-1], leaves(trees[-1])[0])[0] in words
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
        inside.append([tuple(column.tolist()) for column in readings[0][0] if (column >= 0).any()])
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


def read_known_roots(tmp_path, monkeypatch, after):
    # A singleton letter need not have a brought concept. A downstream
    # operation that requires a lit buffer needs a nominated word here.
    def words(model):
        from reading_fixtures import SourceOrder
        monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
        return after
    return read(tmp_path, monkeypatch, words, own_rows=True)


def test_dequeue_advances_which_entry_is_visualized(tmp_path, monkeypatch):
    trees = read_known_roots(tmp_path, monkeypatch, ['visualize', 'apply', 'visualize'])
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
    from Language import OperatorControl
    assert OperatorControl.TREE_OPERATORS == (
        'act', 'activate', 'apply', 'conceptualize', 'visualize',
        'parts', 'wholes', 'cognize', 'extend', 'intend',
        'intersection', 'union', 'nothing', 'everything', 'store',
        'imagine', 'noun', 'verb', 'remember', 'forget', 'recall',
    )
    assert OperatorControl.ENQUEUE_OPERATOR == 'enqueue'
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

    model = install(lesson(tmp_path, monkeypatch, '* done act'), taught_cut())
    try:
        assert not model.attention.control.answers_once()
        nominate(model, ('alpha',))
        supplied(model, monkeypatch, ['act'])
        original_read = speaking(model, monkeypatch)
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
            # The supplied actions are exhausted and the drive is at rest.
            # This row never acts.
            with torch.no_grad():
                model.outputSpace.motor_network.temporal_selection.zero_()
            monkeypatch.setattr(model.attention.network.downward, 'read', original_read)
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


@pytest.mark.parametrize("rules", ["look done", "* -act done"])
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
            assert not model.attention.control.runs('act')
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
    reader = read_known_roots if operation == 'conceptualize' else read
    trees = reader(tmp_path, monkeypatch, ['visualize', operation])
    if operation == 'conceptualize':
        assert (buffers[-2].percepts >= 0).any()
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
