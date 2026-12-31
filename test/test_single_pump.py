"""One matched traversal per Attention choice."""
import pytest
import torch
from HostReads import HostReads, accelerator_rules


def test_silent_junction_cannot_advance_or_replay_a_stroke():
    from GraphPump import output
    from Proprioception import MotorJunctions
    def write(canvas, *args):
        return output(canvas, MotorJunctions(args[0].float(), *args[1:]), 4)
    ids = torch.zeros(2, 3, 1)
    places = torch.tensor([[1., 0.], [0., 1.], [1., 1.]]).expand(2, -1, -1)
    canvas = ids, torch.zeros_like(ids).float(), places, torch.zeros(2, dtype=torch.long)
    at = torch.tensor([[1., 0.], [1., 0.]])
    power = torch.tensor([[0.4], [0.7]], requires_grad=True)
    permit = torch.tensor([1., 0.], requires_grad=True)
    with accelerator_rules(), HostReads() as census:
        first, feedback = write(canvas, torch.tensor([[1], [2]]), power, at, permit)
        paused, quiet = write(first, torch.tensor([[2], [1]]), power, at.flip(1), permit * 0)
        repeated, _ = write(paused, torch.tensor([[1], [2]]), power, at, permit)
        final, _ = write(repeated, torch.tensor([[2], [1]]), power, at.flip(1), permit)
    census.assert_boundary()
    assert first[3].tolist() == [1, 0] and final[3].tolist() == [2, 0]
    assert final[0][0, :, 0].tolist() == [1, 2, 0]
    assert torch.equal(feedback[0], torch.tensor([1., 0., 1., .4])) and not feedback[1].any()
    assert not quiet.any()
    for a,b in zip(first,paused,strict=True):
        assert torch.equal(a,b)
    first[1].sum().backward()
    assert power.grad[1] == 0 and permit.grad[1] != 0


def test_encounter_keeps_raw_sources_and_delayed_modality():
    from GraphPump import gate
    from dataclasses import make_dataclass
    Field = make_dataclass('Field', ['values'])
    evidence = torch.tensor([[[[0.,1.]]], [[[1.,0.]]]])
    raw = Field(evidence)
    mixed = gate(raw, torch.tensor([[[1.,0.]], [[0.,0.]]]), .5)
    assert mixed is not raw and torch.equal(mixed.values, evidence * .5)
    assert torch.equal(gate(raw, torch.ones(2,1,2), 1.).values, evidence)
    assert raw.values.sum() == 2


def test_live_walk_commits_motor_output_after_one_sensory_descent(tmp_path, monkeypatch):
    import Attention
    import Salience
    import SentenceAttends
    import GraphPump
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate

    model = lesson(tmp_path, monkeypatch, 'look imagine act done')
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        # A single pump can read a window larger than the legacy look projection.
        monkeypatch.setattr(model.shared_encoding, 'percept_seats', 0)
        events = []
        choose = Attention.stage_choices
        def forced(scores, legal, idle, available, opened, push_open,
                   looks, pushes, trees, reverses, act, temperature, *options, **named):
            tick = events.count('choose')
            events.append('choose')
            f = torch.full_like(scores, -8.)
            # The first round has only idle while the whole rises (1faa01bbf2).
            if tick <= 1:
                f[:, pushes] = 8.
            elif tick == 2:
                f[:, 0] = 80.
                f[:, trees + model.attention.control.TREE_OPERATORS.index('imagine')] = 8.
                f[:, act] = 8.
            else:
                f[:, 1] = 8.
            return choose(f, legal, torch.zeros_like(idle), available, opened, push_open,
                          looks, pushes, trees, reverses, act, 0., *options, **named)
        monkeypatch.setattr(Attention, 'stage_choices', forced)
        # Supply a single motor-addressed head for the forced action.
        heads = model.attention.network.downward
        emit = heads.emit
        from MotorCortex import vocabulary
        from FieldReverse import spelling
        owner = model._concept_owner()
        row = next(r for r in owner._concept_allocator.brought if bytes(spelling(owner.basic_percepts, r)) == b'alpha')
        point = vocabulary(owner, owner.similarity_codebook.W)[[row]].clone()
        from MotorCortex import stamp
        point = stamp(owner, point, model.where_registry.encode('motor', torch.tensor([0])))
        def command(hidden):
            if events.count('choose') == 2:
                return point[:, None], point.new_zeros(1, 1)
            return emit(hidden)
        monkeypatch.setattr(heads, 'emit', command)
        def wrap(module, name, event):
            original = getattr(module, name)
            def observe(*args, **kwargs):
                if event == 'down':
                    # One traversal with isolated world and motor readings.
                    assert len(args[1]) == 1 and args[1][0].size(2) == 2
                events.append(event)
                return original(*args, **kwargs)
            monkeypatch.setattr(module, name, observe)
        def forbidden(*a, **kw):
            raise AssertionError('separate look or lexical arrival')
        import ModelAttention
        from LookForecast import OccurrenceCredit
        from Memory import STMChunks
        for name in ('_read_round', '_step_round', '_enqueue'):
            monkeypatch.setattr(SentenceAttends.Attends, name, forbidden)
        monkeypatch.setattr(Attention, 'select_occurrence', forbidden)
        monkeypatch.setattr(OccurrenceCredit, 'forecast', forbidden)
        monkeypatch.setattr(ModelAttention, 'forecast_percept', forbidden)
        monkeypatch.setattr(model, '_attention_sentence_payload', forbidden)
        monkeypatch.setattr(type(model.inputSpace.look_network), 'look_intension', forbidden)
        monkeypatch.setattr(SentenceAttends, 'word_activity', forbidden)
        import Legacy
        monkeypatch.setattr(Legacy, 'motor_propose', forbidden)
        monkeypatch.setattr(model.outputSpace.motor_network, 'express', forbidden)
        with torch.no_grad():
            model.outputSpace.motor_network.temporal_selection[:, 0].fill_(.01)
        committed, feedback, received = [], [], []
        register = GraphPump.register
        def registered(reader, rounds, state, inputs, buffer, outgoing, *args, **kwargs):
            from Proprioception import width
            start = width(rounds.history.logits.size(-1))
            feedback.append((start, outgoing.feedback.detach().clone()))
            return register(reader, rounds, state, inputs, buffer, outgoing, *args, **kwargs)
        monkeypatch.setattr(GraphPump, 'register', registered)
        publish = GraphPump.enqueue
        def check(reader, ascent, peak, pushing, grammar, callback):
            result, written = publish(reader, ascent, peak, pushing, grammar, callback)
            if not committed:
                assert not written.any()
            elif len(committed) == 1:
                assert written.all()
                tree = result[2][0]
                slot = STMChunks.at(tree)
                assert torch.equal(tree[STMChunks.ROWS][0, slot[0]], peak.row[0])
                assert torch.equal(tree[STMChunks.TRUTH][0, slot[0]], peak.evidence[0])
            committed.append(written)
            return result, written
        monkeypatch.setattr(GraphPump, 'enqueue', check)
        # Count only typed pump traversals, excluding sentence staging.
        from GraphPump import Ascent, Descent
        path = []
        ascending = []
        def trace(space, method, kind, label):
            original = getattr(space, method)
            def call(x, *args, **kw):
                if isinstance(x, kind):
                    path.append(label)
                    if label == 'M':
                        received.append(x.proprio.detach().clone())
                    if label == 'PS':
                        result = original(x, *args, **kw)
                        ascending.append((result.percepts.values.clone(), None))
                        return result
                    if label == 'CS':
                        sensory, _ = ascending[-1]
                        assert torch.equal(sensory, x.percepts.values)
                        ids, strength = x.motor
                        ascending[-1] = sensory, ids[strength > 0].tolist()
                return original(x, *args, **kw)
            monkeypatch.setattr(space, method, call)
        for space, label in ((model, 'M'), (model.perceptualSpace, 'PS'),
                             (model._concept_owner(), 'CS'), (model.symbolSpace, 'SS')):
            trace(space, 'forward', Ascent, label)
            trace(space, 'reverse', Descent, '-' + label)
        wrap(SentenceAttends, 'narrow', 'up')
        wrap(Salience, 'imagine', 'down')
        wrap(GraphPump, 'output', 'output')
        from RoundProfile import measure
        _, profile = measure(lambda: model.understand(model.inputSpace.prepInput(['alpha'])))
        assert events == ['up','choose','down','output'] * 4
        assert path == ['M', 'PS', 'CS', 'SS', '-M', '-SS', '-CS', '-PS'] * 4
        assert torch.stack(committed).sum() == 1
        assert all(not ids for _, ids in ascending[:3])
        # The next ascent carries both the written word and its reflected
        # place without replacing any of the original sensory observations.
        sensory, written = ascending[3]
        assert written[0] == row and written[1] in owner.basic_percepts.place_rows
        assert any(values.any() for values, _ in ascending)
        offset, stroke = feedback[2]
        assert stroke[0, -1] > 0
        assert not received[2][:, offset:offset+2].any()
        assert not received[3][:, offset:offset+2].any()
        for stage in ('Ascent', 'Attention', 'Descent', 'Feedback'):
            assert profile['networks'][stage]['calls'] == 4
    finally:
        model.End()


@pytest.mark.parametrize("sparse_graph", [False, True])
def test_local_learning_commits_once_after_the_step(tmp_path, monkeypatch, sparse_graph):
    from pathlib import Path
    from types import SimpleNamespace
    from Models import BaseModel
    from data import Data, SentenceStreamDataset
    from Assessment import begin_echo_lesson
    from test_item10_sentence_bricks import _install_space_cut
    from BreakPacket import current

    config = tmp_path / 'pump.xml'
    base = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    config.write_text(base.read_text().replace('<architecture>',
        f'<architecture><singlePump>true</singlePump><sparseGraph>{str(sparse_graph).lower()}</sparseGraph>'
        '<viterbiCredit>true</viterbiCredit>'
        '<sigmaPiPredictors>true</sigmaPiPredictors>').replace('<training>',
        '<training><localBoundaryCut>true</localBoundaryCut>'))
    model, _ = BaseModel.from_config(str(config), data=Data())
    try:
        begin_echo_lesson(model, include_act=True)
        model.environment.teacher = None
        model.train()
        model.ergodic = False
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        data = model.inputSpace.data
        data.train_input = ['a', 'b']
        ds = SentenceStreamDataset(data.train_input, 1)
        monkeypatch.setattr(data, 'has_supervised_outputs', False)
        monkeypatch.setattr(data, 'data_loader', lambda *a, **kw: SimpleNamespace(dataset=ds))
        opt = model.getOptimizer()
        session = model._inverse_session
        # The Bellman backup went with the legacy chooser (d557574741): the
        # cost critic is taught by the session's own cost credit.
        credits = []
        credit = session.cost_credit
        def observe_credit(network, tape, targets):
            assert network is model.attention.network and not targets.requires_grad
            credits.append(targets.detach().clone())
            return credit(network, tape, targets)
        monkeypatch.setattr(session, 'cost_credit', observe_credit)
        # The session reduces each matched descent as it arrives and keeps
        # no receipt of it, so the receipts of the step are counted as they
        # arrive and the one commit is counted where the session makes it.
        arrived, called = [], []
        append, commit = session.append, session.commit
        def arrive(receipt):
            arrived.append(receipt[1])
            return append(receipt)
        def checked(*args, **kwargs):
            # The commit is made inside the step's packet, which publishes it.
            assert args and args[0] is current() and current() is not None
            assert sum(order == 0 for order in arrived) > 1
            assert session.changes
            called.append(True)
            return commit(*args, **kwargs)
        monkeypatch.setattr(session, 'append', arrive)
        monkeypatch.setattr(session, 'commit', checked)
        model.runEpoch(optimizer=opt, batchSize=1, split='train', max_batches=1)
        # Neither spelling of the retired switch can change execution.
        assert not any(hasattr(m, "_graph_matrix") for m in model.modules())
        assert called == [True] and not session.changes and not session.active
        assert credits and all(t.isfinite().all() for t in credits)
    finally:
        model.End()


def test_a_recipe_may_name_the_inverse_but_cannot_decline_it(tmp_path):
    from pathlib import Path
    from util import XMLConfig

    base = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    config = tmp_path / 'recipe.xml'
    switches = '<architecture><projectOnDemand>true</projectOnDemand>'
    config.write_text(base.replace('<architecture>', switches).replace(
        '<training>', '<training><inverseSigmaPi>true</inverseSigmaPi>'))
    architecture = XMLConfig._parse_xml(str(config))['architecture']
    assert 'projectOnDemand' not in architecture
    assert 'inverseSigmaPi' not in architecture['training']
    config.write_text(base.replace('<training>', '<training><inverseSigmaPi>false</inverseSigmaPi>'))
    with pytest.raises(ValueError, match='inverseSigmaPi=false was removed'):
        XMLConfig._parse_xml(str(config))


def test_a_focus_preserves_unrelated_streams_and_lights_nothing_absent():
    from GraphPump import attend
    source = torch.zeros(3, 2, 1, 2)
    source[0, :, 0, 1] = .625
    source[2, :, 0, 0] = .5
    focus = torch.zeros_like(source, requires_grad=True)
    with torch.no_grad():
        focus[1, :, 0, 0] = .5          # a concept the field does not hold
        focus[2, :, 0, 0] = .5
    combined = attend(source, focus, torch.tensor([True, False]), 3.)
    assert torch.equal(combined[:, 1], source[:, 1])
    assert not combined[1].any()
    assert combined[2, 0, 0, 0] == .5 * .875
    torch.testing.assert_close(combined[0, 0, 0, 1], torch.tensor(.625 * .75))
    combined.sum().backward()
    assert not focus.grad[:, 1].any() and focus.grad[2, 0, 0, 0] > 0


def test_look_score_cannot_override_direct_enqueue():
    from Attention import stage_choices
    scores = torch.tensor([[100., 0., 1., 3., 0.]], requires_grad=True)
    live = torch.ones(1, dtype=torch.bool)
    choice = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool),
                           torch.zeros(1, 3), live, live, live,
                           2, 3, 4, 5, 4, 0.)
    assert choice['push'].all() and not choice['look'].any()
    choice['probability'].sum().backward()
    assert scores.grad[0, 0] == 0 and scores.grad[0, 3] == 0 and scores.grad[0, 2] > 0


def test_completed_canvas_survives_rollover_and_omits_partial_lane():
    from GraphPump import blank_segments, seal, collect

    first = torch.tensor([[[1.], [0.]], [[2.], [0.]]])
    ink = torch.tensor([[[.3], [0.]], [[.4], [0.]]], requires_grad=True)
    where = torch.ones_like(ink)
    count = torch.tensor([1, 1])
    with accelerator_rules(), HostReads() as census:
        page = (first, ink, where, count)
        archive = blank_segments(page, 2)
        archive = seal(archive, page, torch.tensor([0, 0]), torch.tensor([True, False]))
        other = (first + 4, ink * 2, where, count)
        archive = seal(archive, other, torch.tensor([1, 0]), torch.tensor([True, True]))
        ids, values, _, counts = collect(archive)
    census.assert_boundary()
    assert counts.tolist() == [2, 1]
    assert ids[..., 0].tolist() == [[1, 5, 0, 0], [6, 0, 0, 0]]
    values.sum().backward()
    assert ink.grad[..., 0].tolist() == [[3., 0.], [2., 0.]]


def test_stop_suppresses_parallel_emission_and_read():
    from Attention import stage_choices

    # look, done, push, act, imagine
    scores = torch.tensor([[1., 0., 0., 3., 4.], [1., 5., 0., 3., 4.]])
    valid = torch.ones_like(scores, dtype=torch.bool)
    live = torch.ones(2, dtype=torch.bool)
    choice = stage_choices(scores, valid, torch.zeros(2, 3), live, live,
                           ~live, 2, 2, 3, 5, 3, 0.)
    assert choice['look'].tolist() == [False, False]
    assert choice['stroke'].tolist() == [True, False]
    assert choice['tree'].tolist() == [1, -1]


def test_full_canvas_accepts_reinforcement_and_defers_new_address_error():
    import pytest
    from BreakPacket import BreakPacket
    from GraphPump import output
    from Proprioception import MotorJunctions

    canvas = (torch.tensor([[[1.]]]), torch.tensor([[[.25]]]),
              torch.tensor([[[1., 0.]]]), torch.ones(1, dtype=torch.long))
    command = MotorJunctions(torch.tensor([[1.]]), torch.tensor([[.25]]),
                             torch.tensor([[1., 0.]]), torch.ones(1))
    packet = BreakPacket()
    with pytest.raises(OverflowError, match='motor junction exceeds canvas capacity'):
        with accelerator_rules(), HostReads() as census, packet.brick(1, 'cpu'):
            reinforced, _ = output(canvas, command, 4)
            rejected, feedback = output(reinforced, command._replace(where=command.where.flip(1)), 4)
            assert not census.count()
    assert packet.reads == 1
    assert reinforced[1].item() == .5
    assert all(torch.equal(a, b) for a, b in zip(reinforced, rejected, strict=True))
    assert not feedback.any()


def test_segment_opening_discards_future_readings_and_resets_only_arrivals():
    from types import SimpleNamespace
    from GraphPump import opening

    held = torch.tensor([[[.4, -.9], [.7, -.2]]])
    model = SimpleNamespace(_sentence_order_zero_reverse=SimpleNamespace(_pump_bottom=held))
    walk = SimpleNamespace(bank=SimpleNamespace(row_ids=torch.tensor([0])))
    inputs = SimpleNamespace(current=torch.ones(2, 1, 2))
    live = torch.tensor([[True, False], [True, False]])
    initial = opening(model, walk, inputs, live)
    assert torch.equal(initial.expected, torch.tensor([[[.4, 0.], [.7, 0.]]]))
    carry = initial._replace(feedback=torch.ones_like(initial.feedback))
    next_tick = carry.reset(torch.tensor([True, False]), opening(model, walk, inputs, ~live))
    assert torch.equal(next_tick.expected, torch.tensor([[[0., .9], [.7, 0.]]]))
    assert not next_tick.feedback[0].any() and next_tick.feedback[1].all()


def test_set_operations_use_resident_stm_operand_without_another_walk(monkeypatch):
    from types import SimpleNamespace
    import IntensionProcess
    from SentenceAttends import Attends, LookInputs

    reader = SimpleNamespace(model=SimpleNamespace(),
                             _walk_state=SimpleNamespace(owner=None))
    current = torch.tensor([[[.5, .25]], [[.25, .75]]])
    operand = torch.tensor([[[.75, .5]], [[.75, .25]]])
    inputs = LookInputs.of(None, None, None, torch.zeros_like(current), None, None, None, None)
    state = inputs.state.temporal(4)
    for extension in (operand, current):
        state = state.advance(extension, torch.rand_like(state.focus[:, 0]), torch.ones(2, dtype=torch.bool))
    inputs = inputs._replace(state=state)
    def forbid(*args, **kwargs):
        raise AssertionError('second traversal')
    monkeypatch.setattr(IntensionProcess, 'extend', forbid)
    monkeypatch.setattr(IntensionProcess, 'present_stm_root', forbid)
    for name, expected in [('union', [[.75, .25], [.75, .25]]),
                           ('intersection', [[.5, .5], [.25, .75]])]:
        result, _ = Attends._field_step(reader, name, torch.ones(2, dtype=torch.bool),
                                         object(), inputs, None)
        assert torch.equal(result.current[:, 0], torch.tensor(expected))


def test_open_pump_requires_command_even_when_idle_scores_win():
    from Attention import stage_choices

    # The reserved look column never licenses a hold. Only act can do so.
    scores = torch.tensor([[2., 1., 3., 0., 0.]]).expand(6, -1).clone()
    scores[2, 4] = 11.
    legal = torch.ones_like(scores, dtype=torch.bool)
    legal[3] = False
    legal[4, 0] = False
    opened = torch.tensor([True, True, True, True, True, False])
    available = torch.tensor([False, True, False, False, True, False])
    with accelerator_rules(), HostReads() as census:
        picked = stage_choices(scores, legal, torch.full((6, 3), 10.),
                               available, opened, ~opened, 2, 3, 4, 5, 4, 0.)
    census.assert_boundary()
    assert picked['action'].tolist() == [2, 2, 5, 1, 2, 5]
    assert picked['look'].tolist() == [False, False, False, False, False, False]
    assert picked['stroke'].tolist() == [False, False, True, False, False, False]
    assert torch.isfinite(picked['probability']).all()


def test_pump_report_separates_failed_commands_stop_and_padding():
    from RoundProfile import work_report

    # A failed sibling alongside a look counts once as an executing lane.
    opened = torch.tensor([True, True, True, True, False])
    closed = torch.tensor([False, False, True, False, True])
    look = torch.tensor([True, False, False, False, False])
    failures = torch.tensor([1, 1, 0, 0, 0])
    missing = torch.full_like(failures, -1)
    turn = (look, missing, torch.zeros_like(look), missing, failures,
            missing, None, opened, closed)
    report = work_report(([turn], [(1., 2.)], 0., 3.))
    assert report['lane_slots'] == 5 and report['open_slots'] == 4
    assert report['failed'] == 2 and report['failed_only'] == 1
    assert report['lane_turns_with_command'] == report['done'] == report['commandless'] == 1


def test_sampled_open_pumps_always_issue_a_command():
    from Attention import stage_choices

    # Vary availability, open pushes and legal menus, including blocked
    # rows with no alternative. No particular sample is required.
    scores = torch.randn(128, 5, requires_grad=True)
    legal = torch.rand_like(scores) > .5
    pending, available, room = torch.rand(3, len(scores)) > .5
    idle = torch.full((len(scores), 3), 30.)
    choice = stage_choices(scores, legal, idle, available,
                           torch.ones_like(pending), room & pending, 2, 3, 4, 5,
                           4, 1.)
    issued = (choice['look'] | choice['stroke'] | (choice['rule'] >= 0)
              | choice['push'] | choice['action'].eq(1))
    assert issued.all()
    assert not choice['look'].any()
    choice['probability'].sum().backward()
    assert torch.isfinite(scores.grad).all()


def test_deposit_reinitializes_recycled_leaf_and_preserves_other_streams():
    from Memory import STMChunks as chunks

    clean = chunks.empty(3, 1, 4, percepts=2)
    dirty = [field.clone() for field in clean]
    for i, field in enumerate(dirty):
        if i not in (*chunks._ROW_FIELDS, chunks.CHILDREN, chunks.READ):
            field.fill_(7)
    dirty[chunks.READ][:, 0] = 3
    dirty[chunks.ROOTS][2, 0] = 0
    dirty[chunks.DEPTH][2] = 1
    dirty[chunks.BUFFER].requires_grad_()
    value = torch.randn(3, 4, requires_grad=True)
    with accelerator_rules(), HostReads() as census:
        out, at = chunks.deposit(tuple(dirty), value, torch.tensor([True, False, True]),
                                 identity=19, named=True)
    census.assert_boundary()
    assert at.tolist() == [1, -1, -1]
    for i, field in enumerate(out):
        assert torch.equal(field[1:], dirty[i][1:])
        if i in chunks._ROW_FIELDS:
            continue
        assert torch.equal(field[0, 0], dirty[i][0, 0])
        expected = {chunks.BUFFER: value[0], chunks.IDENTITY: 19, chunks.NAMED: 1,
                    chunks.INTENSION: torch.stack((value[0], torch.zeros_like(value[0])), -1),
                    chunks.READ: 4, chunks.RECENCY: 0,
                    chunks.STATE: torch.tensor([0., 0., 1., 0.])}.get(i, clean[i][0, 1])
        assert (field[0, 1] == expected).all()
    out[chunks.BUFFER].sum().backward()
    assert torch.equal(value.grad, torch.tensor([[1.]*4, [0.]*4, [0.]*4]))
    assert not dirty[chunks.BUFFER].grad[0, 1].any()
    assert dirty[chunks.BUFFER].grad[1:].eq(1).all()


def test_winner_is_one_live_concept_at_one_place_across_orders():
    from Spaces import ConceptualSpace

    # The first concept has stronger evidence if two occurrences are
    # incorrectly pooled together. The last seat is unassigned.
    field = torch.tensor([[[[.75, 0.], [0., .75], [1., 1.]]],
                          [[[.125, .75], [.25, 0.], [0., 0.]]],
                          [[[1., 1.], [1., 1.], [1., 1.]]]], requires_grad=True)
    rows = torch.tensor([[1], [37], [-1]])
    ids = torch.tensor([5, 500, -1])
    live = torch.tensor([[True, True, False]])
    with accelerator_rules(), HostReads() as census:
        peak = ConceptualSpace.strongest_concept(field, rows, ids, live, 64)
        quiet = ConceptualSpace.strongest_concept(field * 0., rows, ids, live, 64)
    census.assert_boundary()
    assert peak.row.item() == 37 and peak.identity.item() == 500 and peak.place.item() == 0
    assert torch.equal(peak.evidence, field[1, :, 0])
    assert quiet.row.item() == quiet.place.item() == -1
    peak.evidence.sum().backward()
    assert field.grad.sum() == 2 and field.grad[1, 0, 0].eq(1).all()


def test_direct_push_writes_one_unmixed_witness_without_lexical_lookup():
    from GraphPump import Peak, deposit
    from Memory import STMChunks as C
    from architecture import WHERE_WIRES

    start = WHERE_WIRES + 3
    tree = C.empty(2, 3, start + 4, percepts=2)
    peak = Peak(torch.tensor([23, -1]), torch.tensor([51, -1]), torch.tensor([0, -1]),
                torch.tensor([[.125, .75], [0., 0.]], requires_grad=True))
    codes = torch.rand(2, start + 4, requires_grad=True)
    where = torch.rand(2, WHERE_WIRES)
    when = torch.rand(2, 4)
    ids = torch.tensor([[7, 9], [1, 2]])
    power = torch.rand(2, 2)
    stamp = torch.rand_like(tree[C.STATE][:, 0, 2:])
    with accelerator_rules(), HostReads() as census:
        after, slot = deposit(tree, peak, torch.ones(2, dtype=torch.bool),
                              codes, where, when, start, ids, power, stamp)
    census.assert_boundary()
    assert slot.tolist() == [0, -1]
    assert all(torch.equal(a[1], b[1]) for a, b in zip(tree, after, strict=True))
    for field, expected in ((C.WHERE, where), (C.WHEN, when), (C.STATE, torch.cat((peak.evidence, stamp), -1)),
                            (C.PERCEPTS, ids), (C.PERCEPT_ACTIVITY, power),
                            (C.TRUTH, peak.evidence), (C.ROWS, peak.row)):
        assert torch.equal(after[field][0, 0], expected[0])
    assert torch.equal(after[C.STATE][0, 0, :2], torch.tensor([.125, .75]))
    assert torch.equal(after[C.BUFFER][0, 0], torch.cat((codes[0, :3], where[0], when[0])))
    (after[C.BUFFER].sum() + after[C.TRUTH].sum()).backward()
    assert not codes.grad[1].any() and codes.grad[0, :3].eq(1).all()
    assert not peak.evidence.grad[1].any() and peak.evidence.grad[0].eq(1).all()


def test_direct_read_credit_targets_enqueue_without_request_or_idle():
    from SentenceCredit import reading_pressure
    heads = torch.zeros(1, 1, 3, 6, requires_grad=True)
    live = torch.ones(1, 1, dtype=torch.bool)
    reading_pressure(heads, live, None, live, 3, 4).sum().backward()
    assert not heads.grad[0, 0, 0].any()
    assert heads.grad[0, 0, 1, 3] < 0
    assert heads.grad[0, 0, 1, -1] > 0
    assert heads.grad[0, 0, 2, -1] < 0


def test_legacy_branch_setting_cannot_download_choices(tmp_path, monkeypatch):
    from Assessment import begin_echo_lesson
    from SentenceAttends import Attends
    from test_item18_expect import lesson
    from test_item17_places import nominate

    original = Attends._run_compose_loop_body
    calls = []

    def checked(self):
        with HostReads() as census:
            result = original(self)
        census.assert_boundary()
        calls.append(census.count())
        return result

    model = lesson(tmp_path, monkeypatch, 'look imagine act done',
                   dict(singlePump=True, branchOnChoice=True))
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        monkeypatch.setattr(Attends, '_run_compose_loop_body', checked)
        tick = int(model.when_time)
        with accelerator_rules(), torch.no_grad():
            first = model.understand(model.inputSpace.prepInput(['alpha']))
            assert calls == [0]
            model.set_present(tick)
            second = model.understand(model.inputSpace.prepInput(['alpha']))
            assert calls == [0, 0]
        for key, a in first.__dict__.items():
            if torch.is_tensor(a):
                torch.testing.assert_close(a, vars(second)[key])
    finally:
        model.End()


def test_tree_ascent_seats_both_operands_and_operator_only_at_accepted_place():
    from GraphTree import highlight, inject
    from Memory import STMChunks as C

    tree = list(C.empty(2, 3, 4))
    tree[C.ROWS][:, :3] = torch.tensor([2, 4, 1])
    tree[C.CHILDREN][:, 2] = torch.tensor([0, 1])
    tree[C.TRUTH][:, :2] = torch.tensor([[.5, .25], [.25, .75]])
    current = torch.zeros(2, 6, 2)
    current[:, 5] = .5
    changed, seed = highlight(None, current, tree, torch.tensor([2, -1]))
    assert torch.equal(changed[1], current[1])
    assert torch.equal(changed[:, 5], current[:, 5])
    assert torch.equal(changed[0, [2, 4]], tree[C.TRUTH][0, :2])
    assert changed[0, 1].tolist() == [1., 0.]
    inventory = torch.tensor([[4, 2], [2, 4], [-1, 1], [1, 5], [5, -1]])
    field = inject(torch.zeros(5, 2, 3, 2), inventory, seed, torch.tensor([1, -1]))
    assert torch.equal(field[:2, 0, 1], tree[C.TRUTH][0, [1, 0]])
    assert not field[:, 1].any() and not field[:, :, [0, 2]].any()
    assert not field[2].any() and not field[4].any()


def test_grammar_attachment_uses_next_ascent_without_legacy_compose(tmp_path, monkeypatch):
    import Attention
    import GraphTree
    from Memory import STMChunks as C
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from Assessment import begin_echo_lesson

    model = lesson(tmp_path, monkeypatch, 'look sign act done',
                   dict(singlePump=True))
    try:
        begin_echo_lesson(model)
        model.eval()
        nominate(model, ('alpha',))
        language = model.attention.control
        rule = len(language._compose_binary_rules) + next(
            i for i, op in enumerate(language._compose_unary_rules) if op.method_name == 'sign')
        choose = Attention.stage_choices
        events = []

        def forced(scores, legal, idle, available, opened, push_open,
                   looks, pushes, trees, reverses, act, temperature, *options, **named):
            # Closed lanes continue through the masked schedule.
            i = events.count('choose')
            # The first round has only idle while the whole rises (1faa01bbf2).
            action = (pushes, pushes, looks + rule, 1)[min(i, 3)]
            if i < 4:
                events.append('choose')
            forced_scores = torch.full_like(scores, -8.)
            forced_scores[:, action] = 8.
            return choose(forced_scores, legal, torch.zeros_like(idle), available, opened,
                          push_open, looks, pushes, trees, reverses, act, 0., *options, **named)

        def forbidden(*args, **kw):
            raise AssertionError('legacy compose ran in a graph pump')

        attach, finish = GraphTree.attach, GraphTree.finish

        def installed(*args):
            grammar, inputs, node, seed, missed = result = attach(*args)
            if (args[2] < 0).all():
                assert (node < 0).all() and not missed.any()
                return result
            assert not missed.any() and (node >= 0).all()
            tree = grammar[2][0]
            assert C.gather(tree[C.CHILDREN], node)[0, 0] >= 0
            assert seed.any()
            events.append('attach')
            return result

        def evaluated(model, grammar, node, place, ascent, seed):
            result = finish(model, grammar, node, place, ascent, seed)
            tree = result[2][0]
            if (node < 0).all():
                assert all(torch.equal(a, b) for a, b in zip(tree, grammar[2][0], strict=True)
                           if torch.is_tensor(a))
                return result
            assert C.gather(tree[C.ACTIVATIONS], node).gt(0).all()
            assert torch.equal(tree[C.CHILDREN], grammar[2][0][C.CHILDREN])
            events.append('evaluate')
            return result

        monkeypatch.setattr(Attention, 'stage_choices', forced)
        monkeypatch.setattr(language, 'choose_operation', forbidden)
        monkeypatch.setattr(GraphTree, 'attach', installed)
        monkeypatch.setattr(GraphTree, 'finish', evaluated)
        with torch.no_grad(), accelerator_rules():
            model.understand(model.inputSpace.prepInput(['alpha']))
        assert events == ['choose', 'choose', 'choose', 'attach', 'evaluate', 'choose']
    finally:
        model.End()


@pytest.mark.parametrize('typed', (True, False))
def test_remember_is_offered_only_for_a_tree_it_accepts(tmp_path, monkeypatch, typed):
    """The pump's answer can seat a node at an order its rule does not give.
    ``remember`` refuses that tree, so a menu that masks must not hold it
    open: a refusal changes nothing, and it could be taken at every round."""
    import Attention
    import GraphTree
    from Memory import STMChunks as C
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from Assessment import begin_echo_lesson

    model = lesson(tmp_path, monkeypatch, 'look sign act store done',
                   dict(singlePump=True))
    try:
        begin_echo_lesson(model)
        model.eval()
        nominate(model, ('alpha',))
        language = model.attention.control
        assert language._typed_orders
        monkeypatch.setattr(language, 'learned_legality', False)
        rule = len(language._compose_binary_rules) + next(
            i for i, op in enumerate(language._compose_unary_rules) if op.method_name == 'sign')
        remember = language.TREE_OPERATORS.index('store')
        choose, finish = Attention.stage_choices, GraphTree.finish
        offered, seated = [], []

        def forced(scores, legal, idle, available, opened, push_open,
                   looks, pushes, trees, reverses, act, temperature, *options, **named):
            # The first round has only idle while the whole rises (1faa01bbf2).
            if len(offered) < 4:
                offered.append(bool(legal[0, trees + remember]))
            action = (pushes, pushes, looks + rule, 1)[len(offered) - 1]
            forced_scores = torch.full_like(scores, -8.)
            forced_scores[:, action] = 8.
            return choose(forced_scores, legal, torch.zeros_like(idle), available, opened,
                          push_open, looks, pushes, trees, reverses, act, 0., *options, **named)

        def answered(model, grammar, node, place, ascent, seed):
            grammar = finish(model, grammar, node, place, ascent, seed)
            if (node < 0).all():
                return grammar
            tree = grammar[2][0]
            # An unseated node has its rule's type alone.
            row = torch.full_like(node, -1)
            if not typed:
                ends = tree[C.BLOCK_ENDS][0]
                order = int(C.orders(C.put(tree, node, {C.ROWS: row}, node >= 0))[0, node[0]])
                other = (order + 1) % len(ends)
                row = torch.full_like(node, int(ends[other - 1]) if other else 0)
            seated.append(int(row[0]))
            tree = C.put(tree, node, {C.ROWS: row}, node >= 0)
            return (*grammar[:2], (tuple(tree), *grammar[2][1:]), *grammar[3:])

        monkeypatch.setattr(Attention, 'stage_choices', forced)
        monkeypatch.setattr(GraphTree, 'finish', answered)
        with torch.no_grad(), accelerator_rules():
            model.understand(model.inputSpace.prepInput(['alpha']))
        assert seated and len(offered) == 4
        assert offered == [False, False, True, typed]
    finally:
        model.End()


def test_attached_operator_cannot_outvote_its_own_graph_response():
    from types import SimpleNamespace
    from GraphTree import result_peak

    seed = torch.zeros(3, 7, 2)
    seed[:, 2, 0] = 1.
    evidence = torch.zeros(3, 3, 2, 2)
    evidence[0, :, :, 0] = 1.
    evidence[1, 0, 1] = torch.tensor([.1, .2])
    evidence[2, 0, 0] = 1.
    field = SimpleNamespace(evidence=evidence.requires_grad_(), concept_ids=torch.tensor([20, 40, 50]))
    with accelerator_rules(), HostReads() as census:
        result = result_peak(field, torch.tensor([2, 4, 5]), seed, torch.tensor([1, 0, -1]))
    census.assert_boundary()
    assert result.identity.tolist() == [40, 20, -1]
    result.evidence.sum().backward()
    assert torch.equal(evidence.grad[1, 0, 1], torch.ones(2))
    assert not evidence.grad[:, 2].any()


def test_large_scoped_max_preserves_zero_ties_and_gradients():
    from BasicPercepts import scoped_max
    # Cross the eager tile threshold with a partial tile and tied maxima.
    values = torch.randint(0, 3, (257, 2, 128, 2)).float().requires_grad_()
    scope = torch.rand(2, 63, 128) > .5
    scope[:, 0] = False
    scope[:, 1, :] = True
    with torch.no_grad():
        values[0].zero_()
    actual = scoped_max(values, scope)
    padded = torch.nn.functional.pad(values, (0, 0, 0, 1))
    mask = torch.nn.functional.pad(scope, (0, 1), value=True)
    expected = padded[:, :, None].masked_fill(~mask[None, ..., None], -torch.inf).amax(3)
    assert torch.equal(actual, expected)
    for output in (actual, expected):
        assert torch.isfinite(output).all()
    grad, = torch.autograd.grad(actual.sum(), values)
    ref, = torch.autograd.grad(expected.sum(), values)
    torch.testing.assert_close(grad, ref)


def test_reverse_uses_only_addressed_junctions_and_maps_back_to_physical_rows():
    from GraphPump import bottom_rows
    from Articulation import Articulation
    from SensoryField import Surface
    bank = torch.tensor([7, 1])
    words = Articulation(torch.tensor([[3, 4]]), torch.tensor([[[1, 5], [5, -1]]]),
                         torch.tensor([[.7, .8]]), torch.tensor([[True, True]]), None)
    surface = Surface.open(torch.tensor([[[0, 1]]]), torch.tensor([[[0, 1]]]), 1, 32)
    with accelerator_rules(), HostReads() as reads:
        rows, valid, local = bottom_rows(bank, words, 32)
        values = torch.ones(len(rows), 1, 2) * valid[:, None, None]
        image = surface.imagine(values, torch.tensor([True]), rows=rows, valid=valid)
    reads.assert_boundary()
    assert rows[valid].tolist() == [7, 1, 5]
    assert local.percepts.tolist() == [[[1, 3], [3, -1]]]
    assert image.field.img_count.sum() == 3
    assert image.field.img_count[0, 0, [1, 5, 7]].eq(1).all()


def test_revisiting_a_position_does_not_redirect_an_earlier_operand():
    from types import SimpleNamespace as NS
    from Memory import OCCURRENCE, SYMBOL, RELATION
    from ParseForest import ParseForest

    language = NS(_compose_binary_rules=(), _compose_unary_rules=(NS(method_name='not'),),
                  parts_of_speech=NS(seats={'not': NS(concept=7)}))
    leaf = (OCCURRENCE, 3)
    parse = ParseForest(None, [(0, 0, 0), (2, 0, 0), (0, 0, 1)], [3, 3],
                        [None, ((SYMBOL, 7), leaf)], [(RELATION, 1), leaf],
                        [0, 0, 0], language)
    assert parse.operands[1] == (0,)
    assert parse.roots == (1, 2)
    assert parse.parents == [1, None, None]


def test_multiple_percepts_at_one_position_keep_the_first_arrival_before_its_operator():
    from STMParse import program, record_arrival
    events = torch.full((2, 3, 3), -1, dtype=torch.long)
    order = torch.full((2, 1), -1, dtype=torch.long)
    position = torch.tensor([2, 2])
    depth = torch.ones(2, dtype=torch.long)
    with accelerator_rules(), HostReads() as census:
        events = record_arrival(events, position, order, depth, torch.tensor([True, False]))
        order = torch.tensor([[0], [-1]])
        events = record_arrival(events, position, order, depth + 1, torch.tensor([True, True]))
        positions, actions, _, _ = program(events, order, torch.full_like(order, 2),
            torch.zeros_like(order), torch.zeros_like(order), torch.zeros_like(events[..., 0]),
            torch.zeros_like(order), 0, 1, 2, 4)
    census.assert_boundary()
    assert events[:, 2].tolist() == [[0, 0, 1], [0, 0, 2]]
    assert positions.tolist() == [[2, -1, -1], [2, -1, -1]]
    assert actions[..., 0].tolist() == [[0, 2, -1, -1], [0, -1, -1, -1]]


def test_extension_uses_the_parse_addresses_even_when_a_lexical_filter_omits_a_leaf():
    from types import SimpleNamespace as NS
    from Extension import reading
    from ParseForest import ParseForest

    language = NS(_compose_binary_rules=(), _compose_unary_rules=(), _tree_layer=lambda n: None)
    model = NS(attention=NS(control=language), _concept_owner=lambda: None)
    from Memory import OCCURRENCE
    positions = [2, 0, 1]
    index = ParseForest(None, [(0, -1, i) for i in range(3)], positions,
                        [], [(OCCURRENCE, i) for i in positions], [], language)
    program = NS(action_index=index, parse_words=torch.tensor(positions),
                 concept_ids=[1, 2, 3], interpret_forced=False)
    field = NS(concept_ids=torch.tensor([4]), evidence=torch.arange(6.).view(1, 1, 3, 2))
    roots = reading(model, program, field, 0, torch.tensor([0, 1]))
    assert torch.equal(torch.cat([r.field.values for r in roots]), field.evidence[0, 0, positions])


def test_tensor_only_training_charges_silence_for_unjoined_trees():
    from types import SimpleNamespace as NS
    from Interpret import SilenceLayer
    from Models import BasicModel

    B, W, D, R = 2, 1, 2, 1
    lang = [None] * 30
    lang[6] = torch.zeros(B, W, D)
    lang[10] = torch.zeros(B, W, 3 * D)
    # Row 0: one joined tree (depth 1); row 1: three unjoined trees (depth 3).
    lang[11] = torch.tensor([[1], [3]])
    lang[15] = torch.zeros(B, R, dtype=torch.long)
    lang[27] = torch.full((B, R), -1, dtype=torch.long)
    lang[28] = torch.zeros(B, R, 3, dtype=torch.long)  # word arrived on both rows
    lang[29] = torch.zeros(B, R, dtype=torch.long)
    state = ((torch.zeros(B, 1, D),), tuple(lang), None)
    active = torch.tensor([True, True])
    model = NS(
        _sentence_training=True,
        answer_synthesis=True,
        equality_loss_weight=0.,
        reconstruct_in_loop=False,
        _tensor_pushed_ideas=torch.zeros(B, W, D),
        _publish_sentence_scratch=lambda _state: None,
        _trial_understanding=lambda _state, _sid, _active: None,
        _compose_round_owners=lambda owners, *_args: (owners, owners, None),
        _has_answer_supervision=lambda: False,
        _sentence_operators=None,
        _concept_owner=lambda: NS(components=NS(reference_close=None)),
        inputSpace=NS(data=NS()),
        environment=NS(open_packet=lambda: NS(_training_scope=True)),
    )
    model._sentence_observation = BasicModel._sentence_observation.__get__(model, NS)
    with HostReads() as census:
        obs = model._sentence_observation(state, 0, active)
        silent = (SilenceLayer.silent(lang[11][:, 0], active) | (active & obs['rejected_literals'])) & (obs['arrival_count'] > 0)
    assert census.count() == 0
    assert obs['_tensor_only'] is True
    assert obs['mask'].tolist() == [True, False]
    assert obs['rejected_literals'].tolist() == [False, True]
    assert silent.tolist() == [False, True]
