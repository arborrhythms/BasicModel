"""Sensation owns the receipt. Imagination can only paint an image."""
import pytest
import torch

from SentenceAttends import Attends, AttendBuffer
from SensoryField import Surface


def test_blink_and_rollover_have_distinct_ownership():
    where = torch.tensor([[[0, 1]], [[1, 2]]])
    on = torch.tensor([True, True])
    surface = Surface.open(where, where, 2, 4)
    surface = surface.observe(torch.tensor([2]), torch.ones(1, 2, 1, 2), on[:, None], torch.zeros_like(on, dtype=torch.long))
    surface = surface.imagine(torch.ones(4, 2, 2), on)
    ids = torch.tensor([[2], [1]])
    strength = torch.ones(2, 1)
    unit = torch.tensor([0, 1])
    painted = (ids, strength, strength, unit)
    held = AttendBuffer(unit, ids, strength, {'index': unit}, painted, strength, surface)
    mask = torch.tensor([True, False])
    cleared = held.blink(mask)
    assert all(old is new for old, new in zip(held[:-1], cleared[:-1]))
    for old, new in zip(surface.field, cleared.surface.field):
        assert not new[0].any() and torch.equal(new[1], old[1])
    reset = Attends._reset_lane_buffer(held, mask)
    assert reset.unit.tolist() == [-1, 1]
    assert reset.painted[0].tolist() == [[-1], [1]]
    torch.testing.assert_close(reset.surface, cleared.surface, rtol=0, atol=0)


@pytest.mark.parametrize('pi', [.1, 1.])
@pytest.mark.usefixtures('serial_loop')
def test_look_imagine_blink_and_real_enqueue(tmp_path, monkeypatch, pi):
    from test_item18_expect import lesson, read
    from test_item17_places import nominate
    from reading_fixtures import push_action
    from Memory import STMChunks

    model = lesson(tmp_path, monkeypatch, 'look enqueue imagine blink done',
                   dict(sensoryField=True, sensoryPermeability=pi))
    try:
        model._fixed_round_schedule = pi == 1.
        assert model.sensory_field_enabled and model.sensory_permeability == pi
        nominate(model, ('alpha',))
        chooser = model._stm_reducer()
        names = model.languageSpace.TREE_OPERATORS
        choose = chooser.choose_look
        steps = iter(['imagine', 'look', 'imagine', 'blink', 'enqueue', 'done'])
        commands, receipts, images, allowed = [], [], [], []
        original_choice = Attends._choose_round
        original_field = Attends._field_step

        def script(scores, left, **options):
            command = next(steps, 'done')
            commands.append(command)
            allowed.append(options['push_open'].clone())
            push = push_action(chooser, options)
            index = dict(look=0, done=1, enqueue=push).get(command)
            if index is None:
                index = push + 1 + names.index(command)
            options['replay_action'] = torch.full_like(left, index, dtype=torch.long)
            return choose(scores, left, **options)

        def choice(reader, state, rounds, inputs, tree, slots, grammar, buffer, **kw):
            receipts.append((buffer, state.accepted.clone(), tree[STMChunks.DEPTH].clone()))
            return original_choice(reader, state, rounds, inputs, tree, slots, grammar, buffer, **kw)

        def process(reader, name, selected, stm, inputs, buffer, **kw):
            if name not in ('blink', 'imagine') or not selected.any():
                return original_field(reader, name, selected, stm, inputs, buffer, **kw)
            store = model.symbolSpace.ltm_store
            before = {k: v.clone() for k, v in store.named_buffers()}
            after, painted = original_field(reader, name, selected, stm, inputs, buffer, **kw)
            assert after is inputs
            assert all(old is new for old, new in zip(buffer[:-1], painted[:-1]))
            assert all(torch.equal(before[k], v) for k, v in store.named_buffers())
            if name == 'imagine':
                images.append(painted.surface.field.read(pi))
            return after, painted

        monkeypatch.setattr(chooser, 'choose_look', script)
        monkeypatch.setattr(Attends, '_choose_round', choice)
        monkeypatch.setattr(Attends, '_field_step', process)
        with torch.no_grad():
            read(model, 'alpha')
        report = model.sensory_readout()
        assert report is not None and not report.experience.any()
        assert commands[:6] == ['imagine', 'look', 'imagine', 'blink', 'enqueue', 'done']
        assert not allowed[1].any() and allowed[4].all()
        assert len(images) == 2 and images[1].imagined.any()
        assert receipts[0][0].surface.field.obs_count.any()
        assert receipts[1][0].unit.item() == -1 and not receipts[1][1].any()
        assert receipts[2][0].unit.item() == 0
        assert receipts[2][0].surface.field.obs_count.max() == 2
        for i in (3, 4):
            assert receipts[i][0].unit.item() == 0
            assert not receipts[i][1].any() and not receipts[i][2].any()
        assert not receipts[4][0].surface.field.obs_count.any()
        assert not receipts[4][0].surface.field.img_count.any()
        assert receipts[5][1].any() and receipts[5][2].item() == 1
    finally:
        model.End()


def test_flag_off_matches_implicit_default_exactly(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    from test_item17_places import nominate
    from test_item14_tree_operators import supplied

    def run(options):
        with monkeypatch.context() as patch:
            model = lesson(tmp_path, patch, 'look enqueue imagine done', options)
            try:
                assert not model.sensory_field_enabled
                assert model.sensory_permeability == .1
                assert 'blink' not in model.languageSpace.TREE_OPERATORS
                nominate(model, ('alpha',))
                supplied(model, patch, ['imagine'])
                with torch.no_grad():
                    read(model, 'alpha')
                assert model.sensory_readout() is None
                fields = model._sentence_look_fields[0]
                return tuple(item['field'].evidence.clone() for item in fields), torch.get_rng_state()
            finally:
                model.End()

    initial = torch.get_rng_state()
    implicit = run({})
    torch.set_rng_state(initial)
    explicit = run(dict(sensoryField=False, projectOnDemand=False))
    torch.testing.assert_close(implicit, explicit, atol=0, rtol=0)


def _menu_rows(network):
    """Attention's learned menu rows and the axis that runs over the menu:
    the dense head and bias, or a Sigma/Pi head's last stage's output rows;
    and the progress preferences."""
    if network.use_sigma_pi:
        rows = (('op_head', network.op_head.stages[-1].sigma.weight, 0),)
    else:
        rows = (('op_head', network.op_head, 0), ('op_bias', network.op_bias, 0))
    return (*rows, ('progress_menu', network.progress_menu, 1))


@pytest.mark.parametrize('sigma_pi', [False, True], ids=['linear', 'sigma_pi'])
def test_enabling_blink_preserves_checkpoint_menu_and_feedback(tmp_path, monkeypatch, sigma_pi):
    from test_item18_expect import lesson
    mode = {'sigmaPiPredictors': sigma_pi}
    old = lesson(tmp_path, monkeypatch, 'look enqueue imagine done', mode)
    try:
        with torch.no_grad():
            for _, rows, _ in _menu_rows(old.attention_network):
                rows.normal_()
        new = lesson(tmp_path, monkeypatch, 'look enqueue imagine blink done', dict(sensoryField=True, **mode))
        try:
            assert new.languageSpace.rule_names == (*old.languageSpace.rule_names, 'blink')
            assert new.languageSpace.writes('blink') == new.languageSpace.writes('imagine') == {'activation'}
            fresh = dict((name, rows.detach().clone()) for name, rows, _ in _menu_rows(new.attention_network))
            new.load_state_dict(old.state_dict(), strict=True)
            for (name, original, axis), (_, loaded, _) in zip(_menu_rows(old.attention_network),
                                                              _menu_rows(new.attention_network)):
                assert torch.equal(original, loaded.narrow(axis, 0, original.size(axis)))
                # blink's row starts as built.
                assert torch.equal(loaded.select(axis, -1), fresh[name].select(axis, -1))
        finally:
            new.End()
    finally:
        old.End()


@pytest.mark.usefixtures('serial_loop')
def test_model_retains_both_sources_after_on_demand_look_and_imagination(tmp_path, monkeypatch):
    import Salience
    from test_item18_expect import lesson, read
    from test_item17_places import nominate
    from test_item14_tree_operators import supplied

    model = lesson(tmp_path, monkeypatch, 'look enqueue imagine done',
                   dict(sensoryField=True, sensoryPermeability=.5, projectOnDemand=True))
    try:
        nominate(model, ('alpha',))
        model._fixed_round_schedule = True
        assert model.project_on_demand
        supplied(model, monkeypatch, ['imagine'])
        routes = []
        project = Salience.rows_asked_lanes

        def record(*args, **kwargs):
            routes.append(kwargs.get('gate'))
            return project(*args, **kwargs)

        monkeypatch.setattr(Salience, 'rows_asked_lanes', record)
        with torch.no_grad():
            read(model, 'alpha')
        assert True in routes and False in routes
        report = model.sensory_readout()
        assert report.observed.any() and report.imagined.any()
        assert not hasattr(model.inputSpace, 'sensory_readout')
        field = model._sentence_look_fields[0].surface.field
        torch.testing.assert_close(report, field.read(.5), atol=0, rtol=0)
    finally:
        model.End()
