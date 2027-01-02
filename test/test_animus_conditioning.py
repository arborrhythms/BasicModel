"""Independent checks of the nonverbal protocols and motor learning."""
import json
import random
from pathlib import Path

import pytest
import torch

import AnimusConditioning as ac
from LocalLearning import ConditioningTrace


def check(scene):
    assert len(scene) == len({(x, y) for x, y, _, _ in scene})
    assert all(0 <= x < 32 and 0 <= y < 32 and z == 0 and 1 <= v <= 255
               for x, y, z, v in scene)


def test_cues_and_compounds_have_distinct_heldout_locations_and_levels():
    samples = []
    for held in (False, True):
        cues = [ac.cue(n, held) for n in (48, 80, 90, 96, 102, 112, 144, 180, 250)]
        cues.append(ac.cue(96, held, 180))
        for scene in cues:
            check(scene)
        samples.append(({(x, y) for s in cues for x, y, _, _ in s},
                        {v for s in cues for _, _, _, v in s}))
    assert all(a.isdisjoint(b) for a, b in zip(*samples))


@pytest.mark.parametrize('task', ac.ARENAS)
def test_disjoint_maps_and_interactive_dynamics(task):
    rng = random.Random()
    starts, layouts = set(), set()
    for held in (False, True):
        for i in range(400):
            env = ac.Arena(task, held, rng, i % 2)
            if held:
                assert env.start not in starts and frozenset(env.walls) not in layouts
            else:
                starts.add(env.start)
                layouts.add(frozenset(env.walls))
            check(env.scene())
            assert env.chance(1) == (0 if task == 'switch' else .2)
            toward_switch = 3 if env.switch[0] > env.agent[0] else 2
            hazard = int(env.hazard[1] > env.agent[1])
            if task == 'switch':
                assert env.chance(2) == pytest.approx(1/25)
                assert env.goal not in {(x,y) for x,y,_,_ in env.scene()}
                assert env.step(toward_switch) == 0 and env.unlocked
                assert env.goal in {(x,y) for x,y,_,_ in env.scene()}
                assert env.step(1-hazard) == 1
            elif task == 'beacon':
                assert env.step(1-hazard) == (1 if i % 2 else -1)
            else:
                assert env.step(4) == 0
                assert env.step(hazard) == -1
            with pytest.raises(ValueError, match='over'):
                env.step(4)
            env = ac.Arena(task, held, rng, True)
            toward_wall = 2 if env.switch[0] > env.agent[0] else 3
            env.step(toward_wall)
            old = env.agent
            env.step(toward_wall)
            assert env.agent == old
            for _ in range(8):
                check(env.scene())
                if env.step(rng.randrange(5)):
                    break


def test_schedules_count_responses_or_elapsed_ticks():
    rng = random.Random()
    def payments(name):
        schedule = ac.Schedule(name, 3, rng)
        return [schedule.tick(response) for response in (True, False, False, True, True, True)]
    assert payments('FR-1') == [1, 0, 0, 1, 1, 1]
    assert payments('FR-k') == [0, 0, 0, 0, 1, 0]
    assert payments('FI-k') == [0, 0, 0, 1, 0, 0]
    schedule = ac.Schedule('VR', 4, rng)
    for _ in range(100):
        n = schedule.limit
        assert 1 <= n <= 7
        assert [schedule.tick(True) for _ in range(n)] == [0]*(n-1)+[1]
    # A variable interval pays the first response once its own time is up,
    # however many came before.
    schedule = ac.Schedule('VI', 4, rng)
    for _ in range(100):
        n = schedule.limit
        assert 1 <= n <= 7
        assert [schedule.tick(i % 2 == 0) for i in range(n-1)] == [0]*(n-1)
        assert schedule.tick(False) == 0 and schedule.tick(True) == 1


def test_words_stand_for_intensities_with_their_own_heldout_forms():
    levels = (48, 80, 90, 96, 102, 112, 144, 180)
    seen = [{ac.stimulus('text', n, held)['text'] for n in levels} for held in (False, True)]
    assert len(seen[0]) == len(levels) and seen[0].isdisjoint(seen[1])
    # A word alone has no scene. With a lever it has one place to press.
    assert 'scene' not in ac.stimulus('text', 96)
    assert ac.stimulus('text', 96, lever=True)['scene'] == ac.cue(ac.LEVER)
    assert ac.stimulus('text', 96, second=180)['text'] == 'bell lamp'
    # What is paired with either is a feeling: the strong intensity.
    for modality in ac.MODALITIES:
        assert ac.stimulus(modality, 250) == dict(text='', scene=ac.cue(250))
    assert ac.stimulus('intensity', 96, True, 180) == dict(text='', scene=ac.cue(96, True, 180))


def test_assessment_generates_every_paradigm_in_each_modality_it_has():
    from Assessment import conditioning_battery
    tasks = sum(ac.SUITES, ())
    assert len(set(tasks)) == len(tasks) == 27
    # An animal's box is a map of intensities. Words are asked for.
    assert conditioning_battery() == tuple((task, 'intensity') for task in tasks)
    entries = conditioning_battery(modalities=ac.MODALITIES)
    assert len(entries) == len(set(entries)) == 50
    assert [task for task, _ in entries if _ == 'intensity'] == list(tasks)
    assert {task for task, modality in entries if modality == 'text'} == set(tasks) - set(ac.ARENAS + ac.PATHS)
    # Extinction of a paired stimulus and of a paid response, each schedule
    # of reinforcement, and the paradigms of one stimulus telling of another.
    assert {'extinction', 'operant-extinction', 'FR-1', 'FR-k', 'FI-k', 'VR', 'VI', 'acquisition',
            'discrimination', 'generalization', 'second-order', 'blocking', 'overshadowing',
            'inhibition', 'patterning'} <= set(tasks)
    assert conditioning_battery(tasks=['switch', 'steps', 'VI'], modalities=['text']) == (('VI', 'text'),)


@pytest.mark.parametrize('gamma', [.5, .7, .85])
def test_discount_is_lane_local_static_and_tape_free(gamma):
    from AttentionRF import SummitHeads
    heads = SummitHeads(4, 8, 1, 1)
    trace = ConditioningTrace(heads, 2, gamma)
    pointer = trace.z.data_ptr()
    inputs = torch.ones(2, 4, requires_grad=True)
    available = torch.ones(2, dtype=torch.bool)
    pressure = torch.ones(2)
    code = torch.ones(2, 8)/2
    head = torch.zeros(2, dtype=torch.long)
    trace.observe(heads, inputs, code, head, pressure/2, available)
    assert not trace.z.requires_grad and not hasattr(trace, 'previous')
    assert torch.equal(trace.z, inputs.detach()/2)
    trace.direction.fill_(1.)
    trace.reset([True, False])
    assert not trace.direction[0].any() and trace.direction[1].eq(1).all()
    assert not trace.mass[0] and trace.mass[1] == .5
    for i in range(1, 9):
        trace.observe(heads, inputs, code, head, pressure/2, ~available)
        assert not trace.z[0].any() and trace.z[1, 0].item() == pytest.approx(gamma**i/2)
        assert trace.mass[1].item() == pytest.approx(gamma**i/2)
        assert trace.direction[1, 0, 0].item() == pytest.approx(gamma**i)
        assert trace.z.data_ptr() == pointer
    with pytest.raises(ValueError):
        ConditioningTrace(heads, 2, .86)


@torch.no_grad()
def test_animal_band_and_reward_reach_delayed_motor_weights(tmp_path):
    a = ac.Animal(tmp_path, .7)
    try:
        m = a.model
        assert len(m._concept_owner()._order_caps()) == 1
        assert tuple(m.inputSpace.scene_shape) == (32, 32, 1)
        control = m.attention.control
        catalogue = Path(ac.__file__).resolve().parents[1]/'data/lessons/operator-ages.json'
        for entry in json.loads(catalogue.read_text()):
            name = entry['operator']
            if entry['age'] >= 1.50 and name in control.rule_names:
                assert not control.runs(name)
        assert m.no_backprop and m.attention.network.sigma_pi_critic
        assert not hasattr(m.outputSpace, 'conditioning_motor')
        assert not hasattr(m.outputSpace, 'conditioned_response')
        assert 'conditioningMotor' not in (tmp_path/'conditioning.xml').read_text()
        owner = m._concept_owner()
        assert owner.percept_delay
        sigma = owner.order_zero.candidate_weight
        heads = m.attention.network.downward
        assert not hasattr(m.attention.network, 'motor')
        stage = heads.stages[-1]
        params = (sigma, stage.sigma.candidate_weight, stage.sigma.rf_weights,
                  stage.pi.rf_weights, stage.pi.candidate_weight)
        start = [p.clone() for p in params]
        assert not stage.sigma.rf_weights.any()
        emitted = []
        for _ in range(24):
            a.reset()
            step = a.see(ac.cue(96), learn=True)
            if step.strength > 0:
                emitted.append(step.address)
        assert len(set(emitted)) > 1
        assert all(m.where_registry.slices['scene'][0] <= x < m.where_registry.slices['scene'][1]
                   for x in emitted)
        a.reset()
        scene = ac.frame({(3, 3): 96, (4, 3): 180, (7, 6): 250})
        a.see(scene)
        field = m._last_understanding.sentence_records[-1].understanding_field
        assert field.evidence.abs().sum() > 0
        assert field.where.size(1) > len(scene)
        assert m.conceptualSpace.subspace._concept_activations.abs().sum() > 0
        a.reset()
        a.see(scene, learn=True)
        idea = m._last_understanding.sentence_records[0].scene_idea
        assert idea is not None and idea.abs().sum() > 0
        assert len(m.symbolSpace.ltm_store) > 0
        for _ in range(32):
            a.reset()
            stroke = a.see(ac.cue(96), learn=True)
            assert m.training and a.session.only is None
            a.reward(stroke, 1.)
        from architecture import WHERE_WIRES
        from MotorCortex import address_start
        end = address_start(owner)
        assert not torch.equal(stage.sigma.rf_weights[end-WHERE_WIRES:end],
                               start[2][end-WHERE_WIRES:end])
        for p, prior in zip(params, start):
            assert not torch.equal(p, prior)
            assert not p.requires_grad and p.grad is None
        trace = a.session.conditioning
        trace.z.fill_(1)
        trace.mass.fill_(1)
        m.dispatch_per_row_reset([True])
        assert not trace.z.any() and not trace.mass.any() and not trace.direction.any()
    finally:
        a.model.End()


def test_a_path_is_paid_whole_and_a_graded_move_by_its_nearness():
    rng = random.Random()
    for held in (False, True):
        for distance in (1, 2, 4):
            for _ in range(50):
                w = ac.Walk(distance, held, rng)
                assert w.agent[0] % 2 == int(held)
                check(w.scene()['scene'])
                # Unit steps in the one direction reach the pellet and are paid once, at the end.
                assert [w.step(w.direction) for _ in range(distance)] == [None]*(distance-1) + [1.]
                assert w.won and w.agent == w.pellet
                with pytest.raises(ValueError, match='over'):
                    w.step(w.direction)
                # One wrong move ends the trial with nothing.
                w = ac.Walk(distance, held, rng)
                assert w.step((w.direction+1) % 4) == 0. and w.done and not w.won
    # Nearness is the pyramid match over the map: one at the pellet and
    # halving with each doubling of the cell the two share.
    assert ac.nearness((8, 8), (8, 8)) == 1
    assert ac.nearness((9, 9), (8, 8)) == pytest.approx(.5)
    assert ac.nearness((11, 10), (8, 8)) == pytest.approx(.25)
    assert ac.nearness((31, 31), (0, 0)) == pytest.approx(1/32)
    w = ac.Walk(2, False, rng)
    near = w.step(w.direction, graded=True)
    assert near is not None and not w.done
    assert w.step(w.direction, graded=True) == 1 and w.won


def test_sixteen_lanes_are_one_animal_shaped_step_by_step(tmp_path):
    result = ac.battery(tmp_path, rounds=4, batch=16, tasks=['steps', 'chain', 'VI', 'approach'], longest=2)
    assert result['batch'] == 16 and result['checkpoint'] == 'student.ckpt'
    tasks = {r['task']: r for r in result['results']}
    for r in tasks.values():
        assert r['lanes'] == 16 and r['reload_parity'] and r['original'] == r['restored']
        # One answer for each lane from the one saved mind.
        assert all(len(probe['strength']) == 16 for probe in r['original'])
    steps = tasks['steps']
    assert steps['reward'] == 'pellet' and steps['window'] == 20
    assert sum(row['trials'] for row in steps['training_by_steps'].values()) == 4*16
    # Two steps are asked only once one step has met its criterion.
    assert steps['steps_required'] == 1 + len([m for m in steps['criteria_met'] if m['steps'] < 2])
    assert set(steps['success_by_steps']) == {'1', '2'}
    assert tasks['chain']['training_steps'] == 2*4*16
    assert tasks['VI']['training_steps'] == 2*4*16 and tasks['VI']['extinction_trials'] == 4
    # One set of weights: a single student was built for the sixteen lanes.
    xml = (tmp_path/'conditioning.xml').read_text()
    assert '<batchSize>16</batchSize>' in xml


def test_teacher_makes_one_animal_mind_of_the_whole_battery(tmp_path):
    result = ac.main(['--train', '--eval', '--rounds', '3', '--horizon', '2',
                      '--modalities', *ac.MODALITIES, '--output', str(tmp_path)])
    assert json.loads((tmp_path/'report.json').read_text()) == result
    from Assessment import conditioning_battery
    entries = conditioning_battery(modalities=ac.MODALITIES)
    assert [(r['task'], r['modality']) for r in result['results']] == list(entries)
    assert [tuple(entry) for entry in result['battery']] == list(entries)
    # One mind, saved once, and no age was asked of it.
    assert result['checkpoint'] == 'student.ckpt' and (tmp_path/'student.ckpt').is_file()
    assert not result['isolated'] and not list(tmp_path.glob('age-*'))
    tasks = {(r['task'], r['modality']): r for r in result['results']}
    for r in tasks.values():
        assert r['reload_parity'] and r['original'] == r['restored']
        assert r['training_steps'] >= 3 and r['steps_per_second'] > 0
    seen = result['observed']
    for modality in ac.MODALITIES:
        # Every schedule paid by its own rule and then paid nothing.
        for name in ac.SCHEDULES:
            row = seen[name][modality]
            assert row['schedule'] == name and row['extinction_trials'] == 3
            assert row['training_steps'] == 6
        assert seen['operant-extinction'][modality]['extinction_trials'] == 3
        assert tasks['operant-extinction', modality]['spontaneous_recovery'] is not None
        # Every CS-CR paradigm paired what it pairs and withheld what it withholds.
        assert seen['acquisition'][modality]['paired_trials'] == 3
        assert seen['extinction'][modality] == dict(training_steps=9, paired_trials=3,
                                                    second_order_trials=0, unpaired_trials=3)
        assert seen['discrimination'][modality]['unpaired_trials'] == 3
        assert seen['second-order'][modality]['second_order_trials'] == 3
        assert seen['inhibition'][modality]['unpaired_trials'] == 3
        assert seen['patterning'][modality]['paired_trials'] == 6
        assert tasks['extinction', modality]['spontaneous_recovery'] is not None
    assert tasks['switch', 'intensity']['chance_baseline'] == pytest.approx(1/25)


def test_teacher_command_line_trains_animus_on_its_battery_and_refuses_an_age(tmp_path, monkeypatch, capsys):
    import Teacher as teacher
    calls = []
    monkeypatch.setattr(teacher.Teacher, 'condition', classmethod(
        lambda cls, output, **options: calls.append((output, options)) or
        dict(checkpoint='student.ckpt', results=[], wall_seconds=0.)))
    assert teacher.main(['--personality', 'Animus', '--output', str(tmp_path)]) == 0
    assert calls == [(tmp_path, dict(seed=0, rounds=12, batch=16))]
    for refused in (['--target', '1.0'], ['--gate'], ['--teach-stages']):
        with pytest.raises(SystemExit):
            teacher.main(['--personality', 'Animus', *refused])
    capsys.readouterr()
    assert len(calls) == 1


def test_a_child_can_be_given_the_protocols_it_shares_with_an_animal():
    from Assessment import assess_conditioning
    from Teacher import Teacher
    model = Teacher.student(personality='early')
    try:
        opened = set(model.attention.control.enabled_tree_operators())
        rows = assess_conditioning(model, tasks=('habituation', 'acquisition'), rounds=3)
        assert [(r['task'], r['modality']) for r in rows] == [
            ('habituation', 'intensity'), ('habituation', 'text'),
            ('acquisition', 'intensity'), ('acquisition', 'text')]
        assert all(r['training_steps'] >= 3 for r in rows)
        # The child is as it was built: nothing explores and no operator closed.
        assert not model.attention.network.downward.exploring
        assert set(model.attention.control.enabled_tree_operators()) == opened
        assert float(model.age.item()) == 0
    finally:
        model.End()


def test_animus_keep_in_mind_enables_memory_operators_and_auto_store(tmp_path):
    from Assessment import conditioning_battery
    entries = conditioning_battery(modalities=ac.MODALITIES)
    assert ('keep-in-mind', 'intensity') in entries
    assert ('keep-in-mind', 'text') in entries
    animal = ac.Animal(tmp_path, .7)
    try:
        control = animal.model.attention.control
        enabled = set(control.enabled_tree_operators())
        assert {'activate', 'recall'} <= enabled
        assert float(animal.model.surprise_remember_threshold) == 0.0
        for modality in ac.MODALITIES:
            row = ac.present(animal, 'keep-in-mind', modality, 3, 2, 2, 0)
            assert row['memory_trials'] == 3 and row['delay'] == 2
            assert row['training_steps'] >= 3
            assert row['ltm_entries'] >= 0
    finally:
        animal.model.End()
