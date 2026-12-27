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


@pytest.mark.parametrize('gamma', [.5, .7, .85])
def test_discount_is_lane_local_static_and_tape_free(gamma):
    trace = ConditioningTrace(torch.zeros(2, 4), 2, gamma)
    pointer = trace.z.data_ptr()
    inputs = torch.ones(2, 4, requires_grad=True)
    available = torch.ones(2, dtype=torch.bool)
    pressure = torch.ones(2)
    trace.advance(inputs, available, pressure, pressure/2)
    assert not trace.z.requires_grad and not hasattr(trace, 'previous')
    assert torch.equal(trace.z, inputs.detach()/4)
    trace.direction.fill_(1.)
    trace.reset([True, False])
    assert not trace.direction[0].any() and trace.direction[1].eq(1).all()
    assert not trace.selection[0] and trace.selection[1] == .5
    for i in range(1, 9):
        trace.advance(inputs, ~available, pressure, pressure/2)
        assert not trace.z[0].any() and trace.z[1, 0].item() == pytest.approx(gamma**i/4)
        assert trace.selection[1].item() == pytest.approx(gamma**i/2)
        assert trace.direction[1, 0, 0].item() == pytest.approx(gamma**i)
        assert trace.z.data_ptr() == pointer
    with pytest.raises(ValueError):
        ConditioningTrace(torch.zeros(2, 4), 2, .86)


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
        drive = m.attention.network.motor.drive.candidate_weight
        bias = m.outputSpace.motor_network.select_bias
        from architecture import WHERE_WIRES
        query = m.attention.network.motor.query
        first = len(query.rf_indices) - WHERE_WIRES
        assert query.seats[-1] >= first
        assert not query.candidate_weight[-1].any()
        params = (sigma, drive, bias, query.candidate_weight, query.rf_weights)
        start = [p.clone() for p in params]
        # No reward or answer target has ever been supplied.
        assert not drive.any()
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
        assert not torch.equal(query.candidate_weight[-1], start[3][-1])
        assert not torch.equal(query.rf_weights[first:], start[4][first:])
        for p, prior in zip(params, start):
            assert not torch.equal(p, prior)
            assert not p.requires_grad and p.grad is None
        trace = a.session.conditioning
        trace.z.fill_(1)
        trace.selection.fill_(1)
        m.dispatch_per_row_reset([True])
        assert not trace.z.any() and not trace.selection.any() and not trace.direction.any()
    finally:
        a.model.End()


def test_multiround_real_student_and_reload(tmp_path):
    result = ac.main(['--train', '--eval', '--rounds', '3', '--horizon', '2',
                      '--output', str(tmp_path)])
    assert json.loads((tmp_path/'report.json').read_text()) == result
    tasks = {r['task']: r for r in result['results']}
    assert len(tasks) == 20 and set(tasks) == set(sum(ac.SUITES, ()))
    for r in tasks.values():
        assert r['reload_parity'] and r['original'] == r['restored']
        assert r['training_steps'] >= 3 and r['steps_per_second'] > 0
    assert tasks['acquisition']['spontaneous_recovery'] is not None
    assert tasks['switch']['chance_baseline'] == pytest.approx(1/25)


@torch.no_grad()
def test_spatial_stroke_steers_from_same_operand_and_stays_in_box():
    from MotorCortex import MotorNetwork
    from WhereRegistry import WhereRegistry
    from architecture import WHERE_AXES, AXIS_WIRES

    registry = WhereRegistry([('text', 12), ('scene', (32, 32, 1), (2, 3, 1))])
    lo, hi = registry.slices['scene']
    operand = registry.band(torch.tensor([lo + 16*32 + 16]*3))
    command = torch.zeros(3, 2, WHERE_AXES, AXIS_WIRES)
    command[0, :, 0] = -1
    command[1, :, 0] = 1
    command[:, :, 2] = 1  # depth one, no movement possible
    moved, score = MotorNetwork.spatial_stroke(registry, operand, command.flatten(1), False)
    assert not score.any()
    assert registry.decode(moved).tolist() == [lo + 16*32, lo + 16*32 + 31, lo + 16*32 + 16]
    assert torch.equal(operand[0], operand[1])


def test_opposite_innovations_reverse_displacement_credit_only():
    from AttentionRF import ports
    from architecture import WHERE_WIRES
    query = ports(16, 2*WHERE_WIRES)
    trace = ConditioningTrace(query.candidate_weight, 2, .7)
    inputs = torch.ones(2, 16, requires_grad=True)
    trace.advance(inputs, torch.tensor([True, False]), torch.ones(2), torch.ones(2),
                  torch.ones(2, WHERE_WIRES), torch.zeros(2, WHERE_WIRES))
    assert not trace.direction.requires_grad and not trace.direction[1].any()
    positive, negative = {}, {}
    trace.steer(query, torch.tensor([1., 0.]), positive.__setitem__)
    trace.steer(query, torch.tensor([-1., 0.]), negative.__setitem__)
    for parameter in (query.candidate_weight, query.rf_weights):
        assert positive[parameter].any()
        assert torch.equal(positive[parameter], -negative[parameter])
    assert not positive[query.candidate_weight][query.seats < WHERE_WIRES].any()
    assert not positive[query.rf_weights][:-WHERE_WIRES].any()
