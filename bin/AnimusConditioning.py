"""Nonverbal conditioning protocols for a single-order Animus."""
import argparse
import json
import random
from pathlib import Path
from typing import NamedTuple
from time import perf_counter
from xml.etree import ElementTree as ET

import torch

from Teacher import Teacher


def recipe(source, directory):
    xml = ET.parse(source)
    arch = xml.find('architecture')
    if arch.findtext('conceptLayers') != '1':
        raise ValueError('conditioning requires one conceptual order')
    arch.find('sceneShape').text = '32 32 1'
    for name in ('perceptDelay', 'training/noBackprop', 'training/sigmaPiCostCritic'):
        parent, _, tag = name.rpartition('/')
        block = arch.find(parent) if parent else arch
        if block.find(tag) is None:
            ET.SubElement(block, tag)
        block.find(tag).text = 'true'
    language = xml.find('SymbolSpace/language')
    ET.SubElement(language, 'rulesAvailable').text = 'look enqueue act done'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'conditioning.xml'
    xml.write(path)
    return path

ACTIONS = ('up', 'down', 'left', 'right', 'stay')
DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))
ARENAS = ('approach', 'beacon', 'switch')
OPERANT = ('positive', 'omission', 'shaping', 'control', 'chain', 'FR-1', 'FR-k', 'FI-k', 'VR')
CLASSICAL = ('acquisition', 'generalization', 'discrimination', 'second-order', 'blocking', 'overshadowing')
SUITES = (('habituation', 'sensitization'), CLASSICAL, OPERANT, ARENAS)


class Stroke(NamedTuple):
    action: int
    strength: float
    address: int


class Animal:
    """Teacher owns creation and restoration. No task labels enter the reader."""

    def __init__(self, directory, gamma, checkpoint=None, *, explore=True):
        self.model = Teacher.student(personality='Animus', output=directory,
                                     conditioning=True, checkpoint=checkpoint)
        control = self.model.attention.control
        active = {name for name in control.rule_names if control.runs(name)}
        active.update(control.enabled_tree_operators())
        if active - {'look', 'enqueue', 'act', 'done'} or 'act' not in active:
            raise ValueError(f'unexpected conditioning operators {active}')
        self.session = self.model.getOptimizer()
        self.session.begin_conditioning(gamma, explore=explore)
        self.steps = 0
        self.training_steps = self.emitted = self.training_emitted = 0

    def reset(self):
        self.model.dispatch_per_row_reset([True])

    @torch.no_grad()
    def see(self, scene, *, learn=False, origin=(16, 16)):
        """Return the strongest actual stroke and its native scene address."""
        self.steps += 1
        model = self.model
        self.training_steps += int(learn)
        model.train(learn)
        model.begin_presentation()
        source = model.inputSpace.prepInput([dict(text='', scene=scene)])
        if learn:
            model.runBatch(train=True, optimizer=self.session, batchSize=1, split='train',
                           batch_override=(source, source.new_empty(1, 0)))
            reading = model._last_understanding
        else:
            reading = model.understand(source)
        motor = reading.motor_cortex
        if motor is None:
            raise RuntimeError('no motor cortex in scene reading')
        power = motor.motor_activity
        if not power.numel() or not power.any():
            return Stroke(4, 0., -1)
        self.emitted += 1
        self.training_emitted += int(learn)
        strength, slot = power[:, 0].amax(0).max(0)
        registry = model.where_registry
        address = int(registry.decode(motor.wires[0, slot]))
        lo, hi = registry.slices['scene']
        if not lo <= address < hi:
            return Stroke(4, float(strength), address)
        x, y, _ = registry.place(address).tolist()
        x0, y0, _ = registry.boxes['scene'][0]
        dx, dy = x-x0-origin[0], y-y0-origin[1]
        if abs(dx) > abs(dy):
            action = 3 if dx > 0 else 2
        else:
            action = 1 if dy > 0 else 0 if dy < 0 else 4
        return Stroke(action, float(strength), address)

    def reward(self, decision, value):
        self.session.reinforce(value - decision.strength)

    def probe(self, scene):
        self.reset()
        return self.see(scene).strength

    def replay(self, scenes):
        self.reset()
        return [self.see(scene) for scene in scenes]


def frame(pixels):
    if not pixels or any(not (0 <= x < 32 and 0 <= y < 32 and 1 <= v <= 255)
                         for (x, y), v in pixels.items()):
        raise ValueError('invalid sensory frame')
    return [[x, y, 0, v] for (x, y), v in sorted(pixels.items())]


def shifted(p, delta):
    return (p[0]+delta[0], p[1]+delta[1])


class Arena:
    """The two partitions own different start columns and wall footprints."""

    def __init__(self, task, held, rng, bright):
        if task not in ARENAS:
            raise ValueError(task)
        self.task = task
        x, y = rng.randrange(4 + int(held), 28, 2), rng.randrange(4, 28)
        self.start = self.agent = (x, y)
        # Reflect both axes independently. A fixed motor command cannot
        # solve a translated copy. Even wall offsets preserve split parity.
        dx, dy = rng.choice((-1, 1)), rng.choice((-1, 1))
        self.walls = {(x-2*dx, y+i) for i in range(-1, 2)} | {(x+2*dx, y-2*dy)}
        self.hazard = (x, y+dy)
        self.beacon = (x-dx, y-dy)
        self.bright = bright
        self.switch = (x+dx, y)
        self.unlocked = task != 'switch'
        self.a, self.b = (x, y-dy), self.switch
        if task == 'switch':
            self.a = (x+dx, y-dy)
        self.goal = self.b if task == 'beacon' and not bright else self.a
        self.ended = False

    def scene(self):
        pixels = dict.fromkeys(self.walls, 40)
        pixels[self.hazard] = 86
        if self.task == 'beacon':
            pixels[self.beacon] = 230 if self.bright else 65
            pixels[self.b] = 195
        if self.unlocked:
            pixels[self.a] = 170
        else:
            pixels[self.switch] = 130
        # An occupied tile displays the animal until it leaves.
        pixels[self.agent] = 255
        return frame(pixels)

    def transition(self, position, unlocked, action):
        candidate = shifted(position, DELTAS[action])
        if candidate in self.walls or any(i not in range(32) for i in candidate):
            candidate = position
        unlocked = unlocked or candidate == self.switch
        reward = 0
        if candidate == self.hazard or (self.task == 'beacon' and candidate in (self.a, self.b)
                                        and candidate != self.goal):
            reward = -1
        elif unlocked and candidate == self.goal:
            reward = 1
        return candidate, unlocked, reward

    def step(self, action):
        if action not in range(len(ACTIONS)):
            raise ValueError('invalid action')
        if self.ended:
            raise ValueError('episode is over')
        self.agent, self.unlocked, reward = self.transition(self.agent, self.unlocked, action)
        self.ended = bool(reward)
        return reward

    def chance(self, horizon):
        # Uniform random walk, absorbing successes and failures. Evaluation
        # only. Nothing about future locations enters the motor policy.
        from collections import defaultdict
        mass, success = {(self.start, self.task != 'switch'): 1.}, 0.
        for _ in range(horizon):
            following = defaultdict(float)
            for (p, opened), probability in mass.items():
                for action in range(5):
                    q, state, reward = self.transition(p, opened, action)
                    if reward == 1:
                        success += probability/5
                    elif not reward:
                        following[q, state] += probability/5
            mass = following
        return success


class Schedule:
    def __init__(self, kind, k, rng):
        if k < 2 or kind not in ('FR-1', 'FR-k', 'FI-k', 'VR'):
            raise ValueError('invalid reinforcement schedule')
        self.kind, self.k, self.rng = kind, k, rng
        self.restart()

    def restart(self):
        self.elapsed = self.count = 0
        self.limit = (1 if self.kind == 'FR-1' else
                      self.rng.randint(1, 2*self.k-1) if self.kind == 'VR' else self.k)

    def tick(self, response):
        self.elapsed += 1
        self.count += int(response)
        progress = self.elapsed if self.kind == 'FI-k' else self.count
        if response and progress >= self.limit:
            self.restart()
            return 1.
        return 0.


def cue(level, held=False, second=None):
    # Even/odd columns and intensities identify disjoint stimulus sets.
    i = int(held)
    pixels = {(8+i, 8): level+i}
    if second is not None:
        pixels[16+i, 8] = second+i
    return frame(pixels)


def navigate(animal, task, rounds, horizon, seed):
    def trial(train, held):
        layouts = random.Random(f'{seed}-{task}-{held}')
        wins = harms = unlocks = 0
        chance = 0.
        for episode in range(rounds):
            arena = Arena(task, held, layouts, episode % 2 == 0)
            animal.reset()
            chance += arena.chance(horizon)
            for _ in range(horizon):
                decision = animal.see(arena.scene(), learn=train, origin=arena.agent)
                reward = arena.step(decision.action)
                if train:
                    animal.reward(decision, reward)
                if reward:
                    wins += reward == 1
                    harms += reward < 0
                    break
            unlocks += arena.unlocked and task == 'switch'
        return wins/rounds, harms/rounds, unlocks/rounds, chance/rounds
    before = trial(False, False)
    training = trial(True, False)
    post = trial(False, False)
    test = trial(False, True)
    return dict(baseline_accuracy=before[0], post_train_accuracy=post[0], heldout_accuracy=test[0],
                training_success_rate=training[0], training_negative_rate=training[1],
                chance_baseline=test[3], heldout_negative_rate=test[1], heldout_unlock_rate=test[2]
                if task == 'switch' else None, horizon=horizon)


def orient(animal, task, rounds):
    def present(level, learn=False, held=False):
        stroke = animal.see(cue(level, held), learn=learn)
        if learn:
            animal.reward(stroke, float(level == 250))
        return stroke.strength

    animal.reset()
    before = present(96)
    animal.reset()
    series = [present(96, True) for _ in range(rounds)]
    adapted = present(96)
    salient = transfer = None
    if task == 'sensitization':
        salient = present(250, True)
        transfer = [present(96, True) for _ in range(rounds)]
    animal.reset()
    return dict(response_before=before, response_after=adapted if transfer is None else transfer[0],
                heldout_response=present(96, held=True), neutral_curve=series,
                adapted_response=adapted, salient_response=salient, transfer_curve=transfer)


def pavlov(animal, task, rounds):
    def stimulus(which, held=False):
        if which == 'AB':
            return cue(96, held, 180)
        if which == 'B':
            i = int(held)
            return frame({(16+i, 8): 180+i})
        return cue(which, held)

    def response(which, held=False):
        return animal.probe(stimulus(which, held))

    def pair(which, outcome):
        animal.reset()
        cs = animal.see(stimulus(which), learn=True)
        if outcome == 'US':
            animal.see(cue(250), learn=True)
            reward = 1.
        elif outcome == 'CS':
            reward = animal.see(cue(96), learn=True).strength
        else:
            reward = 0.
        animal.reward(cs, reward)

    probe = 'B' if task in ('blocking', 'overshadowing', 'second-order') else 96
    before = response(probe)
    if task != 'overshadowing':
        for _ in range(rounds):
            pair(96, 'US')
            if task == 'discrimination':
                pair('B', None)
    if task in ('blocking', 'overshadowing', 'second-order'):
        for _ in range(rounds):
            if task == 'second-order':
                pair('B', 'CS')
            else:
                pair('AB', 'US')
    post = response(probe)
    result = dict(response_before=before, response_after=post, heldout_response=response(probe, True),
                  response_A=response(96), response_B=response('B'))
    if task == 'generalization':
        result['heldout_gradient'] = {str(level+1): response(level, True)
                                      for level in (48, 80, 90, 96, 102, 112, 144)}
    if task == 'acquisition':
        for _ in range(rounds):
            pair(96, None)
        extinct = response(96)
        animal.reset()
        animal.model.sleep(max_repeats=1, transition_steps=1, optimizer=animal.session)
        animal.model.eval()
        resting = response(96)
        result.update(extinction_drop=post-extinct, spontaneous_recovery=resting-extinct,
                      after_extinction=extinct, after_sleep=resting)
    return result


def operant(animal, task, rounds, k, seed):
    rng = random.Random(f'{seed}-{task}')
    schedule = Schedule(task if task in ('FR-k', 'FI-k', 'VR') else 'FR-1', k, rng)

    def press(level, held):
        return int(animal.see(cue(level, held)).action == 0)

    def measure(held):
        animal.reset()
        first = press(96, held)
        if task == 'chain':
            return float(first and animal.see(cue(180, held)).action == 3)
        if task == 'control':
            animal.reset()
            return .5*(first + 1-press(180, held))
        return float(first)

    before = measure(False)
    rewarded = hits = 0
    animal.reset()
    for i in range(rounds):
        if task == 'chain':
            animal.reset()
        delta = task == 'control' and i % 2
        action = animal.see(cue(180 if delta else 96), learn=True)
        hit = action.action == 0
        hits += hit
        if task == 'chain':
            animal.reward(action, 0.)
            if not hit:
                continue
            action = animal.see(cue(180), learn=True)
            reward = float(action.action == 3)
        elif task == 'shaping':
            # Moving, then vertical movement, then the final upward response.
            accepted = ((0, 1, 2, 3), (0, 1), (0,))[3*i//rounds]
            reward = float(action.action in accepted)
        else:
            reward = schedule.tick(hit and not delta)
        rewarded += reward
        animal.reward(action, reward)
    post = measure(False)
    result = dict(baseline_accuracy=before, post_train_accuracy=post, heldout_accuracy=measure(True),
                  chance_baseline=.04 if task == 'chain' else .5 if task == 'control' else .2,
                  initial_responses=hits, reinforcers=rewarded)
    if task == 'control':
        for label, level in (('SD', 96), ('S_delta', 180)):
            animal.reset()
            result[label] = press(level, True)
    if task == 'omission':
        animal.reset()
        for _ in range(rounds):
            animal.reward(animal.see(cue(96), learn=True), 0.)
        result['extinction_drop'] = post - measure(False)
    return result


def probes(task):
    if task in ARENAS:
        return [Arena(task, True, random.Random(task), bright).scene() for bright in (True, False)]
    return [cue(96, True), cue(180, True), cue(96, True, 180)]


@torch.no_grad()
def run_task(directory, task, rounds, horizon, k, seed, gamma):
    import gc
    start = perf_counter()
    suite = next(i for i, names in enumerate(SUITES, 1) if task in names)
    animal = Animal(directory, gamma, explore=suite >= 3)
    result = dict(suite=suite, task=task, rounds=rounds, baseline_accuracy=None,
                  post_train_accuracy=None, heldout_accuracy=None, chance_baseline=None,
                  extinction_drop=None, spontaneous_recovery=None)
    model = animal.model
    tracked = dict(order_zero=model._concept_owner().order_zero.candidate_weight,
                   drive=model.attention.network.motor.drive.candidate_weight,
                   selection=model.outputSpace.motor_network.select_bias,
                   query=model.attention.network.motor.query.candidate_weight)
    before = {name: p.clone() for name, p in tracked.items()}
    path = directory/'student.ckpt'
    try:
        if suite == 1:
            metrics = orient(animal, task, rounds)
        elif suite == 2:
            metrics = pavlov(animal, task, rounds)
        elif suite == 3:
            metrics = operant(animal, task, rounds, k, seed)
        else:
            metrics = navigate(animal, task, rounds, horizon, seed)
        result.update(metrics, training_steps=animal.training_steps, emitted_steps=animal.emitted,
                      training_emitted=animal.training_emitted,
                      parameter_l1_change={name: float((p-before[name]).abs().sum())
                                           for name, p in tracked.items()})
        steps = animal.steps
        elapsed = perf_counter()-start
        animal.reset()
        Teacher.save_checkpoint(animal.model, path)
        expected = animal.replay(probes(task))
    finally:
        animal.model.End()
    del animal, model, tracked, before
    gc.collect()
    restored = Animal(directory, gamma, path, explore=suite >= 3)
    try:
        actual = restored.replay(probes(task))
    finally:
        restored.model.End()
    result.update(reload_parity=actual == expected, original=[s._asdict() for s in expected],
                  restored=[s._asdict() for s in actual], steps=steps, steps_per_second=steps/elapsed,
                  wall_seconds=perf_counter()-start, protocol_seconds=elapsed)
    return result


def battery(output, rounds=12, horizon=5, k=3, seed=0, gamma=.7, tasks=None):
    if rounds < 3 or horizon < 2 or k < 2 or not .5 <= gamma <= .85:
        raise ValueError('need at least three rounds, two steps, k >= 2 and gamma in [0.5, 0.85]')
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    report = dict(rounds=rounds, horizon=horizon, k=k, seed=seed, gamma=gamma, results=[])
    for task in tasks or sum(SUITES, ()):
        result = run_task(directory, task, rounds, horizon, k, seed, gamma)
        report['results'].append(result)
        report['wall_seconds'] = perf_counter()-started
        (directory/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(result), flush=True)
        if not result['reload_parity']:
            raise RuntimeError(f'{task} responses changed on reload')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', required=True)
    parser.add_argument('--eval', action='store_true', required=True)
    parser.add_argument('--output', type=Path, default=Path('output/animus'))
    parser.add_argument('--tasks', nargs='+', choices=sum(SUITES, ()))
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gamma', type=float, default=.7)
    args = vars(parser.parse_args(argv))
    args.pop('train')
    args.pop('eval')
    return battery(**args)


if __name__ == '__main__':
    main()
