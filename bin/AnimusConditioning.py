"""Conditioning protocols for a single-order Animus.

The battery is the animal's whole education. ``Assessment.conditioning_battery``
generates it (every protocol, in each modality it has) and
``Teacher.condition`` trains one Animus through it. No age gates it.

A stimulus is an intensity (one pixel of the scene) or a word of the text.
The unconditioned stimulus is a strong intensity in both, so a word is
conditioned as a word paired with a feeling. A response is the model's own
stroke. A word has no place in the scene to press, so the operant
protocols show a lever with it."""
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
    ET.SubElement(language, 'rulesAvailable').text = 'look act done'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'conditioning.xml'
    xml.write(path)
    return path

ACTIONS = ('up', 'down', 'left', 'right', 'stay')
DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))
ARENAS = ('approach', 'beacon', 'switch')
SCHEDULES = ('FR-1', 'FR-k', 'FI-k', 'VR', 'VI')
OPERANT = ('positive', 'omission', 'shaping', 'control', 'chain', 'operant-extinction', *SCHEDULES)
CLASSICAL = ('acquisition', 'extinction', 'generalization', 'discrimination', 'second-order', 'blocking',
             'overshadowing', 'inhibition', 'patterning')
SUITES = (('habituation', 'sensitization'), CLASSICAL, OPERANT, ARENAS)
MODALITIES = ('intensity', 'text')
# One word for each intensity a protocol names. The held-out form of a word
# is its capital, as the held-out form of an intensity is one level and one
# column away. The gradient's words share fewer letters as they go from 96.
WORDS = {96: 'bell', 180: 'lamp', 48: 'coat', 80: 'boat', 90: 'bolt', 102: 'belt', 112: 'tell', 144: 'tall'}
LEVER = 60


class Stroke(NamedTuple):
    action: int
    strength: float
    address: int


class Animal:
    """Teacher owns creation and restoration. No task labels enter the reader."""

    def __init__(self, directory, gamma, checkpoint=None, *, explore=True, model=None):
        """``model`` is a student another caller made (a child's, for the
        protocols the two share); it is left as it was built."""
        self.model = model if model is not None else Teacher.student(
            personality='Animus', output=directory, conditioning=True, checkpoint=checkpoint)
        control = self.model.attention.control
        active = {name for name in control.rule_names if control.runs(name)}
        active.update(control.enabled_tree_operators())
        # An animal has these three alone. A child brought to a shared
        # protocol keeps whatever its age has opened.
        if 'act' not in active or (model is None and active - {'look', 'act', 'done'}):
            raise ValueError(f'unexpected conditioning operators {active}')
        self.session = self.model.getOptimizer()
        self.session.begin_conditioning(gamma, explore=explore)
        self.steps = 0
        self.training_steps = self.emitted = self.training_emitted = 0

    def reset(self):
        self.model.dispatch_per_row_reset([True])

    @torch.no_grad()
    def explore(self, on):
        """Motor exploration is of training alone, and of the protocols with a response to find."""
        self.model.attention.network.motor.exploring = bool(on)

    @torch.no_grad()
    def see(self, scene, *, learn=False, origin=(16, 16)):
        """Return the strongest actual stroke and its native scene address.

        ``scene`` is a frame of pixels or a whole stimulus (words, a frame or both)."""
        stimulus = scene if isinstance(scene, dict) else dict(text='', scene=scene)
        self.steps += 1
        model = self.model
        self.training_steps += int(learn)
        model.train(learn)
        model.begin_presentation()
        source = model.inputSpace.prepInput([stimulus])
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
        if k < 2 or kind not in SCHEDULES:
            raise ValueError('invalid reinforcement schedule')
        self.kind, self.k, self.rng = kind, k, rng
        self.restart()

    def restart(self):
        self.elapsed = self.count = 0
        self.limit = (1 if self.kind == 'FR-1' else
                      self.rng.randint(1, 2*self.k-1) if self.kind in ('VR', 'VI') else self.k)

    def tick(self, response):
        self.elapsed += 1
        self.count += int(response)
        progress = self.elapsed if self.kind in ('FI-k', 'VI') else self.count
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


def word(level, held=False):
    name = WORDS[level]
    return name.capitalize() if held else name


def stimulus(modality, level, held=False, second=None, *, lever=False):
    """One presentation. The strongest intensity (250) is the unconditioned
    stimulus and is an intensity in every modality."""
    if modality not in MODALITIES:
        raise ValueError(modality)
    if modality == 'intensity' or level == 250:
        return dict(text='', scene=cue(level, held, second))
    text = word(level, held) if second is None else f'{word(level, held)} {word(second, held)}'
    return dict(text=text, scene=cue(LEVER, held)) if lever else dict(text=text)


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


def orient(animal, task, rounds, modality='intensity'):
    def present(level, learn=False, held=False):
        stroke = animal.see(stimulus(modality, level, held), learn=learn)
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


def pavlov(animal, task, rounds, modality='intensity'):
    """The CS-CR paradigms. A is 96 and B is 180, each alone or together."""
    def shown(which, held=False):
        if which == 'AB':
            return stimulus(modality, 96, held, 180)
        if which == 'B':
            if modality == 'text':
                return stimulus(modality, 180, held)
            i = int(held)
            return dict(text='', scene=frame({(16+i, 8): 180+i}))
        return stimulus(modality, which, held)

    def response(which, held=False):
        return animal.probe(shown(which, held))

    def pair(which, outcome):
        animal.reset()
        cs = animal.see(shown(which), learn=True)
        if outcome == 'US':
            animal.see(stimulus(modality, 250), learn=True)
            reward = 1.
        elif outcome == 'CS':
            reward = animal.see(shown(96), learn=True).strength
        else:
            reward = 0.
        animal.reward(cs, reward)

    compound = task in ('blocking', 'overshadowing', 'second-order')
    probe = 'AB' if task in ('inhibition', 'patterning') else 'B' if compound else 96
    before = response(probe)
    trials = dict(US=0, CS=0, none=0)

    def run(which, outcome):
        pair(which, outcome)
        trials[outcome or 'none'] += 1

    if task in ('inhibition', 'patterning'):
        # A+ and AB-: B comes to tell against what A promises. With B+ as
        # well (negative patterning) neither alone tells of the compound.
        for _ in range(rounds):
            run(96, 'US')
            if task == 'patterning':
                run('B', 'US')
            run('AB', None)
    elif task != 'overshadowing':
        for _ in range(rounds):
            run(96, 'US')
            if task == 'discrimination':
                run('B', None)
    if compound:
        for _ in range(rounds):
            run('B', 'CS') if task == 'second-order' else run('AB', 'US')
    post = response(probe)
    result = dict(response_before=before, response_after=post, heldout_response=response(probe, True),
                  response_A=response(96), response_B=response('B'), response_AB=response('AB'))
    if task == 'generalization':
        result['heldout_gradient'] = {str(level+1) if modality == 'intensity' else word(level, True):
                                      response(level, True) for level in (48, 80, 90, 96, 102, 112, 144)}
    if task == 'extinction':
        for _ in range(rounds):
            run(96, None)
        extinct = response(96)
        animal.reset()
        animal.model.sleep(max_repeats=1, transition_steps=1, optimizer=animal.session)
        animal.model.eval()
        resting = response(96)
        result.update(extinction_drop=post-extinct, spontaneous_recovery=resting-extinct,
                      after_extinction=extinct, after_sleep=resting)
    result.update(paired_trials=trials['US'], second_order_trials=trials['CS'], unpaired_trials=trials['none'])
    return result


def operant(animal, task, rounds, k, seed, modality='intensity'):
    """Reinforcement of the model's own stroke. Every schedule ends in
    extinction: as many presentations again with nothing paid."""
    rng = random.Random(f'{seed}-{task}-{modality}')
    schedule = Schedule(task if task in SCHEDULES else 'FR-1', k, rng)

    def shown(level, held=False):
        return stimulus(modality, level, held, lever=True)

    def press(level, held):
        return int(animal.see(shown(level, held)).action == 0)

    def measure(held):
        animal.reset()
        first = press(96, held)
        if task == 'chain':
            return float(first and animal.see(shown(180, held)).action == 3)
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
        action = animal.see(shown(180 if delta else 96), learn=True)
        hit = action.action == 0
        hits += hit
        if task == 'chain':
            animal.reward(action, 0.)
            if not hit:
                continue
            action = animal.see(shown(180), learn=True)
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
                  initial_responses=hits, reinforcers=rewarded, schedule=schedule.kind)
    if task == 'control':
        for label, level in (('SD', 96), ('S_delta', 180)):
            animal.reset()
            result[label] = press(level, True)
    if task in ('omission', 'operant-extinction', *SCHEDULES):
        animal.reset()
        unpaid = 0
        for _ in range(rounds):
            stroke = animal.see(shown(96), learn=True)
            unpaid += stroke.action == 0
            animal.reward(stroke, 0.)
        extinct = measure(False)
        result.update(extinction_drop=post-extinct, extinction_responses=unpaid, extinction_trials=rounds)
        if task == 'operant-extinction':
            animal.reset()
            animal.model.sleep(max_repeats=1, transition_steps=1, optimizer=animal.session)
            animal.model.eval()
            result['spontaneous_recovery'] = measure(False)-extinct
    return result


def probes(task, modality='intensity'):
    if task in ARENAS:
        return [Arena(task, True, random.Random(task), bright).scene() for bright in (True, False)]
    lever = task in OPERANT
    return [stimulus(modality, 96, True, lever=lever), stimulus(modality, 180, True, lever=lever),
            stimulus(modality, 96, True, 180, lever=lever)]


def suite_of(task):
    return next(i for i, names in enumerate(SUITES, 1) if task in names)


def plan(tasks=None, modalities=None):
    """Every protocol in each modality asked for that it has. An animal's
    box is a map of intensities, so that alone is the default; words are
    given on request. Finding a way through a room is of the scene alone."""
    return tuple((task, modality) for task in (tasks or sum(SUITES, ()))
                 for modality in (modalities or MODALITIES[:1])
                 if modality == 'intensity' or task not in ARENAS)


def tracked(model):
    return dict(order_zero=model._concept_owner().order_zero.candidate_weight,
                drive=model.attention.network.motor.drive.candidate_weight,
                selection=model.outputSpace.motor_network.select_bias,
                query=model.attention.network.motor.query.candidate_weight)


@torch.no_grad()
def present(animal, task, modality, rounds, horizon, k, seed):
    """Train one animal through one protocol and measure it there."""
    start = perf_counter()
    suite = suite_of(task)
    result = dict(suite=suite, task=task, modality=modality, rounds=rounds, baseline_accuracy=None,
                  post_train_accuracy=None, heldout_accuracy=None, chance_baseline=None,
                  extinction_drop=None, spontaneous_recovery=None)
    parameters = tracked(animal.model)
    before = {name: p.clone() for name, p in parameters.items()}
    steps, trained, emitted, issued = animal.steps, animal.training_steps, animal.emitted, animal.training_emitted
    animal.explore(suite >= 3)
    if suite == 1:
        metrics = orient(animal, task, rounds, modality)
    elif suite == 2:
        metrics = pavlov(animal, task, rounds, modality)
    elif suite == 3:
        metrics = operant(animal, task, rounds, k, seed, modality)
    else:
        metrics = navigate(animal, task, rounds, horizon, seed)
    elapsed = perf_counter()-start
    result.update(metrics, training_steps=animal.training_steps-trained, emitted_steps=animal.emitted-emitted,
                  training_emitted=animal.training_emitted-issued, steps=animal.steps-steps,
                  steps_per_second=(animal.steps-steps)/elapsed, protocol_seconds=elapsed,
                  parameter_l1_change={name: float((p-before[name]).abs().sum())
                                       for name, p in parameters.items()})
    return result


@torch.no_grad()
def reloaded(animal, directory, gamma, entries):
    """Save the mind, then ask it and its restored copy the same held-out things."""
    import gc
    path = directory/'student.ckpt'
    animal.reset()
    animal.explore(False)
    Teacher.save_checkpoint(animal.model, path)
    expected = {entry: animal.replay(probes(*entry)) for entry in entries}
    animal.model.End()
    gc.collect()
    restored = Animal(directory, gamma, path)
    try:
        restored.explore(False)
        actual = {entry: restored.replay(probes(*entry)) for entry in entries}
    finally:
        restored.model.End()
    return {entry: dict(reload_parity=actual[entry] == expected[entry],
                        original=[s._asdict() for s in expected[entry]],
                        restored=[s._asdict() for s in actual[entry]]) for entry in entries}


def observed(results):
    """What the training itself held of each paradigm: presentations
    paired, paid and unpaid, by protocol and modality."""
    seen = {}
    for r in results:
        row = seen.setdefault(r['task'], {})
        row[r['modality']] = dict(
            training_steps=r['training_steps'],
            **{key: r[key] for key in ('schedule', 'reinforcers', 'extinction_trials', 'paired_trials',
                                       'second_order_trials', 'unpaired_trials') if r.get(key) is not None})
    return seen


def battery(output, rounds=12, horizon=5, k=3, seed=0, gamma=.7, tasks=None, modalities=None, isolated=False):
    """Train on the battery and report it.

    One animal goes through every protocol in order and is saved once
    (``student.ckpt``): that is the animal mind. ``isolated`` instead gives
    each protocol a fresh animal, to measure one alone.
    """
    if rounds < 3 or horizon < 2 or k < 2 or not .5 <= gamma <= .85:
        raise ValueError('need at least three rounds, two steps, k >= 2 and gamma in [0.5, 0.85]')
    from Assessment import conditioning_battery
    entries = conditioning_battery(tasks=tasks, modalities=modalities)
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    report = dict(rounds=rounds, horizon=horizon, k=k, seed=seed, gamma=gamma, isolated=isolated,
                  battery=[list(entry) for entry in entries], results=[])

    def write(result):
        report['wall_seconds'] = perf_counter()-started
        report['observed'] = observed(report['results'])
        (directory/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(result), flush=True)

    animal = None
    try:
        for entry in entries:
            if animal is None:
                animal = Animal(directory, gamma)
            result = present(animal, *entry, rounds, horizon, k, seed)
            report['results'].append(result)
            if isolated:
                result.update(reloaded(animal, directory, gamma, [entry])[entry])
                animal = None
            write(result)
        if animal is not None:
            parity = reloaded(animal, directory, gamma, entries)
            animal = None
            for result in report['results']:
                result.update(parity[result['task'], result['modality']])
            report['checkpoint'] = 'student.ckpt'
            write(dict(checkpoint=str(directory/'student.ckpt'),
                       reload_parity=all(r['reload_parity'] for r in report['results'])))
    finally:
        if animal is not None:
            animal.model.End()
    changed = [f"{r['task']} ({r['modality']})" for r in report['results'] if not r['reload_parity']]
    if changed:
        raise RuntimeError(f'responses changed on reload: {", ".join(changed)}')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', required=True)
    parser.add_argument('--eval', action='store_true', required=True)
    parser.add_argument('--output', type=Path, default=Path('output/animus'))
    parser.add_argument('--tasks', nargs='+', choices=sum(SUITES, ()))
    parser.add_argument('--modalities', nargs='+', choices=MODALITIES)
    parser.add_argument('--isolated', action='store_true', help='a fresh animal for each protocol')
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gamma', type=float, default=.7)
    args = vars(parser.parse_args(argv))
    args.pop('train')
    args.pop('eval')
    return Teacher.condition(**args)


if __name__ == '__main__':
    main()
