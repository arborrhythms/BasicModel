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


def recipe(source, directory, batch=1):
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
    # One lane for each animal presented together.
    arch.find('training/batchSize').text = str(int(batch))
    # Automatic store() keeps delayed retention single-step (activate or recall).
    surprise = arch.find('surpriseRememberThreshold')
    if surprise is None:
        surprise = ET.SubElement(arch, 'surpriseRememberThreshold')
    surprise.text = '0.0'
    language = xml.find('SymbolSpace/language')
    ET.SubElement(language, 'rulesAvailable').text = 'look act done activate recall'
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
# A path shaped a unit step at a time: one step to the pellet, and once
# that meets its criterion two, and so on.
PATHS = ('steps',)
# Delayed retention ("keep something in mind"): automatic store() with
# activate() or recall() (remember/forget join here when enabled).
MEMORY = ('keep-in-mind',)
SUITES = (('habituation', 'sensitization'), CLASSICAL, OPERANT, ARENAS, PATHS, MEMORY)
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


class Strokes(NamedTuple):
    """One presentation's strokes, a lane to each animal: ``[B]``."""
    action: torch.Tensor
    strength: torch.Tensor
    address: torch.Tensor

    def lane(self, i=0):
        return Stroke(int(self.action[i]), float(self.strength[i]), int(self.address[i]))


def mean(values):
    return float(torch.as_tensor(values).float().mean())


class Animal:
    """Teacher owns creation and restoration. No task labels enter the reader.

    ``batch`` lanes are presented together. They are one mind: the lanes
    share every weight and each has its own episode, trace and exploration.
    """

    def __init__(self, directory, gamma, checkpoint=None, *, explore=True, model=None, batch=1):
        """``model`` is a student another caller made (a child's, for the
        protocols the two share); it is left as it was built."""
        self.model = model if model is not None else Teacher.student(
            personality='Animus', output=directory, conditioning=True, checkpoint=checkpoint,
            batch_size=batch)
        control = self.model.attention.control
        active = {name for name in control.rule_names if control.runs(name)}
        active.update(control.enabled_tree_operators())
        # An animal uses conditioning + memory operators (store is automatic;
        # remember/forget join here when enabled). A child brought to a shared
        # protocol keeps whatever its age has opened.
        allowed = {'look', 'act', 'done', 'activate', 'recall', 'store', 'remember', 'forget'}
        if 'act' not in active or (model is None and active - allowed):
            raise ValueError(f'unexpected conditioning operators {active}')
        self.batch = int(batch)
        self.session = self.model.getOptimizer()
        self.session.begin_conditioning(gamma, self.batch, explore=explore)
        self.outcome = torch.zeros(self.batch)
        self.steps = 0
        self.training_steps = self.emitted = self.training_emitted = 0

    def reset(self):
        self.outcome.zero_()
        self.model.dispatch_per_row_reset([True]*self.batch)

    def explore(self, on):
        """Motor exploration is of training alone, and of the protocols with a response to find."""
        self.model.attention.network.downward.exploring = bool(on)

    @torch.no_grad()
    def present(self, stimuli, *, learn=False, origin=(16, 16), valence=None):
        """Present one stimulus to every lane, or a stimulus to each, and
        return each lane's strongest actual stroke: its strength, its scene
        address, and the unit move it is from ``origin`` (the animal's own
        place, one or a lane each): up, down, left, right, or none.
        """
        B = self.batch
        stimuli = [stimuli]*B if isinstance(stimuli, dict) else list(stimuli)
        if len(stimuli) != B:
            raise ValueError(f'{len(stimuli)} stimuli for {B} lanes')
        self.steps += B
        model = self.model
        self.training_steps += B*int(learn)
        model.train(learn)
        model.begin_presentation()
        source = model.inputSpace.prepInput(stimuli)
        # A contingent outcome is felt on the next observation. A paired
        # UCS can instead arrive with the stimulus itself in either modality.
        felt = self.outcome if valence is None else torch.as_tensor(valence).expand(B)
        model._turn_valence = felt.float().reshape(B, 1).clone()
        self.outcome.zero_()
        try:
            if learn:
                model.runBatch(train=True, optimizer=self.session, batchSize=B, split='train',
                               batch_override=(source, source.new_empty(B, 0)))
                reading = model._last_understanding
            else:
                reading = model.understand(source)
        finally:
            model.__dict__.pop('_turn_valence', None)
        motor = reading.motor_cortex
        if motor is None:
            raise RuntimeError('no motor cortex in scene reading')
        power = motor.motor_activity                       # [act ticks, B, slots]
        stay = torch.full((B,), 4)
        if not power.numel() or not power.any():
            return Strokes(stay, torch.zeros(B), torch.full((B,), -1))
        # A text action is not a movement in this environment. Select the
        # strongest physical response before reflecting it into the scene.
        registry = model.where_registry
        lo, hi = registry.slices['scene']
        offset = registry.decode(motor.wires) - registry.motor_scene[0]
        spatial = (offset >= 0) & (offset < hi - lo)
        strength, slot = (power.amax(0) * spatial).max(1)
        issued = strength > 0
        address = torch.where(issued, offset.gather(1, slot[:, None]).squeeze(1) + lo, -1)
        place = registry.place(address.clamp(lo, hi-1))
        x0, y0, _ = registry.boxes['scene'][0]
        origin = torch.as_tensor(origin, device=place.device).expand(B, 2)
        dx, dy = place[:, 0]-x0-origin[:, 0], place[:, 1]-y0-origin[:, 1]
        vertical = torch.where(dy > 0, 1, torch.where(dy < 0, 0, 4))
        action = torch.where(dx.abs() > dy.abs(), torch.where(dx > 0, 3, 2), vertical)
        self.emitted += int(issued.sum())
        self.training_emitted += int(issued.sum())*int(learn)
        return Strokes(torch.where(issued, action, 4).cpu(), strength.detach().float().cpu(),
                       torch.where(issued, address, -1).cpu())

    def see(self, scene, *, learn=False, origin=(16, 16)):
        """One frame of pixels or one stimulus to every lane; the first lane's stroke."""
        stimulus = scene if isinstance(scene, dict) else dict(text='', scene=scene)
        return self.present(stimulus, learn=learn, origin=origin).lane()

    def reward(self, decision, value, lanes=None, *, delivered=False):
        """Pay each lane ``value`` against what its stroke expected.
        ``lanes`` says which were judged; the rest are left as they are."""
        strength = torch.as_tensor(decision.strength, dtype=torch.float32).expand(self.batch)
        valence = torch.as_tensor(value, dtype=torch.float32).expand(self.batch).clamp(-1., 1.)
        judged = torch.ones_like(strength) if lanes is None else torch.as_tensor(lanes, dtype=torch.float32)
        if not delivered:
            self.outcome.copy_(valence * judged)
        from Proprioception import ucs
        self.session.reinforce_outcome(ucs(valence), strength, judged)

    def probe(self, stimulus):
        self.reset()
        return self.present(stimulus).strength

    def replay(self, stimuli):
        self.reset()
        return [{name: values.tolist() for name, values in self.present(stimulus)._asdict().items()}
                for stimulus in stimuli]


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
    lanes = range(animal.batch)

    def trial(train, held):
        layouts = [random.Random(f'{seed}-{task}-{held}-{lane}') for lane in lanes]
        wins = harms = unlocks = 0
        chance = 0.
        for episode in range(rounds):
            arenas = [Arena(task, held, rng, episode % 2 == 0) for rng in layouts]
            animal.reset()
            chance += sum(arena.chance(horizon) for arena in arenas)
            for _ in range(horizon):
                live = [not arena.ended for arena in arenas]
                if not any(live):
                    break
                decision = animal.present([dict(text='', scene=arena.scene()) for arena in arenas],
                                          learn=train, origin=[arena.agent for arena in arenas])
                reward = torch.tensor([arena.step(int(action)) if on else 0
                                       for arena, action, on in zip(arenas, decision.action, live)])
                if train:
                    animal.reward(decision, reward.float(), live)
                wins += int((reward == 1).sum())
                harms += int((reward < 0).sum())
            unlocks += sum(arena.unlocked and task == 'switch' for arena in arenas)
        n = rounds*len(lanes)
        return wins/n, harms/n, unlocks/n, chance/n
    before = trial(False, False)
    training = trial(True, False)
    post = trial(False, False)
    test = trial(False, True)
    return dict(baseline_accuracy=before[0], post_train_accuracy=post[0], heldout_accuracy=test[0],
                training_success_rate=training[0], training_negative_rate=training[1],
                chance_baseline=test[3], heldout_negative_rate=test[1], heldout_unlock_rate=test[2]
                if task == 'switch' else None, horizon=horizon)


def nearness(place, goal):
    """Successive approximation as one number: the spatial pyramid match
    (``Layers.Error.pyramid_match``) of where the animal is against where
    the pellet is, over the map. One at the pellet, a half in its cell of
    two by two, a quarter in its cell of four by four, and so down."""
    from Layers import Error
    maps = torch.zeros(2, 32, 32, 1)
    maps[0, place[1], place[0]] = maps[1, goal[1], goal[0]] = 1
    match, total = Error.pyramid_match(maps[:1], maps[1:], axes=(1, 2))
    return float(match/total)


class Walk:
    """The animal and a pellet ``distance`` unit steps from it in a straight
    line. The two partitions start on different columns."""

    def __init__(self, distance, held, rng):
        margin = distance + 1
        first = margin if margin % 2 == int(held) else margin + 1
        self.agent = (rng.randrange(first, 32-margin, 2), rng.randrange(margin, 32-margin))
        self.direction = rng.randrange(4)
        dx, dy = DELTAS[self.direction]
        self.pellet = (self.agent[0]+dx*distance, self.agent[1]+dy*distance)
        self.left = distance
        self.done = self.won = False

    def scene(self):
        return dict(text='', scene=frame({self.pellet: 170, self.agent: 255}))

    def step(self, action, graded=False):
        """What the move is paid, or None while the path is still right and unfinished.

        A pellet is paid for the whole path and for nothing less: one wrong
        move ends the trial unpaid. Graded, every move is paid by how near
        it leaves the animal (``nearness``) and the trial runs its length.
        """
        if self.done:
            raise ValueError('trial is over')
        self.left -= 1
        if graded:
            self.agent = tuple(min(31, max(0, v)) for v in shifted(self.agent, DELTAS[action]))
            self.won = self.agent == self.pellet
            self.done = self.won or not self.left
            return nearness(self.agent, self.pellet)
        if action != self.direction:
            self.done = True
            return 0.
        self.agent = shifted(self.agent, DELTAS[action])
        self.won = self.done = not self.left
        return 1. if self.won else None


def walk(animal, rounds, seed, *, longest=4, criterion=.8, window=20, graded=False):
    """Shape a path as a behaviorist would. A move is one unit up, down,
    left or right. One right move earns the pellet. When the most recent
    trials meet the criterion, two are required for it, and so on to
    ``longest``; the animal acts once on each presentation of where it now
    is, so the moves it is paid for make a path.
    """
    lanes = range(animal.batch)
    layouts = {held: [random.Random(f'{seed}-steps-{held}-{lane}') for lane in lanes] for held in (False, True)}
    size = max(window, animal.batch)

    def trial(distance, train, held):
        walks = [Walk(distance, held, rng) for rng in layouts[held]]
        animal.reset()
        for _ in range(distance):
            live = [not w.done for w in walks]
            if not any(live):
                break
            decision = animal.present([w.scene() for w in walks], learn=train, origin=[w.agent for w in walks])
            paid = [w.step(int(action), graded) if on else None
                    for w, action, on in zip(walks, decision.action, live)]
            judged = [p is not None for p in paid]
            if train and any(judged):
                animal.reward(decision, torch.tensor([p or 0. for p in paid]), judged)
        return [w.won for w in walks]

    def measure(held):
        return {str(n): mean(trial(n, False, held)) for n in range(1, longest+1)}

    before = measure(False)
    required, recent, met, trained = 1, [], [], {}
    for _ in range(rounds):
        wins = trial(required, True, False)
        row = trained.setdefault(str(required), dict(trials=0, paths=0))
        row['trials'] += len(wins)
        row['paths'] += sum(wins)
        recent = (recent + wins)[-size:]
        if len(recent) == size and sum(recent) >= criterion*size and len(met) < required:
            met.append(dict(steps=required, trials=sum(r['trials'] for r in trained.values())))
            if required < longest:
                required, recent = required+1, []
    post, held = measure(False), measure(True)
    return dict(baseline_accuracy=before['1'], post_train_accuracy=post['1'], heldout_accuracy=held['1'],
                chance_baseline=.2, steps_required=required, criterion=criterion, window=size,
                criteria_met=met, training_by_steps=trained, baseline_by_steps=before,
                success_by_steps=post, heldout_by_steps=held, reward='pyramid' if graded else 'pellet')


def orient(animal, task, rounds, modality='intensity'):
    def present(level, learn=False, held=False):
        stroke = animal.present(stimulus(modality, level, held), learn=learn)
        if learn:
            animal.reward(stroke, float(level == 250))
        return mean(stroke.strength)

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
        return mean(animal.probe(shown(which, held)))

    def pair(which, outcome):
        animal.reset()
        cs = animal.present(shown(which), learn=True)
        if outcome == 'US':
            animal.present(stimulus(modality, 250), learn=True, valence=1.)
            reward = 1.
        elif outcome == 'CS':
            reward = animal.present(shown(96), learn=True).strength
        else:
            reward = 0.
        animal.reward(cs, reward, delivered=True)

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
    extinction: as many presentations again with nothing paid. Each lane
    keeps its own schedule; counts are over all lanes."""
    schedules = [Schedule(task if task in SCHEDULES else 'FR-1', k, random.Random(f'{seed}-{task}-{modality}-{lane}'))
                 for lane in range(animal.batch)]

    def shown(level, held=False):
        return stimulus(modality, level, held, lever=True)

    def second(held=False):
        # The chain's second link is to the animal's right, so a stroke to
        # it is the second response and not the first again.
        i = int(held)
        scene = frame({(24+i, 16): (180 if modality == 'intensity' else LEVER)+i})
        return dict(text='' if modality == 'intensity' else word(180, held), scene=scene)

    def press(level, held):
        return animal.present(shown(level, held)).action == 0

    def measure(held):
        animal.reset()
        first = press(96, held)
        if task == 'chain':
            return mean(first & (animal.present(second(held)).action == 3))
        if task == 'control':
            animal.reset()
            return mean(.5*(first.float() + 1 - press(180, held).float()))
        return mean(first)

    before = measure(False)
    rewarded = hits = 0
    animal.reset()
    for i in range(rounds):
        if task == 'chain':
            animal.reset()
        delta = task == 'control' and i % 2
        action = animal.present(shown(180 if delta else 96), learn=True)
        hit = action.action == 0
        hits += int(hit.sum())
        if task == 'chain':
            # Every lane is shown the second link. It pays only the lanes
            # that made the first.
            animal.reward(action, 0.)
            action = animal.present(second(), learn=True)
            reward = (hit & (action.action == 3)).float()
        elif task == 'shaping':
            # Moving, then vertical movement, then the final upward response.
            accepted = ((0, 1, 2, 3), (0, 1), (0,))[3*i//rounds]
            reward = torch.isin(action.action, torch.tensor(accepted)).float()
        else:
            reward = torch.tensor([schedule.tick(bool(h) and not delta) for schedule, h in zip(schedules, hit)])
        rewarded += float(reward.sum())
        animal.reward(action, reward)
    post = measure(False)
    result = dict(baseline_accuracy=before, post_train_accuracy=post, heldout_accuracy=measure(True),
                  chance_baseline=.04 if task == 'chain' else .5 if task == 'control' else .2,
                  initial_responses=hits, reinforcers=rewarded, schedule=schedules[0].kind)
    if task == 'control':
        for label, level in (('SD', 96), ('S_delta', 180)):
            animal.reset()
            result[label] = mean(press(level, True))
    if task in ('omission', 'operant-extinction', *SCHEDULES):
        animal.reset()
        unpaid = 0
        for _ in range(rounds):
            stroke = animal.present(shown(96), learn=True)
            unpaid += int((stroke.action == 0).sum())
            animal.reward(stroke, 0.)
        extinct = measure(False)
        result.update(extinction_drop=post-extinct, extinction_responses=unpaid, extinction_trials=rounds)
        if task == 'operant-extinction':
            animal.reset()
            animal.model.sleep(max_repeats=1, transition_steps=1, optimizer=animal.session)
            animal.model.eval()
            result['spontaneous_recovery'] = measure(False)-extinct
    return result


def keep_in_mind(animal, rounds, k, modality='intensity'):
    """Delayed cue retention across ``k`` neutral distractor steps.

    ``store()`` is automatic on salient observations, so keeping the cue in
    mind requires either ``activate()`` or ``recall()``.
    """
    cue_stim = stimulus(modality, 96)
    distractor = stimulus(modality, 48)
    held_cue = stimulus(modality, 96, True)
    held_probe = stimulus(modality, 48, True)
    for _ in range(rounds):
        animal.reset()
        animal.present(cue_stim, learn=True, valence=1.)
        for _ in range(k):
            animal.present(distractor, learn=True, valence=0.)
        decision = animal.present(distractor, learn=True, valence=0.)
        animal.reward(decision, 1.)
    animal.reset()
    for _ in range(k):
        animal.present(held_probe, learn=False)
    baseline = mean(animal.present(held_probe, learn=False).strength)
    animal.reset()
    animal.present(held_cue, learn=False, valence=1.)
    for _ in range(k):
        animal.present(held_probe, learn=False)
    retained = mean(animal.present(held_probe, learn=False).strength)
    ltm = getattr(animal.model, 'ltm', None)
    return dict(memory_trials=rounds, delay=k, baseline=baseline, retained=retained,
                heldout=retained - baseline, ltm_entries=0 if ltm is None else len(ltm))


def probes(task, modality='intensity'):
    if task in ARENAS:
        return [dict(text='', scene=Arena(task, True, random.Random(task), bright).scene())
                for bright in (True, False)]
    if task in PATHS:
        return [Walk(distance, True, random.Random(task)).scene() for distance in (1, 2)]
    if task in MEMORY:
        return [stimulus(modality, 96, True), stimulus(modality, 48, True)]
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
                 if modality == 'intensity' or task not in ARENAS + PATHS)


def tracked(model):
    return dict(order_zero=model._concept_owner().order_zero.candidate_weight,
                sigma=model.attention.network.downward.stages[0].sigma.candidate_weight,
                pi=model.attention.network.downward.stages[0].pi.candidate_weight)


@torch.no_grad()
def present(animal, task, modality, rounds, horizon, k, seed, **path):
    """Train one animal through one protocol and measure it there."""
    start = perf_counter()
    suite = suite_of(task)
    result = dict(suite=suite, task=task, modality=modality, rounds=rounds, lanes=animal.batch, baseline_accuracy=None,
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
    elif suite == 4:
        metrics = navigate(animal, task, rounds, horizon, seed)
    elif suite == 5:
        metrics = walk(animal, rounds, seed, **path)
    else:
        metrics = keep_in_mind(animal, rounds, k, modality)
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
    restored = Animal(directory, gamma, path, batch=animal.batch)
    try:
        restored.explore(False)
        actual = {entry: restored.replay(probes(*entry)) for entry in entries}
    finally:
        restored.model.End()
    return {entry: dict(reload_parity=actual[entry] == expected[entry],
                        original=expected[entry], restored=actual[entry]) for entry in entries}


def observed(results):
    """What the training itself held of each paradigm: presentations
    paired, paid and unpaid, by protocol and modality."""
    seen = {}
    for r in results:
        row = seen.setdefault(r['task'], {})
        row[r['modality']] = dict(
            training_steps=r['training_steps'],
            **{key: r[key] for key in ('schedule', 'reinforcers', 'extinction_trials', 'paired_trials',
                                       'second_order_trials', 'unpaired_trials', 'steps_required',
                                       'training_by_steps', 'memory_trials') if r.get(key) is not None})
    return seen


def battery(output, rounds=12, horizon=5, k=3, seed=0, gamma=.7, tasks=None, modalities=None, isolated=False,
            batch=1, longest=4, criterion=.8, reward='pellet'):
    """Train on the battery and report it.

    One animal goes through every protocol in order and is saved once
    (``student.ckpt``): that is the animal mind. ``isolated`` instead gives
    each protocol a fresh animal, to measure one alone.

    ``rounds`` is as long as wanted and ``batch`` lanes of the one animal
    are presented together, each with its own episode, so a protocol holds
    ``rounds`` times ``batch`` trials. ``longest``, ``criterion`` and
    ``reward`` ('pellet', or 'pyramid' for the graded nearness) are of the
    shaped path (``walk``).
    """
    if (rounds < 3 or horizon < 2 or k < 2 or not .5 <= gamma <= .85 or batch < 1 or longest < 1
            or not 0 < criterion <= 1 or reward not in ('pellet', 'pyramid')):
        raise ValueError('need at least three rounds, two steps, k >= 2, gamma in [0.5, 0.85], '
                         'a batch and a path of one or more, a criterion in (0, 1] and a pellet or pyramid reward')
    from Assessment import conditioning_battery
    entries = conditioning_battery(tasks=tasks, modalities=modalities)
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    path = dict(longest=longest, criterion=criterion, graded=reward == 'pyramid')
    report = dict(rounds=rounds, horizon=horizon, k=k, seed=seed, gamma=gamma, isolated=isolated,
                  batch=batch, longest=longest, criterion=criterion, reward=reward,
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
                animal = Animal(directory, gamma, batch=batch)
            result = present(animal, *entry, rounds, horizon, k, seed, **path)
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
    parser.add_argument('--rounds', type=int, default=12, help='trials of each protocol in each lane')
    parser.add_argument('--batch', type=int, default=1, help='lanes of the one animal presented together')
    parser.add_argument('--longest', type=int, default=4, help='the longest path shaped, in unit steps')
    parser.add_argument('--criterion', type=float, default=.8, help='paths paid of the recent trials before one more step is asked')
    parser.add_argument('--reward', choices=('pellet', 'pyramid'), default='pellet',
                        help='of the shaped path: a pellet for the whole path, or each move by its nearness')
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
