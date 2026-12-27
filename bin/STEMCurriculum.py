"""Stream grounded STEM lessons. Only Example enters the student.

A split owns families of facts independently of the draw seed. Randomness
within that family is addressed by (seed, split, band, episode), so changing
a batch width or interleaving another band cannot change an episode.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import combinations, count
import random

from AssessmentStages import load_mnist_raw, unperceived_indexicals
from SyntheticMath import Example, word
from TeachingMaterials import object_levels
from felt_world_corpus import add, distance, shift, touching

SPLITS = ('train', 'validation', 'test')
BANDS = (1, 2, 3, 4, 5)
PIXELS = tuple('pixel ' + word(i) for i in range(1, 10))
NAMES = ('Felix', 'Ciao', 'Aster', 'Beryl', 'Linden', 'Sorrel', 'Ari', 'Mira', 'Kai')
LEVELS = object_levels(PIXELS + NAMES)
STEPS = {name: round(255 * level) for name, level in LEVELS.items()}
DIRECTIONS = {'right': (1, 0), 'left': (-1, 0), 'up': (0, -1), 'down': (0, 1)}
GRID = range(32)


def digest(*parts):
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=16).digest(), 'big')


def partition(key):
    return SPLITS[digest(key) % len(SPLITS)]


@dataclass(frozen=True)
class Episode:
    band: int
    split: str
    index: int
    family: tuple
    case: Example
    chance: float
    facts: dict


def frame(text, pixels):
    return dict(text=text, scene=[[x, y, 0, v] for (x, y), v in sorted(pixels.items())])


def positions(scene):
    return {level: (x, y) for x, y, _, level in scene}


def validate(case):
    if unperceived_indexicals(case):
        raise ValueError('ungrounded indexical')
    for turn in (*case.context, case.text):
        if isinstance(turn, dict):
            occupied = set()
            for x, y, z, level in turn.get('scene', ()):
                if (x not in GRID or y not in GRID or z != 0 or level not in range(1, 256)
                        or (x, y) in occupied):
                    raise ValueError('invalid or overlapping scene pixel')
                occupied.add((x, y))


def identity(rng, split):
    # Reserve identities, including their intensity, in each cast.
    cast = rng.choice((PIXELS, NAMES))
    allowed = [name for name in cast if identity_split(name) == split]
    name = rng.choice(allowed)
    point = rng.randrange(32), rng.randrange(32)
    if rng.randrange(2):
        query, answer, chance = name + ': who or what?', 'who' if name in NAMES else 'what', .5
    else:
        query, answer, chance = 'which pixel?' if name in PIXELS else 'who?', name, 1 / len(cast)
    source = (dict(text=query, scalar=LEVELS[name]) if rng.randrange(3) == 0
              else frame(query, {point: STEPS[name]}))
    return ('identity', name), Example('identity', source, answer), chance, dict(actor=name)


def identity_split(name):
    # Balance the two small inventories without relying on hash luck.
    cast = PIXELS if name in PIXELS else NAMES
    rank = sorted(cast, key=digest).index(name)
    return SPLITS[0 if rank < 5 else 1 if rank < 7 else 2]


def temporal(rng, split):
    changed = rng.choice((False, True))
    while True:
        before = rng.randrange(1, 256)
        after = rng.choice(range(1, 256)) if changed else before
        family = ('delay', *sorted((before, after)))
        if (before != after) == changed and partition(family) == split:
            break
    # Jitter within a level without changing the sign or sharing base pairs.
    jitter = rng.uniform(-.45, 0.)
    first, last = ((level + jitter)/255 for level in (before, after))
    query, choices = rng.choice((('stayed or changed?', ('stayed', 'changed')),
                                 ('did it change?', ('no', 'yes')),
                                 ('stayed or ran?', ('stayed', 'ran'))))
    case = Example('delay', dict(text=query, scalar=last), choices[first != last],
                   context=(dict(text='observe', scalar=first),))
    return family, case, .5, dict(delta=last-first)


def motion(a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    size = abs(dx) + abs(dy)
    if not size:
        return 'stayed', 0
    if dx and dy or size > 6:
        raise ValueError('motion must be cardinal and at most six spaces')
    return next(d for d, u in DIRECTIONS.items() if add(a, u, size) == b), size


def contrast(frames, actors):
    """Read the rendered scene again. Reject even intermediate collisions."""
    tracks = []
    for f in frames:
        coordinates = positions(f['scene'])
        tracks.append({name: coordinates[STEPS[name]] for name in actors})
    for previous, current in zip(tracks, tracks[1:]):
        moves = {a: motion(previous[a], current[a]) for a in actors}
        moving = {a for a, (_, n) in moves.items() if n}
        if not moving or len(moving) == len(actors):
            raise ValueError('a contrast needs both motion and rest')
        for tick in range(1, 7):
            occupied = {add(previous[a], DIRECTIONS.get(d, (0, 0)), min(tick, n))
                        for a, (d, n) in moves.items()}
            if len(occupied) != len(actors):
                raise ValueError('overlapping trajectories')
    return tracks


@lru_cache(None)
def options(cast, split):
    pairs = [p for p in combinations(cast, 2) if partition(('actors', *p)) == split]
    steps = [(d, k) for d in DIRECTIONS for k in range(1, 7)
             if partition(('move', d, k)) == split]
    return pairs, steps


def spatial(rng, split):
    cast = rng.choice((PIXELS, PIXELS, NAMES))
    pairs, steps = options(cast, split)
    pair = rng.choice(pairs)
    mover, anchor = rng.sample(pair, 2)
    d, k = rng.choice(steps)
    u = DIRECTIONS[d]
    kind = rng.choice(('mover', 'stationary', 'distance', 'direction', 'relative',
                       'contact', 'stop', 'trajectory'))
    # A stopped actor moved on the preceding tick, then yielded to the
    # current mover. A third actor stays fixed across that whole episode.
    n = 2 if kind == 'stationary' else rng.randint(3 if kind == 'stop' else 2, 8)
    extras = rng.sample([a for a in cast if a not in pair], n-2)
    actors = [mover, anchor, *extras]
    rng.shuffle(actors)
    towards = rng.choice((True, False))
    gap = rng.randint(1, 5)
    if kind == 'contact':
        gap = rng.choice((1, 2))
    start = (rng.randint(12, 19), rng.randint(12, 19))
    finish = add(start, u, k)
    other = add(finish, u, gap) if towards else add(start, u, -gap)
    prior = add(start, u, -k)
    reserved = {add(start, u, i) for i in range(-k, k+1)} | {other}
    if kind == 'trajectory' and not towards:
        other = add(prior, u, -gap)
        reserved.add(other)
    side = (-u[1], u[0])
    if kind == 'stop':
        reserved.update(add(other, side, i) for i in range(1, k+1))
    layout = {mover: start, anchor: other}
    for a in extras:
        while True:
            p = rng.randrange(32), rng.randrange(32)
            if p not in reserved:
                layout[a] = p
                reserved.add(p)
                break
    def render(places, text):
        return frame(text, {places[a]: STEPS[a] for a in actors})

    prefix = []
    if kind == 'trajectory':
        prefix.append(render({**layout, mover: prior}, 'start'))
    if kind == 'stop':
        prefix.append(render({**layout, anchor: add(other, side, k)}, 'start'))
    frames = [*prefix, render(layout, 'observe'), render({**layout, mover: finish}, '')]
    tracks = contrast(frames, actors)
    old, new = tracks[-2:]
    moved, = [a for a in actors if old[a] != new[a]]
    still = [a for a in actors if old[a] == new[a]]
    direction, length = motion(old[moved], new[moved])
    who, verb = ('what', 'moved') if cast is PIXELS else ('who', 'ran')
    travel = ('to the ' if direction in ('left', 'right') else '') + direction
    description = (f'{moved} moved {word(length)} space{"s" if length != 1 else ""} {travel}'
                   if cast is PIXELS else f'{moved} ran')
    if kind in ('mover', 'stationary') and rng.randrange(2):
        clauses = [description, f'{anchor} stayed']
        rng.shuffle(clauses)
        description = ', '.join(clauses) + '. '
    else:
        description = ''
    def separation(track):
        return distance({track[moved]}, {track[anchor]})
    stopped = [a for a in still if tracks[0][a] != old[a]]
    prompts = {
        'mover': (f'{who} {verb}?', moved, 1/n),
        'stationary': (f'{who} stayed?', still[0], 1/n),
        'distance': (f'how far did {moved} move?', word(length), 1/6),
        'direction': (f'which way did {moved} move?', direction, .25),
        'contact': (f'are {moved} and {anchor} touching?',
                    'yes' if touching({new[moved]}, {new[anchor]}) else 'no', .5),
        'relative': (f'is {moved} approaching or receding from {anchor}?',
                     'approaching' if separation(new) < separation(old) else 'receding', .5),
        'trajectory': (f'how far did {moved} move in total?',
                       word(sum(motion(a[moved], b[moved])[1] for a,b in zip(tracks, tracks[1:]))), 1/6),
    }
    if kind == 'stop':
        answer, = stopped
        prompts[kind] = (f'{who} stopped?', answer, 1/n)
    query, answer, chance = prompts[kind]
    frames[-1]['text'] = description + query
    case = Example(kind, frames[-1], answer, context=tuple(frames[:-1]))
    return ('actors', *pair), case, chance, dict(actors=actors, mover=moved, anchor=anchor,
                                                direction=direction, length=length)


def stream(band, split='train', seed=0, *, start=0, mnist_root=None):
    if split not in SPLITS or band not in BANDS or start < 0:
        raise ValueError('invalid band, split or cursor')
    for index in count(start):
        rng = random.Random(digest(seed, split, band, index))
        if band == 4:
            result = digit(rng, split, mnist_root)
        else:
            result = {1: identity, 2: temporal, 3: spatial, 5: geometry}[band](rng, split)
        family, case, chance, facts = result
        validate(case)
        yield Episode(band, split, index, family, case, chance, facts)


@lru_cache(maxsize=3)
def digits(split, root):
    images, labels = load_mnist_raw(split, root=root)
    if tuple(images.shape[1:]) != (28, 28) or len(images) != len(labels) or not len(images):
        raise ValueError('expected native 28 by 28 MNIST images with labels')
    return images, labels


def native_pixels(image, offset):
    x, y = offset
    if x not in range(5) or y not in range(5) or tuple(image.shape) != (28, 28):
        raise ValueError('native MNIST must fit the scene')
    return {(x+i, y+j): level for j, line in enumerate(image.tolist())
            for i, level in enumerate(line) if level}


def digit(rng, split, root):
    images, labels = digits(split, root)
    index = rng.randrange(len(images))
    key = ('t10k', index) if split == 'test' else ('train', index + (50000 if split == 'validation' else 0))
    offset = (rng.randrange(5), rng.randrange(5))
    pixels = native_pixels(images[index], offset)
    kind = rng.choice(('digit', 'brightness', 'region', 'maximum', 'compare', 'digit motion'))
    facts = dict(sample=key, offset=offset)
    context = ()
    answer, chance = str(int(labels[index])), .1
    query = 'what digit?'
    if kind == 'compare':
        other = rng.randrange(len(images))
        while labels[index] == labels[other]:
            other = rng.randrange(len(images))
        context = (frame('first digit', native_pixels(images[other], offset)),)
        query = 'is the second digit larger?'
        answer, chance = ('yes' if labels[index] > labels[other] else 'no'), .5
        facts['previous'] = (key[0], key[1] - index + other)
    elif kind == 'digit motion':
        context = (frame('observe', pixels),)
        choices = [add(offset, u, k) for u in DIRECTIONS.values() for k in range(1, 5)
                   if all(i in range(5) for i in add(offset, u, k))]
        target = rng.choice(choices)
        moved = native_pixels(images[index], target)
        delta = shift(frozenset(pixels), frozenset(moved))
        direction, length = motion((0, 0), delta)
        if rng.randrange(2):
            query, answer = 'which way did the digit move?', direction
        else:
            query, answer = 'how far did the digit move?', word(length)
        chance, pixels = .25, moved
        facts.update(previous_offset=offset, offset=target)
    elif kind == 'maximum':
        query, answer, chance = 'maximum intensity?', str(max(pixels.values())), 1/255
    elif kind in ('brightness', 'region'):
        side = 1 if kind == 'brightness' else 4
        def total(p):
            return sum(v for (x, y), v in pixels.items()
                       if 0 <= x-p[0] < side and 0 <= y-p[1] < side)
        def draw():
            return (rng.randrange(33-side), rng.randrange(33-side))
        a, b = draw(), draw()
        while total(a) == total(b):
            a, b = draw(), draw()
        adjective = rng.choice(('brighter', 'dimmer'))
        noun = 'pixel' if side == 1 else '4x4 block starting at'
        query = f'is {noun} {a} {adjective} than {noun} {b}?'
        answer = 'yes' if (total(a) > total(b)) == (adjective == 'brighter') else 'no'
        chance = .5
        facts.update(a=a, b=b, side=side)
    return key, Example(kind, frame(query, pixels), answer, context=context), chance, facts


def vector(a, b):
    return b[0]-a[0], b[1]-a[1]


def cross(u, v):
    return u[0]*v[1] - u[1]*v[0]


def collinear(a, b, c):
    return cross(vector(a, b), vector(a, c)) == 0


def parallel(a, b, c, d):
    return cross(vector(a, b), vector(c, d)) == 0 and not collinear(a, b, c)


def intersects(a, b, c, d):
    """Infinite Euclidean lines, including coincident lines."""
    return not parallel(a, b, c, d)


def perpendicular(a, b, c, d):
    u, v = vector(a, b), vector(c, d)
    return u[0]*v[0] + u[1]*v[1] == 0


def length2(a, b):
    x, y = vector(a, b)
    return x*x + y*y


def segment(a, b):
    from math import gcd
    dx, dy = vector(a, b)
    steps = gcd(dx, dy)
    if not steps:
        return {a}
    return {add(a, (dx//steps, dy//steps), i) for i in range(steps+1)}


GEOMETRY = ('collinear', 'midpoint', 'conditional', 'intersect', 'parallel', 'perpendicular',
            'shape', 'circle', 'radius', 'containment', 'symmetry', 'congruent',
            'length chain', 'parallel chain', 'orientation')


def geometry(rng, split):
    kind = rng.choice(GEOMETRY)
    # Withhold construction scales even under rotation and translation.
    # A circle has no orientation, so direction cannot partition templates.
    sizes = sorted(range(2, 8), key=lambda r: digest('geometry', r))
    r = rng.choice(sizes[SPLITS.index(split)::3])
    u = rng.choice(((1, 0), (0, 1), (1, 1), (1, -1)))
    family = ('geometry', kind, r)
    center = rng.randint(10, 21), rng.randint(10, 21)
    v = -u[1], u[0]
    a, b = add(center, u, -r), add(center, u, r)
    pixels = {}
    premises = []
    chance = .5
    facts = dict(center=center, radius=r, direction=u)

    def draw(p, q, level):
        pixels.update(dict.fromkeys(segment(p, q), level))

    def yes(condition):
        return 'yes' if condition else 'no'

    if kind in ('collinear', 'midpoint', 'conditional'):
        premises.append('two distinct points determine a line.')
        if kind == 'conditional':
            # Free motion must have a nonzero component normal to the line.
            direction = rng.choice([d for d, unit in DIRECTIONS.items() if cross(u, unit)])
            k = rng.randint(1, 3)
            target = add(center, v, rng.choice((0, 1)))
            point = add(target, DIRECTIONS[direction], -k)
            query = f'if pixel one moves {word(k)} spaces {direction}, is it on the line?'
            draw(a, b, 210)
            pixels[point] = STEPS[PIXELS[0]]
            answer = yes(collinear(a, b, add(point, DIRECTIONS[direction], k)))
            facts.update(delta=vector(point, target))
        else:
            point = add(center, v if kind == 'collinear' else u, rng.choice((0, 1)))
            for p, name in zip((a, b, point), PIXELS):
                pixels[p] = STEPS[name]
            if kind == 'midpoint':
                query = 'is pixel three the midpoint of pixel one and pixel two?'
                answer = yes(collinear(a, b, point) and length2(a, point) == length2(b, point))
            else:
                query = 'is pixel three on the line through pixel one and pixel two?'
                answer = yes(collinear(a, b, point))
        facts.update(a=a, b=b, point=point)
    elif kind in ('intersect', 'parallel', 'perpendicular', 'orientation'):
        draw(a, b, 100)
        if kind == 'orientation':
            query = 'horizontal, vertical or diagonal?'
            answer = 'horizontal' if a[1] == b[1] else 'vertical' if a[0] == b[0] else 'diagonal'
            chance = 1/3
        else:
            p = add(center, v, 2)
            axis = rng.choice((u, v))
            c, d = add(p, axis, -r), add(p, axis, r)
            draw(c, d, 220)
            if kind == 'intersect':
                query = 'do line one and line two intersect?'
                answer = yes(intersects(a, b, c, d))
            else:
                query = f'are the lines {kind}?'
                answer = yes((parallel if kind == 'parallel' else perpendicular)(a, b, c, d))
            facts.update(a=a, b=b, c=c, d=d)
    elif kind in ('circle', 'radius', 'containment'):
        for x in range(-r, r+1):
            for y in range(-r, r+1):
                if (2*r-1)**2 <= 4*(x*x+y*y) < (2*r+1)**2:
                    pixels[add(center, (x, y))] = 180
        pixels[center] = 255
        if kind == 'containment':
            point = add(center, u, rng.choice((1, r+1)))
            pixels[point] = STEPS[PIXELS[0]]
            query, answer = 'is pixel one inside the circle?', yes(length2(center, point) < r*r)
            facts.update(point=point)
        elif kind == 'radius':
            query, answer, chance = 'what is the radius?', word(r), 1/6
        else:
            axis = rng.choice(tuple(DIRECTIONS.values()))
            p = add(center, axis, rng.choice((r, r-1)))
            pixels[p] = STEPS[PIXELS[0]]
            query, answer = 'is pixel one on the circle?', yes(length2(center, p) == r*r)
            facts.update(point=p)
    elif kind in ('shape', 'symmetry'):
        # A diagonal square spans twice the side displacement. Draw its
        # first vertex only after computing the rotated bounding box.
        height = rng.choice((r, r+1))
        offsets = [(0, 0), add((0, 0), u, r), add((0, 0), v, height),
                   add(add((0, 0), u, r), v, height)]
        center = tuple(rng.randint(-min(axis), 31-max(axis)) for axis in zip(*offsets))
        facts.update(center=center)
        corners = [add(center, offsets[i]) for i in (0, 1, 3, 2)]
        if rng.randrange(3) == 0:
            corners.pop()
        for p, q in zip(corners, corners[1:]+corners[:1]):
            draw(p, q, 180)
        if kind == 'shape':
            query = 'triangle, rectangle or square?'
            answer = 'triangle' if len(corners) == 3 else 'square' if length2(*corners[:2]) == length2(*corners[1:3]) else 'rectangle'
            chance = 1/3
        else:
            query = 'is the figure centrally symmetric?'
            x, y = map(sum, zip(corners[0], corners[2]))
            answer = yes(all((x-i, y-j) in pixels for i, j in pixels))
        facts.update(corners=corners)
    else:
        # Three separate segments. State the two premises on different turns.
        lengths = [r, r, r + rng.randrange(2)]
        axes = [u, u, rng.choice((u, v))] if kind == 'parallel chain' else [u]*3
        lines = []
        for i, axis in enumerate(axes):
            start = add(center, v, 2*i-2)
            end = add(start, axis, lengths[i])
            lines.append((start, end))
            draw(start, end, 60*(i+1))
        relation = parallel if kind == 'parallel chain' else lambda a,b,c,d: length2(a,b) == length2(c,d)
        attribute = 'parallel' if kind == 'parallel chain' else 'equal in length'
        if kind != 'congruent':
            for i in (0, 1):
                neg = '' if relation(*lines[i], *lines[i+1]) else 'not '
                premises.append(f'lines {word(i+1)} and {word(i+2)} are {neg}{attribute}.')
        query = f'are lines one and three {attribute}?'
        answer = yes(relation(*lines[0], *lines[2]))
        facts.update(lines=lines)
    context = tuple(frame(text, pixels) for text in premises)
    return family, Example(kind, frame(query, pixels), answer, context=context), chance, facts
