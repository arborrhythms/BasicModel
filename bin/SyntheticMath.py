"""A finite-vocabulary math teacher. Facts and labels are computed at presentation time."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from math import gcd, prod
from pathlib import Path
import random

from math_chain_corpus import NUMBER_WORDS, HELD_OUT_PAIRS, chain_document


STAGES = ('number names', 'feelings', 'spoken instructions', 'collections', 'sentences', 'successor', 'addition',
          'bound names', 'chains', 'logic', 'subtraction', 'balances', 'products', 'fractions', 'linear equations',
          'right triangles', 'quadratic equations',
          'number properties', 'multi-step reasoning', 'simple proofs')


@dataclass
class Example:
    task: str
    text: str | dict
    answer: str | float
    context: tuple = ()
    prompt: str | None = None


def word(n):
    if n < 0:
        return 'negative ' + word(-n)
    return NUMBER_WORDS[n] if n < len(NUMBER_WORDS) else str(n)


def partition(stage, fact):
    # Reserve the two orders together for commutative problems.
    if stage == 'chains':
        start, *steps = fact
        reserved = set()
        for step in steps:
            reserved.add(partition('addition', (start, step)))
            start += step
        reserved.discard('train')
        if len(reserved) > 1:
            return 'unused'
        return next(iter(reserved), 'train')
    if stage == 'logic':
        fact = tuple(sorted(fact))
    if stage == 'sentences':
        # The shortest reading uses only the color and subject. Keep every
        # expansion of that phrase in its own partition.
        fact = fact[:2]
    if stage == 'addition':
        fact = tuple(sorted(fact))
        if fact == (2, 3) or fact in {tuple(sorted(pair)) for pair in HELD_OUT_PAIRS}:
            return 'test'
    bucket = sha256(repr((stage, fact)).encode()).digest()[0] % 10
    return 'validation' if bucket < 2 else 'test' if bucket < 4 else 'train'


def facts(stage):
    if stage == 'sentences':
        return list(product(range(4), range(4), range(4)))
    if stage == 'logic':
        return list(product(range(6), range(6)))
    if stage == 'successor':
        return [(n,) for n in range(20)]
    if stage == 'chains':
        return [(a, *steps) for a in range(8) for depth in (2, 3)
                for steps in product(range(1, 4), repeat=depth) if a+sum(steps) <= 10]
    if stage == 'addition':
        return [(a, b) for a in range(11) for b in range(a, 11-a)]
    if stage in ('products', 'fractions', 'linear equations', 'quadratic equations'):
        return [(a, b) for a, b in product(range(1, 10), repeat=2)
                if stage not in ('products', 'quadratic equations') or a <= b]
    if stage in ('balances', 'subtraction'):
        return list(product(range(11), repeat=2))
    if stage == 'bound names':
        return [(n,) for n in range(21)]
    if stage == 'right triangles':
        # Euclid's formula gives integral sides and an exact answer.
        return [(m, n) for m in range(2, 10) for n in range(1, m)]
    if stage == 'number properties':
        return [(a, b) for a in range(2, 13) for b in range(2, 13) if a <= b]
    if stage == 'multi-step reasoning':
        return [(a, b, c) for a in range(1, 7) for b in range(1, 5) for c in range(1, 5)]
    if stage == 'simple proofs':
        return [(a, b, c) for a in range(1, 6) for b in range(1, 6) for c in range(1, 6)]
    raise ValueError(f'unknown stage {stage!r}')


def drawing(number):
    # A bracketed row of independently emitted marks, including the empty row.
    return '[' + '*' * number + ']'


def collection_scene(groups, shape, rng):
    slots = rng.sample(range(prod(shape)), sum(groups))
    places = iter((i // (shape[1]*shape[2]), i // shape[2] % shape[1], i % shape[2]) for i in slots)
    lights = rng.sample(range(32, 256), len(groups))
    return [[*next(places), light] for size, light in zip(groups, lights) for _ in range(size)]


def clause_examples(split):
    """Questions about the text alone. Both directions of a pair stay together."""
    first, second, person, instrument = {
        'train': ('Jo', 'Lee', 'woman', 'camera'),
        'validation': ('Sam', 'Bo', 'child', 'binoculars'),
        'test': ('Alec', 'Bea', 'man', 'telescope'),
    }[split]
    scene = f'I saw the {person} with the {instrument}'
    # Neither attachment is privileged. Only the common observations are scored.
    cases = [Example('observation', scene, 'I', prompt='who saw someone ?'),
             Example('observation', scene, person, prompt='who did I see ?'),
             Example('observation', scene, instrument, prompt='what object was mentioned ?')]
    # The same ambiguous sentence also follows evidence for either possessor.
    # The question asks for an object in the story, never a parse identifier.
    for owner in ('I', f'the {person}'):
        cases.append(Example('observation', scene, owner, (f'{owner} carried the {instrument}',),
                             prompt=f'who carried the {instrument} ?'))
    for a, b in ((first, second), (second, first)):
        cases.append(Example('subject', f'{a} helped {b}', a, prompt='who helped ?'))
        cases.append(Example('object', f'{a} helped {b}', b, prompt='who was helped ?'))
        # Vary either predicate independently. A one-clause shortcut fails
        # one of the two minimal contrasts, even with the operands reversed.
        for left, right in (('helped', 'helped'), ('thanked', 'helped'), ('helped', 'thanked')):
            text = f'{a} {left} {b} and {b} {right} {a}'
            for position, subject, verb, patient in (
                    ('first', a, left, b), ('second', b, right, a)):
                cases.append(Example('clause subject', text, subject,
                                     prompt=f'who {verb} in the {position} clause ?'))
                cases.append(Example('clause object', text, patient,
                                     prompt=f'who was {verb} in the {position} clause ?'))
            cases.append(Example('agreement', text, 'yes' if left == right == 'helped' else 'no',
                                 prompt='was someone helped in both clauses ?'))
    return cases


def examples(stage, split, seed, count, shape):
    """Generate count facts, each in every presentation mode of the stage."""
    if stage not in STAGES or split not in ('train', 'validation', 'test') or count < 1:
        raise ValueError('expected a curriculum stage, a valid split and a positive fact count')
    if len(shape) != 3 or min(shape) < 1 or prod(shape) < 10:
        raise ValueError('collection lessons require at least ten scene locations')
    rng = random.Random(f'{seed}/{stage}/{split}')
    primitive = stage in ('number names', 'feelings', 'spoken instructions', 'collections')
    pool = ([(n,) for n in range(11)] if primitive else
            [f for f in facts(stage) if partition(stage, f) == split])
    if not pool:
        raise ValueError(f'no {split} facts for {stage}')
    result = []
    for start in range(0, count, len(pool)):
        selected = rng.sample(pool, min(len(pool), count-start))
        if start == 0 and stage == 'addition' and split == 'test' and (2, 3) not in selected:
            selected[0] = (2, 3)
        for fact in selected:
            result.extend(_render(stage, split, fact, shape, rng))
    if stage == 'sentences':
        result.extend(clause_examples(split))
    return result


def _render(stage, split, fact, shape, rng):
    a = fact[0]
    x = word(a)
    fold = ('train', 'validation', 'test').index(split)
    # Hold out combinations of known cues and quantities. Each cue occurs
    # with other numbers in the teaching set.
    frame = (a + fold) % 3
    if stage == 'number names':
        rows = [Example('feeling to word', dict(text='', scalar=25*a/255.), x)]
        if split == 'train':
            rows.insert(0, Example('paired word and feeling', dict(text=x, scalar=25*a/255.), x))
        return rows
    if stage == 'feelings':
        return [Example('word to feeling', x, 25*a/255.)]
    if stage == 'spoken instructions':
        cue = ('say', 'repeat', 'echo')[frame]
        return [Example('spoken instruction', f'{cue} {x}', x)]
    if stage == 'collections':
        return [Example('count objects', dict(text='how many ?', scene=collection_scene((a,), shape, rng)), x),
                Example('make objects', ('draw', 'mark', 'show')[frame] + ' ' + x, drawing(a))]
    if stage == 'sentences':
        _, color, verb = fact
        name = ('Lee', 'Jo', 'Sam', 'Bo')[a]
        who = ('cat', 'dog', 'fox', 'owl')[a]
        hue = ('red', 'blue', 'green', 'gold')[color]
        act = ('ran', 'sat', 'hid', 'slept')[verb]
        pair = f'{hue} {who}'
        clause = f'the {pair} {act}'
        setting = (f'{name} saw the {pair}',)
        counted = ('the ' if verb % 2 else '') + pair + (' ' + act if verb >= 2 else '')
        return [Example('recall', 'who was there ?', name, setting),
                Example('read two', pair, pair), Example('read four', clause, clause),
                Example('subject', clause, who, prompt=f'what {act} ?'),
                Example('reference', f'he {act}', name, setting, f'who {act} ?'),
                Example('property', clause, hue, prompt=f'what color is the {who} ?'),
                Example('word count', counted, word(len(counted.split())), prompt='how many words ?')]
    if stage == 'logic':
        a, b = fact
        p, q = a % 2 == 0, b % 2 == 0
        premise = (f'{word(a)} is ' + ('even' if p else 'odd'),
                   f'{word(b)} is ' + ('even' if q else 'odd'))
        return [Example(op, f'is {word(a)} even {op} {word(b)} even ?', 'yes' if truth else 'no', premise)
                for op, truth in [('and', p and q), ('or', p or q), ('xor', p != q)]]
    if stage == 'successor':
        return [Example('successor', f'what follows {x} ?', word(a + 1))]
    if stage == 'bound names':
        return [Example(task, doc.sentences[doc.question], doc.answer, doc.sentences[:doc.question])
                for task, steps in [('identity', ()), ('alias', (None,))]
                for doc in [chain_document(task, a, steps, training=False, rng=rng)]]
    if stage == 'chains':
        steps = fact[1:]
        rows = []
        for distractors in (0, 1):
            task = 'distractor' if distractors else f'{len(steps)} steps'
            doc = chain_document(task, a, steps, training=False, rng=rng, distractors=distractors)
            rows.append(Example(task, doc.sentences[doc.question], doc.answer, doc.sentences[:doc.question]))
        return rows
    if stage == 'number properties':
        a, b = fact
        x, y = word(a), word(b)
        rows = min(a, shape[0])
        cols = min(b, shape[1])
        grid = [[xi, yi, 0, 180] for xi in range(rows) for yi in range(cols)]
        return [
            Example('parity sum', f'is {x} plus {y} even or odd ?', 'even' if (a + b) % 2 == 0 else 'odd'),
            Example('parity product', f'is {x} times {y} even or odd ?', 'even' if (a * b) % 2 == 0 else 'odd'),
            Example('divisibility', f'does {x} divide {word(a * b)} ?', 'yes'),
            Example('non-divisibility', f'does {x} divide {word(a * b + 1)} ?', 'no'),
            Example('gcd', f'what is the greatest common divisor of {x} and {y} ?', word(gcd(a, b))),
            Example('remainder', f'what is the remainder of {y} divided by {x} ?', word(b % a)),
            Example('tile rectangle', dict(text='how many tiles in the rectangle ?', scene=grid), word(rows * cols)),
        ]
    if stage == 'multi-step reasoning':
        a, b, c = fact
        x, y, z = word(a), word(b), word(c)
        return [
            Example('multi-step arithmetic', 'what is the final number ?', word((a + b) * c),
                    (f'start with {x}', f'add {y}', f'multiply by {z}')),
            Example('multi-step reverse', 'what is the number ?', x,
                    (f'a number times {y} plus {z} is {word(a * b + c)}',)),
            Example('multi-step scene',
                    dict(text=f'add {y} more. how many now ?', scene=collection_scene((a,), shape, rng)),
                    word(a + b)),
            Example('multi-step transfer', 'how many coins does Jo have now ?', word(c + b),
                    (f'Lee has {word(a + b)} coins and Jo has {z} coins', f'Lee gives {y} coins to Jo')),
        ]
    if stage == 'simple proofs':
        a, b, c = fact
        x, y, z = word(a), word(b), word(c)
        u, v = (2 * a, 2 * b) if c % 2 == 0 else (2 * a, 2 * b + 1)
        rule = ('the sum of two even numbers is even'
                if c % 2 == 0 else 'the sum of an even number and an odd number is odd')
        p, q, r = a + 1, (a + 1) * (b + 1), (a + 1) * (b + 1) * (c + 1)
        return [
            Example('parity proof', 'is x plus y even ?', 'yes' if (u + v) % 2 == 0 else 'no',
                    (rule, f'x is {word(u)}', f'y is {word(v)}')),
            Example('divisibility transitivity', f'does {word(p)} divide {word(r)} ?', 'yes',
                    ('if p divides q and q divides r then p divides r',
                     f'{word(p)} divides {word(q)}', f'{word(q)} divides {word(r)}')),
            Example('order transitivity', 'is alpha > gamma ?', 'yes',
                    ('if u > v and v > w then u > w', 'alpha > beta', 'beta > gamma')),
            Example('order transitivity', 'is gamma > alpha ?', 'no',
                    ('if u > v and v > w then u > w', 'alpha > beta', 'beta > gamma')),
            Example('distributive identity',
                    f'{x} times ({y} plus {z}) equals {x} times {y} plus {x} times ?',
                    z,
                    ('for all numbers, a times (b plus c) equals a times b plus a times c',)),
        ]
    a, b = fact
    if stage in ('addition', 'products') and rng.randrange(2):
        a, b = b, a
    x, y = word(a), word(b)
    if stage == 'addition':
        total = word(a + b)
        expression = f'{x} plus {y}'
        doc = chain_document('sum', a, (b,), training=False, rng=rng)
        return [Example('bound sum', doc.sentences[doc.question], total, doc.sentences[:doc.question]),
                Example('verbal sum', f'what is {expression} ?', total),
                Example('combine collections', dict(text='how many altogether ?', scene=collection_scene((a, b), shape, rng)), total),
                Example('draw sum', f'draw {expression}', drawing(a + b))]
    if stage == 'subtraction':
        return [Example(stage, f'what is {x} minus {y} ?', word(a-b))]
    if stage == 'balances':
        context = (f'I have {x} coins. I owe {y} coins.',)
        return [case for level, label in ((.2, 'mild'), (.8, 'strong'))
                for case in (Example('balance', dict(text='what is my balance ?', scalar=level),
                                     word(a-b), context),
                             Example('felt intensity', dict(text='how does my worry feel ?', scalar=level),
                                     label, context))]
    if stage == 'products':
        return [Example(stage, f'what is {x} times {y} ?', word(a*b))]
    if stage == 'fractions':
        f = Fraction(a, b) + Fraction(1, b)
        return [Example(stage, f'reduce {a}/{b} plus 1/{b}', str(f))]
    if stage == 'linear equations':
        return [Example(stage, f'{x} times x plus one is {word(a*b+1)}. find x', y)]
    if stage == 'right triangles':
        return [Example(stage, f'right triangle legs {word(a*a-b*b)} and {word(2*a*b)}. find hypotenuse',
                        word(a*a+b*b))]
    return [Example(stage, f'x squared minus {word(a+b)} times x plus {word(a*b)} is zero. find roots',
                    f'{x} and {y}')]


def echo_practice(seed, count):
    """Generate short pronounceable forms and place each target among two others."""
    from AgeChart import Question
    from What import PlacedText
    rng = random.Random(seed)
    vocabulary = [c + v for c in 'bdfgklmnprstvz' for v in 'aeiou']
    words = rng.sample(vocabulary, min(len(vocabulary), max(3, count)))
    practice = []
    for word in words:
        others = rng.sample([other for other in words if other != word], 2)
        for position in range(3):
            phrase = others.copy()
            phrase.insert(position, word)
            offset = sum(len(part.encode()) + 1 for part in phrase[:position])
            practice.append(Question(' '.join(phrase), PlacedText(word, offset)))
    return words, practice


def prepare_word_boundaries(model, seed, rounds):
    """Teach and probe the reader's segmentation on different generated word pairs."""
    from cut_lesson import measure, present_cut
    forms, _ = echo_practice(seed, 16)
    words = forms + list(NUMBER_WORDS[:11])
    marks = (' ', '.', '?')
    probes = [(left, mark, right) for left, right in zip(words, words[8:])
              for mark in marks]

    def score():
        return sum(measure(parts, model.inputSpace._unit_span_fn)['passed'] for parts in probes)

    before = passed = score()
    for _ in range(rounds):
        if passed == len(probes):
            break
        for _ in range(model.perceptualSpace.chunk_promotion_threshold):
            present_cut(model, words)
        for mark in marks:
            for start in range(0, len(words), 6):
                group = words[start:start + 6]
                pairs = [left + mark + right for left in group for right in group if right != left]
                present_cut(model, pairs)
        passed = score()
    return dict(before=before, passed=passed, total=len(probes))


# Larger updates in the short echo lesson can turn a single correct
# stroke into repeated strokes on subsequent passes.
ECHO_LEARNING_RATE = 3e-4



def prepare_echo(model, optimizer, *, seed, count, rounds, teacher=None):
    """Limit only the early motor lesson's step size, retaining optimizer state."""
    rates = [(group, group['lr']) for group in getattr(optimizer, 'param_groups', ())]
    try:
        for group, rate in rates:
            group['lr'] = min(rate, ECHO_LEARNING_RATE)
        return _prepare_echo(model, optimizer, seed=seed, count=count, rounds=rounds, teacher=teacher)
    finally:
        for group, rate in rates:
            group['lr'] = rate


def _prepare_echo(model, optimizer, *, seed, count, rounds, teacher):
    """Measure single-word echo on the student, teaching only while it is missing."""
    from AgeChart import Question
    from Assessment import ECHO_OPERATORS, _text_row, assess_word_echo, begin_echo_lesson, present_context
    from Teacher import Teacher
    teach = (teacher or Teacher).teach
    words, _ = echo_practice(seed, count)
    begin_echo_lesson(model)
    familiar = [Question(word, word) for word in words]
    history = []
    for attempt in range(rounds + 1):
        result = assess_word_echo(model)
        history.append(dict(stage='single-word echo', measure=result['measure'], round=attempt, checks=result['cases'],
                            status=result['status'], passed=result['passed'], total=result['total']))
        if attempt:
            history[-1]['practiced_echo'] = _text_row(model, familiar)
        if result['status'] == 'passed' or attempt == rounds:
            return history
        # Use the early lesson's reading and output operations for practice.
        # Restore the student's grammar before measuring transfer.
        if attempt == 0:
            boundaries = prepare_word_boundaries(model, seed, rounds)
            history[-1]['word_boundaries'] = boundaries
            if boundaries['passed'] != boundaries['total']:
                history.append(dict(stage='word boundaries', status='learning', **boundaries))
                return history
        language = model.attention.control
        rules, tree = language.rule_available.clone(), language.tree_available.clone()
        try:
            language.rule_available.zero_()
            language.tree_available.zero_()
            if hasattr(language, 'sync_enabled_tree_ops'):
                language.sync_enabled_tree_ops()
            for name in ECHO_OPERATORS:
                language.make_available(name)
            model.train()
            for word in words:
                present_context(model, (word,))
                model.dispatch_per_row_reset([True])
            teach(model, familiar, optimizer)
        finally:
            language.rule_available.copy_(rules)
            language.tree_available.copy_(tree)
            if hasattr(language, 'sync_enabled_tree_ops'):
                language.sync_enabled_tree_ops()
        # Practice the same response through the operator inventory used at assessment.
        teach(model, familiar, optimizer)


def practice_recall(model, optimizer, cases, *, rounds, teacher=None):
    """Measure delayed recall before and after each pass with What.past.

    Keep this diagnostic separate from the echo and arithmetic passing bars.
    Each case supplies one previous observation and one question.
    """
    from Assessment import _text_row, begin_echo_lesson
    from Teacher import Teacher
    teach = (teacher or Teacher).teach
    begin_echo_lesson(model)
    cases = tuple(cases)
    for attempt in range(rounds + 1):
        if attempt:
            teach(model, cases, optimizer, previous_input=True)
        yield _text_row(model, cases, previous_input=True)


@contextmanager
def lexical_practice(model, optimizer):
    """Restrict local proposals to lexical selection during vocabulary review."""
    previous = optimizer.only
    optimizer.only = model.outputSpace.motor_network.selection
    try:
        yield
    finally:
        optimizer.only = previous


def teach_examples(model, cases, optimizer, *, teacher=None):
    """Teach paired premises at the boundary and isolate the voluntary questions."""
    import torch
    from Teacher import Teacher
    teach = (teacher or Teacher).teach
    questions = [replace(c, answer=torch.tensor([[c.answer]])) if isinstance(c.answer, float) else c
                 for c in cases]
    if questions:
        teach(model, questions, optimizer)


def teach_course(model, **options):
    from pretrain_to_age import teach_math_course
    return teach_math_course(model, **options)


def run_demo(model=None, *, through='addition', facts_per_round=2, rounds=2, seed=0):
    """Run a compact multimodal synthetic math playground demo and return course + modality summary."""
    from AssessmentMath import early_abilities, number_modalities
    from Models import BaseModel
    from data import Data
    from pathlib import Path

    owns_model = model is None
    if owns_model:
        config = Path(__file__).resolve().parents[1] / 'data/Basis.xml'
        model, _ = BaseModel.from_config(str(config), data=Data())
    try:
        course = teach_course(
            model,
            seed=seed,
            facts_per_round=facts_per_round,
            rounds=rounds,
            through=through,
        )
        abilities = early_abilities(model, seed=seed, count=min(4, max(1, facts_per_round)))
        modalities = number_modalities(model, list(range(min(4, max(1, facts_per_round)))), include_scalar=True)
        return dict(course=course, abilities=abilities, modalities=modalities)
    finally:
        if owns_model:
            model.End()


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    from Models import BaseModel
    from data import Data
    from Teacher import Teacher

    parser = argparse.ArgumentParser(description='Train on generated word, feeling and collection lessons.')
    parser.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[1]/'data/Basis.xml')
    parser.add_argument('--seed', type=int, help='Optional corpus draw for replay')
    parser.add_argument('--facts', type=int, default=4)
    parser.add_argument('--rounds', type=int, default=8)
    parser.add_argument('--through', choices=STAGES, default=STAGES[-1])
    parser.add_argument('--review', action='store_true', help='Rehearse early language training cases between math batches')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args(argv)
    if args.seed is None:
        import secrets
        args.seed = secrets.randbits(63)
    model, _ = BaseModel.from_config(str(args.model), data=Data())
    try:
        if args.resume and not model.load_weights(str(args.resume), require_match=True):
            raise ValueError(f'could not restore {args.resume}')
        report = model.environment.teacher.teach_math(model, seed=args.seed, facts_per_round=args.facts,
                                         rounds=args.rounds, through=args.through, review=args.review)
        if args.save:
            Teacher.save_checkpoint(model, args.save)
        report['corpus_draw'] = args.seed
        print(json.dumps(report))
    finally:
        model.End()


if __name__ == '__main__':
    main()


def school_examples(stage, split, seed, count, shape=(32, 32, 1)):
    """Partition primitive facts too, before rendering their sensory forms."""
    if stage not in ('number names', 'feelings', 'spoken instructions', 'collections'):
        return examples(stage, split, seed, count, shape)
    if split not in ('train', 'validation', 'test') or count < 1:
        raise ValueError('expected a valid split and positive count')
    pool = [(n,) for n in range(11) if partition(stage, (n,)) == split]
    rng = random.Random(f'{seed}/{stage}/{split}')
    return [case for fact in rng.sample(pool, min(count, len(pool)))
            for case in _render(stage, split, fact, shape, rng)]


def grounded_not_examples(split, seed, count):
    """Existence and its complement on a fixed, fully observed sensory field.

    Split by the anchor's spatial support before rendering. Empty scenes
    remain genuinely empty; their preceding anchor distinguishes episodes
    without changing the truth of absence or giving away the requested label.
    """
    if split not in ('train', 'test') or count < 1:
        raise ValueError('expected train/test and a positive count')
    rng = random.Random(f'{seed}/grounded-not/{split}')
    columns = list(range(0, 16) if split == 'train' else range(16, 32))
    rng.shuffle(columns)
    result = []
    for x in columns:
        anchor = dict(text='field', scene=[[x, 4, 0, 255]])
        for present in (True, False):
            scene = [[x, 12, 0, 255]] if present else []
            truth = 'true' if present else 'false'
            opposite = 'false' if present else 'true'
            observation = dict(text='exists', scene=scene)
            result.append(Example('existence', observation, truth, context=(anchor,)))
            result.append(Example('not-scene', dict(text='not', scene=scene), opposite,
                                  context=(anchor, observation)))
            result.append(Example('not-word', 'not ' + truth, opposite,
                                  context=(anchor, dict(text=truth, scene=scene))))
        # The empty field's pervasive complement is observable too, not
        # merely the spelling of a Boolean label.
        everything = [[u, v, 0, 255] for u in range(32) for v in range(32)]
        result.extend((Example('everything', dict(text='everything', scene=everything), 'true', context=(anchor,)),
                       Example('nothing', dict(text='nothing', scene=[]), 'false', context=(anchor,))))
        if len(result) >= count:
            break
    # One grounding block is the smallest complete curriculum.
    return result[:max(8, count)]


WORLD_ENTITIES_PATH = Path(__file__).resolve().parents[1] / 'data/lessons/world-entities.json'
WORLD_PAIRS = (('Felix', 'Ciao'), ('self', 'Felix'), ('cat', 'dog'))
# Disjoint stimulus casts per pre-1.0 game so separate games do not overwrite
# each other's policy. ``s1_implies`` permutes (a, b) so static a -> b fails.
STAGE_CASTS = {
    's1_activate':    (('Felix', 'self'), ('self', 'cat'), ('cat', 'Felix')),
    's1_conceptualize': (('Ciao', 'dog'), ('dog', 'mat'), ('mat', 'Ciao')),
    's1_visualize':   (('rug', 'bell'), ('bell', 'flash'), ('flash', 'rug')),
    's1_imagine':     (('glow', 'stripe'), ('stripe', 'shade'), ('shade', 'glow')),
    's1_store_recall': (('orb', 'arc'), ('arc', 'dot'), ('dot', 'orb')),
    's1_implies':     (('pip', 'rim'), ('rim', 'hub'), ('hub', 'pip'),
                       ('rim', 'pip'), ('hub', 'rim'), ('pip', 'hub')),
    's1_sign':        (('kite', 'ring'), ('leaf', 'wave')),
    's1_act':         (('tap', 'nod'), ('nod', 'hum'), ('hum', 'tap')),
    's1_noun':        tuple(permutations(('cup', 'key', 'pen'), 2)),
}


def world_entities():
    """Canonical persistent entities and their fixed sensory forms across all ages."""
    return json.loads(WORLD_ENTITIES_PATH.read_text())


def entity_scene(name, origin):
    """Render a persistent world entity's canonical intensity/offset form at ``origin``."""
    spec = world_entities()[name]
    level = int(spec['intensity'])
    ox, oy = origin
    return sorted([[ox + int(dx), oy + int(dy), 0, level] for dx, dy in spec['offsets']])


SYSTEM1_STAGES = tuple('s1_' + name for name in (
    'activate', 'conceptualize', 'visualize', 'imagine', 'store_recall',
    'sign', 'implies', 'act', 'noun', 'nothing', 'everything', 'measure',
    'intersection', 'union', 'complement', 'overlap', 'underlap', 'connected',
    'boundary', 'conjunction'))


ACTIVATE_DELAYS = (0, 1, 2, 3, 4)
STORE_RECALL_TRAIN_DELAYS = (5, 6, 7, 8, 9)
STORE_RECALL_TEST_DELAYS = (8, 9)


def _distractor_turns(stage, a, x, u, y, variant, delay):
    """Render ``delay`` silent distractor turns inside the episode's field half."""
    # The neutral recall probe must not reveal the missing cue by exclusion.
    others = (('grain', 'beam') if stage == 's1_store_recall' else
              [name for name, _ in STAGE_CASTS[stage] if name != a])
    half = (x // 16) * 16
    turns = []
    for k in range(delay):
        other = others[(variant + k) % len(others)]
        ox = half + ((u - half + 1 + 2 * k) % 12)
        oy = 6 + ((y - 6 + 2 * (k + 1)) % 20)
        turns.append(dict(text='', scene=entity_scene(other, (ox, oy))))
    return tuple(turns)


def system1_case(stage, x, y, variant, cast, *, delay=None):
    """Render a sensory fact; compute its target from the observed support.

    The anchor identifies an episode even when its task field is empty or
    pervasive. Canonical world entities keep the same intensity and relative
    form across train, test, and every age stage.
    """
    op = stage.removeprefix('s1_')
    a, b = cast
    def scene(points):
        return [[u, v, 0, 255] for u, v in sorted(points)]
    def turn(text, points):
        return dict(text=text, scene=scene(points))
    def eturn(text, pixels):
        return dict(text=text, scene=pixels)
    def truth(value):
        return 'true' if value else 'false'
    # Keep all local regions inside their split's half of the field (dx <= 2, shift <= 1).
    u = (x // 16) * 16 + x % 12
    p, q = {(u, y)}, {(u + 1, y)}
    # Field games include genuinely empty and pervasive scenes. Vary both
    # anchor coordinates so deduplication cannot discard repeated absences.
    anchor = turn('', {(x, 4 if stage in STAGE_CASTS else y - 4)})
    if op == 'activate':
        d = (variant % len(ACTIVATE_DELAYS)) if delay is None else int(delay)
        return Example(stage, eturn('', entity_scene(a, (u, y))), a,
                       context=(eturn(a, entity_scene(a, (u, y))),
                                *_distractor_turns(stage, a, x, u, y, variant, d)))
    if op == 'store_recall':
        d = STORE_RECALL_TEST_DELAYS[variant % len(STORE_RECALL_TEST_DELAYS)] if delay is None else int(delay)
        return Example(stage, anchor, a,
                       context=(eturn(a, entity_scene(a, (u, y))),
                                *_distractor_turns(stage, a, x, u, y, variant, d)))
    if op == 'conceptualize':
        label, other = (a, b) if (variant // 6) % 2 == 0 else (b, a)
        form = entity_scene(label, (u, y))
        is_match = variant % 2 == 0
        probe = entity_scene(label if is_match else other, (u + 1, y + 1))
        answer = label if is_match else ''
        return Example(stage, eturn('', probe), answer,
                       context=(eturn(label, form),))
    if op == 'visualize':
        return Example(stage, a, a, context=(eturn(a, entity_scene(a, (u, y))),))
    if op == 'imagine':
        whole = p | q if variant % 2 else p
        return Example(stage, turn('', q), a if (whole & q) else '',
                       context=(turn(a, whole),
                                turn('', p)))
    if op == 'sign':
        cue, target = cast
        form = entity_scene(cue, (u, y))
        shifted = entity_scene(cue, (u + 1, y + 1))
        return Example(stage, eturn(cue, shifted), target,
                       context=(eturn(f'{cue} {target}', form),))
    if op == 'implies':
        return Example(stage, eturn(a, entity_scene(a, (u, y))), b,
                       context=(eturn(a, entity_scene(a, (u, y))),
                                eturn(b, entity_scene(b, (u + 1, y + 2)))))
    if op == 'act':
        return Example(stage, eturn('', entity_scene(a, (u, y))), a,
                       context=(eturn(a, entity_scene(a, (u, y))),))
    if op == 'noun':
        return Example(stage, eturn('', entity_scene(a, (u, y))), a,
                       context=(eturn(a, entity_scene(a, (u, y))),
                                eturn(b, entity_scene(b, (u + 1, y + 2)))))
    if op in ('nothing', 'everything', 'measure'):
        full = {(i, j) for i in range(32) for j in range(32)}
        field = (full, set(), p, set())[variant % 4] if op == 'everything' else (p if variant % 2 else set())
        context = (anchor,)
        if op == 'measure':
            # Conflicting earlier observations are superseded by the final
            # explicitly time-local measurement, not a Boolean convention.
            context += (turn('', p if not field else set()),)
        prompt = 'everything' if op == 'everything' else ''
        answer = field == full if op == 'everything' else bool(field)
        return Example(stage, turn(prompt, field), truth(answer), context=context)
    if op == 'boundary':
        region = {(u + i, y + j) for i in range(3) for j in range(3)}
        point = (u, y + 1) if variant % 2 else (u + 1, y + 1)
        neighbors = {(point[0] + dx, point[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        answer = point in region and not neighbors <= region
        return Example(stage, turn('boundary', {point}), truth(answer),
                       context=(anchor, turn('', region)))
    if op == 'connected':
        left, right = p, (q if variant % 2 else {(u + 2, y)})
        answer = any(abs(i - k) + abs(j - l) == 1 for i, j in left for k, l in right)
    elif op == 'union':
        left, right = ((set(), set()), (p, set()), (set(), q), (p, q))[variant % 4]
        answer = bool(left | right)
    elif op in ('intersection', 'complement', 'overlap', 'underlap'):
        left, right = ((p, p), (p, q), (set(), q), (p | q, p))[variant % 4]
        result = {'intersection': left & right, 'union': left | right,
                  'complement': left - right, 'overlap': left & right,
                  'underlap': (left | right) - (left & right)}[op]
        answer = bool(result)
    elif op in ('conjunction', 'and and or'):
        first, second = bool((variant % 4) // 2), bool(variant % 2)
        left, right = p if first else set(), q if second else set()
        word = 'or' if op == 'and and or' and variant % 8 >= 4 else 'and'
        answer = bool(left or right) if word == 'or' else bool(left) and bool(right)
        # Preserve the authored Boolean pairs alongside their sensory facts.
        prompt = f'{truth(first)} {word} {truth(second)}'
        return Example(stage, prompt, truth(answer), context=(anchor,
                       turn('', left), turn('', right)))
    else:
        raise ValueError(f'unknown System 1 stage {stage!r}')
    return Example(stage, op, truth(answer), context=(anchor, turn('', left), turn('', right)))


def system1_examples(stage, split, seed, count):
    """Disjoint spatial episodes, varied independently of their truth labels."""
    if stage not in (*SYSTEM1_STAGES, 'and and or'):
        raise ValueError(f'unknown System 1 stage {stage!r}')
    if split not in ('train', 'test') or count < 1:
        raise ValueError('expected train/test and a positive count')
    rng = random.Random(f'{seed}/system1/{stage}/{split}')
    start = 0 if split == 'train' else 16
    locations = [(x, y) for x in range(start, start + 16) for y in range(6, 28)]
    rng.shuffle(locations)
    if stage in STAGE_CASTS:
        # Sampling modulo 12 can alias two distinct source positions and
        # cause XML deduplication to drop one class from the balanced set.
        locations = [(x, y) for x, y in locations if x < start + 12]
    def _delay_for(i):
        if stage == 's1_activate':
            if split == 'train':
                return ACTIVATE_DELAYS[(i * len(ACTIVATE_DELAYS)) // count]
            return ACTIVATE_DELAYS[i % len(ACTIVATE_DELAYS)]
        if stage == 's1_store_recall':
            if split == 'train':
                return STORE_RECALL_TRAIN_DELAYS[(i * len(STORE_RECALL_TRAIN_DELAYS)) // count]
            return STORE_RECALL_TEST_DELAYS[i % len(STORE_RECALL_TEST_DELAYS)]
        return None
    casts = STAGE_CASTS.get(stage, WORLD_PAIRS)
    if stage == 's1_conceptualize':
        # Each pair shares a cue and displacement. Reverse the three directed
        # edges on alternate blocks so either other form can be a foil.
        cases = []
        for i in range(min(count, 2 * len(locations))):
            case = system1_case(stage, *locations[i // 2], i, casts[(i // 2) % len(casts)])
            if split == 'train' and i < count // 2:
                cue, = case.context
                x, y = locations[i // 2]
                # Name the first translation, then compare the second.
                first = dict(text='', scene=entity_scene(cue['text'], (x + 1, y)),
                             target=cue['text'], valence=.5)
                case.context = (cue, first)
            cases.append(case)
        return cases
    # Keep every input combination on the exam. During training, alternate
    # rare and common outcomes at independent locations within each block.
    balanced = {
        's1_everything': (0, 1, 0, 2),
        's1_union': (0, 1, 0, 2, 0, 3),
        's1_underlap': (0, 1, 0, 2, 0, 3),
        's1_conjunction': (3, 0, 3, 1, 3, 2),
    }.get(stage) if split == 'train' else None
    cases = []
    for i, (x, y) in enumerate(locations[:count]):
        variant = balanced[i % len(balanced)] if balanced else i
        case = system1_case(stage, x, y, variant, casts[i % len(casts)], delay=_delay_for(i))
        if split == 'train' and stage in ('s1_store_recall', 's1_implies'):
            # A static transfer schedule. All signs in a block receive the
            # same outcome. The last block and every exam are unaided.
            phase = 3 * i // count
            # Both windows are judged, including omission during fading.
            # Other observations (especially distractors) remain unjudged.
            case.context[0]['valence'] = .5 if phase == 0 else 0.
            case.text['valence'] = .5 if phase == 1 else 0.
        cases.append(case)
    return cases
