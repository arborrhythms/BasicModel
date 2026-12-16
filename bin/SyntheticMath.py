"""A finite-vocabulary math teacher. Facts and labels are computed at presentation time."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
import random

from math_chain_corpus import NUMBER_WORDS, HELD_OUT_PAIRS, chain_document


STAGES = ('number names', 'feelings', 'spoken instructions', 'collections', 'sentences', 'successor', 'addition',
          'bound names', 'chains', 'logic', 'subtraction', 'balances', 'products', 'fractions', 'linear equations',
          'right triangles', 'quadratic equations')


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



def prepare_echo(model, optimizer, *, seed, count, rounds):
    """Limit only the early motor lesson's step size, retaining optimizer state."""
    rates = [(group, group['lr']) for group in getattr(optimizer, 'param_groups', ())]
    try:
        for group, rate in rates:
            group['lr'] = min(rate, ECHO_LEARNING_RATE)
        return _prepare_echo(model, optimizer, seed=seed, count=count, rounds=rounds)
    finally:
        for group, rate in rates:
            group['lr'] = rate


def _prepare_echo(model, optimizer, *, seed, count, rounds):
    """Measure single-word echo on the student, teaching only while it is missing."""
    from AgeChart import Question
    from Assessment import ECHO_OPERATORS, _text_row, assess_word_echo, begin_echo_lesson, present_context
    from pretrain_to_age import teach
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
        language = model.languageSpace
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


def practice_recall(model, optimizer, cases, *, rounds):
    """Measure delayed recall before and after each pass with What.past.

    Keep this diagnostic separate from the echo and arithmetic passing bars.
    Each case supplies one previous observation and one question.
    """
    from Assessment import _text_row, begin_echo_lesson
    from pretrain_to_age import teach
    begin_echo_lesson(model)
    cases = tuple(cases)
    for attempt in range(rounds + 1):
        if attempt:
            teach(model, cases, optimizer, previous_input=True)
        yield _text_row(model, cases, previous_input=True)


@contextmanager
def lexical_practice(model, optimizer):
    """For a reader who can already speak, fit only lexical selection.

    Keep the regular teacher, objectives and optimizer. Suppressing gradients
    at step time also prevents momentum drift on the established reader.
    """
    def select(opt, args, kwargs):
        for group in opt.param_groups:
            for parameter in group['params']:
                if parameter is not model.outputSpace.motor_network.selection:
                    parameter.grad = None
    hooks = []
    try:
        for opt in model._optimizer_leaves(optimizer):
            hooks.append(opt.register_step_pre_hook(select))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def teach_examples(model, cases, optimizer):
    """Teach paired premises at the boundary and isolate the voluntary questions."""
    import torch
    from pretrain_to_age import teach
    questions = [replace(c, answer=torch.tensor([[c.answer]])) if isinstance(c.answer, float) else c
                 for c in cases]
    if questions:
        teach(model, questions, optimizer)


def teach_course(model, *, seed=0, facts_per_round=4, rounds=8, through=STAGES[-1], review=False):
    """Teach the first missed skill, recheck prior skills, then give a separate exam."""
    from Assessment import assess_math_examples
    if through not in STAGES or rounds < 1 or facts_per_round < 1:
        raise ValueError('invalid course target or budget')
    shape = model.inputSpace.scene_shape
    if not (model.inputSpace.reads_text and model.inputSpace.reads_intensity
            and model.answers_text and model.answers_intensity):
        raise ValueError('the synthetic course needs word and intensity inputs and outputs')
    optimizer = model.getOptimizer()
    if review:
        from pretrain_to_age import begin_review
        begin_review(model, optimizer)
        # Keep the student's optimizer moments and continue at the early
        # language rate while alternating modalities and reviewing speech.
        for group in getattr(optimizer, 'param_groups', ()):
            group['lr'] = min(group['lr'], ECHO_LEARNING_RATE)
        model._optimizer = optimizer
    history = prepare_echo(model, optimizer, seed=seed, count=facts_per_round, rounds=rounds)
    if history[-1]['status'] != 'passed':
        return dict(status='learning', first_unmet=history[-1]['stage'], history=history)
    if review:
        from AgeChart import Question, early_lessons
        from pretrain_to_age import review_batch
        prior_lessons = early_lessons('train')
        # Reuse only the training cast, now without a preceding cue.
        names = dict.fromkeys(q.context[0] for q in prior_lessons['one word'])
        prior_lessons['echo'] = tuple(Question(word, word) for word in names)
    stages = STAGES[:STAGES.index(through)+1]
    for index, stage in enumerate(stages):
        for attempt in range(rounds + 1):
            for prior in stages[:index+1]:
                cases = examples(prior, 'validation', seed, facts_per_round, shape)
                checks = assess_math_examples(model, cases)
                history.append(dict(stage=prior, round=attempt, checks=checks))
                if not all(row['correct'] for row in checks):
                    break
            else:
                break
            if attempt == rounds:
                return dict(status='learning', first_unmet=prior, history=history)
            training = examples(prior, 'train', seed + attempt + index * rounds, facts_per_round, shape)
            lexical = review and prior in ('number names', 'feelings') and model.age.item() >= 1
            with lexical_practice(model, optimizer) if lexical else nullcontext():
                teach_examples(model, training, optimizer)
                if review:
                    review_batch(model, prior_lessons, ('echo', 'recognise a form', 'one word'), optimizer,
                                 4 * (index * rounds + attempt))
    exam = {stage: assess_math_examples(model, examples(stage, 'test', seed, facts_per_round, shape))
            for stage in stages}
    passed = all(row['correct'] for checks in exam.values() for row in checks)
    report = dict(history=history, exam=exam)
    if through == STAGES[-1]:
        from AssessmentMath import assess_math_grades
        grades = assess_math_grades(model, seed, facts_per_round)
        report['assessment_grades'] = grades
        passed = passed and all(row['status'] == 'passed' for row in grades.values())
    report['status'] = 'passed' if passed else 'transfer failed'
    return report


def run_demo(model=None, *, through='addition', facts_per_round=2, rounds=2, seed=0):
    """Run a compact multimodal synthetic math playground demo and return course + modality summary."""
    from AssessmentMath import early_abilities, number_modalities
    from Models import BaseModel
    from data import Data
    from pathlib import Path

    owns_model = model is None
    if owns_model:
        config = Path(__file__).resolve().parents[1] / 'data/Basic.xml'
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
    from pretrain_to_age import save_checkpoint

    parser = argparse.ArgumentParser(description='Train on generated word, feeling and collection lessons.')
    parser.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[1]/'data/Basic.xml')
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
            save_checkpoint(model, args.save)
        report['corpus_draw'] = args.seed
        print(json.dumps(report))
    finally:
        model.End()


if __name__ == '__main__':
    main()
