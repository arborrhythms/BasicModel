"""Frozen cut, perceptual arithmetic and academic exercises for the staged trainer."""
import hashlib
import json
from pathlib import Path

from math_chain_corpus import NUMBER_WORDS, HELD_OUT_PAIRS

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'data/math'
LEVELS = ('cardinality', 'number-word', 'sum-scenes', 'fractions', 'conditional-probability', 'linear-equations',
          'quadratics', 'derivatives', 'integrals', 'matrix-determinants')


def example(text, answer, *, context=()):
    return dict(text=text, answer=answer, context=list(context))


def scenes(count, layout):
    return [[(layout + i) % 8, ((layout + i) // 8) % 8, 0, 128]
            for i in range(count)]


# These explanations supply procedures without filling in an exercise's answer.
METHODS = {
    'fractions': 'Use a common denominator. Add the numerators and reduce the result.',
    'conditional-probability': 'Restrict the sample to the stated group. Divide the favorable count by its total.',
    'linear-equations': 'Undo the addition on both sides, then divide by the coefficient.',
    'quadratics': 'Factor the polynomial. Each factor can vanish. Compare the resulting roots.',
    'derivatives': 'Differentiate the power first, then evaluate the derivative at the given point.',
    'integrals': 'Find an antiderivative. Subtract its lower endpoint value from its upper endpoint value.',
    'matrix-determinants': 'Multiply the main diagonal entries and subtract the other diagonal product.',
}


def transfer_prompt(stage, x, y):
    """Apply the same operation in a different representation on reserved pairs."""
    return {
        'fractions': f'A tank receives {x}/8 L and {y}/4 L. How many liters were added?',
        'conditional-probability': f'Red contains {x} circles and {y} squares. What fraction of red is circular?',
        'linear-equations': f'A bill of {x*y+1} includes a fee of 1. At {x} per hour, how many hours?',
        'quadratics': f'Two numbers add to {x+y} and multiply to {x*y}. Give the larger.',
        'derivatives': f'Position is {x} times time squared. What is velocity at time {y}?',
        'integrals': f'Flow at time t is {2*x}t. What volume arrives between 0 and {y}?',
        'matrix-determinants': f'Columns ({x},2) and (1,{y}) span what signed area?',
    }[stage]


def exercises():
    for stage in LEVELS:
        for index in range(64):
            a, b = divmod(index, 8)
            x, y = a + 1, b + 1
            split = 'validation' if (a + b) % 8 == 0 else 'test' if (a + b) % 8 == 1 else 'train'
            if stage == 'cardinality':
                # Each count occurs at every starting position in the box.
                # Reserve layouts separately within each cardinality.
                if b:
                    continue
                for layout in range(64):
                    part = ('validation' if layout % 8 == 0 else
                            'test' if layout % 8 == 1 else 'train')
                    yield dict(stage=stage, split=part, **example(
                        dict(text='How many?', scene=scenes(x, layout)), NUMBER_WORDS[x]))
                continue
            elif stage == 'number-word':
                # The word and scalar are observed together, in varied scene layouts.
                row = example(dict(text='Name the number.', scalar=x / 8, scene=scenes(x, index)), NUMBER_WORDS[x])
            elif stage == 'sum-scenes':
                if (x,y) in HELD_OUT_PAIRS:
                    split = 'test'
                row = example(dict(text='How many altogether?', scene=scenes(y, index)),
                              NUMBER_WORDS[x+y], context=[dict(text='First group.', scene=scenes(x, index))])
            elif stage == 'fractions':
                from fractions import Fraction
                row = example(f'Add {x}/8 and {y}/4. Simplify.', str(Fraction(x,8)+Fraction(y,4)))
            elif stage == 'conditional-probability':
                from fractions import Fraction
                row = example(f'Of the red tiles, {x} are round and {y} square. Given red, what is P(round)?', str(Fraction(x,x+y)))
            elif stage == 'linear-equations':
                row = example(f'Solve {x}u + 1 = {x*y+1} for u.', str(y))
            elif stage == 'quadratics':
                row = example(f'Find the larger root of u^2 - {x+y}u + {x*y} = 0.', str(max(x,y)))
            elif stage == 'derivatives':
                row = example(f'For f(t) = {x}t^2, find f\'( {y} ).', str(2*x*y))
            elif stage == 'integrals':
                row = example(f'Integrate {2*x}t from 0 to {y}.', str(x*y*y))
            else:
                row = example(f'Find the determinant of [[{x},1],[2,{y}]].', str(x*y-2))
            yield dict(stage=stage, split=split, **row)
            if stage in METHODS:
                if split == 'train':
                    yield dict(stage=stage, split=split, **example(
                        row['text'], row['answer'], context=[METHODS[stage]]))
                elif split == 'test':
                    yield dict(stage=stage, split='transfer', **example(
                        transfer_prompt(stage, x, y), row['answer']))
        if stage == 'number-word':
            for x in range(1, 9):
                yield dict(stage=stage,split='train',**example(
                    dict(text=NUMBER_WORDS[x],scalar=x / 8),NUMBER_WORDS[x]))


def reading_subgoals():
    """Unordered pairs of familiar forms are assigned before rendering a case."""
    nouns = ('drum', 'bell', 'lamp', 'book', 'cup', 'coin', 'key', 'hat')
    materials = ('wood', 'glass', 'stone', 'metal', 'clay', 'paper', 'wool', 'silk')
    colors = ('blue', 'green', 'red', 'gold', 'pink', 'gray', 'white', 'black')
    for a, noun in enumerate(nouns):
        for b, material in enumerate(materials):
            band = (a + b) % 8
            if band >= 6:
                continue
            split = 'train' if band < 4 else 'validation' if band == 4 else 'test'
            sequence = f'{noun} {material}' if a % 2 else f'{material} {noun}'
            three = f'{sequence} {colors[(a+2*b) % 8]}'
            relation = ('in', 'on')[(a + b // 2) % 2]
            statement = f'The {noun} is {relation} the {material} box.'
            for name, case in (
                ('two-forms-in-order', example(sequence, sequence)),
                ('three-unrelated-forms', example(three, three)),
                ('property-and-thing', example(f'What color is the {noun}?',
                    colors[b], context=[f'The {noun} is {colors[b]}.'])),
                ('where-in-or-on', example(f'Where is the {noun}?',
                    f'{relation} the {material} box', context=[statement])),
            ):
                yield dict(stage=name, split=split, **case)


def cut_rows(root):
    data = root / 'data'
    words = set(json.loads((data/'lessons/parts-of-speech.json').read_text())['vocabulary'])
    words.update(json.loads((data/'felt/manifest.json').read_text())['vocabulary'])
    words.update(NUMBER_WORDS)
    words.update(json.loads((data/'lessons/early-age.json').read_text())['train'])
    words.update(json.loads((data/'lessons/cut-forms.json').read_text()))
    for path in sorted((data/'games/recipes').glob('*.json')):
        recipe = json.loads(path.read_text())
        for entries in recipe['fillers'].values():
            for entry in entries:
                words.update(v for v in entry.values() if isinstance(v,str))
    words = sorted(words)
    from training_corpus import units
    texts = (text for _, _, _, doc in units(root, include_extensions=False) for text in doc)
    marks = {c for text in texts for c in text if c.isascii() and not c.isalnum()}
    from itertools import chain
    for row in chain(exercises(), reading_subgoals()):
        for item in [*row['context'], row['text'], row['answer']]:
            text = item.get('text','') if isinstance(item,dict) else item
            marks.update(c for c in text if c.isascii() and not c.isalnum())
    # Include the marks seen only in felt scenes or in the passage curriculum.
    felt = json.loads((data/'felt/manifest.json').read_text())
    for entry in felt['files']:
        for line in (data/'felt'/entry['path']).read_text().splitlines():
            for item in json.loads(line)['entries']:
                marks.update(c for c in item['text'] if c.isascii() and not c.isalnum())
    passages = json.loads((data/'lessons/passage-transfer.json').read_text())
    for split in passages.values():
        for case in split:
            for text in [*case['context'], case['text'], case['answer']]:
                marks.update(c for c in text if c.isascii() and not c.isalnum())
    marks = sorted(marks | {'\n'})
    pairs = list(zip(words, words[1:] + words[:1]))
    for word in words:
        yield dict(stage='single', text=word)
    for left, right in pairs:
        yield dict(stage='space', text=f'{left} {right}')
    for mark in marks:
        for left, right in pairs:
            yield dict(stage='delimiter', mark=mark, text=f'{left} {right}')
            yield dict(stage='delimiter', mark=mark, text=f'{left}{mark}{right}')
    for n in range(100):
        yield dict(stage='digits', text=str(n))
    for n in range(100):
        yield dict(stage='number-word', text=f'{n} {words[n % len(words)]}')


def cut_probes(rows):
    """Reserve nonadjacent pairs of familiar forms. Never teach a probe surface."""
    trained = {row['text'] for row in rows}
    words = [row['text'] for row in rows if row['stage'] == 'single']
    marks = sorted({row['mark'] for row in rows if row['stage'] == 'delimiter'})
    reserved = {}
    for mark in marks:
        pairs = [(left, mark, right) for left, right in zip(words, words[2:])
                 if left != right and f'{left}{mark}{right}' not in trained]
        if len(pairs) < 8:
            raise ValueError(f'insufficient reserved pairs for {mark!r}')
        reserved[mark] = pairs[:8]
    return reserved


def freeze(root=ROOT):
    dest = root/'data/math'
    files = []
    for name, rows in [('cut', cut_rows(root)), ('reading-subgoals', reading_subgoals()),
                       ('exercises', exercises())]:
        payload = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows).encode()
        filename = name+'.jsonl'
        (dest/filename).write_bytes(payload)
        files.append(dict(file=filename,sha256=hashlib.sha256(payload).hexdigest()))
    path = dest/'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['graded_lessons'] = files
    path.write_text(json.dumps(manifest,indent=1,sort_keys=True)+'\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['freeze'])
    parser.parse_args()
    freeze()
