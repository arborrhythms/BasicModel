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


def exercises():
    for stage in LEVELS:
        for index in range(64):
            a, b = divmod(index, 8)
            x, y = a + 1, b + 1
            split = 'validation' if (a + b) % 8 == 0 else 'test' if (a + b) % 8 == 1 else 'train'
            if stage == 'cardinality':
                row = example(dict(text='How many?', scene=scenes(x, index)), NUMBER_WORDS[x])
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
        if stage == 'number-word':
            for x in range(1, 9):
                yield dict(stage=stage,split='train',**example(
                    dict(text=NUMBER_WORDS[x],scalar=x / 8),NUMBER_WORDS[x]))


def cut_rows(root):
    data = root / 'data'
    words = set(json.loads((data/'lessons/parts-of-speech.json').read_text())['vocabulary'])
    words.update(json.loads((data/'felt/manifest.json').read_text())['vocabulary'])
    words.update(NUMBER_WORDS)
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
    for row in exercises():
        for item in [*row['context'], row['text'], row['answer']]:
            text = item.get('text','') if isinstance(item,dict) else item
            marks.update(c for c in text if c.isascii() and not c.isalnum())
    marks = sorted(marks | {'\n'})
    for index, word in enumerate(words):
        other = words[(index+1) % len(words)]
        yield 'single', word
        yield 'space', f'{word} {other}'
        for delimiter in marks:
            yield 'delimiter', f'{word} {other}'
            yield 'delimiter', f'{word}{delimiter}{other}'
    for n in range(100):
        yield 'digits', str(n)
        yield 'number-word', f'{n} {words[n % len(words)]}'


def freeze(root=ROOT):
    dest = root/'data/math'
    files = []
    for name, rows in [('cut', (dict(stage=k,text=v) for k,v in cut_rows(root))),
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
