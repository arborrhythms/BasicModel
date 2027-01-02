"""Externally observable presentations for the measured rows in ModelAge.md."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Question:
    text: str
    answer: str
    prompt: str | None = None
    context: tuple = ()


def sensory_question(case):
    """Present a legacy prompt as a real turn after its supplied context.

    A multimodal statement retains its object on the question turn. The
    desired answer is untouched and never contributes to either input.
    """
    if not case.prompt:
        return case
    from dataclasses import replace
    source = (dict(case.text, text=case.prompt) if isinstance(case.text, dict)
              else case.prompt)
    context = case.context + ((case.text,) if case.text != source else ())
    return replace(case, text=source, prompt=None, context=context)


DATA = Path(__file__).resolve().parents[1] / 'data'


def measured_rows():
    return json.loads((DATA / 'lessons/age-chart.json').read_text())


def next_barrier(assessment):
    """Name the next chart group without presenting it or predicting failure."""
    age = assessment.get('age')
    if age is None:
        return None
    upcoming = [row for row in measured_rows() if row['age'] > age]
    if not upcoming:
        return None
    years = upcoming[0]['age']
    outcomes = {row['measure']: row['status'] for row in assessment['rows']}
    measures = [row['measure'] for row in upcoming if row['age'] == years
                and outcomes.get(row['measure']) != 'passed']
    statuses = {outcomes.get(name, 'unassessed') for name in measures}
    return dict(age=years, measures=measures,
                status=next(iter(statuses)) if len(statuses) == 1 else 'mixed')


def xor_mse_bar():
    return next(row['maximum_mse'] for row in measured_rows() if row['measure'] == 'exclusive or')


def echo_lesson():
    """The echo lesson (plan §9.15, 4): each word of the 1.00 row among two
    others of that row, at each place in turn, the answer that word alone
    (``data/lessons/echo-among-words.json``). Its measure is the 1.00 row."""
    held = json.loads((DATA / 'lessons/echo-among-words.json').read_text())
    from What import PlacedText
    cases = []
    for case in held['cases']:
        words = case['text'].split(' ')
        at = case['place']
        if words[at] != case['answer']:
            raise ValueError('the echo lesson must name the word at its marked place')
        start = sum(len(word.encode('utf8')) + 1 for word in words[:at])
        cases.append(Question(case['text'], PlacedText(case['answer'], start)))
    return tuple(cases)


def early_lessons(split, *, source=DATA / 'lessons/early-age.json'):
    """Present the same tasks with a reserved cast for assessment."""
    spec = json.loads(source.read_text())
    if set(spec['train']).intersection(spec['heldout']):
        raise ValueError('early age lessons must reserve the assessment cast')
    recall, forms = [], []
    for word in spec[split]:
        for question in spec['recall_questions']:
            recall.append(Question(question, word, context=(word,)))
        forms.append(Question(word, word, context=(word,)))
        forms.append(Question(word + spec['near_match_suffix'], '', context=(word,)))
    return {'one word': tuple(recall), 'recognise a form': tuple(forms)}


def chart():
    corpus = DATA / 'corpus-lessons.json'
    stages = json.loads(corpus.read_text())['stages']
    lesson = stages[0]
    sentences = tuple(sentence for document in lesson['documents']
        for record in document['records'] for sentence in record['sentences'])
    four_word_sentences = tuple(dict.fromkeys(sentence for stage in stages
        for document in stage['documents'] for record in document['records']
        for sentence in record['sentences'] if len(sentence.split()) == 4))
    words = tuple(dict.fromkeys(word for sentence in sentences for word in sentence[:-1].split()))
    counting = tuple(str(i) for i in range(1, 10))
    lesson_words = words + counting[:6]
    two = tuple(dict.fromkeys(' '.join(sentence.split()[:2]) + '.' for sentence in sentences))
    sources = dict(words=lesson_words, first_ten=lesson_words[:10], two=two,
                   sentences=sentences, four=four_word_sentences)
    early = early_lessons('heldout')
    rows = []
    for row in measured_rows():
        if 'system1_operator' in row or 'system1_operators' in row:
            from SyntheticMath import WORLD_PAIRS, system1_case
            cases = tuple(system1_case(row['measure'], 16 + v, 8 + v, v, WORLD_PAIRS[v % len(WORLD_PAIRS)]) for v in range(4))
            rows.append((row['age'], row['measure'], cases))
            continue
        if 'early_lesson' in row:
            rows.append((row['age'], row['measure'], early[row['early_lesson']]))
            continue
        cases = [Question(text, row.get('answer', text))
                 for text in sources[row['corpus']]] if 'corpus' in row else []
        for case in row.get('cases', ()):
            if isinstance(case, str):
                cases.append(Question(case, case))
            else:
                cases.append(Question(case['text'], case['answer'], case.get('prompt'),
                                      tuple(case.get('context', ()))))
        rows.append((row['age'], row['measure'], tuple(cases)))
    return tuple(rows)


def synthetic_chart(seed):
    """Instantiate the measured sentence frames with a fresh, consistent cast."""
    import random
    import re
    from What import PlacedText

    rng = random.Random(seed)
    roles = (
        (('Felix', 'Ciao', 'Aster', 'Beryl', 'Linden', 'Sorrel'),
         ('Ada', 'Jo', 'Bo', 'Lex', 'Tess', 'Finn', 'Eli', 'Paz')),
        (('cat', 'dog'), ('fox', 'yak', 'owl', 'emu')),
        (('mat', 'rug'), ('bed', 'box', 'bag', 'log')),
        (('red', 'blue', 'green', 'gold'), ('pink', 'tan', 'gray', 'teal', 'brown')),
        (('x', 'y'), ('p', 'q', 'j', 'k')),
    )
    cast = {old: new for names, choices in roles
            for old, new in zip(names, rng.sample(choices, len(names)))}
    for name in ('Aster', 'Beryl', 'Linden', 'Sorrel'):
        cast[name + 'x'] = cast[name] + 'x'

    def render(text):
        return re.sub(r'\b\w+\b', lambda match: cast.get(match[0], match[0]), text)

    for age, measure, cases in chart():
        if measure.startswith('s1_'):
            from SyntheticMath import system1_examples
            yield age, measure, tuple(system1_examples(measure, 'train', seed, 16))
            continue
        if measure == 'exclusive or':
            pairs = [(a, b) for a in (0, 1) for b in (0, 1)]
            rng.shuffle(pairs)
            yield age, measure, tuple(pairs)
            continue
        if measure == 'test_echo_a_word_with_its_own_look':
            cases = echo_lesson()
        generated = []
        for case in cases:
            answer = render(case.answer)
            if isinstance(case.answer, PlacedText):
                prefix = case.text.encode()[:case.answer.place].decode()
                answer = PlacedText(answer, len(render(prefix).encode()))
            generated.append(Question(render(case.text), answer,
                render(case.prompt) if case.prompt else None, tuple(map(render, case.context))))
        # Boolean rows enumerate a finite truth table. Vary presentation order.
        rng.shuffle(generated)
        yield age, measure, tuple(generated)


def lesson_groups(cases, width, *, multimodal=False):
    """Contiguous lanes with matching context depth and presentation mode.

    Keep different input modalities in separate groups and present non-text
    targets individually. Never pad a lesson with another supervised example.
    """
    if width < 1:
        raise ValueError("lesson batch size must be positive")
    def key(case):
        if (not isinstance(case.text, (str, dict) if multimodal else str)
                or not all(isinstance(t, (str, dict)) for t in case.context)
                or not (case.answer is None or isinstance(case.answer, str))):
            return None
        modalities = tuple(tuple(sorted(t)) if isinstance(t, dict) else None for t in case.context)
        query = tuple(sorted(case.text)) if isinstance(case.text, dict) else None
        return modalities, query, case.answer is None, case.prompt
    start = 0
    while start < len(cases):
        kind = key(cases[start])
        stop = start + 1
        while (kind is not None and stop < min(start + width, len(cases))
               and key(cases[stop]) == kind):
            stop += 1
        yield start, cases[start:stop]
        start = stop


WORD_PAIRS = (('bat', 'bag'), ('pen', 'pet'), ('cup', 'cub'), ('fan', 'fat'))


def previous_sentences(split, count, *, single=False):
    """A one-step echo under continuous input, outside the certified chart.

    Keep each adjacent pair balanced. Hold out the combination of the two
    offsets so that complete triples never repeat on the exam.
    """
    messages = [f'{a} {b}' for a in ('ba', 'da', 'ga', 'ka') for b in ('mi', 'mu')]
    if single:
        messages = [word for pair in WORD_PAIRS for word in pair]
    shift = {'train': 1, 'test': 3}[split]
    cases = []
    for i in range(min(count, 48)):
        delta, a = divmod(i, len(messages))
        b = (a + delta + 1) % len(messages)
        c = (b + (delta + shift) % 6 + 1) % len(messages)
        cases.append(Question(messages[c], messages[b], context=(
            messages[a], dict(text=messages[b], target=messages[a]))))
    return cases


def degraded_words(split, count):
    """Two stored words, followed by the ambiguous beginning of either.

    Reserve the reverse order of each stem pair for assessment. Cross
    both endings independently so the distractor cannot supply the answer.
    """
    cases = []
    n = len(WORD_PAIRS)
    pairs = [(i, (i+1) % n) for i in range(n)] + [(0, 2), (1, 3)]
    for i, j in pairs:
        if split == 'test':
            i, j = j, i
        for a in WORD_PAIRS[i]:
            for b in WORD_PAIRS[j]:
                for target in (a, b):
                    cases.append(Question(target[:-1], target, context=(a, b)))
    return cases[:count]
