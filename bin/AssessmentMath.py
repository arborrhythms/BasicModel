"""Seeded assessment of arithmetic and of the link between number words and intensity."""
import random

import torch

from AgeChart import Question
from math_chain_corpus import NUMBER_WORDS, graded


def math_cases(seed, count):
    """Sample test documents from each grade, keeping answer lines outside the input."""
    if count < 1:
        raise ValueError('math examples per grade must be positive')
    rng = random.Random(seed)
    for grade, splits in graded(seed).items():
        if grade == 'counting':
            cases = [Question(f'what follows {left} ?', right)
                     for left, right in zip(NUMBER_WORDS, NUMBER_WORDS[1:])]
        else:
            cases = [Question(doc.sentences[doc.question], doc.answer,
                              context=doc.sentences[:doc.question]) for doc in splits['test']]
        yield grade, rng.sample(cases, min(count, len(cases)))


@torch.no_grad()
def number_modalities(model, numbers, *, include_scalar=False):
    """Read each quantity across configured modalities and score both outputs from each reading."""
    from Assessment import _State, preserved
    from Output import intensity
    from Spaces import SentenceTooLong
    from What import What

    records = []
    state = _State(model)
    space = model.inputSpace
    for number in numbers:
        if not 0 <= number <= 10:
            raise ValueError('the intensity lesson represents numbers zero through ten')
        word, level = NUMBER_WORDS[number], 25 * number
        scene = [[0, 0, 0, level]] if level else torch.zeros(1, 1)
        modes = [('word', word), ('pixel', dict(text='', scene=scene))]
        if include_scalar:
            modes.append(('scalar', dict(text='', scalar=level / 255.)))
        for sense, stimulus in modes:
            record = dict(number=number, source=sense, expected_word=word, expected_value=level / 255.)
            records.append(record)
            needs_intensity = sense in ('pixel', 'scalar')
            if space.model_type != 'embedding' or (sense == 'pixel' and
                    not (space.reads_intensity and space.scene_shape)) or (
                    sense == 'scalar' and not space.reads_intensity) or (
                    sense == 'word' and not space.reads_text):
                record.update(status='unavailable', reason='input modality unavailable')
                continue
            try:
                with preserved(model, state):
                    reading = model.understand(space.prepInput([stimulus]))
                    answer = model.reverseOutput(reading, model.resolveAnswer(reading, What.inference(0)))
                    value = intensity(model, answer) if model.answers_intensity else None
                    record['word'] = answer.texts[0] if model.answers_text and answer.texts else None
                    record['value'] = float(value.item()) if value is not None and value.numel() == 1 else None
            except SentenceTooLong as error:
                record.update(status='unavailable', reason=str(error))
                continue
            record['word_correct'] = record['word'] == word if model.answers_text else None
            record['value_correct'] = (abs(record['value'] - level / 255.) <= .5 / 255.
                                       if record['value'] is not None else None)
            checks = (record['word_correct'], record['value_correct'])
            record['status'] = 'failed' if False in checks else 'unavailable' if None in checks else 'passed'
    return records


def early_abilities(model, seed, count):
    """Ask about the same quantities four ways. Each score stands on its own."""
    from Assessment import assess_math_examples
    from SyntheticMath import Example
    if count < 1:
        raise ValueError('assessment requires a positive number of examples')
    numbers = random.Random(seed).sample(range(11), min(count, 11))
    space = model.inputSpace
    text = space.model_type == 'embedding' and space.reads_text
    felt = space.model_type == 'embedding' and space.reads_intensity
    reports = {}
    for name, available in [('single-word echo', text and model.answers_text),
                            ('feeling to word', felt and model.answers_text),
                            ('word to feeling', text and model.answers_intensity),
                            ('spoken instruction', text and model.answers_text)]:
        if not available:
            reports[name] = dict(status='unavailable', reason='requires the input and output modalities')
            continue
        cases = []
        for n in numbers:
            word, level = NUMBER_WORDS[n], 25*n/255.
            stimulus, expected = word, word
            if name == 'feeling to word':
                stimulus = dict(text='', scalar=level)
            elif name == 'word to feeling':
                expected = level
            elif name == 'spoken instruction':
                cue = ('say', 'repeat', 'echo')[(n+2) % 3]
                stimulus = f'{cue} {word}'
            cases.append(Example(name, stimulus, expected))
        rows = assess_math_examples(model, cases)
        passed = sum(row['correct'] for row in rows)
        unavailable = sum('unavailable' in row for row in rows)
        status = 'passed' if passed == len(rows) else 'failed'
        if passed + unavailable == len(rows) and unavailable:
            status = 'unavailable'
        reports[name] = dict(status=status, passed=passed, total=len(rows), unavailable=unavailable, cases=rows)
    for row in reports.values():
        row['assessed_model_age'] = float(model.age)
    return reports


def assess_math_grades(model, seed, count):
    from Assessment import _text_row
    text = model.inputSpace.model_type == 'embedding' and model.inputSpace.reads_text
    return {grade: _text_row(model, cases) if text else dict(status='unavailable', reason='requires words')
              for grade, cases in math_cases(seed, count)}


def assess_math(model, seed, count):
    from educate import personality_observations, personality_questions
    grades = assess_math_grades(model, seed, count)
    text = model.inputSpace.model_type == 'embedding' and model.inputSpace.reads_text
    numbers = random.Random(seed).sample(range(11), min(count, 11))
    return dict(seed=seed, grades=grades, abilities=early_abilities(model, seed, count), modalities=number_modalities(model, numbers),
                hypotheses=personality_observations(model, personality_questions()) if text else {})
