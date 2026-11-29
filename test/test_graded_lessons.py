import json
from collections import defaultdict

from graded_lessons import ROOT, LEVELS, exercises
from math_chain_corpus import frozen_documents
from training_corpus import sha256_file


def test_frozen_exercises_and_cut_match_the_manifest():
    directory=ROOT/'data/math'
    manifest=json.loads((directory/'manifest.json').read_text())
    for entry in manifest['graded_lessons']:
        assert sha256_file(directory/entry['file']) == entry['sha256']
    assert list(exercises()) == [json.loads(line) for line in (directory/'exercises.jsonl').read_text().splitlines()]
    cut=[json.loads(line) for line in (directory/'cut.jsonl').read_text().splitlines()]
    assert {r['stage'] for r in cut} == {'single','space','delimiter','digits','number-word'}
    assert max(len(r['text'].encode()) for r in cut) <= 64


def test_academic_and_modal_prompts_are_held_out_by_input():
    splits=defaultdict(lambda:defaultdict(set))
    for r in exercises():
        key=json.dumps([r['context'],r['text']],sort_keys=True)
        splits[r['stage']][r['split']].add(key)
    assert set(splits)==set(LEVELS)
    for parts in splits.values():
        assert parts['train'] and parts['validation'] and parts['test']
        assert parts['train'].isdisjoint(parts['validation']|parts['test'])
        assert parts['test'].isdisjoint(parts['validation'])


def test_math_loader_and_felt_loader_use_the_frozen_questions():
    from data import Data
    data=Data()
    data.load('math_chain')
    docs=frozen_documents(ROOT/'data/math')
    for part in docs:
        assert getattr(data,part+'_input') == [text for doc in docs[part] for text in doc.sentences]
    data.load('felt')
    assert any(row['scene'] for row in data.train_input)
    assert len(data.train_input)==len(data.text_answers['train'])==len(data.source_addresses['train'])

def test_every_text_measure_has_separate_practice_presentations():
    from AgeChart import chart, early_lessons, echo_lesson
    from age_practice import practice
    lessons = {**practice(), **early_lessons('train'),
               'test_echo_a_word_with_its_own_look': echo_lesson()}
    for _, task, cases in chart():
        if cases:
            assert lessons[task] and set(cases).isdisjoint(lessons[task])
