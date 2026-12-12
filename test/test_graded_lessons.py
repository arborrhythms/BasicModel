import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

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
        for left, right in combinations(parts.values(), 2):
            assert left.isdisjoint(right)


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


def test_cut_checks_eight_unseen_pairs_per_mark_and_frozen_stage_surfaces(tmp_path):
    from cut_lesson import STAGE_PROBES, teach_cut
    from graded_lessons import cut_probes, cut_rows
    rows = list(cut_rows(ROOT))
    frozen = [json.loads(line) for line in (ROOT/'data/math/cut.jsonl').read_text().splitlines()]
    assert rows == frozen
    trained = {r['text'] for r in rows}
    for pairs in cut_probes(rows).values():
        assert len(set(pairs)) == 8
        assert all(''.join(parts) not in trained for parts in pairs)
    from training_corpus import units
    held = {v for _, split, _, doc in units(ROOT) if split != 'train'
            for v in doc if isinstance(v, str)}
    assert all(''.join(case) in held for case in STAGE_PROBES.values())
    presented = []
    # A reader that always returns one unit cannot pass any contrastive probe.
    result = teach_cut(rows, present=presented.extend, spans=lambda b: [(0, len(b))],
                       repetitions=2, blocks=1, report_path=tmp_path/'cut.json')
    for mark in result['delimiters'].values():
        assert mark['first_observed_pass'] is None and mark['presentations'] == 64
    assert len(presented) == sum(r['presentations'] for r in result['phases'])


def test_cardinality_has_reserved_layouts_for_each_count():
    from collections import Counter
    counts = Counter((r['answer'], r['split']) for r in exercises() if r['stage'] == 'cardinality')
    for word in ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'):
        assert counts[word, 'train'] == 48
        assert counts[word, 'validation'] == counts[word, 'test'] == 8


def test_trainer_keeps_all_worked_questions_and_their_premises():
    from educate import math_questions
    documents = (ROOT/'data/math/grade-05.jsonl').read_text().splitlines()
    worked = next(doc for line in documents if (doc := json.loads(line)['document'])['questions'])
    cases = list(math_questions(worked))
    assert len(cases) == len(worked['sentences'])
    for index, target in [*worked['questions'], (worked['question'], worked['answer'])]:
        assert cases[index].answer == target
        assert cases[index].context == tuple(worked['sentences'][:index])
    assert cases[-1].answer is None


def test_trainer_scores_every_frozen_split_and_keeps_speech_out_of_training(tmp_path):
    from educate import cohorts
    from unittest.mock import patch
    assembly = tmp_path/'data/corpus/assembly-01'
    assembly.mkdir(parents=True)
    # Every band includes the same common utterance in a different split.
    shards = []
    for band in range(6):
        path = assembly/f'stage-{100 + band:04}.jsonl'
        records = [dict(text='hello.', split=('test' if band else 'train'))]
        records.extend(dict(text=f'{band} {split} {i}', split=split)
                       for i in range(32) for split in ('train','validation','test'))
        path.write_text(''.join(json.dumps(row) + '\n' for row in records))
        shards.append(dict(path=path.name, sha256=sha256_file(path)))
    manifest = assembly/'manifest.json'
    manifest.write_text(json.dumps(dict(assembly_seconds=1, shards=shards)))
    with patch('educate.assembly_manifest_sha256',
               return_value=json.loads((ROOT/'data/training-corpus.json').read_text())
                    ['stages']['B1']['manifest_sha256']):
        groups = dict(cohorts(tmp_path))
    speech = defaultdict(set)
    for band in range(6):
        split = groups[f'child-directed-{band}']
        recall = groups[f'child-directed-recall-{band}']
        for part, cases in split.items():
            assert len(cases) == len(recall[part]) == 32
            speech[part].update(q.text for q in cases)
            assert [q.text for q in cases] == [q.context[0] for q in recall[part]]
    assert speech['train'].isdisjoint(speech['test'] | speech['validation'])
    assert speech['test'].isdisjoint(speech['validation'])
    for kind in ('math', 'games', 'felt'):
        spec = json.loads((ROOT/f'data/{kind}/manifest.json').read_text())
        for entry in spec.get('grades', spec.get('files', ())):
            split = groups[entry.get('file') or entry['path']]
            assert set(split) == set(entry['rows']) | {'train'}
            assert all(len(split[p]) >= n for p, n in entry['rows'].items())
    assert len(groups['grade-08.jsonl']['train']) == 0
    assert len(groups['grade-08.jsonl']['test']) >= 48
    for name in LEVELS[3:]:
        assert len(groups[name]['transfer']) == 8


def test_vocabulary_reference_has_observed_counts_and_respects_age_range():
    from vocabulary_reference import compare
    spec = json.loads((ROOT/'data/assessment/vocabulary-reference.json').read_text())
    assert compare(None, 0)['status'] == 'no human observations at this month'
    for instrument in spec['instruments']:
        assert instrument['months']
        for counts in instrument['months'].values():
            assert counts.keys() <= spec['prompts'].keys()
            assert all(0 <= c['produced'] <= c['observed'] and c['observed'] > 0
                       for c in counts.values())


def test_recall_choice_requires_the_previous_name_and_then_removes_the_cue(monkeypatch):
    import educate
    from AgeChart import early_lessons
    taught = []
    monkeypatch.setattr(educate, 'teach', lambda model, cases, optimizer, **kw: taught.append(cases))
    def score(model, cases):
        return dict(status='failed', cases=cases)
    monkeypatch.setattr(educate, '_text_row', score)
    report = educate.practice_recall(None, None, 1)
    choices = defaultdict(set)
    for q in taught[-1]:
        assert q.context == (q.answer,)
        choices[q.text].add(q.answer)
    assert len(choices) == 2 and all(len(answers) == 2 for answers in choices.values())
    held = {q.answer for q in early_lessons('heldout')['one word']}
    assert all(answers.isdisjoint(held) for answers in choices.values())
    assert all(q.text not in choices for q in report['uncued recall']['cases'])


def test_text_subgoals_have_reserved_presentations_in_each_direction():
    from graded_lessons import reading_subgoals
    groups = defaultdict(lambda: defaultdict(set))
    for row in reading_subgoals():
        groups[row['stage']][row['split']].add((tuple(row['context']), row['text']))
    for splits in groups.values():
        assert {part: len(rows) for part, rows in splits.items()} == {
            'train': 32, 'validation': 8, 'test': 8}
        assert splits['validation'].isdisjoint(splits['test'])
        assert splits['train'].isdisjoint(splits['test'] | splits['validation'])


def test_course_restores_last_passed_cohort_and_reviews_all_three_stages(tmp_path, monkeypatch):
    import educate
    import eval_operators
    from AgeChart import Question
    from Models import BaseModel

    config = tmp_path/'model.xml'
    config.write_text('<model/>')
    output = tmp_path/'first'
    stage_names = ['child-directed-recall-1', 'category-27-counting.jsonl', 'passage-transfer']
    def cohorts(root, speech):
        for name in stage_names:
            yield name, {p: [Question(name, name)] for p in ('train', 'validation', 'test')}
    class Model:
        def load_weights(self, path, require_match):
            return require_match and Path(path).is_file()
        def save_weights(self, path):
            Path(path).write_text('checkpoint')
        def getOptimizer(self):
            return object()
        def End(self):
            pass
    def early(config, dest, target, epochs, *, baseline, **opts):
        dest.mkdir()
        (dest/'qualified.ckpt').write_text('qualified')
        baseline.write_text('baseline')
        return dict(status='passed', checkpoints=['qualified.ckpt'])
    monkeypatch.setattr(educate, 'train_early', early)
    monkeypatch.setattr(educate, 'load_speech', lambda root: {0: {}})
    monkeypatch.setattr(educate, 'cohorts', cohorts)
    monkeypatch.setattr(educate, 'assess_age', lambda m, all_rows: {'age': 5.})
    monkeypatch.setattr(BaseModel, 'from_config', lambda *args, **kwargs: (Model(), {}))
    taught = []
    def teach_stage(m, qs, opt, *, previous_input=False):
        assert previous_input == qs[0].text.startswith('child-directed-recall-')
        taught.append(qs[0].text)
    monkeypatch.setattr(educate, 'teach', teach_stage)
    def measure(m, cases):
        return {'status': 'failed' if cases[0].text == stage_names[1] else 'passed'}
    monkeypatch.setattr(educate, '_text_row', measure)
    assert educate.run(config, output, ROOT, 1) == 'unmet'
    assert taught == stage_names[:2]
    monkeypatch.setattr(educate, '_text_row', lambda m, qs: {'status': 'passed'})
    monkeypatch.setattr(educate, 'final_transfer', lambda c, p, o: p.is_file())
    def table(models, spec):
        assert set(models) == {'M0', 'MA1', 'MA2', 'MA3'}
        assert all(Path(row['checkpoint']).is_file() for row in models.values())
        return {'rows': [{'rule': 'look'}], 'readings': {
            label: dict(status='complete') for label in models}}
    monkeypatch.setattr(eval_operators, 'operator_table', table)
    assert educate.run(config, tmp_path/'continued', ROOT, 1, resume_course=output) == 'course complete'
    assert taught == stage_names[:2] + stage_names[1:]


def test_interrupted_continuation_reuses_last_committed_early_weights(tmp_path, monkeypatch):
    import educate
    config = tmp_path/'model.xml'
    config.write_text('<model/>')
    prior = tmp_path/'interrupted'
    early = prior/'early'
    early.mkdir(parents=True)
    checkpoint = tmp_path/'predecessor.ckpt'
    checkpoint.write_text('saved first block')
    (prior/'course-inputs.json').write_text(json.dumps(dict(model=sha256_file(config),
        defaults=sha256_file(ROOT/'data/model.xml'), corpus=sha256_file(ROOT/'data/training-corpus.json'))))
    (early/'report.json').write_text(json.dumps(dict(status='error', resumed_from=str(checkpoint),
        resumed_attempts={'one word': 1}, attempts={'one word': 2})))
    baseline = tmp_path/'M0.ckpt'
    baseline.write_text('original')
    (prior/'milestones.json').write_text(json.dumps({'M0': {'checkpoint': str(baseline)}}))
    def train(config, directory, target, epochs, **options):
        assert options['resume'] == checkpoint and options['prior_attempts'] == {'one word': 1}
        return dict(status='exhausted')
    monkeypatch.setattr(educate, 'train_early', train)
    monkeypatch.setattr(educate, 'load_speech', lambda root: {0: {}})
    output = tmp_path/'next'
    assert educate.run(config, output, ROOT, 1, resume_course=prior) == 'exhausted'
    assert Path(json.loads((output/'milestones.json').read_text())['M0']['checkpoint']) == baseline


def test_cloud_questions_require_both_the_scene_and_the_cue():
    from collections import defaultdict
    from educate import cloud_questions
    seen = set()
    splits = cloud_questions()
    assert set(splits) == {'train', 'validation', 'test'}
    for split, cases in splits.items():
        scenes, prompts = defaultdict(dict), defaultdict(set)
        for case in cases:
            cue, = case.context
            assert cue.endswith('?') and case.prompt is None
            assert cue not in scenes[case.text]
            scenes[case.text][cue] = case.answer
            prompts[cue].add(case.answer)
        assert scenes and seen.isdisjoint(scenes)
        seen.update(scenes)
        cast_size = 4 if split == 'train' else 2
        for cue, values in prompts.items():
            if cue.startswith('Who '):
                assert len(values) == cast_size
            else:
                assert values == {'book', 'ball'}
        for scene, answers in scenes.items():
            assert len(answers) == 4
            for clause in scene.rstrip('.').split(' and '):
                person, item = clause.split(' carries a ')
                assert answers[f'Who carries the {item}?'] == person
                assert answers[f'What does {person} carry?'] == item
