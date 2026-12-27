"""Admission requires the restored student's own answers."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from AgeChart import Question, early_lessons
from Teacher import Teacher, main
from What import WhatRelation
from data import Data


def test_independent_delayed_questions_keep_their_document_and_final_short_batch():
    data = Data()
    old = data.train_input, data.source_addresses, data.text_answers, data.has_supervised_outputs
    prefixes, questions, resets = [], [], []
    noop = lambda: None

    def understand(source):
        prefixes.append(source.flatten().tolist())

    def run(**options):
        assert data.text_answers is None and not data.has_supervised_outputs
        assert options['batchSize'] == len(options['questions'])
        for question in options['questions']:
            assert question.relation == WhatRelation.PAST
            questions.append((question.where, data.what(question).what))
        return object(), None

    model = SimpleNamespace(
        _lesson_batch_size=2, inputSpace=SimpleNamespace(data=data,
            prepInput=lambda rows: torch.tensor([len(s) for s in rows])),
        train=noop, End=noop, understand=understand, begin_presentation=noop,
        flush_word_buffers=noop, dispatch_soft_reset=noop, post_tick_compact=noop,
        dispatch_per_row_reset=resets.append, runBatch=run)
    cases = [Question('What was there?', word, context=(word,)) for word in ('Ash', 'Dawn', 'Birch')]
    Teacher.teach_stage(model, cases, None, previous_input=True)
    assert prefixes == [[3, 4], [5]]
    assert resets == [[True, True], [True]]
    assert questions == [(1, 'Ash'), (3, 'Dawn'), (5, 'Birch')]
    assert (data.train_input, data.source_addresses, data.text_answers, data.has_supervised_outputs) == old


@pytest.mark.parametrize('restored_age, expected_exit, ceiling', [(0., 1, .7), (.7, 0, .7), (.7, 0, None)])
def test_gate_requires_clean_reload_and_keeps_training_disjoint(tmp_path, monkeypatch,
                                                              restored_age, expected_exit, ceiling):
    import os
    from Models import BaseModel
    import Teacher as module
    students, events = [], []

    class Student:
        answer_synthesis = True
        inputSpace = SimpleNamespace(model_type='embedding')

        def __init__(self):
            self.age = torch.tensor(0.)
            self.trained = False

        def getOptimizer(self):
            return object()

        def save_weights(self, filename):
            Path(filename).write_text(str(float(self.age)))

        def load_weights(self, filename, require_match):
            assert require_match and self is not students[0]
            self.age.fill_(float(Path(filename).read_text()))
            events.append('load')
            return True

        def End(self):
            pass

    def fresh(*args, **kwargs):
        from xml.etree import ElementTree
        assert os.environ['BASIC_AUTOLOAD'] == '0'
        assert Path(args[0]) == output/'student.xml'
        recipe = ElementTree.parse(args[0])
        assert recipe.findtext('architecture/training/batchSize') == '16'
        # The single pump is the only loop: the recipe names no switch for it.
        assert recipe.find('architecture/singlePump') is None
        students.append(Student())
        return students[-1], {}

    def assess(model, *, all_rows, through_age):
        assert through_age == ceiling
        assert not all_rows
        events.append('assess')
        age = restored_age if model is not students[0] else (.7 if model.trained else 0.)
        model.age.fill_(age)
        rows = [dict(measure='one word', status='passed' if age else 'failed',
                     passed=8 if age else 0, total=8)]
        if age and ceiling is None:
            rows.append(dict(measure='recognise a form', status='failed', passed=4, total=8))
        return dict(age=age, rows=rows, speed={'sentences_per_second': 3.})

    def teach(model, cases, optimizer, *, previous_input):
        if not previous_input:
            assert ceiling is None and cases == early_lessons('train')['recognise a form']
            events.append('forms')
            return
        assert cases == early_lessons('train')['one word']
        events.append('teach')
        model.trained = True

    monkeypatch.setattr(BaseModel, 'from_config', fresh)
    monkeypatch.setattr(Teacher, 'assess_age', staticmethod(assess))
    monkeypatch.setattr(Teacher, 'teach', staticmethod(teach))
    monkeypatch.setattr(Teacher, 'begin_echo_lesson', staticmethod(lambda *a, **kw: None))
    def prepare(*args, **options):
        # The gate's one-word lesson follows with every delayed question.
        assert options == {'recall_follows': True}
        events.append('prepare')

    monkeypatch.setattr(Teacher, 'prepare_early', staticmethod(prepare))
    monkeypatch.setattr(Teacher, 'practice_recall', staticmethod(lambda *a: events.append('practice')))
    monkeypatch.setattr(module, 'measure_speed', lambda student: dict(sentences_per_second=2.))
    monkeypatch.setattr(Teacher, 'load_speech', staticmethod(lambda root: ['speech']))
    monkeypatch.setattr(Teacher, 'reinforce', staticmethod(lambda *a: events.append('reinforce') or {'ok': True}))
    output = tmp_path/'run'
    options = ['--no-review'] if ceiling is None else ['--target', str(ceiling)]
    assert main(['--gate', '--local-root', str(tmp_path), '--min-age', '.7', *options,
                 '--output', str(output)]) == expected_exit
    expected = ['assess', 'prepare', 'practice', 'teach', 'reinforce', 'assess', 'load', 'assess']
    if ceiling is None:
        expected += ['forms', 'reinforce', 'assess'] * 2 + ['load', 'assess']
    assert events == expected
    assert json.loads((output/'report.json').read_text())['reinforcement'][0]['validation'] == {'ok': True}
    report = json.loads((output/'gate.json').read_text())
    assert report['achieved_age'] == restored_age
    assert report['speed'] == 2. and report['chart_speed'] == 3.
    assert (output/'age-0.70.ckpt').exists() == (expected_exit == 0)


def test_unfinished_pump_does_not_publish_a_clause_or_discard_another_lane(monkeypatch):
    import Comprehension
    import Extension
    from ClauseJournal import IncompleteClause

    model = SimpleNamespace(_sentence_leaf_positions=lambda *_: ())
    field = SimpleNamespace(concept_ids=torch.tensor([1]), evidence=torch.ones(1, 2, 1, 2),
                            where=torch.ones(2, 1, 2), when=torch.ones(2, 1, 2))
    record = SimpleNamespace(open_field=field)
    programs = (object(), object())
    completed = object()

    def read(model, program, field, row, positions, *, evaluation):
        if row == 0:
            raise IncompleteClause('no selected relation')
        evaluation.result = completed
        return (SimpleNamespace(field=Extension.ConceptSet(torch.tensor([1]), torch.ones(1, 2))),)

    monkeypatch.setattr(Comprehension, 'close_controls', lambda programs: (None, None))
    monkeypatch.setattr(Comprehension, 'Evaluation', lambda *a, **kw: SimpleNamespace(result=None))
    monkeypatch.setattr(Extension, 'reading', read)
    roots, _, meanings = Extension.understand(model, record, programs)
    assert roots[0] == () and len(roots[1]) == 1
    assert meanings == (None, completed)


def test_assessor_batches_like_contexts_and_scores_each_delayed_lane(monkeypatch):
    import Assessment
    from AgeChart import lesson_groups
    scenes = [Question('What was there?', name, context=({'text': name, 'scene': []},))
              for name in ('one', 'two')]
    cases = [Question('What was there?', word, context=(word,)) for word in ('Ash', 'Bay', 'Dale')]
    assert [len(group) for _, group in lesson_groups(scenes + cases, 16)] == [2, 3]
    data = Data()
    starts = []
    restores = []

    def run(**options):
        assert data.text_answers is None and not data.has_supervised_outputs
        assert options['batchSize'] == len(starts[-1])
        assert [data.what(q).what for q in options['questions']] == starts[-1]
        # The second stream repeats the first word. It must fail independently.
        output = torch.tensor([list(starts[-1][0].encode())] * options['batchSize'])
        return SimpleNamespace(outputPred=output), None

    noop = lambda: None
    student = SimpleNamespace(
        _lesson_batch_size=2, inputSpace=SimpleNamespace(data=data, prepInput=lambda rows: torch.zeros(len(rows))),
        parameters=tuple, buffers=tuple, eval=noop, runBatch=run)
    monkeypatch.setattr(Assessment, '_State', lambda m: SimpleNamespace(restore=lambda: restores.append(m)))
    monkeypatch.setattr(Assessment, 'present_contexts', lambda m, group: starts.append([q.context[0] for q in group]))
    result = Assessment._text_row(student, cases, previous_input=True)
    assert starts == [['Ash', 'Bay'], ['Dale']] and len(restores) == 2
    assert result['status'] == 'failed' and result['passed'] == 2 and result['total'] == 3
    assert [r['returned'] for r in result['cases']] == ['Ash', 'Ash', 'Dale']


def test_local_echo_rehearsal_rotates_review_once_per_independent_batch(monkeypatch):
    from types import SimpleNamespace
    from AgeChart import echo_lesson, early_lessons
    echo = 'test_echo_a_word_with_its_own_look'
    lessons = early_lessons('train')
    lessons[echo] = echo_lesson()
    model = SimpleNamespace(no_backprop=True, _lesson_batch_size=16)
    seen = []
    def teach(model, cases, optimizer, *, previous_input=False):
        seen.append((tuple(cases), previous_input))
    monkeypatch.setattr(Teacher, 'teach', staticmethod(teach))
    Teacher.rehearse(model, lessons, echo, None)
    assert tuple(q for group, _ in seen[::3] for q in group) == lessons[echo]
    assert len(seen) == 3 * ((len(lessons[echo]) + 15) // 16)
    assert seen[1] == (lessons['one word'][:4], True)
    assert seen[4] == (lessons['one word'][4:8], True)
    assert seen[5] == (lessons['recognise a form'][4:8], False)


def test_gate_presents_every_target_peer_and_no_older_task(monkeypatch):
    import Assessment
    import AgeChart
    student = SimpleNamespace(inputSpace=SimpleNamespace(model_type='embedding'), age=torch.zeros(()))
    calls = []
    rows = ((.75, 'forms'), (1., 'echo'), (1., 'peer'), (1.5, 'Felix'))
    monkeypatch.setattr(AgeChart, 'chart', lambda: [(age, name, (name,)) for age, name in rows])
    def score(model, cases):
        calls.extend(cases)
        return dict(status='passed')
    monkeypatch.setattr(Assessment, '_text_row', score)
    result = Assessment.assess_age(student, all_rows=False, through_age=1.)
    assert result['age'] == 1. and calls == ['forms', 'echo', 'peer']
    calls.clear()
    assert Assessment.assess_age(student, all_rows=False)['age'] == 1.5
    assert calls == ['forms', 'echo', 'peer', 'Felix']


def test_barrier_reports_evidence_without_treating_an_unseen_task_as_failed():
    from AgeChart import next_barrier
    after_echo = next_barrier(dict(age=1., rows=[]))
    assert after_echo['age'] == 1.5 and after_echo['measures'] == ['Felix']
    assert after_echo['status'] == 'unassessed'
    rows = [dict(age=2.25, measure='what is cat ?', status='passed'),
            dict(age=2.25, measure='not', status='failed'),
            dict(age=2.5, measure='reading_two', status='failed')]
    assert next_barrier(dict(age=2., rows=rows)) == dict(age=2.25, measures=['not'], status='failed')
    assert next_barrier(dict(age=22., rows=[])) is None


def test_age_audit_distinguishes_different_contexts_and_prompts():
    from audit_age_chart import audit
    q = Question('a', 'a')
    rows = [(1., 'echo', [q]), (2., 'more', [q]),
            (3., 'count', [Question('a', '1'), Question('a', '2', prompt='after one?'),
                           Question('a', '3', context=('b c',))])]
    report = audit(rows)
    assert report['distinct_inputs'] == 3
    assert report['tasks'][1]['repeated_from_younger'] == 1
    assert len(report['conflicts']) == 1
    assert report['conflicts'][0]['presentation'] == [[], 'a', None]


@pytest.mark.parametrize('floor, expected', [(None, 0), ('1.00', 0), ('1.5', 1)])
def test_minimum_is_only_an_admission_floor(tmp_path, monkeypatch, floor, expected):
    def educate(config, output, target, epochs, **kwargs):
        assert target is None and kwargs['gate']
        output.mkdir()
        return dict(status='exhausted', speed=dict(sentences_per_second=1.),
                    reload=dict(age=1., rows=[dict(measure='Felix', status='failed',
                                                  passed=10, total=11)]))
    monkeypatch.setattr(Teacher, 'educate_to_age', staticmethod(educate))
    out = tmp_path / 'run'
    args = ['--gate', '--output', str(out)]
    if floor is not None:
        args.extend(['--min-age', floor])
    assert main(args) == expected
    receipt = json.loads((out/'gate.json').read_text())
    assert receipt['next_barrier'] == dict(age=1.5, measures=['Felix'], status='failed')
    assert receipt['achieved_age'] == 1.


def test_operator_age_table_matches_chart_and_execution_tiers():
    from collections import Counter
    import re
    from Assessment import operator_order
    from OperationSeats import OperatorTier, operator_tier
    doc = (Path(__file__).resolve().parents[1]/'doc/ModelAge.md').read_text()
    section = doc.split('### Current introduction schedule', 1)[1].split('### ', 1)[0]
    found = []
    for line in section.splitlines():
        if not re.match(r'^\| [0-9]', line):
            continue
        age, wff, thinking = line.strip('|').split('|')
        for cell, tier in ((wff, OperatorTier.WFF), (thinking, OperatorTier.THINKING)):
            for name in re.findall(r'`([^`]+)`', cell):
                assert operator_tier('lower' if name == 'lower_unary' else name) is tier
                found.append((float(age), name))
    assert Counter(found) == Counter(operator_order())


def test_prompt_is_a_sensory_turn_after_trusted_context_and_sleep():
    data = Data()
    events = []
    noop = lambda: None
    model = SimpleNamespace(
        trust=.3, inputSpace=SimpleNamespace(data=data, prepInput=lambda rows: rows),
        train=lambda: events.append('train'), End=noop, begin_presentation=noop,
        flush_word_buffers=noop, dispatch_soft_reset=noop, post_tick_compact=noop,
        dispatch_per_row_reset=lambda rows: None)
    model.conceptualSpaces = [SimpleNamespace(_trust=.2)]
    def understand(source):
        assert model.conceptualSpaces[0]._trust == 1.
        events.append(('context', source, model.trust))
    model.understand = understand
    model.sleep = lambda **options: events.append(('sleep', options['max_repeats'], model.trust))
    class Source(list):
        device = 'cpu'
    model.inputSpace.prepInput = Source
    def run(**options):
        events.append(('question', options['batch_override'][0], model.trust))
        assert options['questions'][0].prompt is None
        assert data.what(options['questions'][0]).what == 'Ada'
        return object(), None
    model.runBatch = run
    Teacher.teach_stage(model, [Question('This is Ada.', 'Ada', prompt='What is this?')], None)
    assert events == ['train', ('context', ['This is Ada.'], 1.),
                      ('sleep', 1, .3), 'train', ('question', ['What is this?'], .3)]
    assert model.trust == .3 and model.conceptualSpaces[0]._trust == .2


def test_sensory_question_retains_the_presented_object():
    from AgeChart import sensory_question
    scene = [[0, 0, 0, 50]]
    original = Question(dict(text='This is Ada.', scene=scene), 'Ada', prompt='What is this?')
    asked = sensory_question(original)
    assert asked.text == dict(text='What is this?', scene=scene)
    assert asked.context == (original.text,)
    assert asked.answer == original.answer and asked.prompt is None
    assert sensory_question(asked) is asked


def test_gate_stdout_reports_current_age_not_next_step(tmp_path, monkeypatch, capsys):
    def educate(config, output, target, epochs, **kwargs):
        output.mkdir()
        return dict(
            status='exhausted',
            speed=dict(sentences_per_second=1.5),
            reload=dict(age=1.75, rows=[dict(measure='Felix ran', status='failed',
                                             passed=0, total=2)]),
        )
    monkeypatch.setattr(Teacher, 'educate_to_age', staticmethod(educate))
    out = tmp_path / 'run'
    assert main(['--gate', '--min-age', '1.00', '--output', str(out)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert 'Age gate: model age is 1.75 years' in lines
    summary = json.loads(lines[-1])
    assert summary['achieved_age'] == 1.75
    assert 'next_barrier' not in summary
    receipt = json.loads((out / 'gate.json').read_text())
    assert receipt['achieved_age'] == 1.75
    assert receipt['next_barrier'] == dict(age=2.0, measures=['Felix ran'], status='failed')
