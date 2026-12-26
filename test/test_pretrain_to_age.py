from collections import Counter
from types import SimpleNamespace

from AgeChart import chart, early_lessons
from training_corpus import units
from pathlib import Path


def test_early_assessment_reserves_cast_and_full_presentations():
    train = early_lessons('train')
    held = early_lessons('heldout')
    measured = {name: cases for _, name, cases in chart()}
    staged = {row['text'] if isinstance(row,dict) else row
              for _, split, _, texts in units(Path(__file__).resolve().parents[1])
              if split == 'train' for row in texts}
    for name in train:
        assert measured[name] == held[name]
        assert len(set(train[name])) == 32
        assert len(set(held[name])) == 8
        reserve = {c.context[0] for c in held[name]}
        assert reserve.isdisjoint(c.context[0] for c in train[name])
        assert all(word not in text for word in reserve for text in staged)
    for split in [train, held]:
        forms = split['recognise a form']
        assert sum(c.answer == '' for c in forms) == len(forms) // 2
        for c in forms:
            assert c.answer == (c.text if c.text == c.context[0] else '')
        for q in {c.text for c in split['one word']}:
            assert all(n == 1 for n in Counter(c.answer for c in split['one word'] if c.text == q).values())


def test_loop_reloads_before_advancing_and_stops_on_exhaustion(tmp_path, monkeypatch):
    import torch
    import pretrain_to_age as runner
    from Models import BaseModel
    class Model:
        def __init__(self):
            self.age = torch.tensor(0.)
            self.inputSpace = SimpleNamespace(model_type='embedding')
            self.answer_synthesis = True
        def getOptimizer(self):
            return object()
        def End(self):
            pass
        def save_weights(self, path):
            Path(path).write_text(str(self.age.item()))
        def load_weights(self, path, require_match):
            self.age.fill_(float(Path(path).read_text()))
            return require_match
    models = []
    def fresh(*args, **kwargs):
        models.append(Model())
        return models[-1], {}
    monkeypatch.setattr(BaseModel, 'from_config', fresh)
    ages = iter([0., .7, .7, .7])
    def assess(model, all_rows, through_age=None):
        age = next(ages)
        model.age.fill_(age)
        return dict(age=age, rows=[dict(status='failed', measure='recognise a form' if age else 'one word')])
    monkeypatch.setattr(runner, 'assess_age', assess)
    taught, opened = [], []
    monkeypatch.setattr(runner, 'begin_echo_lesson',
                        lambda model, *, include_act: opened.append((model, include_act)))
    monkeypatch.setattr(runner, 'teach', lambda model, cases, optimizer, *, previous_input:
                        taught.append((model, cases, previous_input)))
    result = runner.run(tmp_path / 'config.xml', tmp_path / 'run', .75, 1)
    assert result['checkpoints'] == ['age-0.70.ckpt']
    assert result['status'] == 'exhausted' and result['first_unmet'] == 'recognise a form'
    assert taught == list(zip(models, early_lessons('train').values(), (True, False)))
    assert opened == [(model, True) for model in models]

def test_train_to_age_rejects_numeric_output_before_scoring(tmp_path, monkeypatch):
    import pytest
    import pretrain_to_age as runner
    from Models import BaseModel
    model = SimpleNamespace(inputSpace=SimpleNamespace(model_type='embedding'),
                            answer_synthesis=False, End=lambda: None)
    monkeypatch.setattr(BaseModel, 'from_config', lambda *args, **kwargs: (model, {}))
    with pytest.raises(ValueError, match='answer synthesis'):
        runner.run(tmp_path / 'config.xml', tmp_path / 'run', .70, 1)
    import json
    report = json.loads((tmp_path / 'run/report.json').read_text())
    assert report['status'] == 'error' and report['history'] == []


def test_temporal_practice_resolves_only_the_previous_input_of_each_episode():
    import torch
    from AgeChart import Question
    from data import Data
    from pretrain_to_age import teach
    data = Data()
    prior = (data.train_input, data.source_addresses, data.text_answers, data.has_supervised_outputs)
    observed = []
    def batch(*, questions, **kwargs):
        q, = questions
        from What import WhatRelation
        assert q.relation == WhatRelation.PAST
        assert not data.has_supervised_outputs and data.text_answers is None
        observed.append((q.where, q.offset, data.what(q).what))
        return object(), None
    model = SimpleNamespace(inputSpace=SimpleNamespace(data=data, prepInput=lambda rows: torch.ones(1)),
                            environment=SimpleNamespace(teacher=None),
                            train=lambda: None, End=lambda: None, understand=lambda x: None,
                            begin_presentation=lambda: None, flush_word_buffers=lambda: None,
                            dispatch_soft_reset=lambda: None, post_tick_compact=lambda: None,
                            dispatch_per_row_reset=lambda mask: None, runBatch=batch)
    cases = [Question('What was there?', word, context=(word,)) for word in ('Ash', 'Bay')]
    teach(model, cases, None, previous_input=True)
    assert observed == [(1, -1, 'Ash'), (3, -1, 'Bay')]
    assert (data.train_input, data.source_addresses, data.text_answers, data.has_supervised_outputs) == prior


def test_guided_scene_training_reads_each_cue_before_the_same_field():
    import torch
    from Teacher import Teacher
    from What import WhatRelation
    from data import Data
    from educate import cloud_questions
    from pretrain_to_age import teach

    cases = cloud_questions()['train'][:4]
    data = Data()
    events = []

    def prepare(rows):
        events.append(rows[0])
        return torch.ones(1)

    def batch(*, questions, **kwargs):
        question, = questions
        assert question.relation == WhatRelation.SUPERVISED
        assert question.prompt is None
        events.append(data.what(question).what)
        return object(), None

    model = SimpleNamespace(inputSpace=SimpleNamespace(data=data, prepInput=prepare),
                            environment=SimpleNamespace(teacher=Teacher(data)), train=lambda: None, End=lambda: None,
                            understand=lambda x: None, begin_presentation=lambda: None,
                            flush_word_buffers=lambda: None, dispatch_soft_reset=lambda: None,
                            post_tick_compact=lambda: None, dispatch_per_row_reset=lambda mask: None,
                            # f8201c1e41: a group's contexts are slept on before its questions.
                            sleep=lambda **kwargs: None,
                            runBatch=batch)
    teach(model, cases, None)
    assert events == [value for case in cases for value in (*case.context, case.text, case.answer)]
    assert len(set(events[::3])) == 4 and len(set(events[1::3])) == 1


def test_teacher_curriculum_opens_motor_and_scores_previous_names(monkeypatch):
    from Teacher import Teacher
    from data import Data

    teacher = Teacher(Data())
    enabled = {'look'}
    language = SimpleNamespace(runs=enabled.__contains__, make_available=enabled.add)
    model = SimpleNamespace(attention=SimpleNamespace(control=language))
    staged = []

    def observe(student, cases, optimizer, *, previous_input):
        assert student is model
        assert enabled == {'look', 'enqueue', 'done', 'act'}
        staged.append((cases, previous_input))

    monkeypatch.setattr(teacher, 'teach_stage', observe)
    lessons = early_lessons('train')
    teacher.teach_curriculum(model, [(name, cases, ()) for name, cases in lessons.items()],
                             optimizer=object())
    assert staged == [(lessons['one word'], True), (lessons['recognise a form'], False)]
