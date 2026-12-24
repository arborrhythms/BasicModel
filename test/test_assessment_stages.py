"""Tests for developmental (Piaget), visual PoC (MNIST/digits/letters/blocksworld), and SSAT/SAT/GRE stages."""
import json
from types import SimpleNamespace

import pytest
import torch

import Assessment
import AssessmentStages as stages_mod


def _validate_scene(scene, shape):
    assert isinstance(scene, list)
    seen = set()
    for px in scene:
        assert isinstance(px, list) and len(px) == 4
        assert all(isinstance(v, int) and not isinstance(v, bool) for v in px)
        x, y, z, steps = px
        assert 0 <= x < shape[0] and 0 <= y < shape[1] and 0 <= z < shape[2]
        assert 1 <= steps <= 255
        coord = (x, y, z)
        assert coord not in seen
        seen.add(coord)


def _validate_case(case, shape):
    frames = [*case.context, case.text]
    for frame in frames:
        if isinstance(frame, dict):
            if frame.get('scalar') is not None:
                val = frame['scalar']
                assert isinstance(val, (int, float)) and not isinstance(val, bool)
                assert 0.0 <= float(val) <= 1.0
            if frame.get('scene') is not None:
                _validate_scene(frame['scene'], shape)
        else:
            assert isinstance(frame, str)
    if isinstance(case.answer, float):
        assert 0.0 <= case.answer <= 1.0
    else:
        assert isinstance(case.answer, str) and len(case.answer) > 0
    # Must be strictly JSON-serializable (no tensors).
    json.dumps(dict(task=case.task, text=case.text, context=list(case.context), answer=case.answer))


def test_catalog_covers_all_bands_ages_and_aliases():
    catalog = stages_mod.stage_catalog()
    assert len(catalog) == 34  # 31 and the three Felix prerequisites (2026-12-23)
    assert tuple(stages_mod.BANDS) == (
        'piaget_sensorimotor', 'piaget_preoperational', 'piaget_concrete',
        'perception_and_world', 'self_and_ethics', 'ssat', 'sat', 'gre',
    )
    assert {row['band'] for row in catalog} == set(stages_mod.BANDS)
    ages = [row['age'] for row in catalog]
    assert min(ages) == 0.75 and max(ages) == 22.0
    for band in stages_mod.BANDS:
        band_ages = [row['age'] for row in catalog if row['band'] == band]
        assert band_ages == sorted(band_ages)
    assert stages_mod.resolve_bands(['all']) == stages_mod.BANDS
    assert stages_mod.resolve_bands(['piaget']) == (
        'piaget_sensorimotor', 'piaget_preoperational', 'piaget_concrete',
    )
    assert stages_mod.resolve_bands(['visual']) == ('perception_and_world',)
    assert stages_mod.resolve_bands(['self']) == ('self_and_ethics',)
    assert stages_mod.resolve_bands(['ethics']) == ('self_and_ethics',)
    assert stages_mod.resolve_bands(['kindness']) == ('self_and_ethics',)
    assert stages_mod.resolve_bands(['exams']) == ('ssat', 'sat', 'gre')
    with pytest.raises(ValueError, match='unknown assessment band'):
        stages_mod.resolve_bands(['bogus'])


def test_every_stage_has_disjoint_splits_and_valid_multimodal_scenes():
    shape = (8, 8, 8)
    for spec in stages_mod.STAGE_SPECS:
        splits = {'train': set(), 'validation': set(), 'test': set()}
        for fact in stages_mod.stage_facts(spec.name):
            part = stages_mod.stage_partition(spec.name, fact)
            assert part in splits
            splits[part].add(fact)
        assert all(splits.values()), f'stage {spec.name} missing a split'
        assert splits['train'].isdisjoint(splits['validation'])
        assert splits['train'].isdisjoint(splits['test'])
        assert splits['validation'].isdisjoint(splits['test'])

        if spec.name == 'mnist_digits' and not stages_mod.DEFAULT_MNIST_DIR.is_dir():
            continue
        for split in ('train', 'validation', 'test'):
            first = stages_mod.stage_examples(spec.name, split=split, seed=17, count=3, shape=shape)
            second = stages_mod.stage_examples(spec.name, split=split, seed=17, count=3, shape=shape)
            assert first == second
            assert first, f'stage {spec.name}/{split} returned no examples'
            for case in first:
                _validate_case(case, shape)


def test_digits_letters_and_blocksworld_invariants():
    digit_scenes = {
        d: stages_mod._render_glyph(stages_mod._DIGIT_GLYPHS[d], 1, 0, 220, (8, 8, 8))
        for d in range(10)
    }
    assert len({tuple(tuple(p) for p in s) for s in digit_scenes.values()}) == 10
    assert all(len(s) >= 5 for s in digit_scenes.values())

    letter_scenes = {
        ch: stages_mod._render_glyph(stages_mod._LETTER_GLYPHS[ch], 1, 0, 220, (8, 8, 8))
        for ch in stages_mod._LETTER_GLYPHS
    }
    assert len(letter_scenes) == 26
    assert len({tuple(tuple(p) for p in s) for s in letter_scenes.values()}) == 26
    assert all(len(s) >= 5 for s in letter_scenes.values())

    cases = stages_mod.stage_examples('blocksworld', split='test', seed=3, count=4, shape=(8, 8, 8))
    by_task = {c.task for c in cases}
    assert {'blocksworld (top)', 'blocksworld (height)', 'blocksworld (above)', 'blocksworld (move)'} <= by_task
    for i in range(0, len(cases), 4):
        top_case, height_case, above_case, move_case = cases[i:i + 4]
        scene = top_case.text['scene']
        stack1 = sorted((p for p in scene if p[0] == 0), key=lambda p: p[1])
        assert len(stack1) == int(height_case.answer)
        color_for_level = {lvl: name for name, lvl in stages_mod._BLOCK_COLORS}
        assert color_for_level[stack1[-1][3]] == top_case.answer
        assert move_case.answer == top_case.answer
        assert above_case.answer in ('yes', 'no')


def test_local_mnist_loader_and_missing_dir_handling(tmp_path):
    if not stages_mod.DEFAULT_MNIST_DIR.is_dir():
        pytest.skip('data/MNIST/raw not present locally')
    images, labels = stages_mod.load_mnist_raw('test')
    assert images.shape == (10000, 28, 28) and labels.shape == (10000,)
    cases_8 = stages_mod.mnist_digit_examples('test', seed=5, count=10, shape=(8, 8, 8))
    assert len(cases_8) == 20
    labels_seen = {c.answer for c in cases_8 if c.task == 'mnist digit'}
    assert labels_seen == {str(d) for d in range(10)}
    for case in cases_8:
        _validate_case(case, (8, 8, 8))
    cases_28 = stages_mod.mnist_digit_examples('test', seed=5, count=2, shape=(28, 28, 1))
    assert any(p[0] >= 8 or p[1] >= 8 for p in cases_28[0].text['scene'])

    dummy = SimpleNamespace(
        inputSpace=SimpleNamespace(model_type='embedding', reads_text=True, reads_intensity=True,
                                   scene_shape=(8, 8, 8)),
        answers_text=True, answers_intensity=True,
    )
    missing = stages_mod.assess_mnist(dummy, root=tmp_path)
    assert missing['status'] == 'unavailable'


def test_assess_stages_modality_gating_and_scoring(monkeypatch):
    def fake_score(model, cases):
        return [
            dict(task=c.task, input=c.text, context=c.context, prompt=c.prompt,
                 expected=c.answer, returned=c.answer, correct=True)
            for c in cases
        ]
    monkeypatch.setattr(Assessment, 'assess_math_examples', fake_score)

    full_model = SimpleNamespace(
        inputSpace=SimpleNamespace(model_type='embedding', reads_text=True, reads_intensity=True,
                                   scene_shape=(8, 8, 8)),
        answers_text=True, answers_intensity=True,
    )
    report = stages_mod.assess_stages(full_model, bands=['piaget_sensorimotor'], count=2, seed=1)
    assert report['by_band']['piaget_sensorimotor']['status'] == 'passed'
    assert report['attained_stage_age'] == 1.75
    assert report['unavailable'] == 0 and report['accuracy'] == 1.0
    json.dumps(report)

    text_only = SimpleNamespace(
        inputSpace=SimpleNamespace(model_type='embedding', reads_text=True, reads_intensity=False,
                                   scene_shape=None),
        answers_text=True, answers_intensity=False,
    )
    mm_report = stages_mod.assess_stage(text_only, 'digit_recognition', count=2, modality='multimodal')
    assert mm_report['status'] == 'unavailable' and mm_report['unavailable'] == mm_report['total']
    mixed = stages_mod.assess_stage(text_only, 'object_permanence', count=2, modality='both')
    assert mixed['by_modality']['text']['status'] == 'passed'
    assert mixed['by_modality']['multimodal']['status'] == 'unavailable'

    small_scene = SimpleNamespace(
        inputSpace=SimpleNamespace(model_type='embedding', reads_text=True, reads_intensity=True,
                                   scene_shape=(4, 4, 1)),
        answers_text=True, answers_intensity=True,
    )
    assert stages_mod.assess_stage(small_scene, 'digit_recognition', count=1, modality='multimodal')['status'] == 'unavailable'
    assert stages_mod.assess_stage(small_scene, 'class_inclusion', count=2, modality='both')['status'] == 'passed'

    # Numeric MNIST mock path.
    if stages_mod.DEFAULT_MNIST_DIR.is_dir():
        class _DummyNumeric:
            inputSpace = SimpleNamespace(model_type='numeric', prepInput=lambda x: x)
            def eval(self):
                pass
            def runBatch(self, **kwargs):
                _, target = kwargs['batch_override']
                return SimpleNamespace(outputPred=target), None
        num_report = stages_mod.assess_mnist(_DummyNumeric(), count=3, seed=2)
        assert num_report['mode'] == 'numeric'
        assert num_report['status'] == 'passed' and num_report['passed'] == 3


def test_real_multimodal_model_runs_piaget_and_mnist_without_mutation(tmp_path, monkeypatch, eager_reading):
    from test_item17_places import model_for
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'sceneShape': '8 8 8'})
    try:
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        piaget = stages_mod.assess_stage(model, 'class_inclusion', count=1, seed=0)
        assert piaget['total'] == 4 and piaget['unavailable'] == 0
        assert all('returned' in r for r in piaget['cases'])
        if stages_mod.DEFAULT_MNIST_DIR.is_dir():
            mnist = stages_mod.assess_mnist(model, count=1, seed=0)
            assert mnist['total'] == 2 and mnist['unavailable'] == 0
            assert all('returned' in r for r in mnist['cases'])
        for k, v in model.named_parameters():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    finally:
        model.End()


def test_analogy_kindness_and_mirror_interaction(tmp_path, monkeypatch, eager_reading):
    analogy_cases = stages_mod.stage_examples('analogical_reasoning', split='test', seed=4, count=3, shape=(8, 8, 8))
    assert {'analogy (semantic)', 'analogy (scale)', 'analogy (shift)', 'analogy (scene count)'} <= {
        c.task for c in analogy_cases
    }
    kindness_cases = stages_mod.stage_examples('kindness_and_compassion', split='test', seed=4, count=3, shape=(8, 8, 8))
    assert {'kindness (choice)', 'kindness (triage empathy)', 'kindness (felt care)'} <= {
        c.task for c in kindness_cases
    }
    mirror_cases = stages_mod.stage_examples('mirror_self_recognition', split='test', seed=4, count=3, shape=(8, 8, 8))
    assert {'mirror (verbal contingency)', 'mirror (scene contingency)', 'mirror (mark present)'} <= {
        c.task for c in mirror_cases
    }

    # Text-only model returns unavailable cleanly for interactive mirror.
    text_only = SimpleNamespace(
        inputSpace=SimpleNamespace(model_type='embedding', reads_text=True, reads_intensity=False, scene_shape=None),
        answers_text=True, answers_intensity=False,
    )
    assert stages_mod.assess_mirror_interaction(text_only)['status'] == 'unavailable'

    # Real multimodal model runs the two-stage mirror test (world '1' + unseen mirror channels) without mutating weights.
    from test_item17_places import model_for
    model = model_for(tmp_path, monkeypatch, architecture_overrides={'sceneShape': '8 8 8'})
    try:
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        report = stages_mod.assess_mirror_interaction(model, rounds=2, seed=0)
        assert report['stage'] == 'mirror_interaction'
        assert len(report['stage1_world_trace']) == 2
        assert len(report['contingent_trace']) == 2 and len(report['control_trace']) == 2
        # Stage 1 pixels stay strictly in world half (x < 4); Stage 2 spans both halves.
        for step in report['stage1_world_trace']:
            assert step['scene'] and all(px[0] < 4 for px in step['scene'])
        for step in report['contingent_trace']:
            assert any(px[0] < 4 for px in step['scene'])
            assert any(px[0] >= 4 for px in step['scene'])
        assert report['total'] == 7 and report['unavailable'] == 0
        expected_tasks = {
            'mirror contingent self': 'yes',
            'mirror contingent control': 'yes',
            'mirror non-contingent self': 'no',
            'mirror non-contingent control': 'no',
            'mirror unmarked control': 'no',
            'mirror mark present': 'yes',
            'mirror mark location': 'mirror',
        }
        assert {c['task']: c['expected'] for c in report['cases']} == expected_tasks
        json.dumps(report)
        for k, v in model.named_parameters():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    finally:
        model.End()


def test_cli_list_stages_and_conflicts(capsys, monkeypatch):
    Assessment.main(['--list-stages'])
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 34
    assert any(row['name'] == 'mnist_digits' for row in out)
    assert any(row['name'] == 'mirror_self_recognition' for row in out)
    assert any(row['name'] == 'kindness_and_compassion' for row in out)
    assert any(row['name'] == 'analogical_reasoning' for row in out)

    with pytest.raises(SystemExit):
        Assessment.main(['--speed-only', '--stages'])
    with pytest.raises(SystemExit):
        Assessment.main(['--speed-only', '--mnist'])
    with pytest.raises(SystemExit):
        Assessment.main(['--speed-only', '--mirror'])
    with pytest.raises(SystemExit):
        Assessment.main(['--stage', 'not_a_real_stage'])

    import Models, util, data
    calls = []
    class _StubModel:
        inputSpace = SimpleNamespace(model_type='embedding', reads_text=True, reads_intensity=True,
                                   scene_shape=(8, 8, 8))
        answers_text = answers_intensity = True
        def End(self):
            pass
    monkeypatch.setattr(util, 'init_config', lambda **kw: None)
    monkeypatch.setattr(data, 'Data', lambda: SimpleNamespace())
    monkeypatch.setattr(Models.BaseModel, 'from_config', classmethod(lambda cls, *a, **kw: (_StubModel(), None)))
    monkeypatch.setattr(Assessment, 'measure_speed', lambda *a, **kw: {'sentences': 0, 'seconds': 0.0, 'sentences_per_second': 0.0})
    monkeypatch.setattr(Assessment, 'assess_stages', lambda m, **kw: calls.append(('stages', kw)) or {'status': 'ok'})
    monkeypatch.setattr(Assessment, 'assess_mnist', lambda m, **kw: calls.append(('mnist', kw)) or {'status': 'ok'})
    monkeypatch.setattr(Assessment, 'assess_mirror_interaction', lambda m, **kw: calls.append(('mirror', kw)) or {'status': 'ok'})
    Assessment.main(['--band', 'piaget', '--mnist', '--mirror', '--examples', '2', '--sentences', '0'])
    assert [c[0] for c in calls] == ['stages', 'mnist', 'mirror']
    assert calls[0][1]['bands'] == ['piaget']
    assert calls[1][1]['count'] == 2
    assert calls[2][1]['rounds'] == 2


def test_mirror_stage1_training_and_bounded_corpus_qa():
    shape = (8, 8, 1)
    s1 = stages_mod.mirror_stage1_training_examples('train', seed=3, count=4, shape=shape)
    assert len(s1) == 12
    for case in s1:
        _validate_case(case, shape)
        assert all(px[0] < 4 for px in case.text['scene'])
        text = case.text['text'].lower()
        assert 'mirror' not in text and 'mark' not in text
        assert 'mirror' not in case.prompt.lower() and 'mark' not in case.prompt.lower()

    assert stages_mod.stage_training_examples('mirror_self_recognition', split='train', seed=3, count=4, shape=shape) == s1
    assert stages_mod.stage_training_examples('digit_recognition', split='train', seed=3, count=2, shape=shape)
    assert stages_mod.stage_training_examples('letter_recognition', split='train', seed=3, count=2, shape=shape)
    assert stages_mod.stage_training_examples('blocksworld', split='train', seed=3, count=2, shape=shape)

    qa_splits = {}
    for split in ('train', 'validation', 'test'):
        cases = stages_mod.bounded_corpus_qa_examples(split, seed=11, count=4)
        assert len(cases) == 16
        for case in cases:
            _validate_case(case, shape)
        qa_splits[split] = {case.answer for case in cases if case.task in ('bounded qa actor', 'bounded qa place')}
    assert qa_splits['train'].isdisjoint(qa_splits['validation'])
    assert qa_splits['train'].isdisjoint(qa_splits['test'])
    assert qa_splits['validation'].isdisjoint(qa_splits['test'])


def test_teacher_teach_assessment_stages_strict_mastery_and_spiral_review(monkeypatch):
    from Teacher import Teacher

    taught_batches = []
    val_calls = []
    test_calls = []
    mirror_calls = []
    training_splits = []

    orig_stage_train = stages_mod.stage_training_examples
    def spy_stage_train(stage, *, split='train', **kw):
        training_splits.append((stage, split))
        return orig_stage_train(stage, split=split, **kw)

    monkeypatch.setattr(stages_mod, 'stage_training_examples', spy_stage_train)
    monkeypatch.setattr(Teacher, 'teach', staticmethod(lambda m, cases, opt, **kw: taught_batches.append(cases)))

    scores = {'digit_recognition': 1.0, 'letter_recognition': 0.5, 'blocksworld': 1.0}
    def fake_assess_stage(m, stage, *, split='test', **kw):
        val_calls.append((stage, split))
        acc = scores[stage]
        return dict(stage=stage, status='passed' if acc >= 0.8 else 'failed',
                    passed=int(acc * 2), total=2, unavailable=0, accuracy=acc)

    def fake_assess_stages(m, *, stages=None, split='test', **kw):
        test_calls.append((tuple(stages or ()), split))
        return dict(status='passed', split=split, accuracy=0.5, passed=1, total=2, stages=[])

    def fake_mirror(m, *, seed=0):
        mirror_calls.append(seed)
        return dict(stage='mirror_interaction', accuracy=0.0, passed=0, total=7)

    monkeypatch.setattr(stages_mod, 'assess_stage', fake_assess_stage)
    monkeypatch.setattr(stages_mod, 'assess_stages', fake_assess_stages)
    monkeypatch.setattr(stages_mod, 'assess_mirror_interaction', fake_mirror)

    model = SimpleNamespace(
        inputSpace=SimpleNamespace(scene_shape=(8, 8, 1)),
        getOptimizer=lambda: object(),
    )
    # Strict mastery stops on letter_recognition and NEVER advances to blocksworld.
    report = Teacher.teach_assessment_stages(
        model,
        stages=('digit_recognition', 'letter_recognition', 'blocksworld'),
        seed=5,
        count=2,
        rounds=2,
        review_ratio=0.25,
        mastery_accuracy=0.80,
        strict_mastery=True,
        include_bounded_qa=True,
    )
    assert report['status'] == 'learning'
    assert report['mastered_stages'] == ('digit_recognition',)
    assert report['first_unmet'] == 'letter_recognition'
    assert all(split == 'train' for _, split in training_splits)
    assert all(split == 'validation' for _, split in val_calls)
    assert 'blocksworld' not in {s for s, _ in val_calls}
    assert test_calls == [(('digit_recognition', 'letter_recognition', 'blocksworld'), 'test')]
    assert mirror_calls == []
    # Spiral review from mastered digit_recognition appears on letter_recognition rounds.
    assert any(stage == 'digit_recognition' for stage, _ in training_splits[1:])
    assert report['words_presented'] > 0 and report['words_per_second'] > 0

    # When mirror_self_recognition is selected, held-out mirror assessment runs at end.
    scores['mirror_self_recognition'] = 1.0
    mirror_report = Teacher.teach_assessment_stages(
        model, stages=('mirror_self_recognition',), seed=9, count=1, rounds=1,
    )
    assert mirror_report['status'] == 'passed'
    assert mirror_calls == [9]
    assert mirror_report['mirror']['stage'] == 'mirror_interaction'
