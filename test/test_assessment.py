"""The assessment observes the native read and leaves no presentation behind."""
import random
from copy import deepcopy
from dataclasses import fields, is_dataclass

import numpy as np
import pytest
import torch

from Assessment import named_tree, tree_text, read_sentence, format_record


def test_repeated_operations_are_counted_and_open_references_stay_marked():
    words = [dict(form='token', position=0)]
    tree = named_tree(['bind.open', ['bind.open', ['lower', 0]]], words)
    assert tree['count'] == 2 and tree['open']
    assert tree['children'][0]['count'] == 1
    assert tree_text(tree) == 'bind.open x2(lower(token))'


@pytest.mark.parametrize('count', (20, 21))
def test_ladder_checks_earlier_rungs_without_supplying_a_tree(monkeypatch, count):
    import AssessmentProbe as probe
    calls = []
    def read(model, text, **kwargs):
        calls.append((text, kwargs))
        word = dict(form=text, position=0, known=True, attention='interpreted', trusted=True, objects=[text])
        return dict(text=text, words=[word], forest=[0], trees=[dict(position=0, word=text)],
                    missing=[], meaning=None, context_meanings=[], answer=text, evidence_kind=None)
    monkeypatch.setattr(probe, 'read_sentence', read)
    vocabulary = dict(word='a', words=[str(i) for i in range(count)], name='a', verb='b')
    report = probe.known_probe(None, vocabulary, source='fixture')
    assert [row['status'] for row in report['rungs'][:4]] == ['passed', 'passed', 'passed', 'failed']
    assert report['rungs'][4]['status'] == 'not applicable'
    assert len(calls) == 3+3*count+1+1
    assert all(not {'tree', 'meaning', 'reference'}.intersection(kwargs) for _, kwargs in calls)
    assert probe.readiness(report, 4) == 'not ready: failed'


def test_failed_lower_rung_blocks_a_declared_later_rung(monkeypatch):
    import AssessmentProbe as probe
    calls = []
    def read(model, text, **kwargs):
        calls.append(text)
        return dict(text=text, words=[], forest=[], trees=[], missing=[0], meaning=None,
                    context_meanings=[], answer=None, evidence_kind=None)
    monkeypatch.setattr(probe, 'read_sentence', read)
    report = probe.known_probe(None, dict(word='a', words=[str(i) for i in range(20)], name='a'), source='fixture')
    assert report['rungs'][0]['status'] == 'failed'
    assert report['rungs'][1]['status'] == report['rungs'][2]['status'] == 'blocked'
    assert len(calls) == 3


def test_a_shared_verb_is_not_the_earlier_subject():
    from AssessmentProbe import _checks
    rung = dict(tree=['verb', ['bind', 0], 1], checks=['earlier_referent'])
    meaning = dict(references=[('sym', 2), None, None], children=[])
    record = dict(missing=[], forest=[rung['tree']], trees=[], words=[],
                  meaning=meaning, context_meanings=[meaning], context_subjects=[('sym', 1)])
    assert 'no earlier referent' in _checks(record, rung)
    meaning['references'][0] = ('sym', 1)
    assert not _checks(record, rung)


def test_native_lane_attribution_keeps_extent_identity_and_all_tied_sources():
    from types import SimpleNamespace
    from Assessment import _native_word_fields
    calls = []
    # Unsorted native identities; an unrelated concept must contribute neither
    # lane. The repeated word has different evidence at its two extents.
    field = torch.tensor([
        [[[.7, 0.], [.1, .2]]],
        [[[0., .8], [0., 0.]]],
        [[[.3, .8], [.9, .6]]],
        [[[1., 1.], [1., 1.]]]])
    def read(*args, keep=True):
        assert not keep, 'a look reads without advancing the unit delay'
        calls.append(args)
        return field
    owner = SimpleNamespace(similarity_codebook=SimpleNamespace(W=torch.zeros(1)),
        cs_lookup=lambda percepts, extents: (percepts, extents),
        cs_read_bank=read, _cs_field_concept_ids=torch.tensor([101, 103, 102, 999]),
        interpret=SimpleNamespace(word_for_form=lambda form: 101),
        definitions=SimpleNamespace(objects=lambda word: (102, 103)),
        _concept_row_of=lambda concept: concept-100)
    spans = torch.tensor([[[0, 1], [2, 3]]])
    model = SimpleNamespace(_concept_owner=lambda: owner, _staged_concepts_in=torch.zeros(1, 3),
        perceptualSpace=SimpleNamespace(_forward_input=dict(native_indices=torch.tensor([[0, 1]]),
            native_part_spans=spans)), wholeSpace=SimpleNamespace(inputShape=(3,),
            concept_evidence_layout=lambda *args: (spans, None),
            subspace=SimpleNamespace(what=SimpleNamespace(primitive_properties=None))))
    import ModelAttention
    original = ModelAttention.native_word_poles
    with _native_word_fields(model) as observations:
        actual = ModelAttention.native_word_poles(model, spans, [['token', 'token']],
            torch.ones(1, 2, dtype=torch.bool))
    assert ModelAttention.native_word_poles is original
    assert owner.cs_read_bank is read and len(calls) == 1
    torch.testing.assert_close(actual, torch.tensor([[[.7, .8], [.9, .6]]]))
    first, second = observations[-1][0]
    assert first['span'] == [0, 1] and second['span'] == [2, 3]
    assert [source['concept'] for source in first['lanes']['for']['sources']] == [101]
    assert [source['concept'] for source in first['lanes']['against']['sources']] == [102, 103]
    assert first['lanes']['for']['sources'][0]['role'] == 'word'
    assert all(source['role'] == 'object' for source in first['lanes']['against']['sources'])
    assert [source['concept'] for source in second['lanes']['for']['sources']] == [102]
    assert [source['concept'] for source in second['lanes']['against']['sources']] == [102]
    assert {source['concept'] for source in first['concepts']} == {101, 102, 103}
    record = dict(text='token', words=[dict(form='token', position=0, known=True,
        attention='left', native_field=first)], trees=[], missing=[0], answer=None)
    printed = format_record(record)
    assert 'for' in printed and 'word 101' in printed and 'object 102' in printed and 'object 103' in printed


def snapshot(model):
    from CorpusCheckpoint import collect
    return dict(parameters={name: value.detach().clone() for name, value in model.named_parameters()},
        state=deepcopy(model.state_dict()), structures=deepcopy(model._collect_structural_extras()),
        continuation=collect(model), clock=model.when_time.clone(),
        rng=torch.random.get_rng_state(), python=random.getstate(), numpy=np.random.get_state(),
        modes={name: module.training for name, module in model.named_modules()})


def equal(actual, expected):
    if torch.is_tensor(expected):
        if expected.layout != torch.strided:
            actual, expected = actual.to_dense(), expected.to_dense()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif is_dataclass(expected):
        assert type(actual) is type(expected)
        for field in fields(expected):
            equal(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            equal(a, b)
    else:
        assert actual == expected


@pytest.mark.usefixtures('taught_models')
def test_probe_restores_memory_clocks_parameters_and_random_streams(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1)
    model._tensor_peer_while_eager = True
    try:
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ['alpha beta'])
        model.understand(model.inputSpace.prepInput(['alpha beta']))
        model.End()
        model.train()
        before = snapshot(model)
        record = read_sentence(model, 'alpha novel', trace=True)
        assert [word['form'] for word in record['words']] == ['alpha', 'novel']
        assert record['words'][0]['known'] and not record['words'][1]['known']
        assert record['words'][0]['native_field']['concepts']
        assert 'tree' in format_record(record)
        equal(snapshot(model), before)
        assert read_sentence(model, 'alpha novel', trace=True) == record
        equal(snapshot(model), before)
        # Removing only the observer leaves the same native reading and walk.
        from contextlib import nullcontext
        import Assessment
        with monkeypatch.context() as patch:
            patch.setattr(Assessment, '_native_word_fields', lambda model: nullcontext([]))
            unobserved = read_sentence(model, 'alpha novel', trace=True)
        compared = deepcopy(record)
        for word in compared['words']:
            word['native_field'] = None
        assert unobserved == compared
        equal(snapshot(model), before)
        from reading_fixtures import SourceOrder, take_binary_rules
        from test_reverse_traversal import _select_completed_binary_path
        monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
        take_binary_rules(model, monkeypatch)
        _select_completed_binary_path(model)
        before = snapshot(model)
        contextual = read_sentence(model, 'alpha novel', context=('alpha beta',), trace=True)
        assert contextual['context_meanings']
        equal(snapshot(model), before)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_a_reading_that_folds_earlier_roots_shows_them_as_context():
    """A sentence read after others may take a rule over a root they left.
    The journal of that sentence holds the rule and not the push."""
    from types import SimpleNamespace as NS
    import torch
    from Assessment import named_tree, reading_forest, tree_text
    language = NS(_compose_binary_rules=[NS(method_name='part', surface_name=None)],
                  _compose_unary_rules=[NS(method_name='not', surface_name=None)])
    words = [dict(position=0, form='alpha'), dict(position=2, form='novel')]

    def forest(*steps):
        return reading_forest(language, NS(actions=torch.tensor(steps), operation_refs=None), [0, 2])

    own = forest((0, -1, 0), (0, -1, 1), (1, 0, -1))
    assert own == [['part', 0, 2]]
    folded = forest((0, -1, 0), (0, -1, 1), (1, 0, -1), (1, 0, -1), (1, 0, -1))
    assert folded == [['part', ['context'], ['part', ['context'], ['part', 0, 2]]]]
    assert tree_text(named_tree(folded[0], words)) == 'part(context(), part(context(), part(alpha, novel)))'
    assert forest((2, 0, 0), (0, -1, 0)) == [['not', ['context']], 0]
    assert forest((3, 0, 0)) == [['context'], ['context']]


def test_failed_probe_restores_the_same_state(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1)
    model._tensor_peer_while_eager = True
    try:
        model.understand(model.inputSpace.prepInput(['alpha']))
        model.End()
        original = model.understand
        def fail(*args, **kwargs):
            original(*args, **kwargs)
            random.random(); np.random.random(); torch.rand(1)
            raise RuntimeError('after the ordinary read')
        monkeypatch.setattr(model, 'understand', fail)
        before = snapshot(model)
        with pytest.raises(RuntimeError, match='after the ordinary read'):
            read_sentence(model, 'novel')
        equal(snapshot(model), before)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_probe_restores_an_enclosing_trial_activity_journal(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    from MemoryActivity import trial_activity, accessed, snapshot as activity_snapshot
    from test_definition_rows import admit
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1)
    model._tensor_peer_while_eager = True
    try:
        word, obj = admit(model, 'alpha')
        owner = model._concept_owner()
        parts = owner._closed_clause_store().parts
        # A relation the reading reads: a part row over the word's object.
        row = parts.add(obj, word, truth_plus=1.)
        original = model.understand
        def read(*args, **kwargs):
            # A real relation read belongs to the probe's nested transaction.
            parts.evidence(row)
            return original(*args, **kwargs)
        monkeypatch.setattr(model, 'understand', read)
        @trial_activity(commit=True)
        def outer():
            accessed(parts, row)
            before = activity_snapshot()
            read_sentence(model, 'alpha')
            assert activity_snapshot() == before
        activity = float(parts.activity[row])
        outer()
        assert float(parts.activity[row]) == pytest.approx(min(1., activity + parts.activity_config.step))
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_measure_speed_reports_sentences_per_second_and_preserves_model(tmp_path, monkeypatch, eager_reading):
    from Assessment import format_speed, measure_speed
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1)
    model._tensor_peer_while_eager = True
    try:
        model.understand(model.inputSpace.prepInput(['alpha beta']))
        model.End()
        model.train()
        before = snapshot(model)
        speed = measure_speed(model, sentences=('alpha beta', 'beta alpha'), warmup=1)
        assert speed['sentences'] == 2
        assert speed['warmup'] == 1
        assert speed['seconds'] > 0.0
        assert speed['sentences_per_second'] == pytest.approx(2.0 / speed['seconds'])
        assert 'sentences/s' in format_speed(speed)
        assert format_speed(None) == 'unavailable'
        equal(snapshot(model), before)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_known_probe_and_format_table_include_speed(monkeypatch):
    import AssessmentProbe as probe

    def read(model, text, **kwargs):
        word = dict(form=text, position=0, known=True, attention='interpreted', trusted=True, objects=[text])
        return dict(text=text, words=[word], forest=[0], trees=[dict(position=0, word=text)],
                    missing=[], meaning=None, context_meanings=[], answer=text, evidence_kind=None)

    monkeypatch.setattr(probe, 'read_sentence', read)
    vocabulary = dict(word='a', words=[str(i) for i in range(20)], name='a', verb='b')
    report = probe.known_probe(None, vocabulary, source='fixture')
    assert report['speed'] is not None
    assert report['speed']['sentences'] == 3 + 3 * 20 + 1 + 1
    assert report['speed']['sentences_per_second'] > 0.0
    table = probe.format_table(report)
    assert 'sentences/s' in table


def test_speed_only_cli_flag_defaults_false_and_suppresses_age(monkeypatch):
    from types import SimpleNamespace
    import Assessment
    import Models
    import util
    import data

    age_calls = []
    speed_calls = []

    class _DummyModel:
        inputSpace = SimpleNamespace(model_type='embedding')

        def End(self):
            pass

    monkeypatch.setattr(util, 'init_config', lambda **kwargs: None)
    monkeypatch.setattr(data, 'Data', lambda: SimpleNamespace())
    monkeypatch.setattr(Models.BaseModel, 'from_config', classmethod(lambda cls, *a, **kw: (_DummyModel(), None)))
    monkeypatch.setattr(Assessment, 'measure_speed', lambda model, **kw: speed_calls.append(1) or {
        'sentences': 1, 'warmup': 0, 'seconds': 0.1, 'sentences_per_second': 10.0,
    })
    monkeypatch.setattr(Assessment, 'assess_age', lambda model, **kw: age_calls.append(1) or {
        'age': 1.0, 'speed': None,
    })

    Assessment.main(['--age'])
    assert len(speed_calls) == 1 and len(age_calls) == 1

    Assessment.main(['--age', '--speed-only'])
    assert len(speed_calls) == 2 and len(age_calls) == 1


def test_synthetic_presentations_cover_the_age_chart_and_graded_arithmetic():
    from AgeChart import chart, synthetic_chart
    from AssessmentMath import math_cases
    from math_chain_corpus import GRADES
    rows = list(synthetic_chart(19))
    assert rows == list(synthetic_chart(19))
    assert rows != list(synthetic_chart(23))
    assert [(a, name) for a, name, _ in rows] == [(a, name) for a, name, _ in chart()]
    assert all(cases for _, _, cases in rows)
    xor_cases = next(cases for _, name, cases in rows if name == 'exclusive or')
    assert set(xor_cases) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    for _, name, cases in rows:
        if name == 'test_echo_a_word_with_its_own_look':
            assert all(q.text.encode()[q.answer.place:].split()[0].decode() == q.answer for q in cases)
    grades = dict(math_cases(19, 3))
    assert list(grades) == [name for name, _ in GRADES]
    assert all(1 <= len(group) <= 3 for group in grades.values())
    assert all(all('the answer is' not in text for text in q.context)
               for cases in grades.values() for q in cases)


def test_begin_echo_lesson_include_act_and_scalar_modalities(tmp_path, monkeypatch):
    from Assessment import begin_echo_lesson
    from AssessmentMath import number_modalities
    from test_item14_single_output import running
    from test_item17_places import model_for

    echo_model = running(tmp_path, monkeypatch, 'look')
    try:
        raised = begin_echo_lesson(echo_model)
        assert echo_model.attention.control.motor_output_enabled()
        assert begin_echo_lesson(echo_model) == ()
        language = echo_model.attention.control
        language.tree_available[language.TREE_OPERATORS.index('act')] = False
        language.sync_enabled_tree_ops()
        assert not language.motor_output_enabled()
        assert begin_echo_lesson(echo_model) == ('act',)
        assert language.motor_output_enabled()
        assert set(raised) == {'enqueue', 'done', 'act'}
    finally:
        echo_model.End()

    mm_model = model_for(tmp_path, monkeypatch, architecture_overrides={'sceneShape': '4 4 1'})
    try:
        rows = number_modalities(mm_model, [0, 1], include_scalar=True)
        assert {row['source'] for row in rows} == {'word', 'pixel', 'scalar'}
        assert len(rows) == 6
    finally:
        mm_model.End()


def _write_test_manifest(tmp_path):
    import json
    shards = []
    entries = {
        'stage-0015.jsonl': [
            dict(split='train', stage=15, text='ball'),
            dict(split='train', stage=15, text='ball'),
            dict(split='validation', stage=15, text='skip val'),
            dict(split='train', stage=15, text='cat'),
        ],
        'stage-0024.jsonl': [
            dict(split='train', stage=24, text='red ball'),
            dict(split='train', stage=24, text='this sentence is far too long for byte cap'),
            dict(split='train', stage=24, text='blue hat'),
        ],
        'stage-0100.jsonl': [
            dict(split='train', stage=100, text='see the cat.'),
            dict(split='train', stage=100, text='cat'),
            dict(split='train', stage=100, text='look at it.'),
        ],
        'stage-1000.jsonl': [
            dict(split='train', stage=1000, text='adult text skipped'),
        ],
    }
    for name, rows in entries.items():
        (tmp_path / name).write_text(''.join(json.dumps(row) + '\n' for row in rows))
        shards.append(dict(path=name, rows=len(rows)))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(version=1, shards=shards)))
    return manifest


def test_curriculum_speed_sentences_are_age_ordered_and_unique(tmp_path, monkeypatch):
    from Assessment import DEFAULT_CURRICULUM_MANIFEST, curriculum_speed_sentences
    manifest = _write_test_manifest(tmp_path)
    original_open = type(manifest).open

    def guarded_open(self, *args, **kwargs):
        assert self.name != 'stage-1000.jsonl'
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(type(manifest), 'open', guarded_open)
    rows = list(curriculum_speed_sentences(manifest, min_age=0.7, max_bytes=20))
    assert rows == [
        (15, 'ball'),
        (15, 'cat'),
        (24, 'red ball'),
        (24, 'blue hat'),
        (100, 'see the cat.'),
        (100, 'look at it.'),
    ]
    assert list(curriculum_speed_sentences(manifest, min_age=2.0, max_bytes=20)) == [
        (24, 'red ball'),
        (24, 'blue hat'),
        (100, 'see the cat.'),
        (100, 'cat'),
        (100, 'look at it.'),
    ]
    assert list(curriculum_speed_sentences(manifest, min_age=3.0, max_bytes=20)) == [
        (100, 'see the cat.'),
        (100, 'cat'),
        (100, 'look at it.'),
    ]
    if DEFAULT_CURRICULUM_MANIFEST.is_file():
        real_sample = list(curriculum_speed_sentences(limit=50, max_bytes=64))
        assert len(real_sample) == 50
        assert len({text for _, text in real_sample}) == 50
        stages = [stage for stage, _ in real_sample]
        assert stages[0] >= 15 and stages == sorted(stages)


def test_measure_sustained_speed_uses_unique_sentences_and_stops_on_duration(tmp_path):
    import torch.nn as nn
    from types import SimpleNamespace
    from Assessment import format_speed, measure_sustained_speed
    from Spaces import SentenceTooLong

    manifest = _write_test_manifest(tmp_path)
    seen = []

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))
            self.inputSpace = SimpleNamespace(
                model_type='embedding',
                inputShape=(32, 1),
                prepInput=lambda batch: batch[0],
            )

        def understand(self, item):
            if item == 'blue hat':
                raise SentenceTooLong('too long')
            seen.append(item)

        def End(self):
            pass

        def flush_word_buffers(self):
            pass

        def dispatch_soft_reset(self):
            pass

        def post_tick_compact(self):
            pass

    model = DummyModel()
    result = measure_sustained_speed(
        model,
        duration_seconds=60.0,
        warmup=1,
        manifest_path=manifest,
        min_age=0.7,
        max_sentences=3,
        preserve=False,
    )
    assert seen == ['ball', 'cat', 'red ball', 'see the cat.']
    assert len(set(seen)) == len(seen)
    assert result['warmup'] == 1
    assert result['sentences'] == result['unique_sentences'] == 3
    assert result['repeated'] == 0
    assert result['skipped_too_long'] == 1
    assert result['stages_visited'] == [15, 24, 100]
    assert result['first_stage'] == 15 and result['last_stage'] == 100
    assert '3 unique sentences' in format_speed(result)
    assert 'stages 15..100, 0 repeats' in format_speed(result)
