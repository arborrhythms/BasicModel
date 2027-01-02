"""XML school contracts: public stimuli, bounded naps and native ring admission."""
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
import torch

import Assessment
import DebugTrace
from SyntheticMath import SYSTEM1_STAGES
from data import Data, read_conversations


@pytest.mark.parametrize('stage', ['cognize', 'collections', 'addition', 'stem-1'])
def test_emitted_xml_is_disjoint_and_preserves_sensory_turns(tmp_path, stage):
    paths = Assessment.emit_stage_xml(stage, tmp_path)
    splits = {name: read_conversations(path) for name, path in paths.items()}
    def inputs(episodes):
        return {json.dumps([{k: v for k, v in turn.items() if k != 'target'}
                           for turn in episode], sort_keys=True) for episode in episodes}
    assert splits['train'] and splits['test']
    assert inputs(splits['train']).isdisjoint(inputs(splits['test']))
    for episodes in splits.values():
        for episode in episodes:
            assert 'target' in episode[-1]
            assert all(turn['trust'] == 1. for turn in episode)
    if stage in ('collections', 'stem-1'):
        assert any('scene' in turn for episodes in splits.values()
                   for episode in episodes for turn in episode)


def xml_dataset(path, episodes):
    root = ET.Element('WikiOracle')
    for texts in episodes:
        episode = ET.SubElement(root, 'conversation')
        for text in texts:
            turn = ET.SubElement(episode, 'turn', trust='1.0')
            ET.SubElement(turn, 'text').text = text
            ET.SubElement(turn, 'target').text = text
    ET.ElementTree(root).write(path)
    data = Data()
    data.loadXML(path)
    return data


def test_fixed_width_cursor_keeps_all_conversations_and_inactive_lanes(tmp_path):
    data = xml_dataset(tmp_path/'train.xml', [('a', 'b'), ('c',), ('d', 'e', 'f')])
    ds = data.data_loader(split="train", num_streams=5).dataset
    assert ds.num_streams == 5
    seen = []
    while (brick := ds.sentence_stream_brick(4, word_counter=lambda s: len(s.split()),
                                             max_words=16, max_bytes=64)) is not None:
        assert len(brick.counts) == 5 and 0 in brick.counts
        for sources, ends in zip(brick.lane_sources, brick.lane_hard_eos):
            seen.extend(sources)
            for source, end in zip(sources, ends):
                assert end == (source == 5 or data.source_addresses['train'][source]['document'] !=
                               data.source_addresses['train'][source+1]['document'])
    assert sorted(seen) == list(range(6))
    batches = list(data.data_loader(split='train', num_streams=5))
    assert all(len(inputs) == 5 for inputs, _ in batches)


def test_nap_replays_only_the_requested_suffix_and_never_sleeps(monkeypatch):
    from Sleep import nap
    from Consolidation import Consolidation
    import Forgetting
    calls = []
    class Store:
        def __len__(self):
            return 100003
    owner = SimpleNamespace(consolidation=SimpleNamespace(
        run_on_space=lambda cs, **kw: calls.append(('run', kw)) or {}))
    model = SimpleNamespace(_concept_owner=lambda: owner, symbolSpace=SimpleNamespace(ltm_store=Store()))
    monkeypatch.setattr(Consolidation, 'present_ltm', staticmethod(
        lambda cs, ltm, batch, **kw: calls.append(('present', batch, kw)) or {}))
    monkeypatch.setattr(Forgetting, 'sleep_pass', lambda *_: pytest.fail('nap called sleep_pass'))
    nap(model, row_start=100000)
    assert calls[0][1] == 3 and calls[0][2]['start_row'] == 100000
    assert calls[1][1]['start_row'] == 100000
    assert calls[1][1]['max_repeats'] == 1 and calls[1][1]['clarify'] is False
    assert model._nap_row_end == 100003
    with pytest.raises(ValueError):
        nap(model, row_start=-1)


def test_csv_default_and_tracing_guards(tmp_path, monkeypatch):
    from util import ProjectPaths
    from torch.fx.experimental.proxy_tensor import make_fx
    monkeypatch.setattr(ProjectPaths, 'OUTPUT_DIR', str(tmp_path))
    DebugTrace.close_round_csv()
    DebugTrace.configure_round_csv(None)
    try:
        assert DebugTrace.round_csv_on()
        DebugTrace.buffer_round_rows([(0, 0, 0, 'done', 0, 0, -1, -1, -1, 1)])
        assert DebugTrace.read_round_csv(tmp_path/'rounds.csv') == []
        def probe(value):
            assert not DebugTrace.round_csv_on()
            return value + 1
        make_fx(probe)(torch.zeros(1))
        compiled = torch.compile(probe, backend='eager', fullgraph=True)
        assert compiled(torch.zeros(1)).item() == 1
        DebugTrace.flush_round_csv()
        assert DebugTrace.operators_used(tmp_path/'rounds.csv') == {'done': 1}
    finally:
        DebugTrace.close_round_csv()


def test_qualification_only_reads_outputs_and_csv(tmp_path, monkeypatch):
    from Models import BaseModel
    paths = Assessment.emit_stage_xml('cognize', tmp_path)
    config = tmp_path/'config.xml'
    config.write_text('<model><architecture/></model>')
    checkpoint = tmp_path/'checkpoint.ckpt'
    checkpoint.write_text('opaque')
    events = []
    class BlackBox:
        def load_weights(self, path, require_match, resume_training):
            assert not resume_training
            assert require_match and Path(path) == checkpoint
            events.append('load')
            return True
        def eval(self):
            events.append('eval')
        def conversations(self, episodes, *, batch_size):
            return [self.conversation(turns) for turns in episodes]
        def conversation(self, turns):
            assert all('target' not in turn for turn in turns)
            DebugTrace.buffer_round_rows([(len(events), 0, 0, 'look', 0, 0, -1, -1, -1, 0)])
            events.append('conversation')
            return ['deliberately wrong'] * len(turns)
        def End(self):
            events.append('end')
    def build(path, data):
        assert not data.has_supervised_outputs
        DebugTrace.configure_round_csv(ET.parse(path).findtext('architecture/debugRoundCsv'))
        return BlackBox(), {}
    monkeypatch.setattr(BaseModel, 'from_config', build)
    report = Assessment.qualify_checkpoint(config, checkpoint, paths['test'])
    assert report['total'] > 0 and report['passed'] == 0 and not report['qualified']
    assert report['operators'] == {'look': events.count('conversation')}
    assert events[0:2] == ['load', 'eval'] and events[-1] == 'end'


def test_school_lifecycle_uses_only_public_training_api(tmp_path, monkeypatch):
    from Models import BaseModel
    from Teacher import Teacher
    config = tmp_path/'base.xml'
    config.write_text('<model><architecture/><SymbolSpace><language><rulesAvailable>look done</rulesAvailable>'
                      '</language></SymbolSpace></model>')
    events = []
    class Student:
        __slots__ = ()
        def configure_stage(self, path):
            events.append('configure')
        def getOptimizer(self):
            return 'optimizer'
        def runEpoch(self, **kw):
            assert kw == dict(optimizer='optimizer', batchSize=3, split='train')
            events.append('train')
        def save_weights(self, path):
            Path(path).write_text('checkpoint')
            events.append('save')
        def End(self):
            events.append('end')
    def build(path, data):
        root = ET.parse(path)
        assert root.findtext('architecture/training/retainBrickLtm') == 'true'
        assert root.findtext('architecture/napping') == 'true'
        assert data.has_supervised_outputs
        return Student(), {}
    monkeypatch.setattr(BaseModel, 'from_config', build)
    def qualify(config, checkpoint, suites, *, batch_size):
        assert Path(checkpoint).read_text() == 'checkpoint'
        events.append('qualify')
        return {stage: dict(qualified=False, checkpoint=str(checkpoint), score=0., operators={})
                for stage in suites}
    monkeypatch.setattr(Assessment, 'qualify_suites', qualify)
    report = Teacher.school(config, tmp_path/'school', student_type='tiny',
                            stages=['cognize'], epochs=1, batch_size=3)
    assert events == ['configure', 'train', 'save', 'qualify', 'end']
    directory = tmp_path/'school/tiny'
    assert json.loads((directory/'report.json').read_text()) == report
    assert (directory/'stages/cognize/test.xml').is_file()


@pytest.mark.parametrize("scene, trust", [(False, .25), (False, 1.), (True, .5), ("image-only", 1.)])
def test_supervised_run_epoch_uses_sentence_replay_on_scan_cpu(tmp_path, monkeypatch, scene, trust):
    from test_compiled_word_chunk import _tiny_canonical_model
    from MLXTraining import ReferenceScan
    import NativeScan
    data = xml_dataset(tmp_path/'train.xml', [('c', 'a'), ('d', 'b')])
    tree = ET.parse(tmp_path/'train.xml')
    for turn in tree.findall('.//turn'):
        turn.set('trust', str(trust))
    for episode in tree.findall('conversation'):
        turn = episode.find('turn')
        turn.remove(turn.find('target'))
    tree.write(tmp_path/'train.xml')
    data.loadXML(tmp_path/'train.xml')
    resolved = []
    what = data.what
    def observe(question):
        from What import WhatRelation
        if question.relation is WhatRelation.SUPERVISED:
            resolved.append(question.where)
        return what(question)
    monkeypatch.setattr(data, 'what', observe)
    if scene:
        tree = ET.parse(tmp_path/'train.xml')
        for turn in tree.findall('.//turn'):
            if scene == 'image-only':
                turn.find('text').text = ''
            ET.SubElement(turn, 'scene', shape='32 32 1').text = '[[0,0,0,100]]'
        tree.write(tmp_path/'train.xml')
        data.loadXML(tmp_path/'train.xml')
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=3, data=data,
        architecture_overrides={'attentionBudget': 2, 'occurrenceCapacity': 8, 'trust': 1.,
                                'sceneShape': '32 32 1', 'inputIntensity': 1, 'napping': True,
                                'answerSynthesis': True},
        training_overrides={'sentencesPerBrick': 4, 'retainBrickLtm': True})
    monkeypatch.setenv('MODEL_COMPILE', 'mlx-native')
    runtimes = []
    def runtime():
        result = ReferenceScan()
        runtimes.append(result)
        return result
    monkeypatch.setattr(NativeScan, 'NativeRuntime', runtime)
    monkeypatch.setattr(model, 'nap', lambda **kwargs: pytest.fail('host nap during compiled training'))
    try:
        assert model.retain_brick_ltm
        model.runEpoch(optimizer=model.getOptimizer(), batchSize=3, max_batches=2)
        assert runtimes and runtimes[0].last_call['reference']
        assert model._last_stream_completed == ([0, 1, 1] if scene else [0, 2, 2])
        assert set(resolved) == {1, 3}
        assert model._last_answer_mask.tolist() == [False, True, True]
        assert model._last_nap_receipt[:, 0].tolist() == model._last_stream_completed
        torch.testing.assert_close(model._last_nap_receipt[:, 1], model._last_nap_receipt[:, 0] * trust)
        assert DebugTrace.read_round_csv(model.round_csv_path)
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_real_school_checkpoint_can_be_qualified_without_training_object(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from Teacher import Teacher
    with monkeypatch.context() as setup:
        model = _tiny_canonical_model(tmp_path, setup, batch_size=2,
            architecture_overrides={'attentionBudget': 2, 'occurrenceCapacity': 8,
                                    'answerSynthesis': True},
            training_overrides={'numWorkers': 0})
        model.End()
    monkeypatch.setenv('MODEL_COMPILE', 'none')
    report = Teacher.school(tmp_path/'tiny_chunk_model.xml', tmp_path/'school',
                            stages=['cognize'], epochs=1, batch_size=2, count=1)
    assert len(report['stages']) == 1
    receipt = report['stages'][0]
    assert receipt['total'] == 2 and receipt['operators']
    assert Path(receipt['checkpoint']).is_file()
    assert Path(receipt['rounds_csv']).is_file()


def test_real_nap_never_enumerates_old_ltm_relations(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from Consolidation import Consolidation
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1,
                                  architecture_overrides={'napping': True})
    store = model.symbolSpace.ltm_store
    for _ in range(5):
        store.append_idea(torch.randn(store.nDim), trust=1.)
    store.append_relation(store.occurrence_reference(0), store.occurrence_reference(1), truth_plus=1.)
    start = len(store)
    for _ in range(2):
        store.append_idea(torch.randn(store.nDim), trust=1.)
    store.append_relation(store.occurrence_reference(start), store.occurrence_reference(start+1), truth_plus=1.)
    monkeypatch.setattr(store.parts, 'indices', lambda: pytest.fail('historical relation enumeration'))
    try:
        assert model.napping
        receipt = model.nap(row_start=start)
        assert receipt['presented'] == {'s0': 2, 's1': 1}
        assert model.nap()['presented'] == {'s0': 0, 's1': 0}
        assert len(store) == start + 2
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_every_developmental_stage_has_disjoint_datasets(tmp_path):
    from AgeChart import chart
    from Assessment import emit_stage_xml
    from data import read_conversations
    import json
    for index, (_, stage, _) in enumerate(chart()):
        paths = emit_stage_xml(stage, tmp_path / str(index))
        def inputs(path):
            return {json.dumps([{k: v for k, v in turn.items() if k != 'target'}
                                for turn in episode], sort_keys=True)
                    for episode in read_conversations(path)}
        train, test = inputs(paths['train']), inputs(paths['test'])
        assert train and test and train.isdisjoint(test), stage


def test_packed_recall_has_temporal_credit_on_scan_cpu(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from MLXTraining import ReferenceScan
    import NativeScan
    path = tmp_path/'train.xml'
    data = xml_dataset(path, [('Ash', 'What was there?'), ('Bay', 'What did you see?')])
    tree = ET.parse(path)
    for episode in tree.findall('conversation'):
        first, second = episode.findall('turn')
        first.remove(first.find('target'))
        second.find('target').text = first.findtext('text')
    tree.write(path)
    data.loadXML(path)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=3, data=data,
        architecture_overrides={'attentionBudget': 6, 'perceptDelay': True, 'answerSynthesis': True},
        training_overrides={'sentencesPerBrick': 4, 'retainBrickLtm': True},
        language_overrides={'rulesAvailable': 'look done act store remember dequeue conceptualize cognize'})
    monkeypatch.setenv('MODEL_COMPILE', 'mlx-native')
    monkeypatch.setattr(NativeScan, 'NativeRuntime', ReferenceScan)
    before = model.outputSpace.motor_network.temporal_selection.detach().clone()
    try:
        optimizer = model.getOptimizer()
        for _ in range(2):
            model.runEpoch(optimizer=optimizer, batchSize=3)
        assert model._last_answer_mask.tolist() == [False, True, True]
        assert not torch.equal(before, model.outputSpace.motor_network.temporal_selection)
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_not_is_grounded_in_presence_and_absence(tmp_path):
    paths = Assessment.emit_stage_xml('not', tmp_path, count=32)
    episodes = {split: read_conversations(path) for split, path in paths.items()}
    for split, cases in episodes.items():
        assert {episode[-1]['target'] for episode in cases} == {'true', 'false'}
        assert any(turn.get('scene') == [] for episode in cases for turn in episode)
        assert any(turn.get('scene') for episode in cases for turn in episode)
        assert any(len(turn.get('scene', [])) == 1024 for episode in cases for turn in episode)
        assert any(episode[-1]['text'] == 'not' for episode in cases)
        assert any(episode[-1]['text'] == 'not true' for episode in cases)
        assert any(episode[-1]['text'] == 'not false' for episode in cases)
        assert all(turn['trust'] == 1. for episode in cases for turn in episode)
    def stimuli(cases):
        return {json.dumps([{k:v for k,v in turn.items() if k != 'target'} for turn in case], sort_keys=True)
                for case in cases}
    assert stimuli(episodes['train']).isdisjoint(stimuli(episodes['test']))


def test_school_cli_has_its_own_count_default(monkeypatch, capsys):
    from Teacher import Teacher, main
    calls = []
    def school(*args, **kwargs):
        calls.append(kwargs)
        return dict(stages=[], achieved_age=0.)
    monkeypatch.setattr(Teacher, 'school', school)
    assert main(['--school']) == 0
    assert calls[-1]['count'] == 32
    assert main(['--school', '--count', '11']) == 0
    assert calls[-1]['count'] == 11


def test_checkpoint_transfer_preserves_new_xml_operator_menu(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from Models import BaseModel
    with monkeypatch.context() as setup:
        student = _tiny_canonical_model(tmp_path, setup, batch_size=1,
            language_overrides={'rulesAvailable': 'look done act'})
        checkpoint = tmp_path/'prior.ckpt'
        student.save_weights(checkpoint)
        student.End()
    saved = torch.load(checkpoint, weights_only=False)
    old_temporal = None
    for name, value in saved['state_dict'].items():
        if name.endswith('.temporal_selection'):
            old_temporal = value[:8].clone()
            saved['state_dict'][name] = old_temporal
    assert old_temporal is not None
    torch.save(saved, checkpoint)
    config = tmp_path/'tiny_chunk_model.xml'
    tree = ET.parse(config)
    expected = Assessment.stage_operators('not')
    tree.find('SymbolSpace/language/rulesAvailable').text = ' '.join(expected)
    tree.write(config)
    student, _ = BaseModel.from_config(str(config), data=Data())
    try:
        assert student.load_weights(checkpoint, require_match=True, resume_training=False)
        torch.testing.assert_close(student.outputSpace.motor_network.temporal_selection, old_temporal.repeat(2, 1))
        control = student.attention.control
        enabled = {name for name, flag in zip(control.rule_names, control.rule_available.tolist()) if flag}
        assert set(expected) <= enabled
        assert set(expected) & set(control.TREE_OPERATORS) <= set(control.enabled_tree_operators())
    finally:
        student.End()
        DebugTrace.close_round_csv()


def test_school_stage_menus_and_spiral_rehearsal(tmp_path, monkeypatch):
    from Models import BaseModel
    from Teacher import Teacher
    config = tmp_path/'base.xml'
    config.write_text('<model><architecture/><SymbolSpace><language/></SymbolSpace></model>')
    menus, volumes, builds, optimizers = [], [], [], []
    class Student:
        __slots__ = ()
        def getOptimizer(self):
            optimizers.append('optimizer')
            return optimizers
        def configure_stage(self, path):
            root = ET.parse(path)
            assert float(root.findtext('architecture/softOpenOperators')) == 0
            assert float(root.findtext('architecture/surpriseRememberThreshold')) == 0
            menus.append(set(root.findtext('SymbolSpace/language/rulesAvailable').split()))
            volumes.append(len(read_conversations(root.findtext('architecture/data/path'))))
        def runEpoch(self, **kwargs):
            assert kwargs['optimizer'] is optimizers
        def save_weights(self, path): Path(path).write_text('checkpoint')
        def End(self): pass
    def build(path, data):
        builds.append(path)
        return Student(), {}
    monkeypatch.setattr(BaseModel, 'from_config', build)
    def qualify(config, checkpoint, suites, *, batch_size):
        return {stage: dict(qualified=True, checkpoint=str(checkpoint), score=1., operators={'look': 1})
                for stage in suites}
    monkeypatch.setattr(Assessment, 'qualify_suites', qualify)
    from AgeChart import chart
    stages = [name for age, name, _ in chart() if age <= 1.]
    report = Teacher.school(config, tmp_path/'school', stages=stages, epochs=1, count=8)
    assert all(menu == set(Assessment.stage_operators(stage)) for menu, stage in zip(menus, stages))
    assert all(a <= b for a, b in zip(volumes, volumes[1:]))
    assert volumes[-1] > volumes[0]
    assert all(volume % 48 == 0 for volume in volumes)
    assert len(builds) == len(optimizers) == 1
    assert report['achieved_age'] == 1.
    assert len(report['stages'][-1]['retention']) == len(stages) - 1


def test_school_recall_learns_and_qualifies_on_cpu(tmp_path, monkeypatch):
    from Teacher import Teacher
    monkeypatch.setenv('MODEL_COMPILE', 'none')
    report = Teacher.school(Path(__file__).resolve().parents[1]/'data/MM_early.xml',
        tmp_path/'school', stages=['cognize'], epochs=3, batch_size=2, count=2)
    stage, = report['stages']
    assert stage['qualified'], stage
    assert stage['passed'] == stage['total'] == 2
    # An isolated milestone cannot certify omitted prerequisite stages.
    assert report['achieved_age'] == 0.


def test_temporal_context_separates_recall_from_a_changed_containing_form():
    from Articulation import Temporal
    weights = torch.nn.Parameter(torch.zeros(16, 2))
    prior = torch.tensor([[1., 0., 0.]]).expand(3, -1)
    present = torch.tensor([[1., 0., 0.], [1., 1., 0.], [0., 0., 1.]])
    path = Temporal.project(weights, present, prior, torch.arange(3), torch.ones(3, 1, dtype=torch.bool))
    assert path.context.tolist() == [10, 11, 3]
    path.credit(torch.tensor([[True, True], [False, False], [False, True]]),
                torch.tensor([False, True, False])).sum().backward()
    assert weights.grad[11].gt(0).all()  # near-match silence
    assert weights.grad[3, 1] < 0       # recall's previous source


def test_school_certification_updates_only_the_examined_age(tmp_path):
    from Environment import Environment
    from Models import BasicModel

    checkpoint = tmp_path/'checkpoint.ckpt'
    student = SimpleNamespace(environment=Environment, age=torch.tensor(0.))
    weights = torch.arange(4.)
    Environment.write_checkpoint(dict(state_dict=dict(age=student.age, weights=weights),
                                      training_state=dict(step=42)), checkpoint)
    BasicModel.certify_school_age(student, checkpoint, .54)
    saved = Environment.read_checkpoint(checkpoint)
    assert student.age.item() == pytest.approx(.54)
    assert torch.equal(saved['state_dict']['age'], student.age)
    assert torch.equal(saved['state_dict']['weights'], weights)
    assert saved['training_state'] == dict(step=42)


def test_school_failed_extension_keeps_certified_student(tmp_path, monkeypatch):
    from Models import BaseModel
    from Teacher import Teacher
    config = tmp_path/'base.xml'
    config.write_text('<model><architecture/><SymbolSpace><language/></SymbolSpace></model>')
    certifications = []
    class Student:
        __slots__ = ()
        def configure_stage(self, path): pass
        def getOptimizer(self): return None
        def runEpoch(self, **kwargs): pass
        def save_weights(self, path): Path(path).write_text('checkpoint')
        def load_weights(self, path, **kwargs): return True
        def certify_school_age(self, path, age): certifications.append((str(path), age))
        def End(self): pass
    monkeypatch.setattr(BaseModel, 'from_config', lambda *args, **kwargs: (Student(), {}))
    def qualify(config, checkpoint, suites, *, batch_size):
        return {stage: dict(qualified='retention' not in Path(test).parts,
                    checkpoint=str(checkpoint), score=1., operators={'look': 1})
                for stage, test in suites.items()}
    monkeypatch.setattr(Assessment, 'qualify_suites', qualify)
    report = Teacher.school(config, tmp_path/'school',
        stages=['s1_activate', 's1_conceptualize'], epochs=1, count=8)
    assert certifications == [(report['certified_checkpoint'], .54)]
    assert report['achieved_age'] == .54
    assert report['certified_checkpoint'] == report['stages'][0]['checkpoint']
    assert not report['stages'][1]['retention'][0]['qualified']
    menu = ET.parse(report['config']).findtext('SymbolSpace/language/rulesAvailable')
    assert set(menu.split()) == set(Assessment.stage_operators('s1_activate'))


def test_school_resumes_from_cached_certified_stage(tmp_path, monkeypatch):
    from Models import BaseModel
    from Teacher import Teacher
    config = tmp_path/'base.xml'
    config.write_text('<model><architecture/><SymbolSpace><language/></SymbolSpace></model>')
    loaded = []
    trained = []
    allow_second = False
    class Student:
        __slots__ = ('current_stage',)
        def configure_stage(self, path):
            self.current_stage = Path(ET.parse(path).findtext('architecture/data/path')).parent.name
        def getOptimizer(self): return None
        def runEpoch(self, **kwargs):
            trained.append(self.current_stage)
        def save_weights(self, path): Path(path).write_text('checkpoint')
        def load_weights(self, path, **kwargs):
            loaded.append((str(path), kwargs))
            return True
        def End(self): pass
    monkeypatch.setattr(BaseModel, 'from_config', lambda *args, **kwargs: (Student(), {}))
    def qualify(config, checkpoint, suites, *, batch_size):
        return {stage: dict(qualified=True if (allow_second or stage == 's1_activate') else False,
                    checkpoint=str(checkpoint), score=1., operators={'look': 1})
                for stage, test in suites.items()}
    monkeypatch.setattr(Assessment, 'qualify_suites', qualify)
    first = Teacher.school(config, tmp_path/'school',
        stages=['s1_activate', 's1_conceptualize'], epochs=1, count=8)
    assert first['achieved_age'] == .54
    assert trained == ['s1_activate', 's1_conceptualize']
    assert loaded == []
    trained.clear()
    allow_second = True
    second = Teacher.school(config, tmp_path/'school',
        stages=['s1_activate', 's1_conceptualize'], epochs=1, count=8)
    assert trained == ['s1_conceptualize']
    expected_ckpt = str(tmp_path/'school/default/stages/s1_activate/checkpoint.ckpt')
    assert loaded == [(expected_ckpt, {'require_match': True, 'resume_training': False})]
    assert second['achieved_age'] >= .58
    assert len(second['stages']) == 2

    # A prior soft-open recipe could have trained on graph executions even
    # when its declared menu looks identical to the new one.
    old = second['stages'][0]['config']
    recipe = ET.parse(old)
    recipe.find('architecture/softOpenOperators').text = '0.5'
    recipe.write(old)
    trained.clear()
    loaded.clear()
    Teacher.school(config, tmp_path/'school',
        stages=['s1_activate', 's1_conceptualize'], epochs=1, count=8)
    assert trained == ['s1_activate', 's1_conceptualize']
    assert loaded == []


def test_packed_delay_publishes_consumed_frames_and_respects_episode_boundary():
    from Articulation import PackedTemporal
    frames = torch.arange(24, dtype=torch.float).reshape(2, 3, 2, 2)
    priors = torch.zeros_like(frames)
    priors[:, 1] = frames[:, 0]  # only this pair shares a conversation
    owner = SimpleNamespace(_percept_delay_current=torch.full((2, 2, 2), -1.),
                            _percept_delay_previous=torch.full((2, 2, 2), -1.))
    packed = PackedTemporal((), None, torch.empty(0), frames, priors)
    packed.keep(owner, torch.tensor([2, 3]))
    torch.testing.assert_close(owner._percept_delay_current[:, 0], frames[0, 1])
    torch.testing.assert_close(owner._percept_delay_previous[:, 0], frames[0, 0])
    assert owner._percept_delay_previous[:, 1].eq(0).all()
    before = owner._percept_delay_current.clone()
    packed.keep(owner, torch.tensor([0, 1]))
    torch.testing.assert_close(owner._percept_delay_current[:, 0], before[:, 0])


def test_system1_age_chart_opens_at_most_one_operator_per_step():
    from AgeChart import measured_rows, DATA
    from SyntheticMath import SYSTEM1_STAGES
    rows = [row for row in measured_rows() if row['age'] < 1.5]
    operators = json.loads((DATA/'lessons/operator-ages.json').read_text())
    expected = {}
    for row in operators:
        if .54 <= row['age'] <= 1.46:
            expected.setdefault(row['age'], set()).add(row['operator'])
    assert sum(len(v) for v in expected.values()) == 24
    assert len(SYSTEM1_STAGES) == 20
    assert {r['measure'] for r in rows if r['measure'].startswith('s1_')} == set(SYSTEM1_STAGES)
    assert len(rows) == 25  # 23 steps (store/recall at 0.78) plus .75 and 1.00 milestones
    previous, last_age = {'look', 'done', 'act'}, 0.
    milestones = {.70: 'cognize', .75: 'recognise a form',
                  1.: 'test_echo_a_word_with_its_own_look', 1.06: 'not', 1.46: 'and and or'}
    for row in rows:
        assert row['age'] > last_age
        current = set(Assessment.stage_operators(row['measure']))
        added = current - previous
        ops = expected.get(row['age'], set())
        assert previous <= current
        if row['age'] == .78:
            assert added == {'store', 'recall'}
            assert row['measure'] == 's1_store_recall'
        else:
            assert len(added) <= 1
            assert added == (ops - {'act'} - Assessment.GRAPH_EXECUTIONS)
            if row['age'] in milestones:
                assert row['measure'] == milestones[row['age']]
            else:
                assert row['measure'] == 's1_' + next(iter(ops))
        previous, last_age = current, row['age']
    assert set(expected) <= {row['age'] for row in rows}


@pytest.mark.parametrize('stage', [
    *SYSTEM1_STAGES, 'not', 'and and or'])
def test_system1_stages_emit_disjoint_multimodal_xml(tmp_path, stage):
    paths = Assessment.emit_stage_xml(stage, tmp_path, count=32)
    stimuli = {}
    for split, path in paths.items():
        root = ET.parse(path).getroot()
        assert root.tag == 'WikiOracle' and root.get('split') == split
        assert root.findall('conversation')
        episodes = read_conversations(path)
        assert episodes and all('target' in episode[-1] for episode in episodes)
        for episode in episodes:
            assert len(episode) >= 2
            assert all(turn['trust'] == 1. for turn in episode)
            assert any('scene' in turn for turn in episode)
        for scene in root.findall('.//scene'):
            assert scene.get('shape') == '32 32 1'
            for x, y, z, intensity in json.loads(scene.text):
                assert 0 <= x < 32 and 0 <= y < 32 and z == 0 and 0 <= intensity <= 255
        stimuli[split] = {json.dumps([{k: v for k, v in turn.items() if k != 'target'}
                                     for turn in episode], sort_keys=True) for episode in episodes}
        if stage in ('s1_everything', 'not'):
            assert any(len(turn.get('scene', [])) == 1024 for episode in episodes for turn in episode)
        if stage == 'and and or':
            assert {episode[-1]['text'] for episode in episodes} == {
                f'{a} {op} {b}' for a in ('true', 'false') for b in ('true', 'false') for op in ('and', 'or')}
    assert stimuli['train'].isdisjoint(stimuli['test'])


@pytest.mark.parametrize('menu_stage,extra,operation,qualified', [
    ('s1_visualize', '', 'activate', True),
    ('s1_visualize', '', 'idle', False),
    ('s1_visualize', ' nothing', 'activate', False),
    *(('s1_visualize', '', op, False) for op in sorted(Assessment.GRAPH_EXECUTIONS)),
    ('s1_imagine', '', 'activate', True),  # earlier-stage retention
])
def test_system1_qualification_checks_declarative_menu_and_csv(
        tmp_path, monkeypatch, menu_stage, extra, operation, qualified):
    from Models import BaseModel
    datasets = Assessment.emit_stage_xml('s1_visualize', tmp_path/'exam', count=2)
    training = Assessment.emit_stage_xml(menu_stage, tmp_path/'training', count=2)
    config = tmp_path/'config.xml'
    menu = ' '.join(Assessment.stage_operators(menu_stage)) + extra
    config.write_text(f'<model><architecture><data><path>{training["train"]}</path></data></architecture>'
                      f'<SymbolSpace><language><rulesAvailable>{menu}</rulesAvailable></language></SymbolSpace></model>')
    class Student:
        __slots__ = ()
        def load_weights(self, *args, **kwargs): return True
        def eval(self): pass
        def End(self): pass
        def conversations(self, episodes, *, batch_size):
            return [self.conversation(turns) for turns in episodes]
        def conversation(self, turns):
            assert all('target' not in turn for turn in turns)
            DebugTrace.buffer_round_rows([(0, 0, 0, operation, int(operation != 'idle'), 0, -1, -1, -1, 0)])
            return [turn['text'] for turn in turns]
    def build(path, data):
        assert not data.has_supervised_outputs
        DebugTrace.configure_round_csv(ET.parse(path).findtext('architecture/debugRoundCsv'))
        return Student(), {}
    monkeypatch.setattr(BaseModel, 'from_config', build)
    report = Assessment.qualify_checkpoint(config, tmp_path/'opaque.ckpt', datasets['test'])
    assert report['passed'] == report['total'] == 2
    assert report['qualified'] is qualified
    check = report['operator_check']
    assert check['configured_stage'] == menu_stage
    assert check['graph_executions'] == sorted({operation} & Assessment.GRAPH_EXECUTIONS)
    assert set(check['unexercised_configured']) == set(check['configured']) - set(check['exercised'])


def test_system1_field_targets_follow_observed_geometry(tmp_path):
    names = ('nothing', 'everything', 'measure', 'intersection', 'union', 'complement',
             'overlap', 'underlap', 'connected', 'boundary', 'conjunction')
    def support(turn):
        return {(x, y) for x, y, z, value in turn.get('scene', []) if value}
    for name in names:
        path = Assessment.emit_stage_xml('s1_' + name, tmp_path/name, count=16)['test']
        episodes = read_conversations(path)
        assert {episode[-1]['target'] for episode in episodes} == {'true', 'false'}, name
        for episode in episodes:
            last = episode[-1]
            if name in ('nothing', 'measure'):
                expected = bool(support(last))
            elif name == 'everything':
                expected = len(support(last)) == 1024
            elif name == 'boundary':
                region, probe = support(episode[-2]), support(last)
                x, y = next(iter(probe))
                expected = (x, y) in region and any((x+dx, y+dy) not in region
                    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)))
            else:
                left, right = support(episode[-3]), support(episode[-2])
                if name in ('intersection', 'overlap'):
                    expected = any(point in right for point in left)
                elif name == 'union':
                    expected = bool(left) or bool(right)
                elif name == 'complement':
                    expected = any(point not in right for point in left)
                elif name == 'underlap':
                    expected = left != right
                elif name == 'connected':
                    expected = any(abs(x-u)+abs(y-v) == 1 for x, y in left for u, v in right)
                else:
                    expected = bool(left) and bool(right)
            assert last['target'] == ('true' if expected else 'false'), name


def test_system1_sign_keeps_its_mapping_across_spatial_splits(tmp_path):
    paths = Assessment.emit_stage_xml('s1_sign', tmp_path, count=16)
    for path in paths.values():
        episodes = read_conversations(path)
        assert {(episode[-1]['text'], episode[-1]['target']) for episode in episodes} == {
            ('kite', 'ring'), ('leaf', 'wave')}
        for episode in episodes:
            assert episode[1]['scene'] != episode[-1]['scene']


def test_school_corpus_cache_reuses_verified_full_batches(tmp_path, monkeypatch):
    paths = Assessment.generate_corpus(tmp_path, stages=['cognize', 's1_visualize'], count=5, batch_size=3)
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
              for pair in paths.values() for path in pair.values()}
    for pair in paths.values():
        assert len(read_conversations(pair['train'])) >= 6
        assert len(read_conversations(pair['train'])) % 3 == 0
        def inputs(path):
            return {json.dumps([{k: v for k, v in turn.items() if k != 'target'}
                               for turn in episode], sort_keys=True) for episode in read_conversations(path)}
        assert inputs(pair['train']).isdisjoint(inputs(pair['test']))
    monkeypatch.setattr(Assessment, 'emit_stage_xml', lambda *a, **k: pytest.fail('regenerated cached corpus'))
    assert Assessment.generate_corpus(tmp_path, stages=list(paths), count=5, batch_size=3) == paths
    assert all((path.read_bytes(), path.stat().st_mtime_ns) == value for path, value in before.items())
    paths['cognize']['train'].write_text('changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        Assessment.generate_corpus(tmp_path, stages=['cognize'], count=5, batch_size=3)


def test_multi_suite_qualification_loads_checkpoint_once(tmp_path, monkeypatch):
    from Models import BaseModel
    suites = {stage: Assessment.emit_stage_xml(stage, tmp_path/stage, count=2)['test']
              for stage in ('cognize', 's1_visualize')}
    config = tmp_path/'config.xml'
    config.write_text('<model><architecture/></model>')
    calls = []
    class Student:
        def load_weights(self, path, **kwargs):
            assert kwargs == dict(require_match=True, resume_training=False)
            calls.append('load')
            return True
        def eval(self): pass
        def conversations(self, episodes, *, batch_size):
            assert batch_size == 7
            assert all('target' not in turn for episode in episodes for turn in episode)
            calls.append('batch')
            DebugTrace.buffer_round_rows([(0, 0, 0, 'look', 1, 0, -1, -1, -1, 0)])
            return [['wrong'] * len(episode) for episode in episodes]
        def nap(self, *a, **k): pytest.fail('evaluation consolidated')
        def End(self): calls.append('end')
    def build(*args, **kwargs):
        calls.append('build')
        return Student(), {}
    monkeypatch.setattr(BaseModel, 'from_config', build)
    reports = Assessment.qualify_suites(config, tmp_path/'opaque.ckpt', suites, batch_size=7)
    assert set(reports) == set(suites)
    assert calls == ['build', 'load', 'batch', 'batch', 'end']
    assert all(report['total'] == 2 and report['operators'] == {'look': 1} for report in reports.values())


def test_batched_conversations_match_serial_without_napping(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    with monkeypatch.context() as setup:
        model = _tiny_canonical_model(tmp_path, setup, batch_size=3,
            architecture_overrides={'attentionBudget': 2, 'occurrenceCapacity': 8,
                                    'napping': True, 'answerSynthesis': True, 'sceneShape': '32 32 1',
                                    'inputIntensity': 1})
    monkeypatch.setattr(model, 'nap', lambda **kwargs: pytest.fail('evaluation consolidated'))
    episodes = [[dict(text='Aster', trust=1.), dict(text='What was there?', trust=1.)],
                [dict(text='Beryl', trust=1.), dict(text='What was there?', trust=1.)],
                [dict(text='Cedar', trust=.5)], [dict(text='Dawn', trust=1.)],
                [dict(text='Aster', scene=[[2, 3, 0, 100]], trust=1.)],
                [dict(text='Beryl', scene=[], trust=1.)]]
    try:
        path = tmp_path/'original.ckpt'
        model.save_weights(path)
        serial = [model.conversation(episode) for episode in episodes]
        model.End()
        from Models import BaseModel
        model, _ = BaseModel.from_config(str(tmp_path/'tiny_chunk_model.xml'), data=Data())
        monkeypatch.setattr(model, 'nap', lambda **kwargs: pytest.fail('evaluation consolidated'))
        assert model.load_weights(path, require_match=True, resume_training=False)
        batched = model.conversations(episodes, batch_size=3)
        assert batched == serial
        assert len(batched) == len(episodes)
    finally:
        model.End()
        DebugTrace.close_round_csv()



def test_within_brick_nap_credits_real_ladder_at_trust_and_masks_padding(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from Memory import STMChunks
    from Sleep import WithinBrickNap
    from LocalLearning import LocalTrainingStep
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=2)
    owner = model._concept_owner()
    try:
        width = owner.concept_expectation.width
        tree = list(STMChunks.empty(2, 2, width))
        tree[STMChunks.BUFFER][:, :3] = torch.rand(2, 3, width)
        tree[STMChunks.ROOTS][:, 0] = 2
        tree[STMChunks.DEPTH][:] = 1
        tree[STMChunks.CHILDREN][:, 2] = torch.tensor([0, 1])
        tree[STMChunks.TRUTH][:, :3, 0] = 1.
        kinds = torch.zeros(2, tree[STMChunks.BUFFER].size(1), 2, dtype=torch.long)
        kinds[:, 2, 0] = 1
        tree = (*tree, kinds)
        def proposals(trust, finished):
            step = LocalTrainingStep(.01)
            receipt = torch.zeros(2, 2)
            nap = WithinBrickNap(owner, step, receipt)
            nap.close(tree, torch.tensor(finished), torch.tensor(trust))
            return {p: change['E'].clone() for p, change in step.changes.items()}, receipt, nap.layers
        full, receipt, layers = proposals([1., 1.], [True, False])
        quarter, _, _ = proposals([.25, 1.], [True, False])
        zero, _, _ = proposals([0., 1.], [True, False])
        assert receipt.tolist() == [[1., 1.], [0., 0.]]
        assert full and any(value.ne(0).any() for value in full.values())
        assert layers and any(pi.candidate_weight in full for _, pi in layers if pi.n_candidates)
        for parameter in full:
            torch.testing.assert_close(quarter[parameter], full[parameter] * .25)
            assert zero[parameter].eq(0).all()
    finally:
        model.End()
        DebugTrace.close_round_csv()



def test_living_student_applies_xml_menu_and_data_without_replacing_parameters(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=2)
    try:
        optimizer = model.getOptimizer()
        parameters = tuple(map(id, model.parameters()))
        flags = id(model.attention.control.rule_available), id(model.attention.control.tree_available)
        data = model.inputSpace.data
        config = ET.parse(tmp_path/'tiny_chunk_model.xml')
        architecture = config.find('architecture')
        node = architecture.find('data')
        if node is None:
            node = ET.SubElement(architecture, 'data')
        path = node.find('path')
        if path is None:
            path = ET.SubElement(node, 'path')
        language = config.find('SymbolSpace/language')
        menu = language.find('rulesAvailable')
        if menu is None:
            menu = ET.SubElement(language, 'rulesAvailable')
        for stage in ('s1_activate', 'cognize'):
            datasets = Assessment.emit_stage_xml(stage, tmp_path/stage, count=2)
            path.text = str(datasets['train'])
            menu.text = ' '.join(Assessment.stage_operators(stage))
            recipe = tmp_path/'stage.xml'
            config.write(recipe)
            model.configure_stage(recipe)
            assert model.inputSpace.data is data
            assert data.what_extent('train') > 0
            assert tuple(map(id, model.parameters())) == parameters
            assert (id(model.attention.control.rule_available), id(model.attention.control.tree_available)) == flags
            assert {name for name, flag in zip(model.attention.control.rule_names,
                    model.attention.control.rule_available.tolist()) if flag} == set(Assessment.stage_operators(stage))
            assert optimizer.model is model
        budget = config.find('architecture/attentionBudget')
        if budget is None:
            budget = ET.SubElement(architecture, 'attentionBudget')
        budget.text = '17'
        config.write(recipe)
        with pytest.raises(ValueError, match='architecture'):
            model.configure_stage(recipe)
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_system1_preverbal_stages_have_no_prose_instructions(tmp_path):
    from AgeChart import measured_rows
    from data import read_conversations
    from SyntheticMath import SYSTEM1_STAGES
    age_of = {row['measure']: row['age'] for row in measured_rows()}
    for stage in SYSTEM1_STAGES:
        paths = Assessment.emit_stage_xml(stage, tmp_path/stage, count=8)
        for split in ('train', 'test'):
            episodes = read_conversations(paths[split])
            assert episodes
            for episode in episodes:
                for turn in episode:
                    if age_of[stage] < 1.0:
                        assert len(turn['text'].split()) <= 2, (stage, split, turn['text'])


def test_world_entities_persist_across_splits_and_stages(tmp_path):
    from data import read_conversations
    from SyntheticMath import world_entities
    spec = world_entities()
    for name in ('self', 'Felix', 'Ciao'):
        assert name in spec
    seen = {}
    for stage in ('s1_activate', 's1_conceptualize', 's1_noun'):
        paths = Assessment.emit_stage_xml(stage, tmp_path/stage, count=12)
        for split in ('train', 'test'):
            for episode in read_conversations(paths[split]):
                for turn in episode:
                    if turn['text'] in ('self', 'Felix', 'Ciao') and turn.get('scene'):
                        xs = [p[0] for p in turn['scene']]
                        ys = [p[1] for p in turn['scene']]
                        ox, oy = min(xs), min(ys)
                        form = (
                            tuple(sorted((p[0] - ox, p[1] - oy) for p in turn['scene'])),
                            tuple(sorted({p[3] for p in turn['scene']})),
                        )
                        seen.setdefault(turn['text'], set()).add(form)
    for name in ('self', 'Felix', 'Ciao'):
        assert len(seen[name]) == 1, (name, seen[name])


def test_progressive_delay_curriculum_spans_stm_horizon(tmp_path):
    from data import read_conversations
    activate = Assessment.emit_stage_xml('s1_activate', tmp_path/'activate', count=20)
    act_train = read_conversations(activate['train'])
    act_test = read_conversations(activate['test'])
    act_train_lens = [len(ep[1:]) for ep in act_train]
    assert act_train_lens == sorted(act_train_lens)
    assert set(act_train_lens) == {2, 3, 4, 5, 6}
    assert set(len(ep[1:]) for ep in act_test) == {2, 3, 4, 5, 6}
    for ep in (*act_train, *act_test):
        assert ep[-1]['text'] == '' and ep[-1].get('scene')

    store_recall = Assessment.emit_stage_xml('s1_store_recall', tmp_path/'store_recall', count=20)
    sr_train = read_conversations(store_recall['train'])
    sr_test = read_conversations(store_recall['test'])
    sr_train_lens = [len(ep[1:]) for ep in sr_train]
    assert sr_train_lens == sorted(sr_train_lens)
    assert set(sr_train_lens) == {7, 8, 9, 10, 11}
    assert all(len(ep[1:]) >= 10 for ep in sr_test)
    assert set(len(ep[1:]) for ep in sr_test) == {10, 11}
    for ep in (*sr_train, *sr_test):
        assert ep[-1]['text'] == '' and ep[-1].get('scene')
        assert ep[-1]['scene'] != ep[1]['scene']


def test_multi_turn_multi_output_xml_loads_and_scores_each_turn_independently(tmp_path, monkeypatch):
    import SyntheticMath
    from Models import BaseModel

    train_case = SimpleNamespace(
        context=(dict(text='t0', target='a'), dict(text='t1', target='b')),
        text=dict(text='t2'),
        prompt=None,
        answer='c',
    )
    collision_case = SimpleNamespace(
        context=(dict(text='t0', target='x'), dict(text='t1', target='y')),
        text=dict(text='t2', target='z'),
        prompt=None,
        answer='z',
    )
    test_case = SimpleNamespace(
        context=(dict(text='step 1', target='1'), dict(text='step 2', target='2')),
        text=dict(text='step 3', target='3'),
        prompt=None,
        answer=None,
    )

    def fake_examples(stage, split, seed, count):
        assert stage == 's1_activate'
        return [train_case] if split == 'train' else [collision_case, test_case]

    monkeypatch.setattr(SyntheticMath, 'system1_examples', fake_examples)
    paths = Assessment.emit_stage_xml('s1_activate', tmp_path/'multi', count=4, seed=1)

    train_eps = read_conversations(paths['train'])
    test_eps = read_conversations(paths['test'])
    assert len(train_eps) == 1
    assert [turn['target'] for turn in train_eps[0][1:]] == ['a', 'b', 'c']
    assert len(test_eps) == 1
    assert [turn['target'] for turn in test_eps[0][1:]] == ['1', '2', '3']

    supervised = Data()
    supervised.loadXML(paths['test'], targets=True)
    assert [(a['document'], a['sentence']) for a in supervised.source_addresses['train']] == [
        (0, 0), (0, 1), (0, 2), (0, 3)
    ]
    assert supervised.text_answers['train'] == [None, '1', '2', '3']
    assert supervised.has_supervised_outputs is True

    blind = Data()
    blind.loadXML(paths['test'], targets=False)
    assert blind.text_answers['train'] == [None, None, None, None]
    assert blind.has_supervised_outputs is False

    config = tmp_path/'config.xml'
    ops = ' '.join(Assessment.stage_operators('s1_activate'))
    config.write_text(
        f'<model><architecture><data><path>{paths["train"]}</path></data></architecture>'
        f'<SymbolSpace><language><rulesAvailable>{ops}</rulesAvailable></language></SymbolSpace></model>'
    )

    def score_with(replies):
        class Student:
            def load_weights(self, path, **kwargs):
                return True
            def eval(self):
                pass
            def conversations(self, episodes, *, batch_size):
                assert all('target' not in turn for ep in episodes for turn in ep)
                assert [[turn['text'] for turn in ep] for ep in episodes] == [
                    ['Keep', 'step 1', 'step 2', 'step 3']
                ]
                DebugTrace.buffer_round_rows([
                    (0, 0, 0, 'look', 1, 0, -1, -1, -1, 0),
                    (0, 0, 1, 'activate', 0, 0, -1, -1, -1, 0),
                ])
                return replies
            def End(self):
                pass

        monkeypatch.setattr(BaseModel, 'from_config', lambda *a, **k: (Student(), {}))
        return Assessment.qualify_suites(config, tmp_path/'stub.ckpt', {'multi': paths['test']}, batch_size=2)['multi']

    exact = score_with([['', '1', '2', '3']])
    assert exact['passed'] == 3
    assert exact['total'] == 3
    assert exact['score'] == 1.0
    assert exact['qualified'] is True

    at_once = score_with([['', '1 2 3', '', '']])
    assert at_once['passed'] == 0
    assert at_once['total'] == 3
    assert at_once['score'] == 0.0
    assert at_once['qualified'] is False
    assert [r['returned'] for r in at_once['records']] == ['1 2 3', '', '']



def test_school_rehearsal_reuses_native_scan_layout(tmp_path, monkeypatch):
    import ImagePercepts
    import NativeScan
    import util
    from BasicPercepts import stamp_bank_state
    from Models import BaseModel
    from reference_scan import CPUScan

    layouts = tmp_path/'layouts'
    monkeypatch.setenv('BASICMODEL_MLX_LAYOUTS', str(layouts))
    monkeypatch.setenv('MODEL_COMPILE', 'mlx-native')
    builds = []

    class AuditedScan(CPUScan):
        def _run(self, key, build, args, live, width, count, start):
            # Inspect recurrent ports only. The immutable opening history
            # and the codebook are allowed as read-only scan inputs.
            from Memory import ParseFrontier as C
            # Response widths can coincide with D. Locate the tree by
            # its reference and clause scope columns, not by width alone.
            starts = [i for i in range(width - len(C.FIELDS) + 1)
                      if args[i+C.REFS].shape == (batch, nodes, 2, 2)
                      and args[i+C.SCOPE].shape == (batch, nodes, C.SCOPE_WIDTH)]
            assert len(starts) == 1
            base = starts[0]
            assert args[base+C.BUFFER].shape == (batch, nodes, 2)
            assert args[base+C.BUFFER].dtype == torch.long
            assert args[base+C.INTENSION].shape == (batch, nodes, 2)
            return super()._run(key, build, args, live, width, count, start)

        def _compile(self, body, args):
            builds.append(self._sequence)
            return super()._compile(body, args)

    monkeypatch.setattr(NativeScan, 'NativeRuntime', AuditedScan)
    monkeypatch.setattr(util, 'MODEL_AMP', 'off')
    stages = ('s1_activate', 's1_conceptualize')
    width = 4
    corpus = Assessment.generate_corpus(tmp_path/'corpus', stages=stages, count=4, batch_size=width)
    train = Assessment.rehearse_xml(corpus[stages[1]]['train'], [corpus[stages[0]]['train']],
                                   tmp_path/'rehearsal.xml', batch_size=width)
    recipe = ET.parse(Path(__file__).resolve().parents[1]/'data/MM_early.xml')
    for path, value in {
            'architecture/roundReverseRules': 'true',
            'architecture/trust': 1., 'architecture/napping': 'true',
            'architecture/softOpenOperators': 0, 'architecture/debugRoundCsv': tmp_path/'rounds.csv',
            'architecture/training/retainBrickLtm': 'true', 'architecture/training/batchSize': width,
            'architecture/training/sentencesPerBrick': 4, 'architecture/training/autoload': 'false',
            'architecture/training/autosave': 'false', 'architecture/data/dataset': 'xml',
            'architecture/data/path': train,
            'SymbolSpace/language/rulesAvailable': ' '.join(Assessment.stage_operators(stages[1]))}.items():
        node = recipe.getroot()
        for part in path.split('/'):
            child = node.find(part)
            node = child if child is not None else ET.SubElement(node, part)
        node.text = str(value)
    config = tmp_path/'config.xml'
    recipe.write(config)
    prepare = ImagePercepts.prepare_scan
    shapes = set()

    def checked_prepare(basic, bank):
        padded = prepare(basic, bank)
        n, o = len(bank.rows), bank.token.size(1)
        shapes.add((n, o))
        activity = torch.rand_like(bank.activity)
        state = torch.rand(*activity.shape, 2, device=activity.device)
        def read(b):
            pad = b.token.size(1) - o
            stamped = stamp_bank_state(b, torch.nn.functional.pad(state, (0, 0, 0, pad)),
                                       basic=basic, for_read=True)
            return basic.read_bank(stamped, torch.nn.functional.pad(activity, (0, pad)))
        ref, actual = read(bank), read(padded)
        for left, right in ((ref.values, actual.values[:n]), (ref.events, actual.events[:n, :, :o]),
                            (ref.boundaries, actual.boundaries[:, :n]), (ref.index, actual.index[:, :o]),
                            (ref.reading, actual.reading[:, :o]), (ref.codes, actual.codes[:n])):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        assert not actual.values[n:].any() and not actual.events[:, :, o:].any()
        return padded

    monkeypatch.setattr(ImagePercepts, 'prepare_scan', checked_prepare)
    data = Data()
    data.loadXML(train)
    model, _ = BaseModel.from_config(str(config), data=data)
    try:
        model.attention.network.downward.enable_exploration()
        batch, nodes = width, model.conceptualSpace.stm._live_buffer.size(1)
        model.configure_stage(str(config))
        assert model.round_reverse_rules
        optimizer = model.getOptimizer()
        receipts = []
        epoch1_builds = None
        epoch1_hashes = None
        for epoch in range(2):
            previous = len(receipts)
            model.runEpoch(optimizer=optimizer, batchSize=width, split='train')
            receipts = sorted(layouts.glob('*.json'))
            assert len(receipts) >= previous + 2
            hashes = {p.stem.split('-')[1] for p in receipts}
            if epoch == 0:
                assert 1 <= len(builds) < len(receipts)
                epoch1_builds = len(builds)
                epoch1_hashes = hashes
            else:
                assert len(builds) == epoch1_builds
                assert hashes == epoch1_hashes
        assert len(shapes) > 1
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_disjoint_stage_casts_and_permuted_implies_anti_cheat(tmp_path):
    from SyntheticMath import STAGE_CASTS, system1_examples
    primaries = {stage: {name for pair in pairs for name in pair}
                 for stage, pairs in STAGE_CASTS.items()}
    seen = set()
    for stage, names in primaries.items():
        assert names.isdisjoint(seen), (stage, names & seen)
        seen |= names
    # s1_implies permutes (a, b) so the same first stimulus maps to distinct targets.
    targets_by_a = {}
    for ex in system1_examples('s1_implies', 'train', 0, 12):
        targets_by_a.setdefault(ex.context[0]['text'], set()).add(ex.answer)
    assert targets_by_a and all(len(ts) > 1 for ts in targets_by_a.values())


def test_pre2_early_age_uses_non_grammatical_cues():
    from AgeChart import early_lessons
    for split in ('train', 'heldout'):
        for q in early_lessons(split)['cognize']:
            assert len(q.text.split()) == 1


def test_qualify_records_collapse_diagnostics_and_retention_operator_policy(tmp_path):
    from Assessment import _qualify_records
    recipe = ET.ElementTree(ET.fromstring(
        '<model><architecture><data><path/></data></architecture>'
        '<SymbolSpace><language><rulesAvailable>act activate store recall done look</rulesAvailable></language></SymbolSpace></model>'))
    train_xml = tmp_path / 'train.xml'
    train_xml.write_text('<WikiOracle stage="s1_store_recall" split="train"/>')
    recipe.find('architecture/data/path').text = str(train_xml)
    test_xml = tmp_path / 'test.xml'
    test_xml.write_text('<WikiOracle stage="s1_activate" split="test"/>')
    log = tmp_path / 'rounds.csv'
    DebugTrace.close_round_csv()
    DebugTrace.configure_round_csv(str(log))
    try:
        DebugTrace.buffer_round_rows([(0, 0, 0, 'recall', 1, 0, -1, -1, -1, 1)])
        DebugTrace.flush_round_csv()
    finally:
        DebugTrace.close_round_csv()
    # Retention suite solved 100% by newer operator ('recall') passes.
    ok_records = [dict(expected=w, returned=w, correct=True) for w in ('Felix', 'self', 'cat')]
    ret = _qualify_records(recipe, tmp_path / 'ckpt', test_xml, log, ok_records)
    assert ret['qualified'] is True
    assert ret['operator_check']['missing_exercised'] == []
    assert ret['collapsed'] is False
    # Constant-token prediction ('self' for all 3 classes) flags collapsed=True.
    bad_records = [dict(expected=w, returned='self', correct=w == 'self') for w in ('Felix', 'self', 'cat')]
    bad = _qualify_records(recipe, tmp_path / 'ckpt', test_xml, log, bad_records)
    assert bad['qualified'] is False
    assert bad['collapsed'] is True
    assert bad['min_class_score'] == 0.0
    assert bad['max_predicted_share'] == 1.0


def test_teacher_school_probe_later_and_rebalance_collapsed_xml(tmp_path, monkeypatch):
    from Models import BaseModel
    from Teacher import Teacher
    config = tmp_path / 'base.xml'
    config.write_text('<model><architecture/><SymbolSpace><language/></SymbolSpace></model>')
    trained = []

    class Student:
        def configure_stage(self, path):
            self.stage = Path(ET.parse(path).findtext('architecture/data/path')).parent.name

        def getOptimizer(self):
            return None

        def runEpoch(self, **kwargs):
            trained.append(self.stage)

        def save_weights(self, path):
            Path(path).write_text('ckpt')

        def End(self):
            pass

    monkeypatch.setattr(BaseModel, 'from_config', lambda *a, **kw: (Student(), {}))
    monkeypatch.setattr(Assessment, 'qualify_suites',
        lambda cfg, ckpt, suites, *, batch_size: {
            stage: dict(qualified=(stage == 's1_activate'), checkpoint=str(ckpt), score=1.0 if stage == 's1_activate' else 0.33,
                        operators={'look': 1})
            for stage in suites})
    report = Teacher.school(config, tmp_path / 'school',
                            stages=['s1_activate', 's1_conceptualize', 's1_visualize'],
                            epochs=2, count=8, probe_later=True)
    assert trained == ['s1_activate', 's1_activate', 's1_conceptualize', 's1_conceptualize', 's1_visualize', 's1_visualize']
    assert report['achieved_age'] == 0.54
    assert all(row['trials'] > 0 and row['sentences'] >= row['trials'] for row in report['stages'])

    # rebalance_collapsed_xml doubles under-predicted target classes only.
    train_xml = Path(report['stages'][0]['train'])
    before = len(ET.parse(train_xml).getroot().findall('conversation'))
    out_xml = Teacher.rebalance_collapsed_xml(
        train_xml,
        [dict(expected='Felix', returned='self', correct=False),
         dict(expected='self', returned='self', correct=True),
         dict(expected='cat', returned='self', correct=False)],
        tmp_path / 'rebalanced.xml')
    after = len(ET.parse(out_xml).getroot().findall('conversation'))
    assert after > before


def test_activation_distractors_never_preview_conceptualization(tmp_path):
    from SyntheticMath import world_entities
    levels = {world_entities()[name]['intensity'] for name in ('Felix', 'self', 'cat')}
    for path in Assessment.emit_stage_xml('s1_activate', tmp_path, count=48).values():
        for episode in read_conversations(path):
            assert all(pixel[3] in levels for turn in episode[1:] for pixel in turn['scene'])


@pytest.mark.parametrize('stage', ['s1_store_recall', 's1_implies'])
def test_static_transfer_fades_before_exam(tmp_path, stage):
    paths = Assessment.emit_stage_xml(stage, tmp_path, count=48)
    train = read_conversations(paths['train'])
    assert len(train) == 48
    for i, episode in enumerate(train):
        assert episode[1]['valence'] == (.5 if i < 16 else 0.)
        assert episode[-1]['valence'] == (.5 if 16 <= i < 32 else 0.)
        assert not any(turn['valence'] for turn in episode[2:-1])
    assert not any(turn['valence'] for ep in read_conversations(paths['test']) for turn in ep)


def test_spiral_rehearsal_balances_both_games_at_each_lane_position(tmp_path):
    from collections import Counter
    stages = ('s1_activate', 's1_conceptualize')
    old, new = [Assessment.emit_stage_xml(stage, tmp_path/stage, count=48)['train']
                for stage in stages]
    path = Assessment.rehearse_xml(new, [old], tmp_path/'mixed.xml', batch_size=48)
    episodes = read_conversations(path)
    assert len(episodes) == 96
    assert sum(map(len, episodes)) == 406
    for slot in range(2):
        targets = Counter(ep[-1]['target'] for ep in episodes[slot::2])
        assert targets == {'Felix': 8, 'self': 8, 'cat': 8, 'Ciao': 4, 'dog': 4, 'mat': 4, '': 12}


def test_field_training_stays_balanced_after_xml_deduplication(tmp_path):
    from collections import Counter
    for stage in (*SYSTEM1_STAGES[SYSTEM1_STAGES.index('s1_nothing'):], 'and and or', 'not'):
        paths = Assessment.emit_stage_xml(stage, tmp_path/stage, count=48)
        train = read_conversations(paths['train'])
        assert Counter(ep[-1]['target'] for ep in train) == {'true': 24, 'false': 24}, stage
        assert len(read_conversations(paths['test'])) == 48, stage


def test_imagine_answers_only_when_the_observed_whole_contains_the_probe(tmp_path):
    for path in Assessment.emit_stage_xml('s1_imagine', tmp_path, count=48).values():
        for cue, whole, part, probe in read_conversations(path):
            assert part['scene'][0] in whole['scene']
            present = probe['scene'][0] in whole['scene']
            assert probe['target'] == (whole['text'] if present else '')


def test_school_pumping_is_context_only_through_the_full_chart():
    from AgeChart import chart
    pumps = {'conceptualize', 'cognize', 'visualize', 'imagine'}
    for age, name, _ in chart():
        assert not pumps.intersection(Assessment.stage_operators(name)), name
    assert set(Assessment.stage_operators('recognise a form')) == {'activate', 'look', 'done', 'act'}
    assert {'store', 'recall'} <= set(Assessment.stage_operators('s1_store_recall'))


def test_each_early_game_opens_with_a_public_neutral_cue(tmp_path):
    from AgeChart import chart
    cues = {}
    for age, stage, _ in chart():
        if age >= 2:
            continue
        paths = Assessment.emit_stage_xml(stage, tmp_path/stage, count=8)
        openings = [ep[0] for path in paths.values() for ep in read_conversations(path)]
        assert all('target' not in t and t['valence'] == 0 for t in openings)
        assert all(t.get('scene') in (None, [[0, 0, 0, 32]]) for t in openings)
        cue, = {t['text'] for t in openings}
        assert cue.strip()
        cues[stage] = cue
    assert cues['test_echo_a_word_with_its_own_look'] == 'Say'
    assert cues['s1_implies'] == "What's next?"
    assert cues['recognise a form'] == 'Same word?'
    assert len(set(cues.values())) == len(cues)


def test_school_plateau_keeps_best_training_checkpoint_and_counts_all_practice(tmp_path, monkeypatch):
    from Models import BaseModel
    from Teacher import Teacher
    base = tmp_path/'base.xml'
    base.write_text('<model><architecture/><SymbolSpace><language/></SymbolSpace></model>')
    passes, exams = [], []
    class Student:
        def getOptimizer(self): return None
        def configure_stage(self, path): pass
        def runEpoch(self, **kwargs): passes.append(kwargs['split'])
        def save_weights(self, path): Path(path).write_text(str(len(passes)))
        def End(self): pass
    monkeypatch.setattr(BaseModel, 'from_config', lambda *args, **kwargs: (Student(), {}))
    def qualify(config, checkpoint, suites, *, batch_size):
        name, path = next(iter(suites.items()))
        index = int(Path(checkpoint).read_text())
        if ET.parse(path).getroot().get('split') == 'test':
            exams.append(index)
            return {name: dict(qualified=False, checkpoint=str(checkpoint))}
        return {name: dict(total=8, passed=[1, 3, 3, 5, 4, 4][index-1])}
    monkeypatch.setattr(Assessment, 'qualify_suites', qualify)
    result = Teacher.school(base, tmp_path/'school', stages=['cognize'], epochs=2,
                            batch_size=8, count=8, patience=2, max_passes=9)
    row, = result['stages']
    assert passes == ['train'] * 6
    assert exams == [4]
    assert row['training_errors'] == [7, 5, 5, 3, 4, 4]
    assert row['stop_reason'] == 'plateau'
    assert row['selected_pass'] == 4
    assert (row['trials'], row['sentences']) == (48, 144)
    assert result['achieved_age'] == 0


def test_selected_later_pass_cannot_replace_certified_prefix(tmp_path, monkeypatch):
    from Models import BaseModel
    from Teacher import Teacher
    base = tmp_path/'base.xml'
    base.write_text('<model><architecture/><SymbolSpace><language/></SymbolSpace></model>')
    certifications = []
    class Student:
        def getOptimizer(self): return None
        def configure_stage(self, path): pass
        def runEpoch(self, **kwargs): pass
        def load_weights(self, *args, **kwargs): return True
        def save_weights(self, path): Path(path).write_text('checkpoint')
        def certify_school_age(self, path, age): certifications.append(age)
        def End(self): pass
    monkeypatch.setattr(BaseModel, 'from_config', lambda *args, **kwargs: (Student(), {}))
    monkeypatch.setattr(Assessment, 'qualify_suites', lambda cfg, ckpt, suites, **kw: {
        name: dict(qualified=True, checkpoint=str(ckpt)) for name in suites})
    for _ in range(2):
        report = Teacher.school(base, tmp_path/'school', stages=['s1_activate', 'recognise a form'],
                                epochs=1, count=8, probe_later=True)
        first, later = report['stages']
        assert later['qualified'] and later['retention'][0]['qualified']
        assert report['achieved_age'] == .54
        assert report['certified_checkpoint'] == first['checkpoint']
        assert certifications == [.54]


def test_suffix_foils_are_supervised_silence_in_packed_school(tmp_path):
    for path in Assessment.emit_stage_xml('recognise a form', tmp_path, count=48).values():
        data = Data()
        data.loadXML(path, targets=True)
        eps = read_conversations(path)
        assert len(eps) % 2 == 0
        for i in range(0, len(eps), 2):
            match, foil = eps[i:i+2]
            assert match[:-1] == foil[:-1]
            word = match[-2]['text']
            assert match[-1]['text'] == word
            assert foil[-1]['text'] == word + 'x'
            assert data.text_answers['train'][3*i:3*i+6] == [None, None, word, None, None, '']


def test_automatic_storage_still_requires_recall_and_exact_answers(tmp_path):
    stage = 's1_store_recall'
    menu = ' '.join(Assessment.stage_operators(stage))
    recipe = ET.ElementTree(ET.fromstring(
        f'<model><architecture/><SymbolSpace><language><rulesAvailable>{menu}</rulesAvailable></language></SymbolSpace></model>'))
    path = Assessment.emit_stage_xml(stage, tmp_path, count=4)['test']
    log = tmp_path/'rounds.csv'
    records = [dict(expected='orb', returned='orb', correct=True)]
    def check(op):
        DebugTrace.configure_round_csv(str(log))
        DebugTrace.buffer_round_rows([(0, 0, 0, op, 1, 0, -1, -1, -1, 1)])
        DebugTrace.close_round_csv()
        return Assessment._qualify_records(recipe, tmp_path/'ckpt', path, log, records)
    assert check('recall')['operator_check']['missing_exercised'] == ['store']
    ET.SubElement(recipe.find('architecture'), 'surpriseRememberThreshold').text = '0.0'
    assert check('recall')['qualified']
    assert not check('activate')['qualified']
    records[0].update(returned='dot', correct=False)
    assert not check('recall')['qualified']
