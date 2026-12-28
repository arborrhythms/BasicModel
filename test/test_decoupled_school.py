"""XML school contracts: public stimuli, bounded naps and native ring admission."""
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
import torch

import Assessment
import DebugTrace
from data import Data, read_conversations


@pytest.mark.parametrize('stage', ['one word', 'collections', 'addition', 'stem-1'])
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
    paths = Assessment.emit_stage_xml('one word', tmp_path)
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
    def qualify(config, checkpoint, test):
        assert Path(checkpoint).read_text() == 'checkpoint'
        events.append('qualify')
        return dict(qualified=False, checkpoint=str(checkpoint), score=0., operators={})
    monkeypatch.setattr(Assessment, 'qualify_checkpoint', qualify)
    report = Teacher.school(config, tmp_path/'school', student_type='tiny',
                            stages=['one word'], epochs=1, batch_size=3)
    assert events == ['train', 'save', 'end', 'qualify']
    directory = tmp_path/'school/tiny'
    assert json.loads((directory/'report.json').read_text()) == report
    assert (directory/'stages/one-word/test.xml').is_file()


@pytest.mark.parametrize("scene", [False, True, "image-only"])
def test_supervised_run_epoch_uses_sentence_replay_on_scan_cpu(tmp_path, monkeypatch, scene):
    from test_compiled_word_chunk import _tiny_canonical_model
    from MLXTraining import ReferenceScan
    import NativeScan
    data = xml_dataset(tmp_path/'train.xml', [('c', 'a'), ('d', 'b')])
    tree = ET.parse(tmp_path/'train.xml')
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
    try:
        assert model.retain_brick_ltm
        model.runEpoch(optimizer=model.getOptimizer(), batchSize=3, max_batches=2)
        assert runtimes and runtimes[0].last_call['reference']
        assert model._last_stream_completed == ([0, 1, 1] if scene else [0, 2, 2])
        assert set(resolved) == {1, 3}
        assert model._last_answer_mask.tolist() == [False, True, True]
        assert model._nap_row_end == len(model.symbolSpace.ltm_store)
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
                            stages=['one word'], epochs=1, batch_size=2, count=1)
    assert len(report['stages']) == 1
    receipt = report['stages'][0]
    assert receipt['total'] == 1 and receipt['operators']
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
