"""Compose-loop recall and sentence-local remember budgets, including native scan."""
import torch
import pytest

import DebugTrace
from Memory import STMChunks as C


def test_recall_operator_retrieves_remembered_idea_into_stm_and_logs_csv(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    from test_item14_tree_operators import supplied
    model = lesson(tmp_path, monkeypatch, 'look done act activate remember recall',
                   {'attentionBudget': 8, 'debugRoundCsv': str(tmp_path/'rounds.csv')})
    try:
        trees = supplied(model, monkeypatch, ['remember'])
        with torch.no_grad():
            read(model, 'alpha')
        remembered = C.parse_read(trees[-1][C.BUFFER], C.root(trees[-1]).clamp_min(0)).clone()
        store = model.symbolSpace.ltm_store
        assert len(store) > 0
        matching = torch.isclose(store.slots[:len(store)], remembered).all(-1)
        assert matching.any()
        store.compact_rows([int(matching.long().argmax())])
        model.dispatch_per_row_reset([True])
        transitions = []
        recall = C.recall
        def observed(state, bank, gate):
            result = recall(state, bank, gate)
            transitions.append((tuple(t.clone() for t in state),
                (tuple(t.clone() for t in result[0]), *(t.clone() for t in result[1:]))))
            return result
        # A fresh patch scope avoids wrapping the previous scripted chooser.
        monkeypatch.undo()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(C, 'recall', staticmethod(observed))
            patch.setattr(type(store), '_sync_unit_slots', lambda *a: pytest.fail('recall renormalized LTM'))
            supplied(model, patch, ['recall'])
            with torch.no_grad():
                read(model, 'alpha')
        hits = [(before, result) for before, result in transitions if result[1].any()]
        assert len(hits) == 1
        before, (after, hit, row, truth) = hits[0]
        slot = C.most_active_root(after)
        torch.testing.assert_close(C.parse_read(after[C.BUFFER], slot), remembered)
        assert C.parse_read(after[C.RECENCY], slot).eq(1.).all()
        old = C.held(before)
        torch.testing.assert_close(after[C.RECENCY][old], (before[C.RECENCY][old]-.125).clamp_min(0))
        DebugTrace.flush_round_csv()
        assert DebugTrace.operators_used(tmp_path/'rounds.csv')['recall'] == 1
    finally:
        model.End()
        DebugTrace.close_round_csv()


@pytest.mark.parametrize('sensory_field', [False, True])
def test_recall_not_offered_when_ltm_empty(tmp_path, monkeypatch, sensory_field):
    from test_item18_expect import lesson, read
    from Attention import ComposeRounds
    model = lesson(tmp_path, monkeypatch, 'look done act recall',
                   {'attentionBudget': 3, 'sensoryField': sensory_field,
                    'debugRoundCsv': str(tmp_path/'rounds.csv')})
    offered = []
    choose = ComposeRounds.choose
    def observe(self, chooser, key, can_look, **options):
        if options.get('tree_open') is not None:
            offered.append(options['tree_open'][:, model.attention.control.TREE_OPERATORS.index('recall')].clone())
        return choose(self, chooser, key, can_look, **options)
    monkeypatch.setattr(ComposeRounds, 'choose', observe)
    try:
        assert len(model.symbolSpace.ltm_store) == 0
        with torch.no_grad():
            read(model, 'alpha')
        assert offered and not torch.cat(offered).any()
        from Language import NEED_END, STORE_STM, STORE_ACTIVATION
        control = model.attention.control
        assert control.rule_names.count('recall') == 1
        assert control.TREE_OPERATORS[-1] == 'recall'
        if sensory_field:
            assert control.TREE_OPERATORS[-2] == 'blink'
        assert control._operator_needs[control.rule_names.index('recall'), NEED_END]
        assert control.writes('recall') == {STORE_STM, STORE_ACTIVATION}
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_remember_respects_per_sentence_cap_across_rollover(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_decoupled_school import xml_dataset
    from MLXTraining import ReferenceScan
    from SentenceAttends import Attends, REM_VALID, REM_ROUND
    from reading_fixtures import push_action, pushing
    import NativeScan
    data = xml_dataset(tmp_path/'train.xml', [('a b c', 'd e f')])
    from xml.etree import ElementTree as ET
    xml = ET.parse(tmp_path/'train.xml')
    first = xml.find('conversation/turn')
    first.remove(first.find('target'))
    xml.write(tmp_path/'train.xml')
    data.loadXML(tmp_path/'train.xml')
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, data=data,
        architecture_overrides={'attentionBudget': 32, 'memoriesPerSentence': 1,
                                'debugRoundCsv': str(tmp_path/'rounds.csv')},
        training_overrides={'sentencesPerBrick': 2, 'retainBrickLtm': True},
        language_overrides={'rulesAvailable': 'look done apply remember'})
    chooser = model._stm_reducer()
    choose = chooser.choose_look
    names = model.attention.control.TREE_OPERATORS
    def choose_remember(key, can_look, **options):
        push = pushing(chooser, options, can_look)
        base = push_action(chooser, options) + int(bool(chooser._push_menu_column.numel()))
        remember = options['tree_open'][:, names.index('remember')]
        applying = options['tree_open'][:, names.index('apply')]
        action = torch.where(remember, base + names.index('remember'),
                 torch.where(applying, base + names.index('apply'),
                 torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))))
        return choose(key, can_look, **dict(options, replay_action=action))
    monkeypatch.setattr(chooser, 'choose_look', choose_remember)
    records = []
    operators = Attends.operators
    def observe(self):
        result = operators(self)
        records.append((self._remember_records, self._stream_seg_hist))
        return result
    monkeypatch.setattr(Attends, 'operators', observe)
    runtimes = []
    def runtime():
        value = ReferenceScan()
        runtimes.append(value)
        return value
    monkeypatch.setattr(NativeScan, 'NativeRuntime', runtime)
    monkeypatch.setenv('MODEL_COMPILE', 'mlx-native')
    try:
        model.runEpoch(optimizer=model.getOptimizer(), batchSize=1, max_batches=1)
        assert runtimes and runtimes[0].last_call['reference']
        assert model._last_stream_completed == [2]
        record, segments = records[-1]
        valid, rounds = record[REM_VALID][0], record[REM_ROUND][0]
        assert valid.sum() == 2
        assert segments[rounds[valid], 0].tolist() == [0, 1]
        assert len(record) == REM_VALID + 6  # exported record has no private counter
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_recall_uses_one_matmul_and_preserves_eviction_and_inactive_lanes():
    from torch.fx.experimental.proxy_tensor import make_fx
    tree = C.empty(2, 2, 4)
    for value in (torch.tensor([[1., 0, 0, 0]]).expand(2, -1),
                  torch.tensor([[0., 1, 0, 0]]).expand(2, -1)):
        tree, slot = C.deposit(tree, value, torch.ones(2, dtype=torch.bool))
        tree = C.activate(tree, slot, torch.ones(2, dtype=torch.bool))
    points = torch.tensor([[0., 2, 0, 0], [-1., 0, 0, 0]])
    bank = (torch.nn.functional.normalize(points, dim=-1), points,
            torch.tensor([3, -1]), torch.zeros(2, dtype=torch.long), torch.tensor([[1., 0], [1., 0]]))
    gate = torch.tensor([True, False])
    from HostReads import accelerator_rules
    with accelerator_rules():
        graph = make_fx(C.recall)(tree, bank, gate)
    assert sum(node.target == torch.ops.aten.mm.default for node in graph.graph.nodes) == 1
    result, hit, rows, truth = graph(tree, bank, gate)
    assert hit.tolist() == [True, False]
    assert rows[0] == 3
    assert C.parse_read(result[C.RECENCY], C.most_active_root(result))[0] == 1.
    torch.testing.assert_close(C.parse_read(result[C.BUFFER], C.most_active_root(result))[0], points[0])
    assert result[C.DEPTH].tolist() == [2, 2]
    for old, new in zip(tree, result):
        torch.testing.assert_close(old[1], new[1])


def test_recall_executes_in_native_reference_scan(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_decoupled_school import xml_dataset
    from MLXTraining import ReferenceScan
    from reading_fixtures import push_action, pushing
    import NativeScan
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1,
        data=xml_dataset(tmp_path/'train.xml', [('alpha',)]), ltm_capacity=64,
        architecture_overrides={'attentionBudget': 5, 'debugRoundCsv': str(tmp_path/'rounds.csv')},
        language_overrides={'rulesAvailable': 'look done recall'})
    store = model.symbolSpace.ltm_store
    point = torch.arange(1, store.nDim + 1, device=store.slots.device, dtype=store.slots.dtype)
    for point in (point, -point):
        store.append_idea(point, trust=1., order=0)
    chooser = model._stm_reducer()
    choose = chooser.choose_look
    names = model.attention.control.TREE_OPERATORS
    def choose_recall(key, can_look, **options):
        push = pushing(chooser, options, can_look)
        base = push_action(chooser, options) + int(bool(chooser._push_menu_column.numel()))
        recall = options['tree_open'][:, names.index('recall')]
        action = torch.where(recall, base + names.index('recall'),
                 torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1)))
        return choose(key, can_look, **dict(options, replay_action=action))
    monkeypatch.setattr(chooser, 'choose_look', choose_recall)
    runtimes = []
    def runtime():
        result = ReferenceScan()
        runtimes.append(result)
        return result
    monkeypatch.setattr(NativeScan, 'NativeRuntime', runtime)
    monkeypatch.setenv('MODEL_COMPILE', 'mlx-native')
    try:
        model.runEpoch(optimizer=model.getOptimizer(), batchSize=1, max_batches=1)
        assert runtimes and runtimes[0].last_call['reference']
        DebugTrace.flush_round_csv()
        assert DebugTrace.operators_used(tmp_path/'rounds.csv')['recall'] > 0
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_ltm_unit_bank_survives_checkpoint_and_residency(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch, 'look done recall')
    try:
        store = model.symbolSpace.ltm_store
        point = torch.arange(1, store.nDim + 1, device=store.slots.device, dtype=store.slots.dtype)
        store.append_idea(point, trust=1., order=0)
        expected = torch.nn.functional.normalize(store.slots[:1].clone(), dim=-1)
        checkpoint = {name: value.clone() for name, value in store.state_dict().items()}
        store._unit_slots.zero_()
        store.load_state_dict(checkpoint)
        torch.testing.assert_close(store._unit_slots[:1], expected)
        with model._concept_owner().mtm.resident_ideas(model):
            resident = model.symbolSpace.ltm_store
            assert resident is not store
            torch.testing.assert_close(resident._unit_slots[:1], expected)
            resident.append_idea(-point, trust=1., order=0)
        torch.testing.assert_close(store._unit_slots[:2], torch.cat((expected, -expected)))
    finally:
        model.End()
        DebugTrace.close_round_csv()
