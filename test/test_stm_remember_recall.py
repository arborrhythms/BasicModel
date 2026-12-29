"""Compose-loop recall and sentence-local store budgets, including native scan."""
import torch
import pytest

import DebugTrace
from Memory import STMChunks as C


def test_remember_operator_retrieves_stored_idea_into_stm_and_logs_csv(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    from test_item14_tree_operators import supplied
    model = lesson(tmp_path, monkeypatch, 'look done act activate store recall',
                   {'attentionBudget': 8, 'debugRoundCsv': str(tmp_path/'rounds.csv')})
    try:
        trees = supplied(model, monkeypatch, ['store'])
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
        recall = C.remember
        def observed(state, bank, memory, gate, forget, recall_gate=None):
            result = recall(state, bank, memory, gate, forget, recall=recall_gate)
            transitions.append((tuple(t.clone() for t in state),
                (tuple(t.clone() for t in result[0]), *(t.clone() for t in result[1:4]))))
            return result
        # A fresh patch scope avoids wrapping the previous scripted chooser.
        monkeypatch.undo()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(C, 'remember', staticmethod(lambda state, bank, memory, gate, forget, recall=None: observed(state, bank, memory, gate, forget, recall)))
            patch.setattr(type(store), '_sync_slot_sq_norm', lambda *a: pytest.fail('recall renormalized LTM'))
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
        used = DebugTrace.operators_used(tmp_path/'rounds.csv')
        assert used['recall'] == 1
        assert used.get('remember', 0) == used.get('forget', 0) == 0
    finally:
        model.End()
        DebugTrace.close_round_csv()


@pytest.mark.parametrize('sensory_field', [False, True])
def test_remember_not_offered_when_ltm_empty(tmp_path, monkeypatch, sensory_field):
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
        assert control.TREE_OPERATORS[-3:] == ('remember', 'forget', 'recall')
        if sensory_field:
            assert control.TREE_OPERATORS[-4] == 'blink'
        assert control.DISABLED_TREE_OPERATORS == frozenset(('remember', 'forget'))
        assert control._operator_needs[control.rule_names.index('remember'), NEED_END]
        assert control.writes('remember') == control.writes('forget') == {STORE_STM, STORE_ACTIVATION}
        assert control.writes('store') == {STORE_STM}
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_store_respects_per_sentence_cap_across_rollover(tmp_path, monkeypatch):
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
        language_overrides={'rulesAvailable': 'look done apply store'})
    chooser = model._stm_reducer()
    choose = chooser.choose_look
    names = model.attention.control.TREE_OPERATORS
    def choose_remember(key, can_look, **options):
        push = pushing(chooser, options, can_look)
        base = push_action(chooser, options) + int(bool(chooser._push_menu_column.numel()))
        remember = options['tree_open'][:, names.index('store')]
        applying = options['tree_open'][:, names.index('apply')]
        action = torch.where(remember, base + names.index('store'),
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


def test_remember_uses_one_matmul_and_preserves_eviction_and_inactive_lanes():
    from torch.fx.experimental.proxy_tensor import make_fx
    tree = C.empty(2, 2, 4)
    for value in (torch.tensor([[1., 0, 0, 0]]).expand(2, -1),
                  torch.tensor([[0., 1, 0, 0]]).expand(2, -1)):
        tree, slot = C.deposit(tree, value, torch.ones(2, dtype=torch.bool))
        tree = C.activate(tree, slot, torch.ones(2, dtype=torch.bool))
    points = torch.tensor([[0., 2, 0, 0], [-1., 0, 0, 0]])
    bank = (points.square().sum(-1), points,
            torch.tensor([3, -1]), torch.full((2,), -1), torch.tensor([[1., 0], [1., 0]]), torch.empty(0), 2, torch.ones(2, dtype=torch.bool))
    gate = torch.tensor([True, False])
    memory = (torch.ones(2, 2), torch.ones(2, 2, dtype=torch.bool))
    from HostReads import accelerator_rules
    with accelerator_rules():
        graph = make_fx(lambda t, b, m, r, f, c: C.remember(t, b, m, r, f, c))(
            tree, bank, memory, gate, torch.zeros_like(gate), torch.zeros_like(gate))
    assert sum(node.target == torch.ops.aten.mm.default for node in graph.graph.nodes) == 1
    result, hit, rows, truth, _ = graph(tree, bank, memory, gate, torch.zeros_like(gate), torch.zeros_like(gate))
    assert hit.tolist() == [True, False]
    assert rows[0] == 3
    assert C.parse_read(result[C.RECENCY], C.most_active_root(result))[0] == 1.
    torch.testing.assert_close(C.parse_read(result[C.BUFFER], C.most_active_root(result))[0], points[0])
    assert result[C.DEPTH].tolist() == [2, 2]
    for old, new in zip(tree, result):
        torch.testing.assert_close(old[1], new[1])


def test_remember_executes_in_native_reference_scan(tmp_path, monkeypatch):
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


def test_ltm_squared_norms_survives_checkpoint_and_residency(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch, 'look done remember')
    try:
        store = model.symbolSpace.ltm_store
        point = torch.arange(1, store.nDim + 1, device=store.slots.device, dtype=store.slots.dtype)
        store.append_idea(point, trust=1., order=0)
        expected = store.slots[:1].float().square().sum(-1)
        checkpoint = {name: value.clone() for name, value in store.state_dict().items()}
        store._slot_sq_norm.zero_()
        store.load_state_dict(checkpoint)
        torch.testing.assert_close(store._slot_sq_norm[:1], expected)
        with model._concept_owner().mtm.resident_ideas(model):
            resident = model.symbolSpace.ltm_store
            assert resident is not store
            torch.testing.assert_close(resident._slot_sq_norm[:1], expected)
            resident.append_idea(-point, trust=1., order=0)
        torch.testing.assert_close(store._slot_sq_norm[:2], expected.repeat(2))
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_unnormalized_score_uses_sq_norm_and_preserves_magnitude():
    from Memory import memory_scores
    from torch.fx.experimental.proxy_tensor import make_fx
    points = torch.tensor([[.3, 0], [.6, 0], [.3, .3]])
    q = points[:1].clone()
    norms = points.square().sum(-1)
    graph = make_fx(memory_scores)(q, points, norms)
    ops = [str(node.target) for node in graph.graph.nodes if node.op == 'call_function']
    assert ops.count('aten.mm.default') == 1
    assert not any('norm' in op or 'div' in op for op in ops)
    scores = graph(q, points, norms)
    torch.testing.assert_close(scores, torch.tensor([[.09, 0., 0.]]), atol=1e-6, rtol=0)
    assert scores.argmax() == 0


def test_order_boundaries_bucketize_monotone_codes():
    from Memory import order_boundaries, infer_order
    codes = torch.tensor([[1.], [2.], [3.]])
    cue = torch.tensor([[1.8]])
    assert infer_order(cue, order_boundaries(codes, (1, 1, 1))).tolist() == [1]
    codes[1:] += 1
    shifted = order_boundaries(codes, (1, 1, 1))
    assert infer_order(cue, shifted).tolist() == [0]
    assert infer_order(codes, shifted).tolist() == [0, 1, 2]


def working_bank(points, capacity, parents=None):
    n = len(points)
    return (points.square().sum(-1), points, torch.arange(n),
            torch.full((n,), -1) if parents is None else parents,
            torch.tensor([[1., 0.]]).repeat(n, 1), torch.empty(0), capacity, torch.ones(n, dtype=torch.bool))


def test_remember_returns_containing_relation_r():
    from Memory import LongTermMemory, prime_memory
    store = LongTermMemory(32, 8)
    for point in torch.eye(32)[:3]:
        store.append_idea(point, trust=1., order=0)
    for i in range(2):
        store.parts.add(store.occurrence_reference(i), store.occurrence_reference(2),
                        truth_plus=1., position=i)
    assert store.parent_r[:3].tolist() == [2, 2, -1]
    bank = working_bank(store.slots[:3], 3, store.refresh_parents())
    memory = torch.ones(2, 3), torch.ones(2, 3, dtype=torch.bool)
    _, best, hit = prime_memory(store.slots[:2], bank, memory,
                                torch.tensor([True, True]), torch.tensor([False, False]))
    assert hit.all() and best.tolist() == [2, 2]


def test_remember_queries_mtm_first_then_pulls_nonresident_ltm():
    points = torch.eye(3)
    bank = working_bank(points, 2)
    memory = torch.tensor([[1., .5, 10.]]), torch.tensor([[True, True, False]])
    yes, no = torch.tensor([True]), torch.tensor([False])
    # recall() content-matches only non-resident LTM rows without modifying weight.
    state, _ = C.deposit(C.empty(1, 3, 3), points[0:1], yes)
    state, hit, row, _, memory = C.remember(state, bank, memory, no, no, recall=yes)
    assert hit.all() and row.tolist() == [2]
    assert memory[1].tolist() == [[True, False, True]]
    torch.testing.assert_close(memory[0], torch.tensor([[1., .5, 10.]]))
    assert C.parse_read(state[C.RECENCY], C.most_active_root(state)).eq(1.).all()
    # Second recall skips already-resident MTM rows (0 and 2), evicts lowest-weight row 0 (1.0 < 10.0), and pulls row 1.
    state, hit, row, _, memory = C.remember(state, bank, memory, no, no, recall=yes)
    assert hit.all() and row.tolist() == [1]
    assert memory[1].tolist() == [[False, True, True]]
    torch.testing.assert_close(memory[0], torch.tensor([[1., .5, 10.]]))


def test_remember_triangulation_and_forget_dual():
    from Memory import prime_memory
    points = torch.tensor([[1., 0.], [0., 1.], [.5, .5]])
    bank = working_bank(points, 3)
    memory = torch.ones(1, 3), torch.ones(1, 3, dtype=torch.bool)
    yes, no = torch.tensor([True]), torch.tensor([False])
    for cue in points[:2]:
        memory, best, hit = prime_memory(cue[None], bank, memory, yes, no)
    assert hit.all() and memory[0][0, 2] > memory[0][0, 0] and memory[0][0, 2] > memory[0][0, 1]
    before = memory[0].clone()
    memory, _, hit = prime_memory(points[2:], bank, memory, no, yes)
    assert not hit.any() and memory[1].all() and memory[0][0, 2] < before[0, 2]
    memory, best, hit = prime_memory(points[2:], bank, memory, yes, no)
    assert hit.all() and best.tolist()[0] in (0, 1)


def test_ltm_eviction_prefers_low_weight_entries():
    from Memory import LongTermMemory
    from Forgetting import forget, ForgettingConfig
    store = LongTermMemory(32, 3)
    for point in torch.eye(32)[:3]:
        store.append_idea(point, trust=.5, order=0)
    store.activity.fill_(.5)
    store.weight.copy_(torch.tensor([3., 1., .1]))
    forget(store, ForgettingConfig(high_water=1., low_water=.7))
    assert len(store) == 2
    torch.testing.assert_close(store.slots[:2], torch.eye(32)[:2])
    torch.testing.assert_close(store.weight[:2], torch.tensor([3., 1.]))


def test_recall_bank_uses_static_bucket_capacity_across_ltm_growth():
    from Memory import LongTermMemory, prime_memory
    from MemoryCache import stage_recall
    ltm = LongTermMemory(44, 512)
    signature = None
    yes = torch.ones(48, dtype=torch.bool)
    for n in (0, 1, 2, 5, 33):
        while len(ltm) < n:
            ltm.append_idea(torch.eye(44)[len(ltm)], trust=1., order=0)
        names, bank, state = stage_recall(ltm, ltm, None, None, 48)
        shapes = [(x.shape, x.dtype, x.stride()) for x in (*bank, *state)]
        if signature is None:
            signature = shapes
        assert shapes == signature
        assert len(names) == n and bank[-1].tolist() == [True] * n + [False] * (512 - n)
        assert (bank[3][n:] == -1).all()
        # Padded zero points would outrank every live row for a zero cue.
        cue = torch.zeros(48, 44)
        if n:
            cue[0, n-1] = 1.
            compact = (*[x[:n] for x in bank[:5]], *bank[5:7], bank[-1][:n])
            reference = tuple(x[:, :n] for x in state)
        for read in (yes, ~yes, yes):
            state, best, hit = prime_memory(cue, bank, state, read, ~read)
            assert not state[0][:, n:].any() and not state[1][:, n:].any()
            if n:
                reference, expected, live = prime_memory(cue, compact, reference, read, ~read)
                torch.testing.assert_close(best, expected)
                torch.testing.assert_close(hit, live)
                for full, small in zip(state, reference):
                    torch.testing.assert_close(full[:, :n], small)
            else:
                assert not hit.any()


def test_store_remember_multi_brick_growth_with_priming_commit(tmp_path, monkeypatch):
    from MemoryCache import stage_recall, settle_recall
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=48, ltm_capacity=512,
        language_overrides={'rulesAvailable': 'look done store recall remember forget'})
    owner, durable = model._concept_owner(), model.ltm
    yes = torch.ones(48, dtype=torch.bool)
    try:
        for start, end in ((0, 1), (1, 35), (35, 37)):
            with owner.mtm.resident_ideas(model):
                working = model.symbolSpace.ltm_store
                names, bank, state = stage_recall(durable, working, owner, None, 48)
                assert len(names) == start
                initial = state[1][0]
                if start:
                    cue = 32 if start > 32 else 0
                    tree, _ = C.deposit(C.empty(48, 3, durable.nDim),
                                        durable.slots[cue].expand(48, -1), yes)
                    tree, hit, _, _, state = C.remember(tree, bank, state, ~yes, ~yes, recall=yes)
                    assert hit.all()
                    torch.testing.assert_close(C.parse_read(tree[C.BUFFER], C.most_active_root(tree)),
                                               durable.slots[cue].expand(48, -1))
                    _, _, _, _, state = C.remember(tree, bank, state, ~yes, yes)
                for row in range(start, end):
                    point = torch.zeros(durable.nDim)
                    point[row] = 1.
                    working.append_idea(point, trust=1., order=0)
                settle_recall(durable, owner.mtm.idea_cache, names, initial, state)
                if start:
                    held, weights, pulled = owner.mtm.idea_cache.priming[-1]
                    assert len(held) == len(weights) == len(pulled) == start
            assert len(durable) == end
            assert durable.weight[start:end].eq(1.).all()
            if start:
                assert durable.weight[cue] == 0
            assert durable._slot_sq_norm[:end].eq(1.).all()
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_rollback_to_one_resident_invalidates_seat_32():
    from Memory import LongTermMemory
    from MemoryCache import stage_recall
    durable, working = (LongTermMemory(44, 512) for _ in range(2))
    for point in torch.eye(44)[:33]:
        for store in (durable, working):
            store.append_idea(point, trust=1., order=0)
    name = durable.row_name(32)
    assert working._occupied_names()[3][name] == 32
    # A count-only rollback leaves the backing column and its version intact.
    working._write_count(1)
    assert name not in working._occupied_names()[3]
    _, bank, (_, resident) = stage_recall(durable, working, None, None, 48)
    assert resident[:, 0].all() and not resident[:, 1:].any()
    assert bank[6] == 1


def test_sigma_fixed_route_overlapping_candidate_slot_32():
    from SigmaPi4 import SparseSigma4
    from SparseGraph import Sigma
    layer = SparseSigma4(64, 32, 2, n_candidates=32)
    layer.normalized = False
    layer.negation.scale = 0.
    layer.enable_four_route(init_existing=False)
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    edge = layer.add_read(31, 2)
    with torch.no_grad():
        layer.four_routes[edge].copy_(torch.eye(2))
    bank = Sigma(layer)
    assert bank.op.rows[[0, 32]].tolist() == [31, 31]
    assert bank.slot[31] == 0
    assert float(bank.op.weight[0, 2]) == pytest.approx(1.0, abs=1e-5)
    assert bank.slot[30] == 31


@pytest.mark.parametrize('alpha,expect_finite', [(0.0, False), (0.5, True)])
def test_soft_open_operators_stay_legal_with_scaled_reward(tmp_path, monkeypatch, alpha, expect_finite):
    from types import SimpleNamespace
    from Proprioception import operator_slots
    from SentenceAttends import Attends
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch, 'look done act activate',
                   {'attentionBudget': 4, 'softOpenOperators': alpha})
    try:
        control = model.attention.control
        assert control.soft_open_alpha == alpha
        chooser = model._stm_reducer()
        names = control.TREE_OPERATORS
        store_idx = names.index('store')
        act_idx = names.index('activate')
        rem_idx = names.index('remember')
        fgt_idx = names.index('forget')
        width = max(int(chooser._look_menu_columns.max().item()),
                    int(chooser._tree_menu_columns.max().item())) + 1
        menu = torch.zeros(1, width)
        tree_open = torch.zeros(1, len(names), dtype=torch.bool)
        chooser.train()
        out = chooser.choose_look(
            menu, torch.tensor([False]), tree_open=tree_open,
            learned_legality=True, open_rows=torch.tensor([True]))
        tree_offset = out['logits'].shape[-1] - len(names)
        assert bool(torch.isfinite(out['logits'][0, tree_offset + store_idx])) is expect_finite
        # remember and forget remain disabled even during training with softOpenOperators.
        assert not bool(torch.isfinite(out['logits'][0, tree_offset + rem_idx]))
        assert not bool(torch.isfinite(out['logits'][0, tree_offset + fgt_idx]))
        # At eval time, soft-open never exposes staged operators.
        chooser.eval()
        out_eval = chooser.choose_look(
            menu, torch.tensor([False]), tree_open=tree_open,
            learned_legality=True, open_rows=torch.tensor([True]))
        assert not bool(torch.isfinite(out_eval['logits'][0, tree_offset + store_idx]))
        if alpha == 0.5:
            first_tree, _ = operator_slots(model, chooser)
            attends = object.__new__(Attends)
            attends.model = model
            attends.walk = SimpleNamespace(chooser=chooser)
            actions = torch.tensor([[first_tree + store_idx, first_tree + store_idx, first_tree + act_idx]])
            values = torch.tensor([[-1.0, 1.0, -1.0]])
            scaled = attends._soft_open_scale(actions, values)
            torch.testing.assert_close(scaled, torch.tensor([[-0.5, 1.0, -1.0]]))
    finally:
        model.End()
        DebugTrace.close_round_csv()


def test_store_and_recall_are_credit_linked_via_birth_settlement(tmp_path, monkeypatch):
    from MemoryCache import stage_recall, settle_recall
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, ltm_capacity=64,
        language_overrides={'rulesAvailable': 'look done store recall'})
    try:
        optimizer = model.getOptimizer()
        critic = model.attention.network.critic
        store_idx = critic.names.index('store')
        durable = model.ltm
        owner = model._concept_owner()
        assert hasattr(durable, 'ltm_settled')
        point = torch.zeros(durable.nDim)
        point[0] = 1.0
        witness = torch.ones(1, critic.inputs)
        clause = dict(held=torch.ones(1, dtype=torch.bool), root=0, nodes=point[None],
                      children=torch.full((1, 2), -1), orders=torch.zeros(1, dtype=torch.long),
                      truth=torch.tensor([[1.0, 0.0]]))
        with owner.mtm.resident_ideas(model):
            working = model.symbolSpace.ltm_store
            working.write_wff([clause], trust=1.0, owner=owner, witnesses=witness)
        assert len(durable) == 1
        assert not bool(durable.ltm_settled[0])
        before_bias = critic.bias[store_idx].detach().clone()
        before_pi = critic.cost_pi[store_idx].detach().clone()
        before_sigma = critic.cost_sigma[store_idx].detach().clone()
        yes = torch.ones(1, dtype=torch.bool)
        no = torch.zeros(1, dtype=torch.bool)
        with owner.mtm.resident_ideas(model):
            working = model.symbolSpace.ltm_store
            names, bank, state = stage_recall(durable, working, owner, None, 1)
            initial = state[1][0]
            tree, _ = C.deposit(C.empty(1, 2, durable.nDim), point[None], yes)
            _, hit, _, _, state = C.remember(tree, bank, state, no, no, recall=yes)
            assert hit.all()
            settle_recall(durable, owner.mtm.idea_cache, names, initial, state)
        assert bool(durable.ltm_settled[0])
        changed = (not torch.equal(critic.bias[store_idx], before_bias)
                   or not torch.equal(critic.cost_pi[store_idx], before_pi)
                   or not torch.equal(critic.cost_sigma[store_idx], before_sigma))
        assert changed
    finally:
        model.End()
        DebugTrace.close_round_csv()
