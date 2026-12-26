"""Contiguous corpus slots and the registered compose policies."""
import pytest
import torch

from data import SentenceStreamDataset


@pytest.mark.parametrize('count', [1, 2, 4, 8])
def test_contiguous_slots(count):
    texts = [f'row {i}' if i % 8 else ' ' for i in range(32)]
    ds = SentenceStreamDataset(texts, 4)
    expected = [[x for x in texts[i:i+8] if x.strip()] for i in range(0, 32, 8)]
    result = [[] for _ in expected]
    while not ds.all_done():
        ticks = ds.sentence_brick(count, max_words=2, word_counter=lambda s: len(s.split()))
        assert 1 <= len(ticks) <= count
        for rows, _, ends, sources in ticks:
            assert len(rows) == len(ends) == len(sources) == 4
            for lane, (text, source) in enumerate(zip(rows, sources, strict=True)):
                if text:
                    assert text == texts[source[0]]
                    result[lane].append(text)
                else:
                    assert source == []
    assert result == expected


def test_cursor_refuses_clipping():
    ds = SentenceStreamDataset(['a', 'b c'], 1)
    with pytest.raises(ValueError):
        ds.sentence_brick(2, max_words=1, word_counter=lambda s: len(s.split()))


def test_stage_boundary_pads_then_resumes():
    from Corpus import CurriculumStreamDataset
    ds = CurriculumStreamDataset(['a', 'b', 'c', 'd'], 2, stages=[0, 0, 1, 1],
                                 document_ids=list(range(4)))
    ticks0 = ds.sentence_brick(2, max_bytes=2)
    assert len(ticks0) == 1 and ticks0[0][0] == ['a', 'b']
    checkpoint = ds.cursor_state()
    ticks1 = ds.sentence_brick(2, max_bytes=2)
    assert len(ticks1) == 1 and ticks1[0][0] == ['c', 'd']
    ds.restore_cursor(checkpoint)
    ticks2 = ds.sentence_brick(2, max_bytes=2)
    assert len(ticks2) == 1 and ticks2[0][0] == ['c', 'd']


def test_blind_stroke_does_not_disable_later_enqueue_credit():
    from SentenceCredit import reading_pressure
    # Simultaneous look and act, then a push, then a read-aware stroke.
    heads = torch.zeros(1, 3, 3, 8, requires_grad=True)
    unread = torch.tensor([[True, True, False]])
    pending = torch.tensor([[False, True, False]])
    loss = reading_pressure(heads, unread, pending, torch.ones_like(unread), 3, 4)
    grad, = torch.autograd.grad(loss.sum(), heads)
    assert grad[0, 0, 0, 0] < 0
    assert grad[0, 0, 1, -1] < 0 and grad[0, 0, 1, 3] > 0
    assert grad[0, 1, 1, 3] < 0
    assert grad[0, :2, 2, 4].gt(0).all()
    assert grad[0, :2, 2, -1].lt(0).all()
    assert not grad[0, 2].any()


@pytest.mark.parametrize('count', [2, 4])
def test_ragged_segment_credit_cannot_reach_other_slots(count):
    from SentenceCredit import reading_pressure
    scores = torch.randn(4, count, 8, 3, 8, requires_grad=True)
    stop = torch.arange(4 * count) % 8 + 1
    time = torch.arange(8)
    live = time < stop[:, None]
    loss = reading_pressure(scores.flatten(0, 1), live, live & (time > 0), live, 3, 4)
    grad, = torch.autograd.grad(loss[0], scores, retain_graph=True)
    assert not grad.flatten(0, 1)[1:].any()
    assert not grad[0, 0, 1:].any()
    total, = torch.autograd.grad(loss.sum(), scores)
    assert not total.flatten(0, 1)[~live].any()
    assert total[0, 1, 1, 1, 3] < 0


def test_one_slot_preserves_forward_and_gradients():
    from test_item11_joint_candidates import student
    ds = SentenceStreamDataset(['a'], 1)
    rng = torch.get_rng_state()

    def read(batch):
        # Replay the same random tie draws, without pinning initialization.
        torch.set_rng_state(rng)
        model = student()
        try:
            model.train()
            # What the read teaches is what it proposes to the local session
            # (4011121613), gathered and not yet committed.
            session = model.getOptimizer()
            session.clear()
            with torch.no_grad():
                out = model.understand(model.inputSpace.prepInput(batch[0]))
            loss = out.input_reconstruction.sentence_costs
            names = {p: name for name, p in model.named_parameters()}
            grads = {names[p]: {objective: change.detach().clone() for objective, change in group.items()}
                     for p, group in session.changes.items()}
            return loss.detach(), grads
        finally:
            model.End()

    original = ds.next_tick(max_bytes=4)
    ds.reset_cursor()
    packed = ds.sentence_brick(1, max_bytes=4)
    assert len(packed) == 1 and packed[0][:3] == original
    first, grads = read(original)
    second, actual = read(packed[0][:3])
    assert grads and torch.equal(first, second)
    assert any(change.ne(0).any() for group in grads.values() for change in group.values())
    torch.testing.assert_close(actual, grads, atol=0, rtol=0)


def test_dependent_documents_keep_full_occupancy_across_ticks():
    ds = SentenceStreamDataset(list('abcdefgh'), 2, document_ids=[0, 0, 1, 2, 3, 4, 5, 6])
    ticks = ds.sentence_brick(4, max_bytes=1)
    assert [t[0] for t in ticks] == [['a', 'e'], ['b', 'f'], ['c', 'g'], ['d', 'h']]
    assert [t[2] for t in ticks] == [[False, True], [True, True], [True, True], [True, True]]
    assert ds.all_done()
    ds = SentenceStreamDataset(list('abcd'), 1, document_ids=[0, 1, 1, 2])
    ticks = ds.sentence_brick(4, max_bytes=1)
    assert [t[0] for t in ticks] == [['a'], ['b'], ['c'], ['d']]
    assert [t[2] for t in ticks] == [[True], [False], [True], [True]]


def test_pipelined_silent_timeout_charges_motor_idle():
    from types import SimpleNamespace as NS
    import Output
    from SentenceAttends import Attends
    from Understanding import MotorCortex

    # Row 0: silent done at round 1.
    # Row 1: unread timeout with forced done at round 2 (motor_logits finite count == 1 on round 2) -> charges round 1 (last_eligible).
    # Row 2: post-read silence on motor_idle at rounds 1 and 2 -> charges both post-read motor_idle rounds.
    actions = torch.tensor([[[0, 6, 6], [6, 6, 1], [-1, -1, -1]],
                            [[0, 6, 6], [6, 2, 6], [6, 6, 1]],
                            [[0, 6, 6], [6, 2, 6], [6, 6, 6]]])
    logits = torch.zeros(3, 3, 3, 7)
    logits[1, 2, 2, :] = -torch.inf
    logits[1, 2, 2, 1] = 0.
    proposal = torch.ones(3, 3, 3)
    failed = torch.zeros(3, 3, 3, dtype=torch.bool)
    round_actions = torch.tensor([[0, 1, -1], [0, 2, 1], [0, 2, 6]])
    columns = dict(action=round_actions, failed=torch.zeros_like(round_actions, dtype=torch.bool),
                   proposal=torch.ones_like(round_actions))
    pushed = torch.tensor([[False, False], [False, False], [False, True]])
    data = NS(what=lambda q: NS(available=True, what=q))
    language = NS(not_trying_cost=8., TREE_OPERATORS=('act',))
    model = NS(attention=NS(control=language), inputSpace=NS(data=data),
               _sentence_answer_questions=('a', 'b', 'c'),
               _output_target_cost=lambda *_: torch.full((3,), 2.5))
    chooser = NS(fragment_kinds=(), _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    stages = NS(actions=actions.transpose(0, 1), logits=logits.transpose(0, 1),
                proposal=proposal.transpose(0, 1), failed=failed.transpose(0, 1))
    path = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
              decision_column=lambda key: pushed,
              _walk_state=NS(live=torch.ones(3, 1, dtype=torch.bool)),
              _painted=(None, None, None, torch.zeros(3, dtype=torch.long)),
              _round_count=3, _compose_rounds=NS(stages=stages))
    field = MotorCortex(torch.tensor([0]), torch.ones(1, 3, 1, 2), torch.zeros(3, 1, 2),
                        torch.zeros(3, 1, 2), None, motor_activity=torch.zeros(1, 3, 1))
    construction = Output.AnswerConstruction(actual=None, derivation=None, answer_field=field,
                                              byte_amounts=torch.zeros(3, 1, 256))
    delta = Attends._answer_returns(path, construction, torch.full((3,), 8.))
    torch.testing.assert_close(delta, torch.tensor([[0., 8., 0.], [0., 8., 0.], [0., 0., 8.]]))


def test_pipelined_clause_credit_gives_done_zero_remaining_cost():
    from types import SimpleNamespace as NS
    from SentenceAttends import Attends

    # Round 0: paint stroke (remaining=3), Round 1: motor_idle after painting (remaining=2), Round 2: done (remaining=1).
    actions = torch.tensor([[[0, 6, 3], [6, 6, 6], [6, 6, 1]]])
    logits = torch.zeros(1, 3, 3, 7)
    proposal = torch.ones(1, 3, 3)
    failed = torch.zeros(1, 3, 3, dtype=torch.bool)
    round_actions = torch.tensor([[3, 6, 1]])
    columns = dict(action=round_actions, failed=torch.zeros_like(round_actions, dtype=torch.bool),
                   eligible=torch.ones_like(round_actions, dtype=torch.bool),
                   proposal=torch.ones_like(round_actions))
    language = NS(not_trying_cost=8., illegal_operator_cost=1., TREE_OPERATORS=('act',), learned_legality=True)
    model = NS(attention=NS(control=language))
    stages = NS(actions=actions.transpose(0, 1), logits=logits.transpose(0, 1),
                proposal=proposal.transpose(0, 1), failed=failed.transpose(0, 1))
    path = NS(model=model, round_column=columns.get, _motor_output=False, _round_count=3,
              _compose_rounds=NS(stages=stages), present=torch.ones(1, dtype=torch.bool),
              clause_credit=lambda rc, normalize_answer=False: Attends.clause_credit(path, rc, normalize_answer=normalize_answer),
              _clause_returns=lambda rc, normalize_answer=False: Attends._clause_returns(path, rc, normalize_answer=normalize_answer))
    delta, mask = Attends.clause_credit(path, 0.25)
    # 3 rounds * 3 stages: [r0_p, r0_c, r0_m, r1_p, r1_c, r1_m, r2_p, r2_c, r2_m]
    motor_delta = delta[0, 2::3]
    torch.testing.assert_close(motor_delta, torch.tensor([0.5, 0.25, 0.0]))
    assert mask[0, 8].item() is True


def test_pipelined_stage_selection_and_progress_idle_aot_fullgraph():
    from Attention import stage_choices
    from AttentionNetwork import AttentionNetwork
    from SentenceCredit import reading_pressure
    net = AttentionNetwork(
        type('E', (), dict(fields_width=4, proprio_width=4, stm_width=4, concept_dim=0))(),
        type('M', (), dict(_menu_rows=torch.arange(6)))(),
        width=4,
    )
    net.idle_head = torch.nn.Parameter(torch.zeros(3, 4))
    net.idle_bias = torch.nn.Parameter(torch.zeros(3))
    net.progress_idle = torch.nn.Parameter(torch.zeros(4, 3))
    scores = torch.tensor([[4., -1., -1., 2., 1., -1.],
                           [4., 8., -1., 2., 1., -1.]], requires_grad=True)
    h = torch.ones(2, 4, requires_grad=True)
    def run(s, hidden):
        idle = torch.nn.functional.linear(hidden, net.idle_head, net.idle_bias)
        unseen_empty = s[:, 0] > 0
        unseen_pending = s[:, 0] <= 0
        zeros = torch.zeros(2, dtype=torch.bool)
        idle = net.progress_idle_scores(idle, s.shape[1], unseen_empty, unseen_pending, zeros, zeros)
        live = torch.ones(2, dtype=torch.bool)
        # look, done, rule, push, act, dequeue
        st = stage_choices(s, torch.ones_like(s, dtype=torch.bool), idle,
                           live, live, s[:, 0] > 0, 2, 3, 4, 6, 4, 0.)['stages']
        loss = reading_pressure(st.logits[:, None], torch.ones(2, 1, dtype=torch.bool),
                                torch.zeros(2, 1, dtype=torch.bool), torch.ones(2, 1, dtype=torch.bool), 3, 4)
        return st.actions, loss.sum()
    ref = run(scores, h)
    compiled = torch.compile(run, backend='aot_eager', fullgraph=True)(scores, h)
    torch.testing.assert_close(compiled, ref, rtol=0, atol=0)
    params = (scores, h, net.idle_head, net.idle_bias, net.progress_idle)
    torch.testing.assert_close(torch.autograd.grad(compiled[1], params, allow_unused=True),
                               torch.autograd.grad(ref[1], params, allow_unused=True), rtol=0, atol=0)


def _install_space_cut(monkeypatch, model):
    import re

    def space_spans(raw):
        data = bytes(raw) if isinstance(raw, (bytes, bytearray)) else str(raw).encode("ascii", errors="replace")
        return [m.span() for m in re.finditer(br"\S+|\s+", data)]

    monkeypatch.setattr(model.inputSpace, '_unit_span_fn', space_spans)
    monkeypatch.setattr(model, '_install_unit_span_fn',
                        lambda *a, **kw: setattr(model.inputSpace, '_unit_span_fn', space_spans))
    def delimiters(device=None):
        return torch.arange(256, device=device) == ord(' ')

    if model.wholeSpace is None:
        # Keep the benchmark cut identical without constructing a learned module.
        import Meronomy
        from Spaces import PropertySpace
        from types import SimpleNamespace
        fixed = SimpleNamespace(delimiter_values=delimiters)
        monkeypatch.setattr(Meronomy, 'percept_span_table',
                            lambda raw: PropertySpace._device_unit_tiling(fixed, raw, padded=True))
    else:
        monkeypatch.setattr(model.wholeSpace, 'delimiter_values', delimiters)


def test_multi_sentence_brick_streams_lanes_and_skips_ltm(monkeypatch):
    from Assessment import begin_echo_lesson
    from test_item11_joint_candidates import student

    texts = ['a', 'b', 'c', 'd']
    model = student()
    try:
        begin_echo_lesson(model, include_act=True)
        model.environment.teacher = None
        model.train()
        model.ergodic = False
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        model._stm_reducer().chooser.temperature = 0.0
        model.inputSpace.data.train_input = list(texts)
        ds = SentenceStreamDataset(texts, 1)
        model.sentences_per_brick = 2
        opt = model.getOptimizer()
        writes = []
        store = model.symbolSpace.ltm_store
        if store is not None:
            from reading_fixtures import wrap_ltm_method
            wrap_ltm_method(store, 'write_wff', lambda write, target: lambda *a, **kw: writes.append(1), monkeypatch)
        # The trainer is the local session (4011121613): one commit closes
        # the brick, and what it publishes is the proposals it gathered.
        steps = []
        commit = opt.commit
        names = {p: name for name, p in model.named_parameters()}

        def capture_step(*a, **kw):
            steps.append({names.get(p, 'buffer'): sum(group.values()).detach().clone()
                          for p, group in opt.changes.items()})
            return commit(*a, **kw)

        monkeypatch.setattr(opt, 'commit', capture_step)
        monkeypatch.setattr(model, 'getOptimizer', lambda *a, **kw: opt)
        monkeypatch.setattr(model, '_place_observations', lambda *a, **kw: None)
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', False)
        monkeypatch.setattr(model.inputSpace.data, 'data_loader', lambda *a, **kw: type('L', (), {'dataset': ds})())
        model.runEpoch(optimizer=opt, batchSize=1, split='train', max_batches=1)
        assert model._concept_owner().nStreams == 1
        assert len(steps) == 1
        assert not writes
        assert getattr(model, '_active_stream_plan', None) is None
        assert 1 <= ds._stream_steps[0] <= 2
        assert steps[0]
        assert all(torch.isfinite(g).all() for g in steps[0].values())
        assert any(g.ne(0).any() for g in steps[0].values())
    finally:
        model.End()


def test_sentence_stream_brick_packing_capacity_and_rewind():
    from Corpus import CurriculumStreamDataset
    import Meronomy
    from StreamBrick import can_split_stream_separator

    assert not can_split_stream_separator(lambda b: [(0, len(b))])
    assert can_split_stream_separator(Meronomy.percept_spans)

    texts = [f's{i}' if i % 4 else '   ' for i in range(40)]
    ds = SentenceStreamDataset(texts, 4)
    expected = [[x for x in texts[i:i + 10] if x.strip()] for i in range(0, 40, 10)]
    collected = [[] for _ in range(4)]
    rewind_pattern = [4, 2, 0, 3]
    step_idx = 0
    while not ds.all_done():
        brick = ds.sentence_stream_brick(10, max_words=6, word_counter=lambda s: len(s.split()))
        assert brick is not None
        assert len(brick.joined_texts) == 4
        for joined in brick.joined_texts:
            assert len(joined.split()) <= 6
        completed = [min(c, rewind_pattern[(b + step_idx) % len(rewind_pattern)])
                     for b, c in enumerate(brick.counts)]
        if sum(completed) == 0:
            completed = [1 if c > 0 else 0 for c in brick.counts]
        for b, done_n in enumerate(completed):
            collected[b].extend(brick.lane_texts[b][:done_n])
        ds.rewind_stream_brick(brick, completed)
        step_idx += 1
    assert collected == expected

    too_long = SentenceStreamDataset(['a', 'b c d'], 1)
    with pytest.raises(ValueError):
        too_long.sentence_stream_brick(4, max_words=2, word_counter=lambda s: len(s.split()))

    cur = CurriculumStreamDataset(['a0', 'a1', 'b0', 'b1'], 2, stages=[0, 0, 1, 1],
                                  document_ids=[0, 1, 2, 3])
    b0 = cur.sentence_stream_brick(10, max_words=8, word_counter=lambda s: len(s.split()))
    assert b0.lane_texts == [['a0'], ['a1']]
    assert b0.start_stage == 0
    ckpt = cur.cursor_state()
    b1 = cur.sentence_stream_brick(10, max_words=8, word_counter=lambda s: len(s.split()))
    assert b1.lane_texts == [['b0'], ['b1']]
    assert b1.start_stage == 1
    cur.restore_cursor(ckpt)
    b1_again = cur.sentence_stream_brick(10, max_words=8, word_counter=lambda s: len(s.split()))
    assert b1_again.lane_texts == [['b0'], ['b1']]


def test_drain_bound_includes_last_admission_and_respects_short_lanes():
    from StreamBrick import drain_bound
    # First target can close at 24. The second lane can start its last
    # 28-round sentence at round 23, but never at round 24.
    widths = [[1, 1], [4, 5], [1]]
    assert drain_bound(widths, [True, True, False], 64) == 51
    assert drain_bound(widths, [True, True, False], 16) == 32
    assert drain_bound(widths, [False, False, False], 64) == 52
    assert drain_bound([[1], [], [9]], [False, False, True], 64) == 44


def test_stream_brick_transition_and_segment_remaining_aot_fullgraph():
    from StreamBrick import (
        LaneStreamPlan,
        segment_remaining,
        step_stream_state,
        stream_active_live,
        stream_active_own,
    )

    plan = LaneStreamPlan(
        starts=torch.tensor([[0, 2, 4], [0, 3, 0]], dtype=torch.long),
        ends=torch.tensor([[2, 4, 5], [3, 6, 0]], dtype=torch.long),
        count=torch.tensor([3, 2], dtype=torch.long),
        stops_brick=torch.tensor([True, True], dtype=torch.bool),
        target=3,
        max_packed=3,
    )
    full_live = torch.tensor([[True, True, True, True, True, False],
                              [True, True, True, True, True, True]])
    word_slots = torch.arange(6)[None]
    present = torch.tensor([True, True])
    base_own = torch.arange(1, 13, dtype=torch.float32).reshape(2, 6)
    occ_scope = torch.eye(6, dtype=torch.bool)[None].expand(2, 6, 6)

    def fn(sent_idx, completed, lane_stopped, brick_stopping, rounds_closed, taken, seg_id):
        cur_live = stream_active_live(full_live, word_slots, plan, sent_idx)
        cur_own = stream_active_own(base_own, occ_scope, cur_live)
        stepped = step_stream_state(present, rounds_closed, plan, sent_idx, completed, lane_stopped, brick_stopping)
        rem = segment_remaining(taken, seg_id, 3)
        return cur_live, cur_own, *stepped, rem

    sent_idx = torch.tensor([2, 0], dtype=torch.long)
    completed = torch.tensor([2, 0], dtype=torch.long)
    lane_stopped = torch.tensor([False, False])
    brick_stopping = torch.tensor(False)
    rounds_closed = torch.tensor([True, False])
    taken = torch.tensor([[True, True, True, True, True, False],
                          [True, True, True, False, False, False]])
    seg_id = torch.tensor([[0, 0, 0, 1, 1, 1],
                           [0, 0, 0, 0, 0, 0]], dtype=torch.long)

    ref = fn(sent_idx, completed, lane_stopped, brick_stopping, rounds_closed, taken, seg_id)
    compiled = torch.compile(fn, backend='aot_eager', fullgraph=True)(
        sent_idx, completed, lane_stopped, brick_stopping, rounds_closed, taken, seg_id)
    for got_t, ref_t in zip(compiled, ref, strict=True):
        torch.testing.assert_close(got_t, ref_t, atol=0, rtol=0)
    # First finisher closes admission, leaving the second lane in flight.
    assert ref[4].tolist() == [True, False]
    assert bool(ref[5]) is True
    assert ref[6].tolist() == [False, False]
    assert ref[7].tolist() == [True, False]
    assert ref[3].tolist() == [3, 0]
    simultaneous = step_stream_state(present, torch.ones_like(rounds_closed), plan, sent_idx,
                                     completed, lane_stopped, brick_stopping)
    assert simultaneous[1].tolist() == [3, 1]
    assert simultaneous[2].all() and not simultaneous[4].any()
    for close in (True, False):
        # Either a voluntary close or the sentence limit drains the lane.
        tail = step_stream_state(present, torch.tensor([True, close]), plan, *ref[2:6],
                                 sent_rounds=torch.tensor([2, 5]), sent_limit=torch.tensor([5, 5]))
        assert tail[0].tolist() == [2, 0]
        assert tail[1].tolist() == [3, 1]
        assert tail[2].all() and tail[5].all() and not tail[4].any()
        again = step_stream_state(present, tail[5], plan, *tail[:4])
        assert torch.equal(again[1], tail[1])
    assert ref[8].tolist() == [[3, 2, 1, 2, 1, 0], [3, 2, 1, 0, 0, 0]]


@pytest.mark.parametrize("handoff", [False, True])
def test_stream_brick_per_sentence_budget_forces_rollover(monkeypatch, tmp_path, handoff):
    """Lanes that exhaust per-sentence round budget still close and roll over."""
    from pathlib import Path
    from Assessment import begin_echo_lesson
    import Attention
    from Models import BaseModel
    from data import Data
    from StreamBrick import stream_round_budget, stream_sentence_limit

    texts = ['a', 'b', 'c', 'd']
    cfg_path = tmp_path / 'mm_rollover_budget.xml'
    base_xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    cfg_path.write_text(
        base_xml
        .replace('<batchSize>1</batchSize>', '<batchSize>2</batchSize>')
        .replace('<attentionBudget>16</attentionBudget>', '<attentionBudget>16</attentionBudget>')
    )
    # MM_early uses 6 by default; set attentionBudget=16 explicitly if needed.
    if '<attentionBudget>16</attentionBudget>' not in cfg_path.read_text():
        cfg_path.write_text(
            cfg_path.read_text().replace('<attentionBudget>6</attentionBudget>', '<attentionBudget>16</attentionBudget>')
        )
    model, _ = BaseModel.from_config(str(cfg_path), data=Data())
    model._tensor_peer_while_eager = True
    try:
        begin_echo_lesson(model, include_act=True)
        model.environment.teacher = None
        model.train()
        model.ergodic = False
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        model._stm_reducer().chooser.temperature = 0.0
        model.inputSpace.data.train_input = list(texts)
        ds = SentenceStreamDataset(texts, 2, document_ids=[0, 0, 1, 2] if handoff else None)
        import WffExecution
        from SentenceAttends import Attends
        from Memory import STMChunks as C
        from WffFrontier import take
        calls, arrivals = [], []
        execute, read = WffExecution.advance, Attends._pump_up

        def observe(*args, **kwargs):
            calls.append(args[5].clone())
            return execute(*args, **kwargs)

        def marked_root(state, tree, inventory):
            # A distinctive completed meaning, independent of the sampled syntax.
            pair = torch.full_like(state.intension[:, 0], .25)
            pair[..., 1] = .75
            return pair, torch.full_like(state.extension[:, 0], .625), torch.ones_like(calls[-1])

        def inspect(self, state, rounds, inputs, carry, tree, live, sent_idx, active, *args, **kwargs):
            if len(calls) == 1 and not arrivals:
                top = C.at(tree)
                arrivals.append((top.clone(), take(tree[C.INTENSION], top.clamp_min(0)).clone(),
                                 inputs.current.clone(), sent_idx.clone()))
            return read(self, state, rounds, inputs, carry, tree, live, sent_idx, active, *args, **kwargs)

        monkeypatch.setattr(WffExecution, 'advance', observe)
        if handoff:
            monkeypatch.setattr(WffExecution, 'root', marked_root)
            monkeypatch.setattr(Attends, '_pump_up', inspect)
        # A brick admits a sentence only if it can end by 5/8 of the brick's
        # horizon and an eighth of a budget (``refill_deadline``, 0c936c264f).
        # Two sentences of 12 rounds need 24; a brick two deep allows 20, a
        # brick three deep 30, so the second sentence is admitted at depth 3.
        model.sentences_per_brick = 3
        opt = model.getOptimizer()
        monkeypatch.setattr(model, '_place_observations', lambda *a, **kw: None)
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', False)
        monkeypatch.setattr(model.inputSpace.data, 'data_loader', lambda *a, **kw: type('L', (), {'dataset': ds})())

        reducer = model._stm_reducer()
        orig_choose = reducer.choose_look

        def never_done_choose(scores, left, **kw):
            forced = torch.full_like(scores, -100.0)
            forced[:, int(reducer._look_menu_columns[1])] = -1e4
            forced[:, int(reducer._look_menu_columns[0])] = 10.0
            return orig_choose(forced, left, **kw)

        monkeypatch.setattr(reducer, 'choose_look', never_done_choose)

        assert stream_round_budget(16, 2, 2) == 24
        import StreamBrick
        built_plans = []
        orig_build = StreamBrick.build_lane_stream_plan

        def spy_build(brick, **kw):
            plan = orig_build(brick, **kw)
            built_plans.append(plan)
            return plan

        monkeypatch.setattr(StreamBrick, 'build_lane_stream_plan', spy_build)
        seen_completed = []
        # The local trainer reads its bricks through a producer on a private
        # cursor (c088199a9a): the receipt it publishes, not a rewind of the
        # dataset, carries what each lane completed.
        import InputWorkers
        orig_publish = InputWorkers.SentenceProducer.publish

        def spy_publish(producer, cursor, brick, completed=None):
            assert producer.dataset is ds
            assert len(built_plans) == 1
            limit0 = stream_sentence_limit(16, built_plans[0], torch.zeros(2, dtype=torch.long))
            # One word a lane: rounds_per_unit for it and eight to close (2 with Summit, 4 without).
            assert limit0.tolist() == [model.rounds_per_unit + 8] * 2
            seen_completed.append(list(completed))
            return orig_publish(producer, cursor, brick, completed)

        monkeypatch.setattr(InputWorkers.SentenceProducer, 'publish', spy_publish)
        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        assert [active.tolist() for active in calls] == [[True, True], [True, True]]
        if handoff:
            (top, pair, graph, index), = arrivals
            assert index.tolist() == [1, 1]
            assert top[0] >= 0 and top[1] == -1
            assert (pair[0, :, 0] == .25).all() and (pair[0, :, 1] == .75).all()
            assert (graph[0] == .625).all() and (graph[1] == 0).all()
        assert seen_completed == [[2, 2]]
        assert ds._stream_steps == [2, 2]
    finally:
        model.End()


def _loop_reads(hr):
    """Cover window setup, all rounds, rollover and automatic root execution."""
    return {key: count for key, count in hr.reads.items()
            if key[1].startswith(('StreamBrick.py:', 'SentenceAttends.py:', 'RootExecution.py:'))}


def test_stream_brick_rollover_emits_zero_sentence_attends_host_reads(monkeypatch, tmp_path, eager_reading):
    """Multi-sentence rollover executes fixed-schedule compose without SentenceAttends host reads."""
    from pathlib import Path
    from Assessment import begin_echo_lesson
    from HostReads import HostReads, accelerator_rules
    from Models import BaseModel
    from SentenceAttends import Attends
    from data import Data

    texts = ['a', 'b', 'c', 'd']
    cfg_path = tmp_path / 'mm_rollover_reads.xml'
    base_xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    cfg_path.write_text(
        base_xml
        .replace('<batchSize>1</batchSize>', '<batchSize>2</batchSize>')
        .replace('<attentionBudget>6</attentionBudget>', '<attentionBudget>16</attentionBudget>')
    )
    model, _ = BaseModel.from_config(str(cfg_path), data=Data())
    model._fixed_round_schedule = True
    try:
        begin_echo_lesson(model, include_act=True)
        model.environment.teacher = None
        model.train()
        model.ergodic = False
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        model.inputSpace.data.train_input = list(texts)
        ds = SentenceStreamDataset(texts, 2)
        model.sentences_per_brick = 2
        opt = model.getOptimizer()
        monkeypatch.setattr(model, '_place_observations', lambda *a, **kw: None)
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', False)
        monkeypatch.setattr(model.inputSpace.data, 'data_loader', lambda *a, **kw: type('L', (), {'dataset': ds})())

        hr = HostReads()
        orig_run = Attends.run

        def wrapped_run(self_att, *a, **kw):
            with hr:
                return orig_run(self_att, *a, **kw)

        monkeypatch.setattr(Attends, 'run', wrapped_run)
        with accelerator_rules():
            model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        assert _loop_reads(hr) == {}
        assert sum(model._last_stream_completed or ()) >= 2
    finally:
        model.End()


def test_wave_packing_preserves_lane_sources_and_counts_padding():
    from InputWorkers import SentenceProducer
    from StreamBrick import build_lane_stream_plan
    texts = ['aaa', 'a', 'bb', 'cccc']
    for documents, sources, durations in (
            (None, [[1, 0], [2, 3]], (16, 24)),
            ([1, 1, 2, 2], [[0, 1], [2, 3]], (20, 24))):
        dataset = SentenceStreamDataset(texts, 2, document_ids=documents)
        producer = SentenceProducer(dataset, 2, None, None, word_counter=len, attention_budget=64)
        producer.fill()
        brick, rows, _ = producer.pending
        assert brick.lane_sources == sources
        assert rows == [texts[i] for lane in sources for i in lane]
        plan = build_lane_stream_plan(brick, ring=True, waves=True, attention_budget=64,
                                      unit_span_fn=lambda raw: [(i, i+1) for i in range(len(raw))])
        assert plan.wave_rounds == durations
        assert plan.round_bound == sum(durations)
        assert plan.count.tolist() == [2, 2]
