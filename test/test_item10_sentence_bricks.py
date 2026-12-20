"""Contiguous corpus slots and the registered compose policies."""
import pytest
import torch

from Attention import stage_choices
from data import SentenceStreamDataset
from SentenceCredit import chooser_entropy, segment_score_function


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


def choose(scores, idle, pending):
    live = torch.ones_like(pending)
    # look, done, rule, push, act, dequeue
    return stage_choices(scores, torch.ones_like(scores, dtype=torch.bool), idle,
                         pending, live, live, pending, 2, 3, 4, 6, 4, 0.)


def test_release_precedes_refill_and_done_cancels_both():
    scores = torch.tensor([[4., -1., -1., 2., 1., -1.],
                           [4., -1., -1., -1., 1., -1.],
                           [4., 8., -1., 2., 1., -1.],
                           [4., -1., -1., -1., 1., 2.]])
    result = choose(scores, torch.zeros(4, 3), torch.ones(4, dtype=torch.bool))
    assert result['looks'].tolist() == [True, False, False, False]
    assert result['push'].tolist() == [True, False, False, False]
    assert result['stroke'].tolist() == [True, True, False, True]
    assert result['tree'].tolist() == [-1, -1, -1, 1]
    assert result['stages'].actions.tolist() == [[0, 3, 4], [6, 6, 4], [6, 6, 1], [6, 5, 4]]


@pytest.mark.parametrize('backend', ['aot_eager', 'inductor'])
def test_stage_graph_and_independent_gradients(backend):
    def step(scores, idle):
        s = choose(scores, idle, scores[:, 0] > 0)['stages']
        valid = s.logits.isfinite().sum(-1) > 1
        policy, _ = segment_score_function(s.probability, torch.ones_like(scores[:, :3]),
                                            valid, torch.ones_like(idle))
        return s.actions, policy - chooser_entropy(s.logits, valid)

    scores = torch.tensor([[4., -1., -1., 2., 1., -1.],
                           [4., 8., -1., 2., 1., -1.]], requires_grad=True)
    idle = torch.zeros(2, 3, requires_grad=True)
    ref = step(scores, idle)
    got = torch.compile(step, backend=backend, fullgraph=True)(scores, idle)
    torch.testing.assert_close(got, ref)
    def grads(result):
        return torch.autograd.grad(result[1].sum(), (scores, idle))
    actual = grads(got)
    torch.testing.assert_close(actual, grads(ref))
    assert actual[1][0].ne(0).all()
    assert actual[1][1, :2].eq(0).all()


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


@pytest.mark.usefixtures('serial_loop')
def test_snapshot_consumes_previous_unit_and_keeps_replacement(monkeypatch):
    from test_item11_joint_candidates import student
    from SentenceAttends import Attends
    from Assessment import begin_echo_lesson
    import Attention
    model = student()
    try:
        begin_echo_lesson(model, include_act=True)
        model.eval()
        model._install_unit_span_fn()
        # Two atom positions in both the host planner and the device tiler.
        monkeypatch.setattr(model.inputSpace, '_unit_span_fn',
                            lambda text: [(i, i + 1) for i in range(len(text))])
        monkeypatch.setattr(model.wholeSpace, 'delimiter_values',
                            lambda device=None: torch.arange(256, device=device).ne(0))
        net = model.attention_network
        if net.idle_head is None:
            net.idle_head = torch.nn.Parameter(torch.zeros(3, net.width))
        if getattr(net, 'idle_bias', None) is None:
            net.idle_bias = torch.nn.Parameter(torch.zeros(3))
        if getattr(net, 'progress_idle', None) is None:
            net.progress_idle = torch.nn.Parameter(torch.zeros(4, 3))
        original = Attention.stage_choices
        pushed, seen, strokes, incoming = [], [], [], []
        enqueue, step, act = Attends._enqueue, Attends._step_round, Attends._act

        def schedule(scores, legal, idle, pending, available, opened, push_open,
                     looks, pushes, trees, reverses, motor, temperature, *options, **named):
            # Supply a deterministic schedule, leaving the actual reading,
            # arrival, tree write and motor computations intact.
            scores = torch.full_like(scores, -1.)
            turn = len(seen)
            if turn < 2:
                scores[:, 0] = 1.
            if turn in (1, 2):
                scores[:, pushes] = 1.
            if turn == 1:
                scores[:, motor] = 1.
            if turn > 2:
                scores[:, 1] = 1.
            return original(scores, legal, idle * 0, pending, available, opened, push_open,
                            looks, pushes, trees, reverses, motor, temperature, *options, **named)

        def arrive(reader, state, inputs, buffer, *args):
            incoming.append(inputs.current.detach().clone())
            result = enqueue(reader, state, inputs, buffer, *args)
            pushed.append(result[5].clone())
            return result

        def read(reader, *args, **kwargs):
            result = step(reader, *args, **kwargs)
            seen.append(result[2][6].clone())
            return result

        def paint(reader, inputs, *args, **kwargs):
            walk = reader._walk_state
            assert walk.codebook_w.data_ptr() != walk.owner.similarity_codebook.W.data_ptr()
            assert not inputs.history.decisions['pushed'].any()
            strokes.append(inputs.current.detach().clone())
            return act(reader, inputs, *args, **kwargs)

        select = Attention.select_occurrence
        def occurrence(probabilities, **options):
            assert probabilities.size(1) >= 2
            return select(probabilities, sample=False, replay=torch.tensor([len(seen)]))
        monkeypatch.setattr(Attention, 'select_occurrence', occurrence)
        monkeypatch.setattr(Attention, 'stage_choices', schedule)
        monkeypatch.setattr(Attends, '_enqueue', arrive)
        monkeypatch.setattr(Attends, '_step_round', read)
        monkeypatch.setattr(Attends, '_act', paint)
        with torch.no_grad():
            model.understand(model.inputSpace.prepInput(['ab']))
        assert len(seen) == len(pushed) == 2
        assert torch.equal(strokes[0], incoming[0])
        assert seen[0].ne(seen[1]).all()
        for word, receipt in zip(seen, pushed):
            assert word.ge(0).all() and torch.equal(word, receipt)
    finally:
        model.End()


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
            out = model.understand(model.inputSpace.prepInput(batch[0]))
            loss = out.input_reconstruction.sentence_costs
            loss.sum().backward()
            grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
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
    torch.testing.assert_close(actual, grads, atol=0, rtol=0)


@pytest.mark.usefixtures('serial_loop')
def test_serial_checkpoint_loads_with_zero_idle_heads(monkeypatch):
    from AttentionNetwork import AttentionNetwork
    from util import TheXMLConfig

    class Encoding:
        fields_width = 8
        proprio_width = 8
        stm_width = 8
        concept_dim = 0  # no codebook to look down on

    class Menu:
        _menu_rows = torch.arange(8)

    encoding, menu = Encoding(), Menu()
    original = TheXMLConfig.get
    enabled = False

    def setting(name, *args, **kwargs):
        return enabled if name == 'architecture.pipelinedRounds' else original(name, *args, **kwargs)

    monkeypatch.setattr(TheXMLConfig, 'get', setting)
    serial = AttentionNetwork(encoding, menu, width=8, own=2)
    for name in ('idle_head', 'idle_bias', 'progress_idle'):
        assert name not in serial.state_dict()
    enabled = True
    staged = AttentionNetwork(encoding, menu, width=8, own=2)
    staged.load_state_dict(serial.state_dict(), strict=True)
    assert not staged.idle_head.count_nonzero()
    assert not staged.idle_bias.count_nonzero()
    assert not staged.progress_idle.count_nonzero()
    serial.load_state_dict(staged.state_dict(), strict=True)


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
    model = NS(languageSpace=language, inputSpace=NS(data=data),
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
    model = NS(languageSpace=language)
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
    from AttentionNetwork import AttentionNetwork
    from SentenceCredit import reading_pressure
    net = AttentionNetwork(
        type('E', (), dict(fields_width=4, proprio_width=4, stm_width=4, concept_dim=0))(),
        type('M', (), dict(_menu_rows=torch.arange(6)))(),
        width=4, own=2,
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
        st = choose(s, idle, s[:, 0] > 0)['stages']
        loss = reading_pressure(st.logits[:, None], torch.ones(2, 1, dtype=torch.bool),
                                torch.zeros(2, 1, dtype=torch.bool), torch.ones(2, 1, dtype=torch.bool), 3, 4)
        return st.actions, loss.sum()
    ref = run(scores, h)
    compiled = torch.compile(run, backend='aot_eager', fullgraph=True)(scores, h)
    torch.testing.assert_close(compiled, ref, rtol=0, atol=0)
    params = (scores, h, net.idle_head, net.idle_bias, net.progress_idle)
    torch.testing.assert_close(torch.autograd.grad(compiled[1], params, allow_unused=True),
                               torch.autograd.grad(ref[1], params, allow_unused=True), rtol=0, atol=0)


@pytest.mark.usefixtures('serial_loop')
def test_eager_compose_skips_inactive_field_operators_with_fixed_parity(monkeypatch):
    from Assessment import begin_echo_lesson
    from Attention import ComposeRounds
    from SentenceAttends import Attends
    from test_item11_joint_candidates import student

    rng = torch.get_rng_state()

    def build():
        torch.set_rng_state(rng)
        m = student()
        begin_echo_lesson(m, include_act=True)
        m.languageSpace.make_available('cognize')
        m.eval()
        m._install_unit_span_fn()
        return m

    field_calls = []
    orig_field_step = Attends._field_step
    def traced_field_step(self, name, selected, stm, inputs, buffer):
        field_calls.append(name)
        return orig_field_step(self, name, selected, stm, inputs, buffer)

    m_eager = build()
    m_fixed = build()
    try:
        cognize_idx = m_eager.languageSpace.TREE_OPERATORS.index('cognize')
        orig_choose = ComposeRounds.choose

        def deterministic_choose(self, chooser, scores, left, *args, **kwargs):
            turn = int(self.turn)
            forced = scores.new_full(scores.shape, -20.)
            if turn == 0:
                forced[:, chooser._look_menu_columns[0]] = 10.
            elif turn == 1:
                forced[:, chooser._tree_menu_columns[cognize_idx]] = 10.
            else:
                forced[:, chooser._look_menu_columns[1]] = 10.
            if 'pipeline' in kwargs:
                idle, pending, act_col = kwargs['pipeline']
                kwargs['pipeline'] = (idle.new_full(idle.shape, -20.), pending, act_col)
            return orig_choose(self, chooser, forced, left, *args, **kwargs)

        monkeypatch.setattr(ComposeRounds, 'choose', deterministic_choose)
        monkeypatch.setattr(Attends, '_field_step', traced_field_step)
        m_fixed._fixed_round_schedule = True

        run_rng = torch.get_rng_state()
        with torch.no_grad():
            torch.set_rng_state(run_rng)
            r_eager = m_eager.understand(m_eager.inputSpace.prepInput(['hi']))
            eager_calls = list(field_calls)
            field_calls.clear()
            torch.set_rng_state(run_rng)
            r_fixed = m_fixed.understand(m_fixed.inputSpace.prepInput(['hi']))
            fixed_calls = list(field_calls)

        assert eager_calls == ['cognize']
        assert len(fixed_calls) > len(eager_calls)
        torch.testing.assert_close(r_eager.input_reconstruction.sentence_costs,
                                   r_fixed.input_reconstruction.sentence_costs, atol=1e-5, rtol=1e-5)
    finally:
        m_eager.End()
        m_fixed.End()


def _install_space_cut(monkeypatch, model):
    import re

    def space_spans(raw):
        data = bytes(raw) if isinstance(raw, (bytes, bytearray)) else str(raw).encode("ascii", errors="replace")
        return [m.span() for m in re.finditer(br"\S+|\s+", data)]

    monkeypatch.setattr(model.inputSpace, '_unit_span_fn', space_spans)
    monkeypatch.setattr(model, '_install_unit_span_fn',
                        lambda *a, **kw: setattr(model.inputSpace, '_unit_span_fn', space_spans))
    monkeypatch.setattr(model.wholeSpace, 'delimiter_values',
                        lambda device=None: torch.arange(256, device=device) == ord(' '))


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
        steps = []

        def capture_step(*a, **kw):
            steps.append({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})
            return None

        monkeypatch.setattr(opt, 'step', capture_step)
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


@pytest.mark.parametrize('policy', ['serial', 'three', 'four'])
@pytest.mark.usefixtures('serial_loop')
def test_stream_brick_lane_recycling_first_done_stop_and_rewind(monkeypatch, tmp_path, policy):
    from pathlib import Path
    from Assessment import begin_echo_lesson
    import Attention
    from Models import BaseModel
    from SentenceAttends import Attends
    from data import Data

    # Lane 0 has 1-word short sentences; lane 1 has 4-word longer sentences.
    # Lane 0 finishes 3 sentences first and signals brick_stopping; lane 1 finishes < 3 and rewinds.
    texts = [
        'a', 'b', 'c', 'd',
        'w x y z', 'p q r s', 'm n o p', 't u v w',
    ]
    cfg_path = tmp_path / 'mm_early_b2.xml'
    base_xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    if policy != 'serial':
        stages = '<pipelinedRounds>true</pipelinedRounds>'
        if policy == 'four':
            stages += '<laggedRounds>true</laggedRounds>'
        base_xml = base_xml.replace('<architecture>', '<architecture>' + stages)
    cfg_path.write_text(
        base_xml
        .replace('<batchSize>1</batchSize>', '<batchSize>2</batchSize>')
        .replace('<attentionBudget>6</attentionBudget>', '<attentionBudget>12</attentionBudget>')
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
        ds = SentenceStreamDataset(texts, 2)
        model.sentences_per_brick = 3
        writes = []
        store = model.symbolSpace.ltm_store
        if store is not None:
            from reading_fixtures import wrap_ltm_method
            wrap_ltm_method(store, 'write_wff', lambda write, target: lambda *a, **kw: writes.append(1), monkeypatch)
        opt = model.getOptimizer()
        grads = []

        def capture_step(*a, **kw):
            grads.append({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})
            return None

        monkeypatch.setattr(opt, 'step', capture_step)
        monkeypatch.setattr(model, 'getOptimizer', lambda *a, **kw: opt)
        monkeypatch.setattr(model, '_place_observations', lambda *a, **kw: None)
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', False)
        monkeypatch.setattr(model.inputSpace.data, 'data_loader', lambda *a, **kw: type('L', (), {'dataset': ds})())

        original_stage = Attention.stage_choices
        original_look = Attention.Attends if hasattr(Attention, 'Attends') else None
        del original_look
        observed_unreads = []
        orig_read_round = Attends._read_round

        def spy_read_round(self_att, state, rounds, inputs, held_stack, scheduled, pushed, *,
                           attended=None, encoded=None, cur_live=None, **kw):
            live = self_att._walk_state.live if cur_live is None else cur_live
            observed_unreads.append((live & ~state.accepted).detach().cpu())
            return orig_read_round(self_att, state, rounds, inputs, held_stack, scheduled, pushed,
                                   attended=attended, encoded=encoded, cur_live=cur_live, **kw)

        monkeypatch.setattr(Attends, '_read_round', spy_read_round)

        reducer = model._stm_reducer()
        orig_choose_look = reducer.choose_look

        def deterministic_choose_look(scores, left, *, push_open=None, open_rows=None, **kw):
            forced = torch.full_like(scores, -100.0)
            has_left = left if open_rows is None else (open_rows & left)
            need_push = (push_open if push_open is not None else torch.zeros_like(left)) & has_left
            need_look = has_left & ~need_push
            look_cols = reducer._look_menu_columns
            # Rows with open unread word look unless holding a buffer unit to enqueue;
            # rows finished reading their active sentence take done.
            forced[:, int(look_cols[0])] = torch.where(need_look, 100.0, -100.0)
            forced[:, int(look_cols[1])] = torch.where(has_left, -100.0, 100.0)
            push_col = getattr(reducer, '_push_menu_column', None)
            if push_col is not None and push_col.numel():
                forced[:, int(push_col[0])] = torch.where(need_push, 100.0, -100.0)
            return orig_choose_look(forced, left, push_open=push_open, open_rows=open_rows, **kw)

        monkeypatch.setattr(reducer, 'choose_look', deterministic_choose_look)
        # Also force deterministic selection on serial mode if pipelinedRounds=False
        def passthrough_stage(*a, **kw):
            return original_stage(*a, **kw)
        monkeypatch.setattr(Attention, 'stage_choices', passthrough_stage)

        seen_completed = []
        orig_rewind = ds.rewind_stream_brick

        def spy_rewind(brick, completed_counts):
            seen_completed.append(list(completed_counts))
            return orig_rewind(brick, completed_counts)

        monkeypatch.setattr(ds, 'rewind_stream_brick', spy_rewind)

        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        assert model._concept_owner().nStreams == 2
        assert len(seen_completed) == 1
        completed = seen_completed[0]
        assert completed[0] == 3
        assert completed[1] < 3
        assert ds._stream_steps == completed
        assert not writes
        assert len(grads) == 1
        assert grads[0] and all(torch.isfinite(g).all() for g in grads[0].values())
        # Lane 0 saw only 1 active unread position at any look round (never future sentences).
        assert observed_unreads
        assert all(int(u[0].sum()) <= 1 for u in observed_unreads)
    finally:
        model.End()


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


def test_stream_brick_per_sentence_budget_forces_rollover(monkeypatch, tmp_path):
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
        ds = SentenceStreamDataset(texts, 2)
        model.sentences_per_brick = 2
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
        orig_rewind = ds.rewind_stream_brick

        def spy_rewind(brick, completed_counts):
            assert len(built_plans) == 1
            limit0 = stream_sentence_limit(16, built_plans[0], torch.zeros(2, dtype=torch.long))
            assert limit0.tolist() == [12, 12]
            seen_completed.append(list(completed_counts))
            return orig_rewind(brick, completed_counts)

        monkeypatch.setattr(ds, 'rewind_stream_brick', spy_rewind)
        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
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


def test_stream_brick_synchronous_rounds_rollover(monkeypatch, tmp_path):
    """Synchronous rounds cleanly reset carry state across multi-sentence lane rollovers."""
    from pathlib import Path
    from Assessment import begin_echo_lesson
    from Models import BaseModel
    from data import Data

    texts = ['a', 'b', 'c', 'd']
    cfg_path = tmp_path / 'mm_sync_rollover.xml'
    base_xml = (Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml').read_text()
    base_xml = base_xml.replace(
        '<architecture>',
        '<architecture><sensoryField>true</sensoryField><synchronousRounds>true</synchronousRounds><pipelinedRounds>true</pipelinedRounds>',
    )
    cfg_path.write_text(
        base_xml
        .replace('<batchSize>1</batchSize>', '<batchSize>2</batchSize>')
        .replace('<attentionBudget>6</attentionBudget>', '<attentionBudget>16</attentionBudget>')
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
        model.inputSpace.data.train_input = list(texts)
        ds = SentenceStreamDataset(texts, 2)
        model.sentences_per_brick = 2
        opt = model.getOptimizer()
        monkeypatch.setattr(model, '_place_observations', lambda *a, **kw: None)
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', False)
        monkeypatch.setattr(model.inputSpace.data, 'data_loader', lambda *a, **kw: type('L', (), {'dataset': ds})())

        model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)
        assert model._last_stream_completed is not None
        assert sum(model._last_stream_completed) >= 2
    finally:
        model.End()


@pytest.mark.usefixtures('serial_loop')
def test_stream_brick_window_parity_and_host_reads(monkeypatch, tmp_path, eager_reading):
    """Active-sentence bank windowing matches unwindowed narrow() and adds zero in-loop host reads."""
    from pathlib import Path
    from Assessment import begin_echo_lesson
    from HostReads import HostReads, accelerator_rules
    from Models import BaseModel
    from SentenceAttends import Attends, narrow
    from StreamBrick import build_stream_window
    from data import Data

    texts = ['one two', 'three', 'four five', 'six']
    cfg_path = tmp_path / 'mm_window_parity.xml'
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

        windows_seen = []
        parity_checks = []
        orig_read_round = Attends._read_round
        orig_begin = Attends.begin

        def spy_begin(self_att, *a, **kw):
            out = orig_begin(self_att, *a, **kw)
            s = self_att._walk_state
            win = getattr(s, 'stream_window', None)
            if win is not None:
                windows_seen.append((win.W_win, win.W_full, win.O_win, win.O_full))
                assert win.W_win < win.W_full
                assert win.O_win <= win.O_full
                s1_plan = s.stream_plan._replace(starts=s.stream_plan.starts[:, :1], ends=s.stream_plan.ends[:, :1], max_packed=1)
                assert build_stream_window(s.bank, s.full_live, s.occ_word_scope, s1_plan) is None
            return out

        def spy_read_round(self_att, state, rounds, inputs, held_stack, scheduled, pushed, **kw):
            sent_idx = kw.get('sent_idx')
            s = self_att._walk_state
            win = getattr(s, 'stream_window', None)
            if win is not None and sent_idx is not None and len(parity_checks) < 4:
                from StreamBrick import slice_stream_bank, unpad_stream_narrow
                left, kind, rows = scheduled
                unread = s.live if kw.get('cur_live') is None else kw.get('cur_live')
                unread = unread & ~state.accepted & rows[:, None]
                request, intension = s.read.look_intension(kw['encoded'], rows)
                cur_in = inputs.current.transpose(0, 1)[:, :, None]
                prev_in = None if inputs.observed is None else inputs.observed.transpose(0, 1)
                nkw = dict(field_caps=self_att._native_field_caps, return_state=True, projected=kw.get('projected'))
                if prev_in is not None:
                    nkw['previous'] = prev_in
                if intension is not None:
                    nkw['intension'] = intension
                bank_w, own_w, w_idx, w_val, o_idx, o_val = slice_stream_bank(win, s.bank, sent_idx, inputs.own)
                lf_w, ex_w, wd_w, lk_w, _, perc_w, _, ls_w = narrow(
                    self_att.model, bank_w, request, own_w,
                    s.concepts.gather(1, w_idx).masked_fill(~w_val, -1),
                    state.known.gather(1, w_idx) & w_val,
                    unread.gather(1, w_idx) & w_val, cur_in, **nkw)
                lf_u, ex_u, wd_u, lk_u, perc_u, _ = unpad_stream_narrow(
                    win, s.bank, s.owner, w_idx, w_val, o_idx, o_val,
                    lf_w, ex_w, wd_w, lk_w, perc_w, ls_w, kw.get('focus'))
                lf_f, ex_f, wd_f, lk_f, _, perc_f, _, _ = narrow(
                    self_att.model, s.bank, request, inputs.own, s.concepts, state.known, unread, cur_in, **nkw)
                assert torch.equal(ex_u, ex_f)
                assert torch.allclose(wd_u.nan_to_num(-999.), wd_f.nan_to_num(-999.), atol=1e-5, rtol=1e-5)
                assert torch.allclose(lk_u, lk_f, atol=1e-5, rtol=1e-5)
                assert torch.allclose(lf_u.evidence, lf_f.evidence, atol=1e-5, rtol=1e-5)
                assert torch.allclose(perc_u.values, perc_f.values, atol=1e-5, rtol=1e-5)
                parity_checks.append(True)
            return orig_read_round(self_att, state, rounds, inputs, held_stack, scheduled, pushed, **kw)

        hr = HostReads()
        orig_run = Attends.run

        def wrapped_run(self_att, *a, **kw):
            with accelerator_rules(), hr:
                return orig_run(self_att, *a, **kw)

        monkeypatch.setattr(Attends, 'begin', spy_begin)
        monkeypatch.setattr(Attends, '_read_round', spy_read_round)
        monkeypatch.setattr(Attends, 'run', wrapped_run)
        with torch.no_grad():
            model.runEpoch(optimizer=opt, batchSize=2, split='train', max_batches=1)

        assert windows_seen, "expected active-sentence windowing to activate on S=2"
        assert parity_checks, "expected windowed vs unwindowed parity checks to execute"
        assert _loop_reads(hr) == {}
    finally:
        model.End()


