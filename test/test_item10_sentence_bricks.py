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
        rows, _, ends = ds.sentence_brick(count, max_words=2, word_counter=lambda s: len(s.split()))
        assert len(rows) == len(ends) == 4 * count
        for i, (text, source) in enumerate(zip(rows, ds.last_source_indices, strict=True)):
            if text:
                assert text == texts[source[0]]
                result[i // count].append(text)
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
    assert ds.sentence_brick(2, max_bytes=2)[0] == ['a', '', 'b', '']
    checkpoint = ds.cursor_state()
    assert ds.sentence_brick(2, max_bytes=2)[0] == ['c', '', 'd', '']
    ds.restore_cursor(checkpoint)
    assert ds.sentence_brick(2, max_bytes=2)[0] == ['c', '', 'd', '']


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
        net.idle_head = torch.nn.Parameter(torch.zeros(3, net.width))
        original = Attention.stage_choices
        pushed, seen, strokes, incoming = [], [], [], []
        enqueue, step, act = Attends._enqueue, Attends._step_round, Attends._act

        def schedule(scores, legal, idle, pending, available, opened, push_open,
                     looks, pushes, trees, reverses, motor, temperature):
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
                            looks, pushes, trees, reverses, motor, temperature)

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
    assert packed == original
    first, grads = read(original)
    second, actual = read(packed)
    assert grads and torch.equal(first, second)
    torch.testing.assert_close(actual, grads, atol=0, rtol=0)


def test_serial_checkpoint_loads_with_zero_idle_heads(monkeypatch):
    from AttentionNetwork import AttentionNetwork
    from util import TheXMLConfig

    class Encoding:
        fields_width = 8
        proprio_width = 8
        stm_width = 8

    class Menu:
        _menu_rows = torch.arange(8)

    encoding, menu = Encoding(), Menu()
    original = TheXMLConfig.get
    enabled = False

    def setting(name, *args, **kwargs):
        return enabled if name == 'architecture.pipelinedRounds' else original(name, *args, **kwargs)

    monkeypatch.setattr(TheXMLConfig, 'get', setting)
    serial = AttentionNetwork(encoding, menu, width=8, own=2)
    assert 'idle_head' not in serial.state_dict()
    enabled = True
    staged = AttentionNetwork(encoding, menu, width=8, own=2)
    staged.load_state_dict(serial.state_dict(), strict=True)
    assert not staged.idle_head.count_nonzero()
    serial.load_state_dict(staged.state_dict(), strict=True)


def test_dependent_documents_keep_their_lane_while_peers_fill_slots():
    ds = SentenceStreamDataset(list('abcdefgh'), 2, document_ids=[0, 0, 1, 2, 3, 4, 5, 6])
    rows, _, ends = ds.sentence_brick(4, max_bytes=1)
    assert rows == ['a', '', '', '', 'e', 'f', 'g', 'h']
    assert ends == [False] + [True] * 7
    assert ds.sentence_brick(4, max_bytes=1)[0] == ['b', 'c', 'd', '', '', '', '', '']
    assert ds.all_done()
    ds = SentenceStreamDataset(list('abcd'), 1, document_ids=[0, 1, 1, 2])
    assert ds.sentence_brick(2, max_bytes=1)[0] == ['a', '']
    assert ds.sentence_brick(2, max_bytes=1)[0] == ['b', '']
    assert ds.sentence_brick(2, max_bytes=1)[0] == ['c', 'd']
