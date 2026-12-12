"""The answer can teach the chooser even on a hard, silent trajectory."""
import torch

from SentenceCredit import motor_presence


def test_motor_credit_respects_silence_coverage_and_absent_targets():
    logits = torch.zeros(3, 4, 3, requires_grad=True)
    # Last column paints. The first row paints once, the second needs
    # two strokes, the third should keep silent and the fourth has no target.
    actions = torch.tensor([[2, 2, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]])
    proposal = torch.ones_like(actions, dtype=torch.float)
    cost = motor_presence((logits, actions, proposal, 2), torch.tensor([1, 2, 0, -1]))
    gradient, = torch.autograd.grad(cost.sum(), logits)
    assert gradient[0, 0, 2] < 0 and (gradient[1:, 0, 2] > 0).all()
    assert (gradient[:, 1, 2] < 0).all()
    assert (gradient[:, 2, 2] > 0).all()
    assert cost[3] == 0 and not gradient[:, 3].any()


def test_motor_credit_ignores_replay_forced_termination_and_closed_act():
    logits = torch.tensor([[[1., 2., 3.]], [[-torch.inf, 1., -torch.inf]],
                           [[1., 2., -torch.inf]]], requires_grad=True)
    actions = torch.tensor([[0], [1], [0]])
    proposal = torch.tensor([[0.], [1.], [2.]])
    cost = motor_presence((logits, actions, proposal, 2), torch.tensor([1]))
    gradient, = torch.autograd.grad(cost.sum(), logits)
    assert not cost.any() and not gradient.any()


def test_stroke_credit_reaches_only_the_written_feedback_features():
    from architecture import WHERE_WIRES
    from test_attention_look_act import _networks, MENU
    net = _networks().attention
    scores = torch.randn(2, MENU)
    stroke = torch.zeros(2, WHERE_WIRES)
    stroke[1, 0] = 1.
    initial = net.with_stroke(scores, stroke, torch.tensor([0., .25]))
    torch.testing.assert_close(initial, scores, rtol=0, atol=0)
    choices = (initial[:, None], torch.tensor([[2], [0]]), torch.ones(2, 1), 2)
    loss = motor_presence(choices, torch.tensor([1]))
    gradient, occupancy = torch.autograd.grad(loss.sum(), (net.stroke_feedback, net.canvas_feedback))
    assert occupancy[2, 0] < 0 and (occupancy[2, 1:] > 0).all()
    assert gradient[2, 0] > 0
    assert not gradient[:, 1:].any()


def test_delayed_measure_reads_prior_input_without_an_answer_table():
    from types import SimpleNamespace
    from AgeChart import Question
    from Assessment import _text_row
    from What import WhatRelation
    from data import Data

    data = Data()
    saved = data.train_input, data.text_answers, data.source_addresses, data.has_supervised_outputs
    observed = []

    def batch(*, questions, train, **kwargs):
        question, = questions
        assert not train and question.relation == WhatRelation.PAST
        assert not data.has_supervised_outputs and data.text_answers is None
        observed.append((question.target_where, data.what(question).what))
        return SimpleNamespace(outputPred=torch.zeros(1, 1, dtype=torch.uint8)), None

    model = SimpleNamespace(inputSpace=SimpleNamespace(data=data, prepInput=lambda rows: torch.ones(1)),
                            parameters=tuple, buffers=tuple, eval=lambda: None,
                            End=lambda: None, understand=lambda x: None,
                            flush_word_buffers=lambda: None, dispatch_soft_reset=lambda: None,
                            post_tick_compact=lambda: None, runBatch=batch)
    cases = [Question('What was there?', word, context=(word,)) for word in ('Ash', 'Bay')]
    report = _text_row(model, cases, previous_input=True)
    assert observed == [(0, 'Ash'), (0, 'Bay')]
    assert report['passed'] == 0 and report['total'] == 2
    assert (data.train_input, data.text_answers, data.source_addresses, data.has_supervised_outputs) == saved


def test_previous_symbol_is_learnable_without_consulting_the_question():
    from test_attention_look_act import _networks, _state
    net = _networks()
    state = _state()
    previous = torch.zeros_like(state.symbols)
    previous[:, 0, 0] = 1.
    state = state._replace(previous=previous)
    encoded = net.shared(state, None)
    before, _ = net.act.project_concepts(state, encoded=encoded)
    empty, _ = net.act.project_concepts(state._replace(previous=None), encoded=encoded)
    torch.testing.assert_close(before, empty, rtol=0, atol=0)
    current_gradient, = torch.autograd.grad(before[:, 1, 0].sum(), net.act.current_gain, retain_graph=True)
    gradient, = torch.autograd.grad(before[:, 0, 0].sum(), net.act.previous_gain)
    assert gradient.abs().sum() > 0
    with torch.no_grad():
        net.act.previous_gain.add_(gradient)
    after, _ = net.act.project_concepts(state, encoded=encoded)
    assert (after[:, 0, 0] > before[:, 0, 0]).any()
    torch.testing.assert_close(after[:, 1:], before[:, 1:], rtol=0, atol=0)
    with torch.no_grad():
        net.act.current_gain.sub_(current_gradient)
    attenuated, _ = net.act.project_concepts(state, encoded=encoded)
    assert (attenuated[:, 1, 0] < after[:, 1, 0]).any()
    no_previous, _ = net.act.project_concepts(state._replace(previous=None), encoded=encoded)
    torch.testing.assert_close(no_previous, empty, rtol=0, atol=0)


def test_echo_rate_restored_on_early_exit(monkeypatch):
    from types import SimpleNamespace
    import SyntheticMath
    optimizer = SimpleNamespace(param_groups=[dict(lr=.001), dict(lr=.0001)])

    def lesson(model, opt, **kwargs):
        assert [g['lr'] for g in opt.param_groups] == [SyntheticMath.ECHO_LEARNING_RATE, .0001]
        return []

    monkeypatch.setattr(SyntheticMath, '_prepare_echo', lesson)
    SyntheticMath.prepare_echo(None, optimizer, seed=None, count=4, rounds=1)
    assert [g['lr'] for g in optimizer.param_groups] == [.001, .0001]


def test_excess_stroke_cannot_be_hidden_by_many_quiet_rounds():
    logits = torch.tensor([[[0., 1.]], [[0., -4.]], [[0., -3.]]], requires_grad=True)
    action = torch.zeros((3, 1), dtype=torch.long)
    def cost(n):
        return motor_presence((logits[:n], action[:n], torch.ones_like(action[:n]), 1),
                              torch.tensor([0]))
    torch.testing.assert_close(cost(3), cost(1), rtol=0, atol=0)
    gradient, = torch.autograd.grad(cost(3).sum(), logits)
    assert gradient[0, 0, 1] > 0 and not gradient[1:].any()


def test_omitted_prompt_retains_proportional_speech_credit():
    from types import SimpleNamespace
    from SentencePath import visible_cue_weight
    valid = torch.ones(3, 2, 1, dtype=torch.bool)
    hidden = torch.tensor([[False, False], [False, True], [True, True]])
    draw = SimpleNamespace(words=hidden, forms=hidden[..., None])
    model = SimpleNamespace(_omission_targets=dict(counted=valid, draw=draw))
    actual = visible_cue_weight(model, torch.ones(3))
    torch.testing.assert_close(actual, torch.tensor([1., 2 / 3, 1 / 3]), rtol=0, atol=0)
