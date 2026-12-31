"""Motor choices use felt state, and supplied answers score the realized output."""
import torch

from Legacy import motor_project_concepts


def test_words_and_pending_receive_menu_credit_through_proprioception():
    from Proprioception import rows, seated, width
    from test_attention_look_act import _networks, _state, MENU

    networks = _networks()
    chooser = networks.attention
    with torch.no_grad():
        chooser.first.weight.zero_()
        chooser.first.bias.fill_(1.)
        chooser.proprio_proj.weight.zero_()
        chooser.op_bias.zero_()
        chooser.op_head.zero_()
        chooser.op_head[2, 0] = 1.

    places = rows(MENU)
    record = torch.zeros(2, width(MENU))
    words = places['words_left']
    pending = places['unit_pending']
    record[1, words] = 1.
    record[1, pending] = .25
    state = _state().with_proprioception(seated(record))
    scores = chooser(state, None).scores
    torch.testing.assert_close(scores[0], scores[1], rtol=0, atol=0)
    loss = torch.nn.functional.cross_entropy(scores, torch.tensor([2, 0]))
    gradient, = torch.autograd.grad(loss, chooser.proprio_proj.weight)
    active = gradient.ne(0).nonzero().tolist()
    assert active == [[0, words], [0, pending]]
    assert gradient[0, words] > 0
    torch.testing.assert_close(gradient[0, pending], .25 * gradient[0, words])
    with torch.no_grad():
        chooser.proprio_proj.weight.sub_(gradient)
    after = chooser(state, None).scores
    assert after[1, 2] < after[0, 2]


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
    before, _ = motor_project_concepts(net.act, state, encoded=encoded)
    empty, _ = motor_project_concepts(net.act, state._replace(previous=None), encoded=encoded)
    torch.testing.assert_close(before, empty, rtol=0, atol=0)
    current_gradient, = torch.autograd.grad(before[:, 1, 0].sum(), net.act.current_gain, retain_graph=True)
    gradient, = torch.autograd.grad(before[:, 0, 0].sum(), net.act.previous_gain)
    assert gradient.abs().sum() > 0
    with torch.no_grad():
        net.act.previous_gain.add_(gradient)
    after, _ = motor_project_concepts(net.act, state, encoded=encoded)
    assert (after[:, 0, 0] > before[:, 0, 0]).any()
    torch.testing.assert_close(after[:, 1:], before[:, 1:], rtol=0, atol=0)
    with torch.no_grad():
        net.act.current_gain.sub_(current_gradient)
    attenuated, _ = motor_project_concepts(net.act, state, encoded=encoded)
    assert (attenuated[:, 1, 0] < after[:, 1, 0]).any()
    no_previous, _ = motor_project_concepts(net.act, state._replace(previous=None), encoded=encoded)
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


def test_realized_byte_error_is_independent_of_prompt_omission():
    from types import MethodType, SimpleNamespace
    from Layers import Error, RadixLayer
    from Models import BasicModel
    from SentencePath import answer_cost
    from What import WhatAnswer, What

    active = torch.ones(3, dtype=torch.bool)
    valid = torch.ones(3, 2, 1, dtype=torch.bool)
    hidden = torch.tensor([[False, False], [False, True], [True, True]])
    store = RadixLayer(8, initial_cap=8)
    model = SimpleNamespace(
        training=True, perceptualSpace=SimpleNamespace(percept_store=store),
        inputSpace=SimpleNamespace(data=SimpleNamespace(what=lambda question: WhatAnswer(question, 'a'))),
        _omission_targets=dict(counted=valid, draw=SimpleNamespace(words=hidden, forms=hidden[..., None])))
    model._set_answer_silence_mask = MethodType(BasicModel._set_answer_silence_mask, model)
    model._output_target_cost = MethodType(BasicModel._output_target_cost, model)
    questions = [What.present(i) for i in range(3)]
    amounts = torch.zeros(3, 1, 256)
    amounts[:, 0, ord('a')] = .25
    amounts.requires_grad_()
    output = SimpleNamespace(actual=torch.zeros(3, 1), byte_amounts=amounts)
    registry = Error(row_mask=active)
    costs = answer_cost(model, output, {}, questions, active, registry)
    torch.testing.assert_close(costs, costs[0].expand_as(costs), rtol=0, atol=0)
    torch.testing.assert_close(registry.total(objective='output'), costs)
    gradient, = torch.autograd.grad(costs.sum(), amounts)
    assert (gradient[:, 0, ord('a')] < 0).all()
    torch.testing.assert_close(gradient, gradient[:1].expand_as(gradient), rtol=0, atol=0)


def test_unattended_stream_retains_its_previous_observation():
    from SentenceAttends import LookInputs
    original = torch.rand(2, 3, 2)
    latest = torch.rand_like(original)
    inputs = LookInputs.of(None, latest, latest, latest, torch.zeros(2, 2), None, original, None)
    old = torch.rand_like(original)
    new = torch.rand_like(old)
    inputs = inputs._replace(state=inputs.state._replace(symbols=old))
    after = inputs._replace(state=inputs.state._replace(previous=latest, symbols=new))
    retained = after.stands(inputs, torch.tensor([False, True]))
    torch.testing.assert_close(retained.previous[0], original[0])
    torch.testing.assert_close(retained.previous[1], latest[1])
    torch.testing.assert_close(retained.state.symbols[0], old[0])
    torch.testing.assert_close(retained.state.symbols[1], new[1])


def test_motor_credit_compares_the_final_answer_to_the_untouched_canvas(monkeypatch):
    """With no remember operator and a single stream, the output error is
    found once at the sentence's end, for all the strokes together against
    the canvas none had touched (ff2fec1326): both strokes share it."""
    from types import SimpleNamespace
    import Output
    from SentenceAttends import Attends
    from SentenceCredit import segment_score_function
    from Understanding import MotorCortex
    from What import WhatAnswer, What

    seen = []
    def render(model, derivation, field):
        assert not torch.is_grad_enabled()
        seen.append(field.motor_activity.flatten().tolist())
        return Output.AnswerConstruction(actual=None, derivation=derivation)

    def score(rendered, values):
        assert values == ['a']
        strokes = int(rendered.answer_field.motor_activity.sum())
        return torch.tensor([4., .25, .5])[strokes:strokes + 1]

    monkeypatch.setattr(Output, 'single_output', render)
    language = SimpleNamespace(TREE_OPERATORS=('act',), not_trying_cost=2.)
    data = SimpleNamespace(what=lambda q: WhatAnswer(q, 'a'))
    model = SimpleNamespace(attention=SimpleNamespace(control=language), inputSpace=SimpleNamespace(data=data),
                            _sentence_answer_questions=(What.supervised(0),), _output_target_cost=score)
    chooser = SimpleNamespace(fragment_kinds=(), _tree_menu_columns=torch.tensor([2]))
    path = Attends(model, SimpleNamespace(chooser=chooser), 0, torch.tensor([True]))
    path._motor_output = True
    path._round_count = 3
    path._painted = (None, None, None, torch.tensor([2]))
    history = SimpleNamespace(action=torch.tensor([[2], [2], [1]]), failed=torch.zeros(3, 1, dtype=torch.bool),
                              eligible=torch.ones(3, 1, dtype=torch.bool), proposal=torch.full((3, 1), 3.))
    path._compose_rounds = SimpleNamespace(history=history)
    activity = torch.ones(1, 1, 2, requires_grad=True)
    field = MotorCortex(torch.tensor([0]), torch.ones(1, 1, 2, 2), torch.zeros(1, 2, 2),
                        torch.zeros(1, 2, 2), None, motor_activity=activity)
    path._answer_construction = Output.AnswerConstruction(actual=None, derivation=None, answer_field=field,
                                                         byte_amounts=torch.zeros(1, 2, 256))
    path._answer_charge = torch.tensor([1.])
    difference, mask = path.clause_credit(0.)
    assert seen == [[0., 0.]]
    assert not hasattr(path, '_answer_construction')
    torch.testing.assert_close(difference, torch.tensor([[-7., -7., 0.]]))
    logits = torch.zeros(3, 3, requires_grad=True)
    probabilities = logits.softmax(-1).gather(1, history.action).T
    policy, _ = segment_score_function(probabilities, history.proposal.T, mask, difference)
    policy.sum().backward()
    assert logits.grad[0, 2] < 0 and logits.grad[1, 2] < 0
    assert not logits.grad[2].any() and activity.grad is None


def test_candidate_inverse_preserves_held_rows_and_recovers_unnamed_activity():
    from SigmaPi4 import SparseSigma4
    # The first receptive field overlaps both others. Its known contribution
    # must be removed before the two unnamed inputs are recoverable.
    weights = torch.tensor([[.6, 1., 0.], [.8, 0., 1.]])
    sigma = SparseSigma4(3, 3, 2, n_candidates=2)
    sigma.full_start = 1
    sigma.select([0], torch.tensor([[0, -1]]))
    with torch.no_grad():
        # The specified drive uses just the positive matrix. Clear the
        # independently initialized negative lane for this linear system.
        sigma.candidate_weight.copy_(weights)
        sigma.candidate_against.zero_()
    source = torch.tensor([[.75, .5], [.25, 0.], [0., .625]])
    activity = torch.zeros_like(source)
    activity[0] = source[0]
    activity.requires_grad_()
    drive = (weights @ source).T.requires_grad_()
    recovered = sigma._complete_inverse(activity, torch.cat((activity[:1], drive.T)), range(3), None, None)
    torch.testing.assert_close(recovered, source)
    held_grad, candidate_grad = torch.autograd.grad(recovered.square().sum(), (activity, drive))
    assert held_grad[0].abs().sum() > 0 and candidate_grad.abs().sum() > 0


def test_dense_motor_query_can_run_without_sparse_delay():
    from test_attention_look_act import _networks, _state
    networks = _networks()
    state = _state()
    assert state.previous is None
    symbols = torch.rand_like(state.symbols, requires_grad=True)
    state = state._replace(symbols=symbols)
    encoded = networks.shared(state)
    concepts, _ = motor_project_concepts(networks.act, state, encoded=encoded)
    gradient, = torch.autograd.grad(concepts[:, -3:].sum(), symbols)
    assert gradient[:, -3:].abs().sum() > 0
