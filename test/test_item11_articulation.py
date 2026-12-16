"""The response is learned on native identities, independently of the grader."""
from types import SimpleNamespace as NS

import torch

from Articulation import opening
from MotorCortex import empty_canvas


def setup_reader():
    definitions = NS(objects=lambda w: (14,) if w == 10 else (),
                     words=lambda o: (10,) if o == 14 else ())
    owner = NS(_concept_allocator=NS(brought={0: 0, 1: 1, 2: 2, 3: 4}),
               _word_definition_ids=lambda: {10, 11, 12}, symbol_seat=lambda i: i - 10,
               definitions=definitions, basic_percepts=NS(is_value=lambda p: p == 3),
               interpret=NS(word_for_form={'oak': 10, 'elm': 11}.get))
    return NS(_concept_owner=lambda: owner, outputSpace=NS(motor_network=NS(
        rows=5, selection=torch.nn.Parameter(torch.zeros(5, 2)))), inputSpace=NS())


def test_credit_is_local_and_context_transfers_to_a_new_pair():
    model = setup_reader()
    symbols = torch.tensor([[12, 10], [10, -1]])
    path = opening(model, symbols, symbols >= 0)
    # Completely indifferent before practice, even with available vocabulary.
    broad = torch.rand(4, 2)
    torch.testing.assert_close(path.activity(broad), broad, rtol=0, atol=0)
    model.inputSpace.data = NS(what=lambda text: NS(available=True, what=text))
    model._sentence_answer_questions = ('oak', '')
    path.loss(model).sum().backward()
    grad = model.outputSpace.motor_network.selection.grad
    assert grad[2, 1] < 0 and grad[0, 0] > 0
    assert not grad[[1, 3, 4]].any()
    # The context raises a new co-present name, even without a question.
    with torch.no_grad():
        model.outputSpace.motor_network.selection.sub_(grad * 1e-6)
    del model.inputSpace.data
    cues = torch.tensor([[12, 11], [11, -1]])
    other = opening(model, cues, cues >= 0)
    assert other.scores[0, 1] > other.scores[1, 0]


def test_unread_word_has_no_motor_shortcut_and_only_its_own_stroke_spends_it():
    model = setup_reader()
    with torch.no_grad():
        model.outputSpace.motor_network.selection[0, 0] = .002
    cues = torch.tensor([[10], [-1]])
    model.inputSpace._scene_value_reading = torch.tensor([[-1], [3]]), None
    path = opening(model, cues, cues >= 0)
    assert path.sensory.tolist() == [[False], [True]]
    activity = path.with_reading(torch.zeros_like(path.live)).activity(torch.zeros(4, 2))
    assert not activity[:, 0].any()
    assert activity[0, 1] == activity[3, 1] > 0
    assert not activity[1:3, 1].any()
    canvas = empty_canvas(2, 2, 1, device=cues.device, dtype=torch.float32)
    canvas[0][:, 0, 0] = torch.tensor([0, 1])
    canvas[1][:, 0, 0] = 1
    pressure = path.pressure(canvas)
    assert pressure[0, 0] < 0 < pressure[1, 0]


def test_unsupported_target_does_not_teach_silence():
    model = setup_reader()
    model._sentence_answer_questions = ('unseen', None)
    model.inputSpace.data = NS(what=lambda text: NS(available=text is not None, what=text))
    cues = torch.tensor([[10], [11]])
    path = opening(model, cues, cues >= 0)
    path.loss(model).sum().backward()
    assert not model.outputSpace.motor_network.selection.grad.any()


def test_blind_stroke_gets_no_reward_for_replacing_noise(monkeypatch):
    import Output
    from SentenceAttends import Attends
    from Understanding import MotorCortex

    # Same cost after a blind stroke, a look alone and an actual push.
    actions = torch.tensor([[3, 1, 1], [0, 3, 1], [0, 2, 3]])
    columns = dict(action=actions, failed=torch.zeros_like(actions, dtype=torch.bool),
                   proposal=torch.ones_like(actions))
    data = NS(what=lambda q: NS(available=True, what=q))
    language = NS(not_trying_cost=8., TREE_OPERATORS=('act',))
    model = NS(languageSpace=language, inputSpace=NS(data=data),
               _sentence_answer_questions=('a', 'b', 'c'),
               _output_target_cost=lambda *_: torch.full((3,), 2.5))
    chooser = NS(fragment_kinds=(), _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    path = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
              decision_column=lambda key: actions[:, :-1].eq(2),
              _walk_state=NS(live=torch.ones(3, 1, dtype=torch.bool)),
              _painted=(None, None, None, torch.ones(3)))
    field = MotorCortex(torch.tensor([0]), torch.ones(1, 3, 1, 2), torch.zeros(3, 1, 2),
                        torch.zeros(3, 1, 2), None, motor_activity=torch.ones(1, 3, 1))
    construction = Output.AnswerConstruction(actual=None, derivation=None, answer_field=field,
                                              byte_amounts=torch.zeros(3, 1, 256))
    monkeypatch.setattr(Output, 'single_output', lambda *_: construction)
    delta = Attends._answer_returns(path, construction, torch.full((3,), 8.))
    torch.testing.assert_close(delta, torch.tensor([[0., 0., 0.], [0., 0., 0.], [0., 0., -12.]]))


def test_failed_or_missing_read_does_not_earn_a_blind_stroke():
    from SentenceAttends import Attends

    # Failed look, skipped push, failed push, poor act after a push and
    # useful act after a push. Only the last stroke earns repetition.
    actions = torch.tensor([[0, 3, 1, 1], [0, 3, 1, 1], *([[0, 2, 3, 1]] * 3)])
    logits = torch.zeros(5, 4, 4, requires_grad=True)
    failed = torch.zeros_like(actions, dtype=torch.bool)
    failed[0, 0] = failed[2, 1] = True
    columns = dict(logits=logits, action=actions, eligible=actions.ge(0), failed=failed)
    language = NS(TREE_OPERATORS=('act',), not_trying_cost=8.)
    data = NS(what=lambda q: NS(available=True, what=q))
    model = NS(languageSpace=language, round_reverse_rules=False,
               _sentence_answer_questions=tuple('abcde'), inputSpace=NS(data=data))
    chooser = NS(fragment_kinds=(), _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    path = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
              decision_column=lambda key: (actions.eq(2) & ~failed)[:, :-1],
              _walk_state=NS(live=torch.ones(5, 1, dtype=torch.bool)),
              _motor_output=True, _painted=(), _round_count=4, present=actions[:, 0].eq(0),
              _answer_charge=torch.tensor([8., 8., 8., 9., 4.]))
    Attends.silent_emission_loss(path).sum().backward()
    assert not logits.grad[actions.ne(3)].any()
    assert logits.grad[0, 1, 0] < 0 < logits.grad[0, 1, 3]
    assert logits.grad[1, 1, 2] < 0 < logits.grad[1, 1, 3]
    assert logits.grad[2, 2, 2] < 0 < logits.grad[2, 2, 3]
    assert logits.grad[3, 2, 3] > 0 > logits.grad[4, 2, 3]


def test_a_look_that_would_overwrite_the_pending_word_teaches_enqueue():
    from SentenceAttends import Attends
    # No stroke, no voluntary stop and no push. The look at the first
    # round has no pending word. Each later look would displace one.
    actions = torch.zeros(1, 3, dtype=torch.long)
    logits = torch.zeros(1, 3, 4, requires_grad=True)
    columns = dict(logits=logits, action=actions, eligible=actions.ge(0), failed=actions.bool())
    chooser = NS(fragment_kinds=(), _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    model = NS(languageSpace=NS(TREE_OPERATORS=('act',)), round_reverse_rules=False,
               _sentence_answer_questions=('a',), inputSpace=NS(data=NS(what=lambda q: NS(available=True, what=q))))
    path = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
              decision_column=lambda key: actions[:, :-1].bool(), _walk_state=NS(live=actions.ge(0)),
              _motor_output=True, _painted=(), _round_count=3, present=torch.tensor([True]))
    Attends.silent_emission_loss(path).sum().backward()
    assert not logits.grad[0, 0].any()
    assert (logits.grad[0, 1:, 2] < 0).all()
    assert (logits.grad[0, 1:, [0, 1, 3]] > 0).all()


def test_pending_gain_learns_only_on_buffered_units():
    from AttentionNetwork import AttentionNetwork
    attention = NS(pending_gain=torch.nn.Parameter(torch.zeros(())))
    scores = torch.zeros(2, 4)
    pending = torch.tensor([True, False])
    column = torch.tensor([2])
    def read():
        return AttentionNetwork.pending_scores(attention, scores, column, pending)
    assert torch.equal(read(), scores)
    loss = -read().log_softmax(-1)[0, 2]
    loss.backward()
    assert attention.pending_gain.grad < 0
    torch.optim.Adam([attention.pending_gain], lr=5e-4).step()
    assert 0 < read()[0, 2] < .005
    assert read().count_nonzero() == 1


def test_single_sleep_claim_cannot_consume_two_sentence_streams():
    from Models import BasicModel
    claim = torch.rand(1, 1, 8)
    owner = NS(answer_attention=NS(consume=lambda idea, content, **kw: idea + content[:, None]),
               perceptualSpace=NS(subspace=None), _answer_attention_step=lambda *args, **kw: None,
               _answer_attention_obs={'content': torch.ones(2, 8)})
    assert BasicModel._generation_read(owner, claim) is claim
    assert owner._answer_attention_obs is None
    owner._answer_attention_obs = {'content': torch.ones(1, 8)}
    assert torch.equal(BasicModel._generation_read(owner, claim), claim + 1)


def test_short_decision_history_keeps_last_receipt():
    from SentenceAttends import Attends
    path = NS(_walk_state=NS(live=torch.ones(2, 1, dtype=torch.bool)),
              decision_column=lambda name: torch.tensor([[True], [False]]))
    assert Attends._unread_text(path, torch.zeros(2, 4)).tolist() == [
        [True, False, False, False], [True, True, True, True]]


def test_progress_scores_have_no_initial_policy_and_train_separately():
    from AttentionNetwork import AttentionNetwork
    owner = NS(progress_menu=torch.nn.Parameter(torch.zeros(3, 6)))
    scores = torch.randn(4, 6)
    unread, accepted, painted = torch.eye(4, dtype=torch.bool)[:3]
    def read():
        return AttentionNetwork.progress_scores(owner, scores, unread, accepted, painted)
    assert torch.equal(read(), scores)
    read()[1, 4].backward()
    assert owner.progress_menu.grad.count_nonzero() == 1
    assert owner.progress_menu.grad[1, 4] > 0
    torch.optim.Adam([owner.progress_menu], lr=.0005).step()
    adjusted = read()
    assert (adjusted != scores).sum() == 1
    assert 0 < scores[1, 4] - adjusted[1, 4] < .04


def test_unread_drive_requires_the_positively_scored_word_in_this_sentence():
    model = setup_reader()
    with torch.no_grad():
        model.outputSpace.motor_network.selection[1, 0] = .001
    words = torch.tensor([[10, 11], [10, 11], [10, 11], [10, 11]])
    live = words >= 0
    path = opening(model, words, live)
    accepted = torch.tensor([[True, False], [False, True], [True, False], [True, False]])
    live[2, 1] = False
    path.sensory[3, 1] = True
    assert path.unread(live, accepted).tolist() == [True, False, False, False]
    assert not path.with_reading(accepted).live[0, 1]


def test_past_question_does_not_offer_its_present_words_as_lexical_answers():
    from What import What
    model = setup_reader()
    model._sentence_answer_questions = (What.past(1), What.supervised(1))
    words = torch.tensor([[10, 11], [10, 11]])
    path = opening(model, words, words >= 0)
    assert path.live.tolist() == [[False, False], [True, True]]


def test_placed_echo_cannot_teach_silence_on_neighbouring_words():
    from What import PlacedText
    model = setup_reader()
    model.inputSpace.data = NS(what=lambda text: NS(available=True, what=text))
    model._sentence_answer_questions = (PlacedText('elm', 4),)
    words = torch.tensor([[10, 11]])
    path = opening(model, words, words >= 0)
    path.loss(model).sum().backward()
    direct = model.outputSpace.motor_network.selection.grad[:, 0]
    assert direct[0] == 0 and direct[1] < 0


def test_confident_competing_words_preserve_relative_odds_after_push():
    model = setup_reader()
    symbols = torch.tensor([[10, 11, 12]])
    path = opening(model, symbols, symbols >= 0)._replace(scores=torch.tensor([[16., 24., 32.]]))
    read = path.with_reading(torch.tensor([[True, True, False]]))
    assert torch.equal(read.drive(), torch.tensor([[-8., 0., 0.]]).exp() * read.live)
    assert read.activity(torch.zeros(4, 1))[1] == 1
    assert torch.equal(path.with_reading(~path.live).drive(), torch.zeros_like(path.scores))
    single = path.with_reading(torch.tensor([[True, False, False]]))
    assert single.drive()[0, 0] == path.scores[0, 0].tanh()
