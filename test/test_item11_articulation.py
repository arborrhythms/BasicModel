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
    return NS(_concept_owner=lambda: owner, motor_network=NS(
        rows=5, selection=torch.nn.Parameter(torch.zeros(5, 2))), inputSpace=NS())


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
    grad = model.motor_network.selection.grad
    assert grad[2, 1] < 0 and grad[0, 0] > 0
    assert not grad[[1, 3, 4]].any()
    # The context raises a new co-present name, even without a question.
    with torch.no_grad():
        model.motor_network.selection.sub_(grad * 1e-6)
    del model.inputSpace.data
    cues = torch.tensor([[12, 11], [11, -1]])
    other = opening(model, cues, cues >= 0)
    assert other.scores[0, 1] > other.scores[1, 0]


def test_unread_word_has_no_motor_shortcut_and_only_its_own_stroke_spends_it():
    model = setup_reader()
    with torch.no_grad():
        model.motor_network.selection[0, 0] = .002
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
    assert not model.motor_network.selection.grad.any()


def test_blind_stroke_gets_no_reward_for_replacing_noise(monkeypatch):
    import Output
    from SentenceAttends import Attends
    from Understanding import MotorCortex

    # Equal final cost on both paths. The second stream looked first.
    actions = torch.tensor([[2, 1], [0, 2]])
    columns = dict(action=actions, failed=torch.zeros_like(actions, dtype=torch.bool),
                   proposal=torch.ones_like(actions))
    data = NS(what=lambda q: NS(available=True, what=q))
    language = NS(not_trying_cost=8., TREE_OPERATORS=('act',))
    model = NS(languageSpace=language, inputSpace=NS(data=data),
               _sentence_answer_questions=('a', 'b'),
               _output_target_cost=lambda *_: torch.full((2,), 2.5))
    chooser = NS(fragment_kinds=(), _tree_menu_columns=torch.tensor([2]))
    path = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
              _walk_state=NS(live=torch.ones(2, 1, dtype=torch.bool)),
              _painted=(None, None, None, torch.ones(2)))
    field = MotorCortex(torch.tensor([0]), torch.ones(1, 2, 1, 2), torch.zeros(2, 1, 2),
                        torch.zeros(2, 1, 2), None, motor_activity=torch.ones(1, 2, 1))
    construction = Output.AnswerConstruction(actual=None, derivation=None, answer_field=field,
                                              byte_amounts=torch.zeros(2, 1, 256))
    monkeypatch.setattr(Output, 'single_output', lambda *_: construction)
    delta = Attends._answer_returns(path, construction, torch.full((2,), 8.))
    torch.testing.assert_close(delta, torch.tensor([[0., 0.], [0., -12.]]))


def test_failed_or_missing_read_does_not_earn_a_blind_stroke():
    from SentenceAttends import Attends

    # Failed look then act, successful look then poor act, successful
    # look then useful act. Only the last stroke should earn repetition.
    actions = torch.tensor([[0, 2, 1]] * 3)
    logits = torch.zeros(3, 3, 4, requires_grad=True)
    columns = dict(logits=logits, action=actions, eligible=actions.ge(0),
                   failed=torch.tensor([[True, False, False], [False]*3, [False]*3]))
    language = NS(TREE_OPERATORS=('act',), not_trying_cost=8.)
    data = NS(what=lambda q: NS(available=True, what=q))
    model = NS(languageSpace=language, round_reverse_rules=False,
               _sentence_answer_questions=('a', 'b', 'c'), inputSpace=NS(data=data))
    chooser = NS(fragment_kinds=(), _tree_menu_columns=torch.tensor([2]))
    path = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
              _walk_state=NS(live=torch.ones(3, 1, dtype=torch.bool)),
              _motor_output=True, _painted=(), _round_count=3, present=actions[:, 0].eq(0),
              _answer_charge=torch.tensor([8., 9., 4.]))
    Attends.silent_emission_loss(path).sum().backward()
    assert not logits.grad[:, (0, 2)].any()
    assert logits.grad[0, 1, 0] < 0 < logits.grad[0, 1, 2]
    assert logits.grad[1, 1, 2] > 0 > logits.grad[2, 1, 2]
