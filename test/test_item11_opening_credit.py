"""Credit stays local to simultaneous evidence and supervised output."""
from types import SimpleNamespace as NS

import torch

from IntuitionField import associate_opening, learn_pairs
from SentenceAttends import Attends


def test_coincidence_excludes_location_disjoint_intervals_and_frozen_seats():
    weights = torch.eye(3, 5) * .25
    sigma = NS(candidate_weight=weights, candidate_against=weights.clone(),
               candidate_start=4, n_candidates=3)
    raw = torch.zeros(5, 2, 2, 2)
    raw[0, 0, 0, 0] = raw[1, 0, 1, 0] = 1.
    raw[2, 1, 0, 0] = raw[3, 1, 1, 0] = 1.
    raw[4, :, 1, 0] = 1.
    perception = NS(keys=[('bp', i) for i in range(5)], values=raw)
    owner = NS(order_zero=sigma, _percept_field=perception, _frozen_rows=lambda: {4},
               basic_percepts=NS(place_rows={4}, where_seats=set()))
    model = NS(_concept_owner=lambda: owner, _paired_openings=[],
               where_registry=NS(slices={'text': (0, 4), 'scene': (4, 9)}))
    field = NS(where=torch.tensor([[[0, 2], [4, 5]]]*2), evidence=raw,
               when=torch.tensor([[[0, 2], [1, 2]], [[0, 1], [1, 2]]]))
    associate_opening(model, field)
    before = weights.clone()
    learn_pairs(owner, model._paired_openings)
    assert torch.equal(weights[[0, 2]], before[[0, 2]])
    assert weights[1, 0] > 0 and weights[1, 1] > 0 and not weights[1, 2:].any()
    assert (weights.sum(1) + sigma.candidate_against.sum(1) <= 1.).all()


def test_silent_done_penalizes_stopping_without_forcing_blind_act():
    from types import SimpleNamespace
    from SentenceCredit import segment_score_function
    from Understanding import MotorCortex
    from What import What, WhatAnswer
    import Output

    language = SimpleNamespace(TREE_OPERATORS=('act',), not_trying_cost=2., learned_legality=False)
    data = SimpleNamespace(what=lambda q: WhatAnswer(q, 'a'))
    model = SimpleNamespace(languageSpace=language, inputSpace=SimpleNamespace(data=data),
                            _sentence_answer_questions=(What.supervised(0),))
    chooser = SimpleNamespace(fragment_kinds=(), _tree_menu_columns=torch.tensor([2]))
    path = Attends(model, SimpleNamespace(chooser=chooser), 0, torch.tensor([True]))
    path._motor_output = True
    path._round_count = 2
    path._painted = (None, None, None, torch.tensor([0]))
    history = SimpleNamespace(
        action=torch.tensor([[0], [1]]),
        failed=torch.zeros(2, 1, dtype=torch.bool),
        eligible=torch.ones(2, 1, dtype=torch.bool),
        proposal=torch.full((2, 1), 3.),
    )
    path._compose_rounds = SimpleNamespace(history=history)
    field = MotorCortex(
        torch.tensor([0]), torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 2),
        torch.full((1, 1, 2), -1, dtype=torch.long), None, motor_activity=torch.zeros(1, 1, 2),
    )
    path._answer_construction = Output.AnswerConstruction(actual=None, derivation=None, answer_field=field,
                                                         byte_amounts=None)
    path._answer_charge = torch.tensor([3.])
    difference, mask = path.clause_credit(0.)
    torch.testing.assert_close(difference, torch.tensor([[0., 3.]]))
    logits = torch.zeros(2, 3, requires_grad=True)
    probabilities = logits.softmax(-1).gather(1, history.action).T
    policy, _ = segment_score_function(probabilities, history.proposal.T, mask, difference)
    policy.sum().backward()
    assert not logits.grad[0].any()
    assert logits.grad[1, 1] > 0
    assert logits.grad[1, 0] < 0 and logits.grad[1, 2] < 0


def test_motor_inverse_keeps_a_small_full_row_command():
    from SigmaPi4 import SparseSigma4
    sigma = SparseSigma4(4, 2, 2, symbols=None, n_candidates=2)
    sigma.full_start = 0
    with torch.no_grad():
        sigma.candidate_weight.zero_()
        sigma.candidate_against.zero_()
        sigma.candidate_weight[:, :2].copy_(torch.eye(2) * 1.e-5)
    command = torch.tensor([[1.e-5], [0.]], requires_grad=True)
    result = sigma._complete_inverse(torch.zeros(2, 1), command, [0, 1], None, None)
    torch.testing.assert_close(result, torch.tensor([[1.], [0.]]))
    result.sum().backward()
    assert torch.isfinite(command.grad).all()


def test_motor_gradient_limit_scales_with_amp_and_preserves_nonfinite():
    from SigmaPi4 import SparseSigma4
    sigma = SparseSigma4(4, 2, 2, symbols=None, n_candidates=2)
    for param in (sigma.candidate_weight, sigma.candidate_against):
        param.grad = torch.tensor([[1., -1., .125, float('inf')]] * 2)
    sigma.bound_motor_gradients(2.)
    for param in (sigma.candidate_weight, sigma.candidate_against):
        torch.testing.assert_close(param.grad, torch.tensor([[.25, -.25, .125, float('inf')]] * 2))


def test_chooser_entropy_is_finite_with_masked_actions_and_prevents_collapse():
    from SentenceCredit import chooser_entropy

    logits = torch.tensor([[[8.0, -torch.inf, 0.0, 0.0]]])
    logits = logits.clone().detach().requires_grad_(True)
    mask = torch.tensor([[True]])
    entropy = chooser_entropy(logits, mask)
    (-0.1 * entropy).sum().backward()
    assert torch.isfinite(entropy).all() and torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 1].item() == 0.0
    assert logits.grad[0, 0, 0] > 0
    assert logits.grad[0, 0, 2] < 0 and logits.grad[0, 0, 3] < 0


def test_untouched_motor_noise_is_bounded_above_silence(tmp_path, monkeypatch):
    from Output import AnswerConstruction
    from SentenceField import answer_charge
    from Understanding import MotorCortex
    from test_item17_places import model_for

    model = model_for(tmp_path, monkeypatch)
    try:
        empty_motor = MotorCortex(
            concept_ids=torch.zeros(1, dtype=torch.long),
            evidence=torch.zeros(1, 1, 1, 2),
            where=torch.full((1, 1, 2), -1, dtype=torch.long),
            when=torch.full((1, 1, 2), -1, dtype=torch.long),
            percepts=None,
            motor_activity=torch.zeros(0, 1, 1),
        )
        untouched = AnswerConstruction(
            actual=torch.zeros(1, 0),
            derivation=(),
            trace=({'operation': 'output:single'},),
            byte_amounts=torch.zeros(1, 5, 256),
            answer_field=empty_motor,
        )
        c_untouched = float(model._output_target_cost(untouched, ['hello'])[0].detach())
        c_spaces = float(answer_charge(model, torch.zeros(1, 5, 256), 'hello')[0].detach())
        assert c_spaces < c_untouched < 5.0
    finally:
        model.End()


def test_silent_emission_loss_applies_only_to_silent_episodes_and_never_forces_done():
    logits = torch.zeros(2, 3, 3, requires_grad=True)
    # Row 0 (has words): [look, act, done]; round 0 stays untouched, round 1 boosts act, round 2 (before=1) has 0 grad.
    # Row 1 (no words): [act, look, done]; round 0 boosts act, rounds 1-2 (before=1) have 0 grad.
    actions = torch.tensor([[0, 2, 1], [2, 0, 1]])
    eligible = torch.tensor([[True, True, True], [True, True, True]])
    columns = dict(logits=logits, action=actions, eligible=eligible, failed=torch.zeros_like(actions).bool())
    model = NS(languageSpace=NS(TREE_OPERATORS=('act',)), round_reverse_rules=False,
               _sentence_answer_questions=('hello', 'hello'),
               inputSpace=NS(data=NS(what=lambda q: NS(available=True, what=q))))
    path = NS(_motor_output=True, _round_count=3, model=model, round_column=columns.get,
              _painted=(None, None, None, torch.tensor([1, 1])),
              _walk_state=NS(live=torch.tensor([[True], [False]])),
              walk=NS(chooser=NS(fragment_kinds=())), present=torch.ones(2, dtype=torch.bool))
    Attends.silent_emission_loss(path).sum().backward()
    assert not logits.grad[0, 0].any()
    assert logits.grad[0, 1, 2] < 0 and logits.grad[0, 1, 0] > 0 and logits.grad[0, 1, 1] > 0
    assert not logits.grad[0, 2].any()
    assert logits.grad[1, 0, 2] < 0 and logits.grad[1, 0, 1] > 0
    assert not logits.grad[1, 1:].any()


def test_naming_requires_repeated_mutually_unique_partners(monkeypatch):
    import GroundedSequence as sequence
    from Memory import SYMBOL

    assigned = []
    owner = NS(_word_definition_ids=lambda: {10, 11},
               _concept_allocator=NS(brought={20: 20, 21: 21}),
               basic_percepts=NS(is_value=lambda atom: True),
               concept_id_at_row=lambda row: row,
               definitions=NS(objects=lambda word: (), words=lambda obj: ()),
               interpret=NS(define=lambda word, obj: assigned.append((word, obj))))
    pairs = {}
    store = NS(parts=NS(transition_rows=lambda: pairs.keys(), reference_pairs=lambda rows: pairs),
               index_of_row=lambda name: name, referent=torch.tensor([[SYMBOL, i] for i in range(22)]))
    model = NS(_concept_owner=lambda: owner, symbolSpace=NS(ltm_store=store))
    monkeypatch.setattr(sequence, 'observed', lambda model: (20,))

    def practice(edges):
        pairs.clear()
        pairs.update({i: ((None, a), (None, b)) for i, (a, b) in enumerate(edges)})
        sequence.consolidate_naming(model)

    repeated = [(10, 20), (20, 10)] * 2
    practice(repeated[:-1])
    practice(repeated + [(11, 20)])
    practice(repeated + [(10, 21)])
    owner._online_learning_frozen = True
    practice(repeated)
    owner._online_learning_frozen = False
    owner.definitions.objects = lambda word: (21,)
    practice(repeated)
    assert not assigned
    owner.definitions.objects = lambda word: ()
    practice(repeated)
    assert assigned == [(10, 20)]


def test_motor_babbling_explores_in_train_and_stays_deterministic_in_eval(tmp_path, monkeypatch):
    from CognitiveState import CognitiveState
    from test_motor_cortex import _known_rows, _small_model
    from test_item17_places import nominate

    model = _small_model(tmp_path, monkeypatch)
    try:
        nominate(model, ('alpha', 'beta'))
        owner = model._concept_owner()
        mnet = model.motor_network
        assert mnet.motor_temperature == 1.0
        V = int(owner.nVectors)
        rows = _known_rows(model)
        opened = torch.zeros(1, V, 2)
        opened[0, rows[0], 0] = 0.8
        tail = torch.full((1, 4, 2), 0.25)
        cog = CognitiveState.from_open(opened, bind_slots=4)
        cog = cog._replace(symbols=torch.cat((opened, tail), dim=1), primed=torch.cat((opened, tail), dim=1))
        with torch.no_grad():
            mnet.tail_scale.fill_(0.05)
        encoded = model.shared_encoding(cog)
        grid = model.where_registry.grid[:4]
        count = torch.zeros(1, dtype=torch.long)

        mnet.eval()
        p_eval1, a_eval1, w_eval1 = mnet.stroke(
            owner, cog, encoded=encoded, count=count, capacity=8, acting=torch.tensor([True]), text_grid=grid)
        p_eval2, a_eval2, w_eval2 = mnet.stroke(
            owner, cog, encoded=encoded, count=count, capacity=8, acting=torch.tensor([True]), text_grid=grid)
        assert torch.equal(p_eval1, p_eval2)
        torch.testing.assert_close(a_eval1, a_eval2, rtol=0, atol=0)
        torch.testing.assert_close(w_eval1, w_eval2, rtol=0, atol=0)

        mnet.train()
        seen_top = set()
        for _ in range(32):
            mnet.zero_grad(set_to_none=True)
            p, a, w = mnet.stroke(
                owner, cog, encoded=encoded, count=count, capacity=8, acting=torch.tensor([True]), text_grid=grid)
            seen_top.add(int(p[0, 0, 0]))
            torch.testing.assert_close(w, w_eval1, rtol=0, atol=0)
        assert len(seen_top) > 1
        a.sum().backward()
        assert mnet.stages[0].pi.raw.grad is not None and bool(mnet.stages[0].pi.raw.grad.ne(0).any())
        assert mnet.tail_scale.grad is not None and bool(mnet.tail_scale.grad.ne(0).any())

        saved_temp = mnet.motor_temperature
        try:
            mnet.motor_temperature = 0.0
            p0, a0, _ = mnet.stroke(
                owner, cog, encoded=encoded, count=count, capacity=8, acting=torch.tensor([True]), text_grid=grid)
            p1, a1, _ = mnet.stroke(
                owner, cog, encoded=encoded, count=count, capacity=8, acting=torch.tensor([True]), text_grid=grid)
            assert torch.equal(p0, p1)
            torch.testing.assert_close(a0, a1, rtol=0, atol=0)
        finally:
            mnet.motor_temperature = saved_temp
    finally:
        model.End()


def test_clause_credit_normalize_answer_preserves_illegal_and_round_costs():
    from Understanding import MotorCortex
    from What import What, WhatAnswer
    import Output

    language = NS(TREE_OPERATORS=('act',), not_trying_cost=128., illegal_operator_cost=0.25, learned_legality=True)
    data = NS(what=lambda q: WhatAnswer(q, 'a'))
    model = NS(languageSpace=language, inputSpace=NS(data=data), _sentence_answer_questions=(What.supervised(0),))
    chooser = NS(fragment_kinds=(), _tree_menu_columns=torch.tensor([2]))
    path = Attends(model, NS(chooser=chooser), 0, torch.tensor([True]))
    path._motor_output = True
    path._round_count = 3
    path._painted = (None, None, None, torch.tensor([0]))
    history = NS(
        action=torch.tensor([[0], [3], [1]]),
        failed=torch.tensor([[False], [True], [False]]),
        eligible=torch.ones(3, 1, dtype=torch.bool),
        proposal=torch.full((3, 1), 2.),
    )
    path._compose_rounds = NS(history=history)
    field = MotorCortex(
        torch.tensor([0]), torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 2),
        torch.full((1, 1, 2), -1, dtype=torch.long), None, motor_activity=torch.zeros(1, 1, 2),
    )
    const = Output.AnswerConstruction(actual=None, derivation=None, answer_field=field, byte_amounts=None)
    round_c = 1.0 / 64.0
    path._answer_construction = const
    path._answer_charge = torch.tensor([64.])
    raw, _ = path.clause_credit(round_c, normalize_answer=False)
    path._answer_construction = const
    norm, _ = path.clause_credit(round_c, normalize_answer=True)
    torch.testing.assert_close(raw, torch.tensor([[3 * round_c, 0.25 + 2 * round_c, 64.0 + round_c]]))
    torch.testing.assert_close(norm, torch.tensor([[3 * round_c, 0.25 + 2 * round_c, 1.0 + round_c]]))


def test_silent_emission_loss_explore_avoids_suppressed_alternatives():
    logits = torch.tensor([[[0., 0., 0., 0.], [0., -10., 0., 0.], [0., 0., 0., 0.]]], requires_grad=True)
    actions = torch.tensor([[0, 2, 1]])
    columns = dict(logits=logits, action=actions, eligible=actions.ge(0), failed=torch.zeros_like(actions).bool())
    model = NS(languageSpace=NS(TREE_OPERATORS=('act',), not_trying_cost=8.), round_reverse_rules=False,
               _sentence_answer_questions=('a',), inputSpace=NS(data=NS(what=lambda q: NS(available=True, what=q))))
    chooser = NS(fragment_kinds=(), _tree_menu_columns=torch.tensor([2]))
    path = NS(model=model, walk=NS(chooser=chooser), round_column=columns.get,
              _walk_state=NS(live=torch.ones(1, 1, dtype=torch.bool)),
              _motor_output=True, _painted=(), _round_count=3, present=torch.tensor([True]),
              _answer_charge=torch.tensor([8.]))
    Attends.silent_emission_loss(path).sum().backward()
    assert logits.grad[0, 1, 2] > 0
    assert abs(float(logits.grad[0, 1, 1])) < 1e-3 * abs(float(logits.grad[0, 1, 0]))


def test_segment_score_function_caps_off_policy_importance_ratio():
    from SentenceCredit import segment_score_function

    p = torch.tensor([[0.5, 0.25]], requires_grad=True)
    mask = torch.ones_like(p, dtype=torch.bool)
    diff = torch.ones_like(p)
    out_on_default, _ = segment_score_function(p, 1.0 / p.detach(), mask, diff)
    out_on_uncapped, _ = segment_score_function(p, 1.0 / p.detach(), mask, diff, max_ratio=None)
    torch.testing.assert_close(out_on_default, out_on_uncapped, rtol=0, atol=0)
    _, details = segment_score_function(p, torch.tensor([[6.0, 10.0]]), mask, diff, max_ratio=2.0)
    torch.testing.assert_close(details['scale'] * p.detach(), torch.tensor([[2.0, 2.0]]))
