"""Credit through the previous observation and rehearsal at lesson boundaries."""

import torch

from Legacy import motor_project_concepts


def test_negative_first_update_does_not_kill_delayed_symbol_credit():
    from test_attention_look_act import _networks, _state

    net = _networks()
    state = _state()
    previous = torch.zeros_like(state.symbols)
    previous[:, 0, 0] = 1.
    state = state._replace(previous=previous)
    encoded = net.shared(state, None)
    gain = net.act.previous_gain
    initial, _ = motor_project_concepts(net.act, state, encoded=encoded)
    g, = torch.autograd.grad(initial[0, 0, 0], gain)
    with torch.no_grad():
        gain.sub_(g / g.norm() * .01)
    after, _ = motor_project_concepts(net.act, state, encoded=encoded)
    assert after[0, 0, 0] > initial[0, 0, 0]
    grad, = torch.autograd.grad(after[0, 0, 0], gain)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_review_keeps_prior_sources_separate_from_form_answers(monkeypatch):
    import pretrain_to_age as runner
    from AgeChart import early_lessons

    lessons = early_lessons('train')
    calls = []
    def observe(model, cases, optimizer, *, previous_input=False):
        calls.append((previous_input, cases))
    monkeypatch.setattr(runner, 'teach', observe)
    runner.rehearse(object(), lessons, 'recognise a form', object())
    assert [past for past, _ in calls] == [False, True] * 8
    for delayed, name in ((True, 'one word'), (False, 'recognise a form')):
        assert tuple(q for past, cases in calls if past == delayed for q in cases) == lessons[name]


def test_candidate_forms_survive_delay_without_any_explicit_nomination(monkeypatch):
    from pathlib import Path
    from data import Data
    from Models import BaseModel
    from ReferenceLedger import ReferenceLedger
    from Salience import rows_asked
    def read(owner):
        current, previous = owner._delay_state('percept')
        count = len(owner.basic_percepts.index)
        return owner.order_zero_field(torch.stack((current[:count], previous[:count]), 2),
                                      range(count), range(owner.order_zero.nOutput)).permute(1, 2, 0, 3)
    from Assessment import present_context
    from AgeChart import early_lessons
    from pretrain_to_age import teach
    from WordIdentity import WordIdentity

    config = Path(__file__).resolve().parents[1] / 'data' / 'MM_early.xml'
    model, _ = BaseModel.from_config(str(config), data=Data())
    model._tensor_peer_while_eager = True
    owner = model._concept_owner()
    def forbidden(*args, **kwargs):
        raise AssertionError('candidate reads must not promote or install a named concept')
    monkeypatch.setattr(ReferenceLedger, 'promote', forbidden)
    assert not hasattr(owner.interpret, 'install_nomination')
    monkeypatch.setattr(owner, 'bring_concept', forbidden)
    original = WordIdentity.read_forms
    def observe(pool, forms):
        before = pool.form_names.clone()
        out = original(pool, forms)
        assert torch.equal(before, pool.form_names)
        return out
    monkeypatch.setattr(WordIdentity, 'read_forms', observe)
    try:
        assert not hasattr(owner, "concept_mint_count")
        case = early_lessons('train')['one word'][0]
        model.begin_presentation()
        present_context(model, case.context * 4)
        first = read(owner)[:, 0].detach().clone()
        assert first.abs().sum() > 0
        present_context(model, [case.text])
        now, previous = read(owner).unbind(1)
        torch.testing.assert_close(first, previous)
        assert not torch.equal(now, previous)
        sigma = owner.order_zero
        restored = rows_asked(sigma, range(len(owner.basic_percepts.index)), previous.transpose(0, 1), charted=True)
        assert restored.amax() > 0
        # Both readings are functions of the candidate weights, which the
        # local learner credits without autograd: moving the weights moves
        # the present and the delayed reading alike.
        kept = sigma.candidate_weight.detach().clone()
        with torch.no_grad():
            sigma.candidate_weight.mul_(2.)
            moved_now, moved_previous = read(owner).unbind(1)
            sigma.candidate_weight.copy_(kept)
        assert not torch.equal(moved_now, now) and not torch.equal(moved_previous, previous)
        torch.testing.assert_close(read(owner)[:, 1], previous)
        model.dispatch_per_row_reset([True])
        teach(model, [case], model.getOptimizer(), previous_input=True)
        assert owner.form_identity.form_names.eq(-1).all()
        assert not hasattr(owner.form_identity, 'counts')
        assert not owner._concept_allocator.word_descriptions
    finally:
        model.End()


def test_math_review_keeps_delayed_targets_out_of_the_supervised_table(monkeypatch):
    from types import SimpleNamespace
    import Assessment
    import pretrain_to_age
    import SyntheticMath
    from AgeChart import early_lessons

    student = SimpleNamespace(
        inputSpace=SimpleNamespace(scene_shape=(4, 4, 1), reads_text=True, reads_intensity=True),
        answers_text=True, answers_intensity=True, getOptimizer=object,
        age=torch.zeros((), dtype=torch.long))
    calls = []
    monkeypatch.setattr(SyntheticMath, 'prepare_echo', lambda *a, **kw: [dict(status='passed')])
    monkeypatch.setattr(Assessment, 'assess_math_examples', lambda *a: [dict(correct=False)])
    def record(model, cases, optimizer, *, previous_input=False):
        calls.append((previous_input, cases))
    monkeypatch.setattr(pretrain_to_age, 'teach', record)
    result = SyntheticMath.teach_course(student, facts_per_round=1, rounds=2,
                                        through='number names', review=True)
    assert result['first_unmet'] == 'number names'
    training = early_lessons('train')
    assert len(calls) == 8
    for i in range(2):
        numeric, echo, forms, delayed = calls[4*i:4*i+4]
        names = {q.context[0] for q in training['one word']}
        assert not echo[0] and len(echo[1]) == 4
        assert all(not q.context and q.text == q.answer and q.text in names for q in echo[1])
        assert not numeric[0] and all(hasattr(q, 'task') for q in numeric[1])
        assert forms == (False, training['recognise a form'][4*i:4*i+4])
        assert delayed == (True, training['one word'][4*i:4*i+4])


def test_sampled_failed_draw_receives_its_existing_illegal_charge():
    from types import SimpleNamespace
    from SentenceAttends import Attends

    eligible = torch.ones(1, 3, dtype=torch.bool)
    columns = dict(failed=torch.tensor([[True, False, True]]),
                   proposal=torch.tensor([[2., 2., 0.]]))
    menu = SimpleNamespace(learned_legality=True, illegal_operator_cost=.25)
    path = SimpleNamespace(model=SimpleNamespace(attention=SimpleNamespace(control=menu)),
                           _clause_returns=lambda cost: (torch.zeros(1, 3), eligible),
                           round_column=columns.__getitem__)
    charge, mask = Attends.clause_credit(path, 0.)
    assert torch.equal(mask, eligible)
    torch.testing.assert_close(charge, torch.tensor([[.25, 0., 0.]]))
