"""Stage 4e waits train the shared chooser; gold never installs a reading."""
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from GrammarLessons import compose_loss, compose_examples, constituent_examples
from Language import OperationSelectionLayer
from constituent_corpus import corpus
from constituent_measurement import grade, summarize


def test_explicit_brackets_label_student_waits_and_wrong_folds_without_replacing_them():
    from GrammarLessons import ComposeLessonStates, student_costs
    class Sum(torch.nn.Module):
        def forward(self, left, right):
            return left+right
    layer = OperationSelectionLayer(d_model=4, ops=(Sum(),),
                                    unary_ops=(torch.nn.Identity(),))
    language = SimpleNamespace(_tree_layer=lambda _: layer,
        _compose_binary_rules=(SimpleNamespace(method_name='sum'),),
        _compose_unary_rules=(SimpleNamespace(method_name='identity'),))
    capture = ComposeLessonStates()
    # Actual sequence: wait after leaf 0, prematurely fold leaves 0+1, then
    # see leaf 2. The gold tree needs (1,2), which is now unreachable.
    windows = [torch.stack((torch.eye(4)[0], torch.zeros(4))), torch.eye(4)[:2],
               torch.stack((torch.eye(4)[0]+torch.eye(4)[1], torch.eye(4)[2]))]
    for slot, depth, kind, window in zip((0, 3, 6), (1, 2, 2), (0, 1, 0), windows):
        kwargs = dict(depth=torch.tensor([min(2, depth)]), load_depth=torch.tensor([depth]),
                      slots=2, allowance=7, rounds_left=3)
        _, _, route = layer(window[None], **kwargs)
        route = dict(route, kind=torch.tensor([kind]))
        capture.record(slot, window[None], kwargs, route)
    attempted = torch.zeros(1, 25, dtype=torch.bool)
    attempted[0, [0, 3, 6]] = True
    program = SimpleNamespace(leaves=torch.eye(4)[:3], actions=torch.tensor([0, 1, 0]),
        student_states=capture.sentence(0, torch.arange(3), attempted=attempted))
    lesson = dict(tree=['sum', 0, ['sum', 1, 2]], waits=True)
    states = constituent_examples(language, program, lesson['tree'])
    assert [state['target'] for state in states] == [-1, -1, -1]
    assert states[-1]['spans'] == ((0, 1), (2,))
    for state in states:
        torch.testing.assert_close(student_costs(layer, state), state['observed_costs'])
    original = program.actions.clone()
    loss = compose_loss(language, [program], [lesson])
    assert torch.isfinite(loss) and loss.requires_grad
    loss.backward()
    assert any(p.grad is not None and bool(p.grad.any()) for p in layer.chooser.parameters())
    torch.testing.assert_close(program.actions, original, rtol=0, atol=0)
    # When actual operands do match a bracket, its declared operator is taught.
    program.student_states = [dict(states[1], spans=((1,), (2,)))]
    assert constituent_examples(language, program, lesson['tree'])[0]['target'] == 0
    del program.student_states
    with pytest.raises(ValueError, match='captured student states'):
        compose_loss(language, [program], [lesson])


def test_constituent_target_uses_all_native_reference_variants_not_the_rule_id_as_an_action():
    from GrammarLessons import action_rows, bracket_witnesses, charge_bracket, student_target_actions
    from Layers import Error
    layer = SimpleNamespace(r_reduce=3)
    # Rule 1 has two native reference alternatives at actions 3 and 4.
    # Its numerical rule id is action 1, an unrelated masked alternative.
    costs = torch.tensor([.1, torch.inf, .3, .4, .2, .5], requires_grad=True)
    state = dict(target=1, window=torch.zeros(1, 2, 4),
                 kwargs=dict(reference_data=dict(binary_ops=(0, 0, 0, 1, 1), unary_ops=())))
    admitted = student_target_actions(layer, state)
    assert admitted == [3, 4]
    # The cheapest of each side is the witness. The masked action is none,
    # and the other reference of the admitted rule is left to the student.
    actions, targets = bracket_witnesses(costs, admitted)
    assert actions.tolist() == [4, 0] and targets.tolist() == [0., 1.]
    errors = Error()
    charge_bracket(errors, 'compose.choice', costs, admitted)
    errors.total().backward()
    # Adding to a cost where it is too high, taking from it where too low.
    assert costs.grad[4] > 0 > costs.grad[0]
    assert not costs.grad[[1, 2, 3, 5]].any()
    layer.r_apply, layer.chooser = 0, SimpleNamespace(n_copy=1)
    assert action_rows(layer, state, torch.tensor([4, 0, 5])).tolist() == [2, 1, 0]
    state['target'] = -1
    assert student_target_actions(layer, state) == [-1]
    assert bracket_witnesses(costs, [-1])[0].tolist() == [5, 0]


def test_a_bracket_the_menu_no_longer_admits_is_reported_and_its_rival_still_charged():
    from GrammarLessons import charge_bracket
    from Layers import Error
    errors = Error()
    costs = torch.tensor([.1, torch.inf, .3], requires_grad=True)
    actions, change = charge_bracket(errors, 'compose.wait', costs, [1])
    assert actions.tolist() == [0]
    torch.testing.assert_close(change, torch.tensor([.9]))
    assert 'compose.unreachable' in errors._terms
    errors.total().backward()
    assert costs.grad[0] < 0 and torch.isfinite(costs.grad).all()


def test_constituent_grader_rejects_missing_duplicate_and_unlowered_occurrences():
    rows = corpus()
    assert all(text['text'] == lesson['text'] == ' '.join(label['words'])
               for _, text, lesson, label in rows)
    train = [row for row in rows if row[0] == 'train']
    held = [row for row in rows if row[0] == 'eval']
    assert len(train) == 72 and len(held) == 40
    from constituent_corpus import curriculum_order, FAMILY_ORDER
    import numpy as np
    rng = np.random.default_rng(20261010)
    for _ in range(2):
        order = curriculum_order([row[1] for row in train], rng)
        assert sorted(order) == list(range(72))
        families = [train[i][3]['family'] for i in order]
        assert families == sorted(families, key=FAMILY_ORDER.index)
    assert not {row[1]['text'] for row in train} & {row[1]['text'] for row in held}
    graded = []
    for _, _, _, label in held:
        observed = dict(leaf_positions=list(range(len(label['words']))), brackets=label['brackets'],
            lowerings=[dict(span=np['span'], before=0, after=1) for np in label['nps']],
            occurrences=[dict(description=np['description'], address=100+i, written=True, order=1)
                         for i, np in enumerate(label['nps'])],
            individual_writes=[100+i for i in range(len(label['nps']))])
        graded.append(grade(label, observed))
    assert summarize(graded)['passed']
    assert not summarize([grade(row[3], None) for row in held])['passed']
    label = held[0][3]
    observed = graded[0]['observed']
    observed['occurrences'] *= 2
    observed['individual_writes'] *= 2
    observed['lowerings'][0]['after'] = 0
    failed = grade(label, observed)
    assert failed['duplicate_writes'] and not failed['nps'][0]['reduction']
    assert not failed['nps'][0]['one_occurrence']
    assert not grade(held[-1][3], observed)['unlowered_clean']


def test_declared_forms_keep_distinct_targets_when_the_implementation_is_shared():
    class Head(torch.nn.Module):
        def forward(self, left, right):
            return right
    names = ('lower', 'definite', 'universal')
    layer = OperationSelectionLayer(d_model=4, ops=tuple(Head() for _ in names))
    language = SimpleNamespace(_tree_layer=lambda _: layer,
        _compose_binary_rules=tuple(SimpleNamespace(method_name='lower', surface_name=name) for name in names),
        _compose_unary_rules=())
    program = SimpleNamespace(leaves=torch.eye(4)[:2],
                              student_states=[dict(spans=((0,), (1,)))])
    for expected, name in enumerate(names):
        tree = [name, 0, 1]
        binary, _ = compose_examples(language, program, tree)
        assert [target for _, target, _, _, _ in binary if target >= 0] == [expected]
        assert [row['target'] for row in constituent_examples(language, program, tree)
                if row['target'] >= 0] == [expected]


@pytest.mark.slow
def test_native_constituent_lesson_captures_student_states(tmp_path, monkeypatch):
    from identity_experiment import make_model
    import GrammarLessons
    from What import What
    model = make_model(tmp_path, monkeypatch)
    seen = []
    native = GrammarLessons.compose_loss
    def check(language, programs, lessons, **kwargs):
        for program, lesson in zip(programs, lessons):
            states = constituent_examples(language, program, lesson['tree'])
            assert states and all(state['window'].shape[-2:] == (2, 232) for state in states)
            for state in states:
                torch.testing.assert_close(GrammarLessons.student_costs(
                    language._tree_layer(2), state), state['observed_costs'], rtol=1e-5, atol=1e-6)
            for state in states:
                if state['target'] >= 0:
                    # The corpus targets have valid actions,
                    # even when a same-numbered expanded-menu slot is masked.
                    admitted = GrammarLessons.student_target_actions(language._tree_layer(2), state)
                    assert torch.isfinite(state['observed_costs'][admitted]).any()
            seen.extend(states)
        return native(language, programs, lessons, **kwargs)
    monkeypatch.setattr(GrammarLessons, 'compose_loss', check)
    try:
        lessons = [next(lesson for split, text, lesson, label in corpus()
                        if split == 'train' and label['family'] == family)
                   for family in ('np', 'intransitive', 'transitive', 'preposition')]
        monkeypatch.setattr(model.inputSpace.data, 'grammar_lessons', {'train': lessons}, raising=False)
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_sentences; nominated_sentences(model, [lesson['text'] for lesson in lessons])
        inputs = model.inputSpace.prepInput([lesson['text'] for lesson in lessons])
        from constituent_budget import paired_updates_only
        optimizer = model.getOptimizer(lr=.003)
        with paired_updates_only(model, optimizer) as updates:
            model.runBatch(train=True, optimizer=optimizer, batchSize=4,
                split='train', batch_override=(inputs, torch.empty(4, 0)), source_rows=[[b] for b in range(4)],
                questions=tuple(What.present(b, split='train') for b in range(4)))
            assert updates['paired'] == 2
            pressure = model.languageSpace._tree_layer(2).chooser.tool_embedding
            before = pressure.detach().clone()
            pressure.grad = torch.ones_like(pressure)
            disabled = updates['batch_end_disabled']
            optimizer.step()
            assert updates['batch_end_disabled'] == disabled+1
            torch.testing.assert_close(pressure, before, rtol=0, atol=0)
        assert len(seen) > 8 and model.languageSpace._compose_lesson_states is None
    finally:
        model.End()


@pytest.mark.parametrize('sigma_pi', [False, True], ids=['linear', 'sigma_pi'])
def test_wait_lesson_trains_the_chooser_with_the_order_lesson_optimizer(tmp_path, monkeypatch, sigma_pi):
    from identity_experiment import make_model
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        sigma_pi if key == 'architecture.sigmaPiPredictors' else get(key, *args, **kwargs)))
    model = make_model(tmp_path, monkeypatch)
    try:
        layer = model.languageSpace._tree_layer(2)
        optimizer = model.getOptimizer(lr=.003)
        groups = model.objective_parameter_groups(optimizer)
        owned = {id(p) for p in groups['compose_lesson']}
        # The one chooser's rows of the generate walk's choices and their
        # features' projection are the walk's; the rest are the compose lesson's.
        # Sigma/Pi stages that learn locally (training.inverseSigmaPi) are
        # in no optimizer group: they are their own learners.
        from learner_fixtures import local_ids
        local = local_ids(model)
        walk = {id(p) for p in model.languageSpace.generate_parameters()}
        assert walk and walk - local == {id(p) for p in groups['generate_lesson']}
        dispatch = {id(p) for p in model.attention_network.parameters()} - {id(p) for p in model.inputSpace.look_network.parameters()}
        assert owned == (({id(p) for p in layer.chooser.parameters()} - walk) | dispatch) - local
        compose = next(o for o in optimizer.optimizers if getattr(o, 'objective_owner', None) == 'compose_lesson')
        attention = next(o for o in optimizer.optimizers if getattr(o, 'objective_owner', None) == 'attention')
        assert isinstance(compose._inner, torch.optim.Adam) and isinstance(attention._inner, torch.optim.Adam)
        for key in ('lr', 'betas', 'eps', 'weight_decay', 'capturable'):
            assert compose.param_groups[0][key] == attention.param_groups[0][key]
        assert sum(p is layer.chooser.tool_embedding for g in optimizer.param_groups for p in g['params']) == 1
        window = torch.rand(1, 2, layer.d_model)
        from GrammarLessons import action_costs, charge_bracket
        from Layers import Error
        session = getattr(model, '_inverse_session', None)
        layer.train()
        def residual():
            """The bracket says to wait: the Bellman residual of the costs."""
            _, _, route = layer(window, slots=2, allowance=7, rounds_left=3)
            errors = Error()
            charge_bracket(errors, 'compose.wait', action_costs(route)[0], [-1])
            return errors.total()
        before = float(residual().detach())
        credit = []
        # A Sigma/Pi head starts silent: its first step gives the stages
        # below it an inverse, and the second reaches the tools' own table.
        for _ in range(2):
            optimizer.zero_grad()
            residual().backward()
            grad = layer.chooser.tool_embedding.grad
            credit.append(0. if grad is None else float(grad.abs().sum()))
            optimizer.step()
            if session is not None:
                session.commit()
        assert credit[-1] > 0
        assert float(residual().detach()) < before
    finally:
        model.End()


@pytest.mark.learning_certificate
@pytest.mark.artifact_eval
@pytest.mark.phase("stage4e")
def test_four_constituent_gates_on_trained_artifact(phase_artifact, phase_registry):
    import json
    from constituent_corpus import load
    path = phase_registry.resolve(phase_artifact.path)
    texts, labels = load('eval')
    records = json.loads(path.read_text())
    readings = [row for row in records if not row['training']]
    assert Counter(row['id'] for row in readings) == Counter(row['id'] for row in texts)
    result = summarize([grade(labels[row['id']], row['observed']) for row in readings])
    assert result['passed'], result['gates']
