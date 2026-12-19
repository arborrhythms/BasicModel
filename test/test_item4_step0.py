"""Regressions for the two outstanding Item 4 invariants, without seeded passes."""
import pytest
import torch


@pytest.mark.parametrize('name', ('conjunction', 'disjunction', 'sum'))
@pytest.mark.parametrize('stance', ('for', 'against'))
def test_inverse_recovers_each_lane_from_an_against_only_candidate(name, stance):
    from MeaningCodes import compose, exchange, recover_lanes
    # Each code wins at least one coordinate, so both min and max retain
    # enough evidence for the native nonnegative scalar read to be exact.
    a = torch.tensor([[1., 0., .2, .5, .9, 0., 0., 0.]])
    b = torch.tensor([[0., 1., .6, .4, .8, 0., 0., 0.]])
    operands = (a, b)
    if stance == 'against':
        operands = tuple(torch.cat((x[:, :2], exchange(x[:, 2:])), -1) for x in operands)
    parent = torch.cat((torch.ones(1, 2), compose(name, *(x[:, 2:] for x in operands))), -1)
    negative_candidate = torch.cat((a[:, :2], exchange(a[:, 2:])), -1)
    left, right = recover_lanes(name, parent, negative_candidate, b, 2)
    for recovered, target in zip((left, right), operands):
        torch.testing.assert_close(recovered, target, rtol=1e-6, atol=1e-7)
        assert bool((recovered >= 0).all())


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
@pytest.mark.parametrize('count', (2, 7, 33))
def test_initial_reference_choice_can_learn_and_the_linear_one_starts_uniform(count, sigma_pi):
    """The Sigma/Pi readout starts above zero, since a null readout has no
    inverse path to the tools (3170c302b0). Its start is not uniform."""
    from Language import MLPTransformChooser
    from chooser_fixtures import trunk_weight
    chooser = MLPTransformChooser(d_model=8, n_copy=1, n_op=1, binding_choices=True, sigma_pi=sigma_pi)
    source = torch.randn(2, 2, 8)
    # Wide candidate magnitudes expose why shrinking random weights alone
    # cannot establish the conditional initialization contract.
    candidates = torch.randn(2, 2, count, 8) * torch.logspace(-2, 2, count)[None, None, :, None]
    def scored():
        return chooser.score_unary(source, candidates,
            op_indices=torch.zeros(count, dtype=torch.long))[1]
    logits = scored()
    assert torch.isfinite(logits).all()
    if not sigma_pi:
        torch.testing.assert_close(logits.softmax(-1), torch.full_like(logits, 1 / count),
                                   rtol=0, atol=0)
    cost = -logits.log_softmax(-1)[..., 0].mean()
    cost.backward()
    if sigma_pi:
        # The first cost reaches the readout and the trunk below it.
        top = chooser.sp_head.stages[-1].sigma.weight
        assert bool(top.grad.ne(0).any())
        # One trunk reads the slot and the candidate together.
        assert bool(trunk_weight(chooser).grad.ne(0).any())
    else:
        # The candidate's columns of the first layer.
        assert bool(trunk_weight(chooser).grad[:, 8:16].ne(0).any())
    # A short step down the gradient makes the wanted candidate likelier.
    moved = [p for p in chooser.parameters() if p.grad is not None]
    size = torch.stack([p.grad.norm() for p in moved]).norm()
    with torch.no_grad():
        for p in moved:
            p.sub_(p.grad / size * 1e-3)
        assert -scored().log_softmax(-1)[..., 0].mean() < cost


@pytest.mark.parametrize('count', (2, 7, 257))
def test_enabled_prime_is_uncapped_for_every_candidate_menu(count):
    from types import SimpleNamespace
    from Language import OperationSelectionLayer
    owner = SimpleNamespace(d_model=8)
    candidates = torch.randn(2, count, 8)
    prime = torch.randn(2, 8) * 100
    # Opposite extremes demonstrate that content neutrality does not cap
    # the independently declared expectation prior.
    candidates[:, 0] = prime
    candidates[:, 1] = -prime
    from Expectation import OrderPrime
    typed = OrderPrime(prime[:, None], torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long))
    bias = OperationSelectionLayer.prime_bias(owner, candidates, typed, torch.zeros(2, count, dtype=torch.long))
    expected = (torch.nn.functional.normalize(candidates, dim=-1) * prime[:, None]).sum(-1)
    torch.testing.assert_close(bias, expected, rtol=0, atol=0)
    assert bool((bias[:, 0] > bias[:, 1]).all())
    assert bool((bias[:, 0] - bias[:, 1] > 1).all())


def test_episode_state_audit_does_not_materialize_sparse_capacity(monkeypatch):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'test/fixtures/2026-10-08-math-chain-repair-2/closing_episode_state.py'
    spec = importlib.util.spec_from_file_location('sparse_episode_audit', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        raise AssertionError('state audit densified sparse capacity')
    monkeypatch.setattr(torch.Tensor, 'to_dense', forbidden)
    indices = torch.tensor([[19, 2], [41, 7]])
    values = torch.tensor([.25, .5])
    shape = (1_000_000, 1_000_000)
    original = torch.sparse_coo_tensor(indices, values, shape)
    reordered = torch.sparse_coo_tensor(indices.flip(1), values.flip(0), shape)
    changed = torch.sparse_coo_tensor(indices, values + .25, shape)
    assert module.value_digest(original) == module.value_digest(reordered)
    assert module.value_digest(original) != module.value_digest(changed)


@pytest.mark.parametrize('old_flag', (None, 'binding'))
def test_binding_judge_scores_referent_while_surface_readers_keep_their_training(monkeypatch, old_flag):
    from dataclasses import replace
    from types import SimpleNamespace
    from Models import BasicModel
    from Meaning import ConceptualMeaning
    from Layers import Error
    from meaning_fixtures import unsupported as question
    from What import What, WhatAnswer, ReferentTarget
    base = question(ConceptualMeaning.from_description(torch.ones(4)))
    correct = replace(base, role_refs=(('sym', 5), None, None),
                      bindings={'_bound_roles': (('referent', 0),)})
    wrong = replace(correct, role_refs=(('sym', 7), None, None))
    owner = SimpleNamespace(_concept_source_order=lambda _: 0, _row_order=lambda _: 0, word_concepts=lambda _: (5,), _concept_row_of=lambda _: 0,
        similarity_codebook=SimpleNamespace(lookup_rows=lambda *args, **kwargs: torch.ones(1, 4)))
    questions = tuple(What.supervised(i) for i in range(4))
    answers = tuple(WhatAnswer(q, ReferentTarget('target') if i < 3 else 'target')
                    for i, q in enumerate(questions))
    data = SimpleNamespace(answer_mode=old_flag, what=lambda q: answers[q.where])
    model = SimpleNamespace(inputSpace=SimpleNamespace(data=data), _concept_owner=lambda: owner,
        symbolSpace=SimpleNamespace(ltm_store=None), _sentence_answer_questions=questions)
    surface = torch.tensor([2., 0., .1, .2], requires_grad=True)
    from sentence_path_fixtures import answer as score_answer
    registry = Error(row_mask=torch.ones(4, dtype=torch.bool))
    result = score_answer(model, [correct, wrong, base, base], surface, registry=registry)
    # D8 adds text to the graded binding cost. The two named candidates
    # have identical content here; an unbound referent still costs one.
    assert result.tolist() == pytest.approx([2., 0., 1.1, .2])
    registry.total(objective='output').sum().backward()
    assert surface.grad.tolist() == [1., 1., 1., 1.]


@pytest.mark.parametrize('kind', ('referent', 'sentence'))
def test_thought_judge_uses_the_supplied_answer_kind(monkeypatch, kind):
    from types import SimpleNamespace
    from What import What, WhatAnswer, ReferentTarget
    from Meaning import ConceptualMeaning
    from meaning_fixtures import unsupported as question
    from sentence_path_fixtures import answer as score_answer
    import BindingAnswers
    meaning = question(ConceptualMeaning.from_description(torch.ones(4)), (('referent', 0),))
    prompt = What.supervised(0)
    answer = WhatAnswer(prompt, ReferentTarget('an opaque target') if kind == 'referent' else 'target')
    model = SimpleNamespace(_sentence_answer_questions=(prompt,),
        parameters=lambda: (), buffers=lambda: (),
        inputSpace=SimpleNamespace(data=SimpleNamespace(what=lambda _: answer)),
        _output_target_cost=lambda *args, **kwargs: torch.tensor([.75]))
    monkeypatch.setattr(BindingAnswers, 'cost', lambda *args, **kwargs: torch.tensor(.125))
    # An unresolved referent cannot contribute an accepted binding pair.
    assert float(score_answer(model, [meaning], torch.tensor([.75]))[0]) == (1.75 if kind == 'referent' else .75)


def test_open_region_with_only_negation_offers_conclude(monkeypatch):
    from test_item6_2_thinking import world, run, open_part
    from ThoughtReferences import open_slots
    from meaning_fixtures import unsupported as question
    from Queries import GrammarRequest
    import ThoughtStream
    model, registry, store, (a, b, c) = world()
    root = question(open_part(registry, a, 2))
    request = registry.form('not', root)
    action = GrammarRequest(registry.operation_spec('not'), request, ())
    monkeypatch.setattr(ThoughtStream, 'candidates', lambda *args, **kwargs: (action,))
    menus = []
    def choose(_root, _active, actions, **kwargs):
        menus.append(tuple(None if item is None else item.semantic_id for item in actions))
        assert None in actions
        return None
    monkeypatch.setattr(model, '_choose_selected_thought_action', choose)
    result = run(model, root, work_budget=512)
    assert menus == [('not', None)]
    assert result.work.spent < 512 and open_slots(result.meaning)
    assert [r.operation for r in result.records if r.kind == 'thought'] == ['conclude']

