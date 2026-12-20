import pytest
import torch

from Assessment import assess_parthood, audit_parthood_visualization
from AttentionNetwork import OperatorCritic
from ParthoodLesson import ACTIONS, audit, branch, episode
from Teacher import Teacher


def test_common_basis_and_directional_controls():
    seen, new = branch(False), branch(True)
    assert not torch.isin(new.domain.ids, seen.domain.ids).any()
    assert not (seen.field.any(0) & new.field.any(0)).any()
    for lesson, shared, foil in ((seen, 0, 3), (new, 3, 0)):
        truth = lesson.included
        assert truth[shared, 4:6].all() and not truth[4:6, shared].any()
        assert truth[4, 6] and not truth[6, 4] and not truth[foil, 4:6].any()
        common = lesson.visualize(lesson.visualize(lesson.field)).sum(1)
        control = audit(lesson.domain, common, truth)
        for name in ('parts', 'wholes', 'visualize'):
            assert control[name] == dict(lost=0, invented=0)
        corrupted = audit(lesson.domain, common.flip(0), truth)['visualize']
        assert corrupted['lost'] and corrupted['invented']


def test_chooser_only_observes_fields_and_must_choose_depth():
    lesson = branch(True)
    def direct(state):
        assert state.shape == (81, 48)
        return state.new_zeros(len(state), 3)
    _, _, result = episode(direct, lesson)
    assert result['exact_depth'] == 4**2 + 4**2 + 1
    assert result['correct'] == result['exact_depth']
    assert result['lost'] and result['invalid'] == 48
    assert result['depth'][2] == dict(total=8, exact=0)


def test_ordered_transitions_can_reach_every_common_basis():
    # Exhaust the three available first actions as a diagnostic. The
    # teacher never supplies this policy or its ordering to the critic.
    def field_reference(state):
        left, right = state.view(-1, 2, 3, 8).any(-1).long().argmax(-1).unbind(1)
        return -torch.stack((left == right, left > right, right > left), 1).float()

    _, _, score = episode(field_reference, branch(True))
    assert score['correct'] == score['exact_depth'] == 81
    assert score['invalid'] == score['invented'] == score['lost'] == 0


def test_offline_credit_and_held_out_assessment_are_separate():
    critic = OperatorCritic(ACTIONS, 48, normalized=True)
    report = Teacher.teach_parthood(critic, epochs=4)
    assert critic.coverage.sum() >= 4 * 81
    assert critic.cost_sigma.abs().sum() > 0
    saved = {name: t.clone() for name, t in critic.state_dict().items()}
    assert report == assess_parthood(critic)
    assert all(torch.equal(saved[k], v) for k, v in critic.state_dict().items())


def test_published_visualization_audits_direction_even_for_a_unary_lift():
    from test_cs_sparse_weights import _cs, _mint_row
    from test_open_attend import _order_zero
    from symbol_fixtures import readable, weigh
    cs = _cs(nS=128, order=3)
    rows = [_mint_row(cs, k, cs.new_concept()) for k in (0, 1)]
    readable(cs, *rows)
    _order_zero(cs, (rows[0], 0, 1.))
    weigh(cs, cs.add_concept_edge(rows[1], rows[0]), 1.)
    truth = torch.tensor([[True, True], [False, True]])
    report = audit_parthood_visualization(cs, rows, [0, 1], truth)
    assert report['parts'] == report['wholes'] == dict(lost=0, invented=1)
    assert report['visualize'] == dict(lost=0, invented=1)


@pytest.mark.parametrize("normalized,expected_lost", [(False, 0), (True, 4)])
@torch.no_grad()
def test_overlapping_projection_and_structural_witnesses_are_audited_separately(monkeypatch, normalized, expected_lost):
    from util import TheXMLConfig
    from test_cs_sparse_weights import _cs, _mint_row
    from test_open_attend import _order_zero
    from symbol_fixtures import readable, weigh
    from ConceptPlacement import positions
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *a, **kw:
                        normalized if key == 'architecture.NormalizePercepts' else get(key, *a, **kw))
    cs = _cs(nS=128, order=3)
    rows = [_mint_row(cs, k, cs.new_concept()) for k in (0, 0, 0, 0, 1, 1)]
    readable(cs, *rows)
    _order_zero(cs, *((rows[i], i, 1.) for i in range(4)))
    for whole, child in [(4, 0), (4, 1), (5, 0), (5, 2)]:
        weigh(cs, cs.add_concept_edge(rows[whole], rows[child]), 1.)
    truth = torch.eye(6, dtype=torch.bool)
    truth[0, 4:] = truth[1, 4] = truth[2, 5] = True
    table = positions(cs)
    table[rows] = torch.eye(len(rows), table.size(1), device=table.device)
    report = audit_parthood_visualization(cs, rows, [0, 1, 2, 3], truth)
    assert report['parts'] == report['wholes'] == dict(lost=4, invented=0)
    # Nonlinear Sigma saturates each child near 1.0 (lost=0); linear normalized
    # Sigma splits unit mass 1/k across k children ([0.5, 0.5] vs [1.0, 0.0]),
    # losing all 4 overlap inclusions under raw coordinatewise part().
    assert report['visualize'] == dict(lost=expected_lost, invented=0)
    assert report['empty'] == 0


@pytest.mark.parametrize('percepts', [False, True])
@pytest.mark.parametrize('concepts', [False, True])
def test_normalization_preserves_native_witnesses_and_extension_support(percepts, concepts):
    from SigmaPiOperator import concept_softmax, partition
    for lesson in (branch(False), branch(True)):
        domain = lesson.domain
        native, decoded = domain.native.clone(), domain.decoded.clone()
        indices = torch.arange(len(native), device=native.device)
        # Each query has its own activation page. A control may activate
        # more than one coordinate in its order, including the shared atom.
        field = lesson.field.permute(2, 0, 1)
        values = torch.stack((field, torch.zeros_like(field)), -1)
        if percepts:
            values = partition(values, (0, -1))
        if concepts:
            values = concept_softmax(values)
        assert torch.equal(values > 0, torch.stack((field.bool(), torch.zeros_like(field).bool()), -1))
        if percepts or concepts:
            assert (values.sum((0, -1)) <= 1).all()
        common = lesson.visualize(lesson.visualize(values[..., 0].permute(1, 2, 0))).sum(1)
        assert torch.equal(common > 0, decoded > 0)
        assert torch.equal(native, domain.native) and torch.equal(decoded, domain.decoded)
        assert torch.equal(domain.witnesses(indices, downward=True).T, lesson.included)
        assert torch.equal(domain.witnesses(indices, downward=False), lesson.included)
        assert audit(domain, common.gt(0).float(), lesson.included)['visualize'] == dict(lost=0, invented=0)


def test_concept_competition_is_local_and_preserves_vacuous_inputs():
    from SigmaPiOperator import concept_softmax
    values = torch.zeros(3, 2, 4, 2)
    values[:2, 0, 0] = 1.
    values[0, 1, 3, 0] = .2
    expected = torch.zeros_like(values)
    expected[:2, 0, 0] = .25
    expected[0, 1, 3, 0] = 1.
    assert torch.equal(concept_softmax(values), expected)
