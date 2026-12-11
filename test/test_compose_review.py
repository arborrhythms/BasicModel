"""September 27 review: sampling, model credit, evaluation and winning state."""
import pytest
import torch

from Language import OperationSelectionLayer
from test_compose_operations import Add, Negate, layer
from chooser_steering import stand_in


def test_zero_temperature_keeps_the_score_function_gradient():
    step = OperationSelectionLayer(d_model=1, ops=[Add()], unary_ops=[Negate()],
                                   temperature=0)
    stand_in(step)
    step.separate_chooser = True
    with torch.no_grad():
        step.stand_in.reduce.fill_(1)
        step.stand_in.unary.zero_()
    x = torch.tensor([[[1.], [2.], [3.]]], requires_grad=True)
    _, path, route = step(x, sample=True)
    path.sum().backward()
    assert step.stand_in.reduce.grad is None
    assert step.stand_in.unary.grad is None
    (-route['probability'].sum()).backward()
    assert route['action'].tolist() == [1]
    assert 0 < route['probability'].item() < 1
    assert step.stand_in.reduce.grad.abs().sum() > 0
    assert step.stand_in.unary.grad.abs().sum() > 0


def test_temperature_and_forced_mask_do_not_change_model_credit():
    step = layer()
    x = torch.tensor([[[1.], [2.], [3.]]])
    # Rules act at the end of the vine: the binary rule on the last pair, the
    # unary on the last entry.
    expected = torch.tensor([[-torch.inf, 5., -torch.inf, -torch.inf, 0., -torch.inf]]).softmax(-1)
    for temperature in (0., .25, 2.):
        step.temperature = temperature
        _, _, route = step(x, masked_action=torch.tensor([1]))
        assert route['departure_eligible'].gather(1, route['action'][:, None]).all()
        torch.testing.assert_close(route['probabilities'], expected)
        torch.testing.assert_close(route['probability'], expected.gather(1, route['action'][:, None]).squeeze(1))


def test_evaluation_ignores_sampling_temperature_and_draws_nothing(monkeypatch):
    step = layer().eval()
    step.temperature = 3.
    def forbidden(*args, **kwargs):
        raise AssertionError('evaluation requested a random draw')
    monkeypatch.setattr(torch, 'rand', forbidden)
    monkeypatch.setattr(torch, 'rand_like', forbidden)
    x = torch.tensor([[[1.], [2.], [3.]]])
    first = step.derive(x, slots=1, rounds=6)
    second = step.derive(x, slots=1, rounds=6)
    assert torch.equal(first['actions'], second['actions'])


@pytest.mark.parametrize('temperature', [-1., float('inf'), float('nan')])
def test_sampling_temperature_must_be_finite_and_nonnegative(temperature):
    with pytest.raises(ValueError, match='temperature'):
        OperationSelectionLayer(d_model=1, ops=[Add()], temperature=temperature)


def test_sampling_temperature_changes_only_the_hard_draw(monkeypatch):
    step = layer()
    x = torch.tensor([[[1.], [2.], [3.]]])
    # The legal choices are the binary rule on the last pair (1) and the
    # unary on the last entry (4).
    noise = torch.tensor([[0., 0., 0., 0., 6., 0.]])
    monkeypatch.setattr(torch, 'rand_like', lambda like:
                        torch.exp(-torch.exp(-noise.to(like))))
    step.temperature = .1
    _, _, cold = step(x, sample=True)
    step.temperature = 1.
    _, _, warm = step(x, sample=True)
    assert cold['action'].tolist() == [1]
    assert warm['action'].tolist() == [4]
    torch.testing.assert_close(cold['probabilities'], warm['probabilities'])


def test_sampling_temperature_is_read_from_the_shared_xml_element():
    from test_compose_pair_driver import _build
    model = _build('<composeTemperature>0.7</composeTemperature>')
    try:
        assert model.symbolSpace.languageLayer.operation_layer.temperature == .7
        assert model.languageSpace._tree_layer(2) is model.symbolSpace.languageLayer.operation_layer
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.parametrize('explore_loss, expected', [(1., True), (2., False), (3., False)])
def test_only_a_strictly_lower_loss_commits_the_alternative(explore_loss, expected):
    from SentenceCredit import comparison
    parts = torch.tensor([[[2., 0., 0.], [explore_loss, 0., 0.]]])
    audit = comparison(parts, torch.tensor([True]))
    assert audit['wins'].item() is expected
    assert audit['winner'].item() == int(expected)
