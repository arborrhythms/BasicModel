"""Repeated whole-path reads retain their live pre-update cotangent."""
import torch


def test_repeated_reader_uses_one_parameter_and_updates_after_backward():
    from Layers import Error
    from SentencePath import objectives
    from types import SimpleNamespace
    weight = torch.nn.Parameter(torch.arange(36, dtype=torch.float64).reshape(6,6)/36)
    scale = torch.linspace(.5,1.,6,dtype=torch.float64)
    source = torch.linspace(.1,.6,6,dtype=torch.float64)[None].requires_grad_()
    value = sum((source @ weight * scale).square().sum(-1) for _ in range(16))
    expected = torch.autograd.grad(value.sum(), (weight,source), retain_graph=True)
    registry = Error(row_mask=torch.ones(1,dtype=torch.bool))
    registry.add('answer.what', value, category='prediction', objective='output')
    path = SimpleNamespace(registry=registry, parts=torch.zeros(1,3,dtype=torch.float64))
    costs = objectives(path, torch.ones(1,dtype=torch.bool))
    actual = torch.autograd.grad(costs['output'], (weight,source))
    for gradient, wanted in zip(actual, expected):
        torch.testing.assert_close(gradient, wanted, rtol=0, atol=0)


def test_the_readings_costs_and_round_credit_count_once():
    from Layers import Error
    from SentencePath import objectives
    from types import SimpleNamespace
    active = torch.ones(1, dtype=torch.bool)
    for separate in ('chooser', 'compose_policy'):
        weight = torch.ones((), dtype=torch.float64, requires_grad=True)
        reading = Error(row_mask=active)
        reading.add('expectation.symbols', weight * 1., category='expectation')
        reading.add('output.clause_score_function', weight * 1., category='output',
                    objective=separate, side='A')
        costs = objectives(SimpleNamespace(registry=reading, parts=torch.zeros(1, 3)), active)
        for name in ('expectation', separate):
            gradient, = torch.autograd.grad(costs[name], weight, retain_graph=True)
            assert float(gradient) == 1., (name, float(gradient))
