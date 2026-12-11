"""Repeated whole-path reads retain their live pre-update cotangent."""
import torch


def test_repeated_reader_uses_one_parameter_and_updates_after_backward():
    from Layers import Error
    from WholePaths import objectives
    from types import SimpleNamespace
    weight = torch.nn.Parameter(torch.arange(36, dtype=torch.float64).reshape(6,6)/36)
    scale = torch.linspace(.5,1.,6,dtype=torch.float64)
    source = torch.linspace(.1,.6,6,dtype=torch.float64)[None].requires_grad_()
    value = sum((source @ weight * scale).square().sum(-1) for _ in range(16))
    expected = torch.autograd.grad(value.sum(), (weight,source), retain_graph=True)
    registry = Error(row_mask=torch.ones(1,dtype=torch.bool))
    registry.add('answer.what', value, category='prediction', objective='output')
    paths = [SimpleNamespace(registry=registry), SimpleNamespace(registry=registry)]
    costs, exposure = objectives(paths, torch.zeros(1,2,3), torch.ones(1,dtype=torch.bool),
        [dict(output_round=torch.tensor([0]))])
    assert exposure.tolist() == [[1.,0.]]
    actual = torch.autograd.grad(costs['output'], (weight,source))
    for gradient, wanted in zip(actual, expected):
        torch.testing.assert_close(gradient, wanted, rtol=0, atol=0)


def test_the_readings_costs_count_once_whatever_the_number_of_trials():
    """A trial copies the reading's terms; neither they nor the credit of the
    reading's rounds change with the number of trials (review of 95c9d23a2b)."""
    from Layers import Error
    from WholePaths import objectives
    from WalkTrials import _copy_containers
    from types import SimpleNamespace
    active = torch.ones(1, dtype=torch.bool)
    for separate in ('chooser', 'compose_policy'):
        for trials in (0, 1, 3):
            weight = torch.ones((), dtype=torch.float64, requires_grad=True)
            reading = Error(row_mask=active)
            reading.add('expectation.symbols', weight * 1., category='expectation')
            paths = [SimpleNamespace(registry=reading)]
            for _ in range(trials):
                trial = Error(row_mask=active)
                trial._terms = _copy_containers(reading._terms)
                # A trial's own cost, beside what it copied.
                trial.add('expectation.trial', weight.detach() * 1., category='expectation')
                paths.append(SimpleNamespace(registry=trial))
            # The credit of the reading's rounds is added to the reading alone,
            # after its trials copied it.
            reading.add('output.clause_score_function', weight * 1., category='output',
                        objective=separate, side='A')
            costs, _ = objectives(paths, torch.zeros(1, 1 + trials, 3), active,
                                  [dict(output_round=torch.tensor([0]))] * trials)
            for name in ('expectation', separate):
                gradient, = torch.autograd.grad(costs[name], weight, retain_graph=True)
                assert float(gradient) == 1., (name, trials, float(gradient))
