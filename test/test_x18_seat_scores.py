import pytest
import torch
from torch.nn.functional import normalize

from IdentityRows import meet_ratios
from PartsOfSpeech import PartsOfSpeech


def make_speech(arguments, start=0):
    speech = PartsOfSpeech(tuple(f'arg{i}' for i in range(len(arguments))))
    speech._value_start = start
    speech._value_width = arguments.shape[-1]
    speech._value_arguments = arguments
    return speech


def dense_scores(speech, values):
    start = speech._value_start
    direction = normalize(values[..., start:start + speech._value_width], dim=-1)
    return meet_ratios(direction[..., None, :], speech._value_arguments.to(values))[0]


@pytest.mark.parametrize('backend', [None, 'eager', 'aot_eager'])
def test_seat_scores_match_dense_values_and_gradients(backend):
    speech = make_speech(torch.tensor([[1., 0., 0.], [.3, .8, .1], [0., 0., 0.]]), start=1)
    values = torch.arange(2 * 65 * 5, dtype=torch.float64).reshape(2, 65, 5)
    values = values.remainder(19).sub(9).transpose(0, 1)
    values[0, 0, 1:4] = torch.tensor([1., 0., 0.])
    values[0, 1, 1:4] = 0.
    values.requires_grad_()

    score = speech.value_scores
    if backend is not None:
        score = torch.compile(score, backend=backend, fullgraph=True)
    actual, expected = score(values), dense_scores(speech, values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weights = torch.arange(actual.numel(), dtype=values.dtype).reshape_as(actual).remainder(11)
    grad_actual, = torch.autograd.grad(actual, values, weights)
    grad_expected, = torch.autograd.grad(expected, values, weights)
    torch.testing.assert_close(grad_actual, grad_expected, rtol=0, atol=0)


@pytest.mark.parametrize('shape', [(2,), (1,), (2, 0, 4), (0, 4)])
def test_seat_scores_preserve_narrow_and_empty_value_shapes(shape):
    speech = make_speech(torch.ones(3, 4), start=1)
    values = torch.ones(shape)
    torch.testing.assert_close(speech.value_scores(values), dense_scores(speech, values), rtol=0, atol=0)


def test_full_stm_seat_scores_bound_each_meet_allocation():
    args = torch.ones(83, 448)
    speech = make_speech(args)
    values = torch.ones(8, 512, 448)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        scores = speech.value_scores(values)

    meets = [event.cpu_memory_usage for event in profile.events() if event.name == 'aten::minimum']
    full_meet = 8 * 512 * args.numel() * args.element_size()
    assert max(meets, default=0) <= full_meet // 16
    torch.testing.assert_close(scores[0, 0], dense_scores(speech, values[0, 0]), rtol=0, atol=0)
