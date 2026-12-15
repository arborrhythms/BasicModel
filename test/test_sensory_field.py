"""Source ownership, cumulative writes, filtering and synchronous projection."""
import pytest
import torch

from SensoryField import SensoryField, Surface, integrate, permeability


def example():
    field = SensoryField.empty((2, 2), 'cpu')
    look = torch.tensor([[[1., 0.], [0., 0.]], [[.5, .25], [0., 0.]]])
    image = torch.tensor([[[0., 1.], [1., 1.]], [[1., 1.], [.5, .25]]])
    return (field, look, torch.tensor([[True, True], [True, False]]),
            image, torch.tensor([[True, False], [False, True]]),
            torch.tensor([False, True]))


def test_blink_is_lane_local_and_zero_is_a_write():
    args = example()
    first = integrate(*args)
    field = integrate(first, *args[1:])
    assert field.obs_count.dtype == field.img_count.dtype == torch.int32
    assert field.obs_count.tolist() == [[2, 2], [1, 0]]
    assert field.img_count.tolist() == [[2, 0], [0, 1]]
    assert field.read().surprise[0, 0].tolist() == [1., -1.]
    assert not field.read().surprise[1, 1].any()
    assert torch.equal(field.read().experience[1, 1], args[3][1, 1] * .1)
    cleared = field.blink(args[-1])
    for before, after in zip(field, cleared):
        assert not after[1].any() and torch.equal(before[0], after[0])
    assert not args[0].obs_count.any()


def test_simultaneous_writes_equal_either_order_and_absence_preserves_history():
    prior, x, a, y, b, blink = example()
    off, keep = torch.zeros_like(a), torch.zeros_like(blink)
    target = integrate(prior, x, a, y, b, blink)
    first = integrate(prior, x, a, y, off, blink)
    second = integrate(prior, x, off, y, b, blink)
    assert torch.equal(first.read().experience, first.obs_mean)
    torch.testing.assert_close(target, integrate(first, x, off, y, b, keep))
    torch.testing.assert_close(target, integrate(second, x, a, y, off, keep))
    torch.testing.assert_close(target, integrate(target, x, off, y, off, keep))


@pytest.mark.parametrize('backend', ['aot_eager', 'inductor'])
def test_fullgraph_write_credit_and_blink_gradient_boundary(backend):
    field, x, a, y, b, blink = example()
    leaves = x.requires_grad_(), y.requires_grad_()
    def step(x, y):
        first = integrate(field, x, a, y, b, blink)
        return first, first.read(), first.blink(blink)
    def run(fn):
        out = fn(*leaves)
        return out, torch.autograd.grad(out[-1].read().experience.sum(), leaves)
    expected = run(step)
    torch.testing.assert_close(run(torch.compile(step, fullgraph=True, backend=backend)), expected)
    observed, imagined = expected[1]
    assert not observed[1].any() and not imagined[1].any()
    assert not observed[~a].any() and not imagined[~b].any()
    torch.testing.assert_close(observed[0, 0], torch.full((2,), 1/1.1))
    torch.testing.assert_close(imagined[0, 0], torch.full((2,), .1/1.1))


def test_repeated_looks_after_imagination():
    field = SensoryField.empty((1, 1), 'cpu')
    off = torch.zeros(1, 1, dtype=torch.bool)
    keep = off[:, 0]
    observed = torch.tensor([[[.2, 0.]]])
    imagined = torch.tensor([[[.8, 0.]]])
    field = integrate(field, observed, off, imagined, ~off, keep)
    for _ in range(3):
        field = integrate(field, observed, ~off, imagined, off, keep)
    torch.testing.assert_close(field.read().experience, (3 * observed + .1 * imagined) / 3.1)


@pytest.mark.parametrize('pi', [0., .1, .5, 1.])
def test_permeability_and_repetition(pi):
    field = SensoryField.empty((1, 2), 'cpu')
    x = torch.tensor([[[1., 0.], [.5, .45]]])
    y = torch.tensor([[[0., 1.], [0., 1.]]])
    on = torch.ones(1, 2, dtype=torch.bool)
    keep = ~on[:, 0]
    first = integrate(field, x, on, y, on, keep)
    field = first
    for _ in range(32):
        field = integrate(field, x, ~on, y, on, keep)
    result = field.read(pi)
    assert torch.equal(first.read(pi).experience, result.experience)
    assert torch.equal(result.surprise, x - y)
    assert result.experience[0, 0, 0] >= result.experience[0, 0, 1]
    assert bool(result.experience[0, 1, 0] < result.experience[0, 1, 1]) == (pi > .05)
    if pi == 0:
        assert torch.equal(result.experience, x)
    for _ in range(32):
        field = integrate(field, x, on, y, ~on, keep)
    assert (field.read(pi).experience[..., 0] > field.read(pi).experience[..., 1]).all()


@pytest.mark.parametrize('bad', [0, -1, 2, float('nan')])
def test_invalid_model_dial(bad):
    with pytest.raises(ValueError, match='sensoryPermeability'):
        permeability(bad)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_fixed_addresses_duplicate_coverage_and_no_specialization(backend):
    def step(where, when, ids, values, image, selected, lanes):
        surface = Surface.open(where, when, 4, 8)
        surface = surface.observe(ids, values, where[..., 1] > where[..., 0], selected)
        surface = surface.imagine(image, lanes)
        return surface, surface.field.read(.5)

    where = torch.tensor([[[0, 1], [0, 1], [0, 1], [1, 2]]])
    when = torch.tensor([[[0, 1], [0, 1], [1, 2], [0, 1]]])
    ids = torch.tensor([5, 1, 5])
    values = torch.rand(3, 1, 4, 2)
    image = torch.rand(8, 1, 2)
    on = torch.tensor([True])
    args = where, when, ids, values, image, torch.tensor([1]), on
    field, result = step(*args)
    assert field.pages.tolist() == [[1, 1, 3, 4]]
    assert field.field.obs_count[0, :, 5].tolist() == [0, 1, 0, 1, 1]
    assert field.field.img_count[0, :, 5].tolist() == [0, 1, 0, 0, 0]
    assert torch.equal(result.observed[0, 1, 5], values[[0, 2], 0, :2].amax((0, 1)))
    assert torch.equal(result.imagined[0, 1, 5], image[5, 0])
    torch.testing.assert_close(result.experience[0, 1, 5],
                               (result.observed[0, 1, 5] + .5 * image[5, 0]) / 1.5)
    from torch._dynamo.testing import CompileCounterWithBackend
    counter = CompileCounterWithBackend(backend)
    compiled = torch.compile(step, backend=counter, fullgraph=True, dynamic=False)
    for data in (args, (when, where, ids.roll(1), values.roll(1, 0), image, torch.tensor([3]), ~on)):
        torch.testing.assert_close(compiled(*data), step(*data))
    assert counter.frame_count == 1


def test_unlocated_image_and_empty_bank_do_not_invent_observations():
    empty = torch.empty(2, 0, 2, dtype=torch.long)
    surface = Surface.open(empty, empty, 4, 8)
    surface = surface.observe(torch.empty(0, dtype=torch.long), torch.empty(0, 2, 0, 2),
                              torch.zeros(2, 0, dtype=torch.bool), torch.full((2,), -1))
    image = torch.rand(4, 2, 2)
    surface = surface.imagine(image, torch.tensor([True, False]))
    assert surface.pages.shape == (2, 4)
    assert not surface.field.obs_count.any()
    report = surface.field.read()
    assert not report.surprise.any()
    assert torch.equal(report.experience[0, 0, :4], image[:, 0] * .1)
    assert not report.experience[1].any()


def test_reordered_percepts_and_duplicate_extents_have_one_stable_address():
    where = torch.tensor([[[0, 1], [0, 1]]])
    surface = Surface.open(where, where, 4, 8)
    rows = torch.tensor([1, 3])
    active = torch.ones(1, 2, dtype=torch.bool)
    selected = torch.tensor([0])
    x = torch.rand(2, 1, 2, 2)
    surface = surface.observe(rows, x, active, selected)
    surface = surface.observe(rows.flip(0), x.flip(0), active, selected)
    assert surface.field.obs_count.sum() == 4
    assert torch.equal(surface.field.obs_mean[0, 1, rows], x[:, 0].amax(1))
    assert not surface.field.obs_count[:, 2:].any()
