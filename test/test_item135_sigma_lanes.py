"""The signed LDU coefficient routes each input onto one of two piles."""
import pytest
import torch

from Layers import NotLayer, SelectedSigma, signed_lanes


@pytest.mark.usefixtures('reduced_evidence')
def test_the_reduction_uses_unsquashed_sums():
    sums = torch.tensor([[20., 19.], [19., 20.], [20., 20.], [0., 0.], [.5, 0.]])
    assert torch.equal(sums[:3].tanh(), torch.ones(3, 2))
    reduction = NotLayer(1)
    assert torch.equal(reduction.from_sums(sums), signed_lanes((sums[:, 0] - sums[:, 1]).tanh()))
    assert torch.equal(reduction.from_sums(sums, nonlinear=False)[-1], sums[-1])


@pytest.mark.usefixtures('reduced_evidence')
def test_both_lanes_pass_through_the_full_ldu_and_stream_selection():
    sigma = SelectedSigma(4, 3, 4)
    # Both triangles, a diagonal twin, duplicate reads, and an unheld symbol.
    sigma.select([0, 1, 2], torch.tensor([[0, 4, 1, 6], [1, 4, 3, 2], [2, 5, 3, 7]]))
    lanes = torch.rand(4, 2, 3, 2)
    inputs = torch.arange(4)
    rows = torch.tensor([[0, 2], [1, -1]])
    signed = sigma(NotLayer.difference(lanes), inputs, rows, stream_rows=True)
    assert torch.equal(sigma.read_lanes(lanes, inputs, rows, stream_rows=True), signed_lanes(signed))
    weights = sigma.up(torch.eye(4))
    plus = weights.clamp_min(0)
    minus = (-weights).clamp_min(0)
    sums = torch.einsum('ri,ible->rble', plus, lanes) + torch.einsum('ri,ible->rble', minus, lanes.flip(-1))
    expected = sums.tanh()[rows.clamp_min(0), torch.arange(2)] * (rows >= 0)[..., None, None]
    sigma.negation.scale = 0
    result = sigma.read_lanes(lanes, inputs, rows, stream_rows=True)
    torch.testing.assert_close(result, expected)
    assert bool((result[0] > 0).all())
    actual_grad, = torch.autograd.grad(result.sum(), sigma.value)
    assert torch.isfinite(actual_grad).all() and actual_grad.abs().sum() > 0


def test_order_zero_keeps_both_piles_and_the_next_order_can_read_the_contrary(monkeypatch):
    from util import TheXMLConfig
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import wire_percepts, write_place
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: 'no' if key == 'architecture.collapseEveryOrder' else get(key, *args, **kwargs))
    cs = _cs(nS=64, order=2)
    row = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = [basic.promote(basic.reserve((i,), ())) for i in (7, 8)]
    sigma = wire_percepts(cs, row, p, q)
    write_place(sigma, row, p, 1.)
    write_place(sigma, row, q, .75, negated=True)
    observed = torch.tensor([[[[.5, 0.]]], [[[1., 0.]]]])
    result = cs.order_zero_field(observed, [p, q], torch.tensor([row]))
    expected = torch.tensor([.5, .75])
    torch.testing.assert_close(result.flatten(), expected)
    from types import SimpleNamespace
    extent = torch.tensor([[[0, 2]]])
    perception = SimpleNamespace(values=observed, keys=(('bp', p), ('bp', q)), where=extent, when=extent)
    cs.cs_read_percept_field(perception)
    seats = cs._field_inventory_rows().reshape(-1)
    refinement = cs.refinement_field(perception)
    torch.testing.assert_close(refinement[seats == row].flatten(), expected.min().expand(2))
    upper = SelectedSigma(2, 1, 2)
    upper.select([0], torch.tensor([[0, 3]]))
    with torch.no_grad():
        upper.value.fill_(1.)
    lanes = torch.cat((torch.zeros_like(result), result))
    upwards = upper.read_lanes(lanes, [0, 1], [0])
    torch.testing.assert_close(upwards.flatten(), expected.flip(-1).tanh())


def test_independent_lane_weights_reduce_the_new_piles_and_follow_the_read():
    sigma = SelectedSigma(3, 1, 3)
    sigma.select([0], torch.tensor([[0, 1, 2]]))
    with torch.no_grad():
        sigma.value.fill_(1.)
    lanes = torch.tensor([[0., 0.], [.2, .7], [0., 0.]])
    classical = sigma.read_lanes(lanes, range(3), [0])
    old = {k: v.clone() for k, v in sigma.state_dict().items() if k != 'contrary'}
    with torch.no_grad():
        sigma.contrary[1, 0] = 3.
    # One input, independently weighted: F = .2 + 2*.7, A = 0.
    expected = signed_lanes(torch.tensor([1.6]).tanh())
    for setting in (0, 1):
        sigma.negation.scale = setting
        torch.testing.assert_close(sigma.read_lanes(lanes, range(3), [0]), expected)
    sigma.select([0], torch.tensor([[0, 2, 1]]))
    torch.testing.assert_close(sigma.read_lanes(lanes, range(3), [0]), expected)
    sigma.read_lanes(lanes, range(3), [0])[0, 0].backward()
    assert sigma.contrary.grad[2, 0] > 0
    restored = SelectedSigma(3, 1, 3)
    restored.load_state_dict(sigma.state_dict())
    torch.testing.assert_close(restored.read_lanes(lanes, range(3), [0]), expected)
    restored.load_state_dict(old)
    assert torch.equal(restored.read_lanes(lanes, range(3), [0]), classical)


def test_seated_definition_and_reverse_request_follow_independent_lane_weights():
    from FieldProjection import close
    from Layers import sigma_transpose
    from test_item17_symbols import _small_space, weigh

    owner, store, _, rows = _small_space()
    _, cats, _, green, _ = rows
    position = owner.add_concept_edge(green, cats)
    weigh(owner, position, 1.)
    sigma, place = store.entry_place(position)
    with torch.no_grad():
        sigma.contrary[place, 0] = 3.
    seats = [cats, green]
    field = torch.tensor([[[[.1, .2]]], [[[0., 0.]]]])
    # For is .1 + 2 * .2: the against lane is read at three, less its one.
    expected = torch.tensor([.5, 0.])
    for setting in (0, 1):
        store.negation.scale = sigma.negation.scale = setting
        torch.testing.assert_close(close(owner, seats, field)[1, 0, 0], expected)
    bound = store.bind(seats)
    request = torch.tensor([[[0., 0.]], [[.8, .1]]])
    attribution = sigma_transpose(bound, request, observed=torch.ones(bound.nInput, 1, 2))
    torch.testing.assert_close(attribution[bound._things.index(('sym', cats)), 0], torch.tensor([.8, .8]))


def test_gradient_can_move_the_against_lane_to_the_for_pile():
    sigma = SelectedSigma(1, 1, 1)
    sigma.select([0], torch.tensor([[0]]))
    # Teach only the contrary read. This isolates its effect on the other input lane.
    optimizer = torch.optim.SGD([sigma.contrary], lr=.5)
    only_for, only_against = torch.eye(2).reshape(2, 1, 2)
    before = sigma.read_lanes(only_for, [0], [0]).detach()
    total = sigma.sums(only_against, [0], [0], reduce_lanes=True)
    (total - 1).square().sum().backward()
    optimizer.step()
    assert (sigma.contrary >= 0).all()
    assert torch.equal(sigma.read_lanes(only_for, [0], [0]), before)
    for setting in (0, 1):
        sigma.negation.scale = setting
        torch.testing.assert_close(sigma.read_lanes(only_against, [0], [0]),
                                   torch.tensor([[1., 0.]]).tanh())


def test_order_zero_owns_both_lane_weights_and_freezes_both_on_the_same_row():
    from test_cs_sparse_weights import _cs, _mint_row

    owner = _cs(nS=16, order=1)
    frozen = _mint_row(owner, 0, 301)
    live = _mint_row(owner, 0, 302)
    sigma = owner.install_order_zero()
    owner.freeze_concept(301)
    parameters = owner.getParameters()
    for value in (sigma.value, sigma.contrary):
        assert sum(parameter is value for parameter in parameters) == 1
        gradient, = torch.autograd.grad(value.sum(), value)
        assert gradient[sigma.entry_row == frozen].eq(0).all()
        assert gradient[sigma.entry_row == live].eq(1).all()
