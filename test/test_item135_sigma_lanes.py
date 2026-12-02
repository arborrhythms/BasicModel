"""The signed LDU coefficient routes each input onto one of two piles."""
import torch

from Layers import NotLayer, SelectedSigma, signed_lanes


def test_the_reduction_uses_unsquashed_sums():
    sums = torch.tensor([[20., 19.], [19., 20.], [20., 20.], [0., 0.], [.5, 0.]])
    assert torch.equal(sums[:3].tanh(), torch.ones(3, 2))
    reduction = NotLayer(1)
    assert torch.equal(reduction.from_sums(sums), signed_lanes((sums[:, 0] - sums[:, 1]).tanh()))
    assert torch.equal(reduction.from_sums(sums, nonlinear=False)[-1], sums[-1])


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
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: 0 if key == 'architecture.notScale' else get(key, *args, **kwargs))
    cs = _cs(nS=64, order=2)
    row = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = [basic.promote(basic.reserve((i,), ())) for i in (7, 8)]
    sigma = wire_percepts(cs, row, p, q)
    write_place(sigma, row, p, 1.)
    write_place(sigma, row, q, .75, negated=True)
    observed = torch.tensor([[[[.5, 0.]]], [[[1., 0.]]]])
    result = cs.order_zero_field(observed, [p, q], torch.tensor([row]))
    expected = torch.tensor([.5, .75]).tanh()
    torch.testing.assert_close(result.flatten(), expected)
    upper = SelectedSigma(2, 1, 2)
    upper.select([0], torch.tensor([[0, 3]]))
    with torch.no_grad():
        upper.value.fill_(1.)
    lanes = torch.cat((torch.zeros_like(result), result))
    upwards = upper.read_lanes(lanes, [0, 1], [0])
    torch.testing.assert_close(upwards.flatten(), expected.flip(-1).tanh())
