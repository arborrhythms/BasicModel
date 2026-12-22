"""``look``'s read of the conceptual field (sigma-pi §21, rule 80; round
6d, eleventh pass): one network every use shares, its request a mask in 0
to 1 at the concepts' rows; the
field placed at the concepts' rows and the last look's field spread once."""
import pytest
import torch

#: Both request heads: linear (``sigmaPiPredictors`` false) and Sigma/Pi.
predictors = pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))


def head_parameters(head):
    """The weights of a request head: the linear head's weight, or every
    parameter of a Sigma/Pi stack."""
    return [head.weight] if isinstance(head, torch.nn.Linear) else list(head.parameters())


def head_state(head):
    """A copy of a request head's learned state."""
    return {name: value.detach().clone() for name, value in head.state_dict().items()}


def taught_toward(head, reader, target, band, steps=200):
    """Teach a Sigma/Pi ``head`` by gradient that ``band`` of its intension
    for the unit input is ``target``; its own weights cannot be written by
    hand."""
    optimizer = torch.optim.Adam(head.parameters(), lr=.05)
    for _ in range(steps):
        optimizer.zero_grad()
        intent = reader.intension(torch.tensor([[1., 0., 0., 0.]]))
        ((intent[0, band, 0] - target) ** 2).sum().backward()
        optimizer.step()


@predictors
def test_endpoint_request_separates_same_start_parts_and_has_a_live_gradient(sigma_pi):
    from types import SimpleNamespace
    from BasicPercepts import WHERE_WIRES, WHEN_WIRES
    from LookNetwork import LookNetwork, spatial_match
    from SigmaPi4 import magnitude_step
    from WhereRegistry import WhereRegistry
    spans = torch.tensor([[[0, 1], [0, 5], [0, 5], [5, 6], [0, 0]]])
    bank = SimpleNamespace(span=spans, where=spans[:, [1, 3]], registry=WhereRegistry([('text', 6)]),
                           activity=spans[..., 1] > spans[..., 0], place_axes=None)
    pw = 4
    concept_dim = pw + WHERE_WIRES + WHEN_WIRES
    book = torch.nn.Module()
    book.register_buffer('W', torch.randn(3, concept_dim))
    reader = LookNetwork(3, 8, concept_dim=concept_dim, codebook=book, sigma_pi=sigma_pi)
    hidden = torch.ones(1, 8)
    def scores(**options):
        intent = reader.intension(hidden)
        band = intent[:, pw:pw + WHERE_WIRES + WHEN_WIRES, 0]
        return spatial_match(bank, band, **options)[0]
    score = scores()
    assert torch.equal(score[:1], score[1:2])
    (score[1] - score[0]).backward()
    if sigma_pi:
        # A stack's weights are shared by every output: the gradient
        # reaches the head as a whole.
        assert sum(float(p.grad.abs().sum()) for p in head_parameters(reader.ask) if p.grad is not None) > 0
    else:
        assert reader.ask.weight.grad[pw:pw + WHERE_WIRES].abs().sum() > 0
    with torch.no_grad():
        for p in head_parameters(reader.ask):
            if p.grad is not None:
                # A stack's weights are magnitudes, each literal lane its
                # own (e81babb6e4): the step that follows the gradient is
                # the magnitude's, which does not lower a weight at zero.
                p.add_(magnitude_step(p, p.grad) if sigma_pi else p.grad)
    score = scores()
    assert score[1] > score[0] and score[1] == score[2]


@predictors
def test_look_selects_two_times_at_one_place(sigma_pi):
    from types import SimpleNamespace
    from BasicPercepts import WHERE_WIRES, WHEN_WIRES, muxed
    from LookNetwork import LookNetwork, spatial_match
    pw = 4
    concept_dim = pw + WHERE_WIRES + WHEN_WIRES
    book = torch.nn.Module()
    book.register_buffer('W', torch.randn(3, concept_dim))
    read = LookNetwork(3, 4, concept_dim=concept_dim, codebook=book, sigma_pi=sigma_pi)
    times = torch.eye(WHEN_WIRES)[:2][None]
    where = torch.zeros(1, 2, WHERE_WIRES)
    coordinates = torch.cat((where, times), -1)
    bank = SimpleNamespace(table=muxed(torch.zeros(1, 2, 1), torch.stack((coordinates, 1-coordinates), -1)),
                           width=1, when_band=times, span=torch.zeros(1, 2, 2), registry=None, place_axes=None)
    when = slice(pw + WHERE_WIRES, pw + WHERE_WIRES + WHEN_WIRES)
    for wanted in (0, 1):
        if sigma_pi:
            taught_toward(read.ask, read, times[0, wanted], when)
            read.zero_grad()
        else:
            with torch.no_grad():
                read.ask.weight.zero_()
                read.ask.weight[when, 0].copy_(times[0, wanted])
        intent = read.intension(torch.tensor([[1., 0., 0., 0.]]))
        direction = intent[:, pw:pw + WHERE_WIRES + WHEN_WIRES, 0]
        for readings in (None, 2):
            scores = spatial_match(bank, direction, readings=readings)
            assert scores.argmax(-1).item() == wanted
            scores[0, wanted].backward(retain_graph=True)
        if sigma_pi:
            assert sum(float(p.grad.abs().sum()) for p in head_parameters(read.ask) if p.grad is not None) > 0
        else:
            assert read.ask.weight.grad[pw + WHERE_WIRES + wanted].abs().sum() > 0


@predictors
def test_the_request_starts_small_on_every_concept_and_is_taught_from_its_read(sigma_pi):
    from LookNetwork import LookNetwork
    read = LookNetwork(6, 8, sigma_pi=sigma_pi)
    with torch.no_grad():
        read.set_ask_start(-4.)
    x = read.encoding.of(read.given(torch.rand(2, 6, 2), torch.rand(2, 6, 2)))
    assert x.fields.shape == (2, 4 * 6)
    units = read.units(x)
    request = read.request(units)
    assert request.shape == (6, 2, 2)
    torch.testing.assert_close(request[..., 1], torch.full((6, 2), torch.sigmoid(torch.tensor(-4.)).item()))
    torch.testing.assert_close(request[..., 0], torch.full((6, 2), torch.sigmoid(torch.tensor(-4.)).item()))
    # The request is a logistic of a linear read: a cost on it reaches the
    # read's top and, once the top is not nothing, the units below it.
    request[3, 0, 0].backward()
    if sigma_pi:
        # The start is the head's own bias. Both poles' last stages start
        # as the same weak partial isometry (1eb5a72f2d): the request stays
        # at its start, as asserted above, and the cost has a route to the
        # encoder before the head has learned anything.
        for head in (read.ask, read.ask_against):
            start = head.stages[-1].sigma.weight.diagonal()
            assert torch.equal(start, torch.full_like(start, 1 / 64))
        assert read.ask_bias.grad[3] > 0
        assert sum(float(p.grad.abs().sum()) for p in head_parameters(read.ask) if p.grad is not None) > 0
        assert any(p.grad is not None and p.grad.any() for p in read.encoder.parameters())
    else:
        assert read.ask.bias.grad[3] > 0 and read.ask.weight.grad[3].abs().sum() > 0
        assert read.first.weight.grad is None or not read.first.weight.grad.any()


def test_a_field_is_placed_at_its_concepts_rows_and_spread_once():
    from types import SimpleNamespace
    from LookNetwork import at_rows
    evidence = torch.zeros(3, 1, 2, 2)
    evidence[0, 0, 0] = torch.tensor([.4, 0.])
    evidence[0, 0, 1] = torch.tensor([.7, .1])
    evidence[2, 0, 1] = torch.tensor([1.5, .2])
    field = SimpleNamespace(evidence=evidence)
    held = at_rows(torch.tensor([4, -1, 1]), field, 5, 1)
    assert held.shape == (1, 5, 2)
    torch.testing.assert_close(held[0, 4], torch.tensor([.7, .1]))
    torch.testing.assert_close(held[0, 1], torch.tensor([1., .2]))
    assert not held[0, [0, 2, 3]].any()


def test_spatial_request_uses_the_same_live_axes_for_parts_and_readings():
    """Once the first span is consumed, both directions resolve the remaining field."""
    from types import SimpleNamespace
    from BasicPercepts import POINT_WIRES
    from LookNetwork import spatial_match

    spans = torch.tensor([[[0, 1], [2, 3], [3, 4], [4, 5]]]).expand(2, -1, -1)
    start = torch.zeros(2, 4, POINT_WIRES)
    start[:, :, 0] = torch.tensor([-1., 0., 1. / 3., 2. / 3.])
    axes = (start, torch.zeros_like(start))
    bank = SimpleNamespace(span=spans, place_axes=(axes, axes))
    active = torch.tensor([[False, True, True, True], [True, True, True, True]])
    request = torch.zeros(2, 2 * POINT_WIRES)
    request[:, 0] = 1.
    request.requires_grad_()
    parts = spatial_match(bank, request, activity=active)
    readings = spatial_match(bank, request, activity=active, readings=4)
    torch.testing.assert_close(parts, readings)
    torch.testing.assert_close(readings[0, 1:], torch.tensor([-1., 0., 1.]))
    torch.testing.assert_close(readings[1], start[1, :, 0])
    torch.testing.assert_close(spatial_match(bank, -request, activity=active), -parts)
    (readings[0, 3] - readings[0, 1]).backward()
    assert request.grad[0, 0] == 2 and not request.grad[1].any()
