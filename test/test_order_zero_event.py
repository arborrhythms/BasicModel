"""Order zero keeps content, location, time and selecting attention together."""
import torch
from architecture import WHERE_WIRES, WHEN_WIRES, STATE_WIRES
from OrderZero import EventSigma


def test_event_inverse_uses_ascent_layout_and_preserves_binding():
    size = 2 + WHERE_WIRES + WHEN_WIRES + STATE_WIRES
    sigma = EventSigma(2, size)
    with torch.no_grad():
        sigma.weight[0, 0] = .5
        sigma.weight[0, 2] = .25
    what = torch.eye(2)
    where = torch.eye(WHERE_WIRES)[:2]
    when = torch.eye(WHEN_WIRES)[:2]
    state = torch.eye(STATE_WIRES)[:2]
    for places in (where, where.flip(0)):
        query = sigma.mux(what, places, when)
        assert not query[:, -STATE_WIRES:].any()
        projection = sigma.operator()
        event = sigma.encode(query, projection)
        assert event.shape == (2, size)
        torch.testing.assert_close(event[:, 0], .5 * what[:, 0] + .25 * places[:, 0])
        for attention in (state, state.flip(0)):
            stored = sigma.stamp(event, attention)
            recovered = sigma.demux(sigma.decode(stored, projection))
            for result, expected in zip(recovered, (what, places, when, attention), strict=True):
                torch.testing.assert_close(result, expected)
                assert ((result >= 0) & (result <= 1)).all()
        assert not event[:, -STATE_WIRES:].any()


def test_event_survives_idea_store_without_percept_bank():
    from Memory import Memory
    width = 2 + WHERE_WIRES + WHEN_WIRES + STATE_WIRES + 4
    sigma = EventSigma(2, width)
    projection = sigma.operator()
    what = torch.ones(2, 2)
    where = torch.eye(WHERE_WIRES)[:2]
    when = torch.eye(WHEN_WIRES)[:2]
    state = torch.eye(STATE_WIRES)[:2]
    events = sigma.stamp(sigma.encode(sigma.mux(what, where, when), projection), state)
    ideas = Memory.Ideas(width, 2, percept_width=sigma.form)
    for event in events:
        ideas.append_idea(event.detach(), trust=1.)
    decoded = sigma.demux(sigma.decode(ideas.slots, projection))
    for result, expected in zip(decoded, (what, where, when, state), strict=True):
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


def test_event_recognition_consumes_location_before_stamping_and_keeps_silence():
    sigma = EventSigma(2, 2 + WHERE_WIRES + WHEN_WIRES + STATE_WIRES)
    what = torch.tensor([[1., 0.], [1., 0.]])
    places = torch.eye(WHERE_WIRES)[:2]
    when = torch.zeros(2, WHEN_WIRES)
    codes = sigma.addresses(what, places, when)
    op = sigma.operator()
    for selected in (torch.tensor([0, 1]), torch.tensor([1, 0])):
        x = sigma.mux(what, places[selected], when)
        y = sigma.encode(x, op)
        scores = sigma.recognize(y, codes)
        assert torch.equal(scores.argmax(0), selected)
    silent = torch.zeros(2, 1, 2)
    assert all(not part.any() for part in sigma.reconstruct(silent, op, codes))


def test_event_inverse_separates_content_space_and_time_on_both_poles():
    sigma = EventSigma(2, 2 + WHERE_WIRES + WHEN_WIRES + STATE_WIRES)
    eye = torch.eye(sigma.form)
    codes = sigma.addresses(*eye.split((2, WHERE_WIRES, WHEN_WIRES), -1))
    activity = torch.rand(sigma.form, 2, 2)
    parts = sigma.reconstruct(activity, sigma.operator(), codes)
    assert torch.equal(torch.cat(parts[:3], -1), activity.movedim(0, -1))
    assert not parts[3].any()


def test_event_weight_learns_across_coordinates_without_changing_stamp():
    sigma = EventSigma(2, 2 + WHERE_WIRES + WHEN_WIRES + STATE_WIRES)
    what = torch.eye(2)
    where = torch.eye(WHERE_WIRES)[:2]
    when = torch.eye(WHEN_WIRES)[:2]
    state = torch.eye(STATE_WIRES)
    query = sigma.mux(what, where, when)
    projected = sigma.encode(query, sigma.operator())
    projected[0, 1].backward()
    assert sigma.weight.grad[1, 2] == 1
    with torch.no_grad():
        sigma.weight.add_(sigma.weight.grad, alpha=.25)
    op = sigma.operator()
    event = sigma.stamp(sigma.encode(query, op), state)
    for actual, expected in zip(sigma.demux(sigma.decode(event, op)), (what, where, when, state), strict=True):
        torch.testing.assert_close(actual, expected)
