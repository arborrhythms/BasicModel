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
                p.add_(p.grad)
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
        # The start is the head's own bias; its stack's last stage starts
        # at zero, so it is the top that is reached and not the encoder.
        assert read.ask_bias.grad[3] > 0
        assert sum(float(p.grad.abs().sum()) for p in head_parameters(read.ask) if p.grad is not None) > 0
        assert all(p.grad is None or not p.grad.any() for p in read.encoder.parameters())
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


@pytest.mark.usefixtures('serial_loop')
def test_sentence_training_reaches_the_request_in_the_model(tmp_path, monkeypatch):
    """Measure whether ordinary sentence training reaches the attention request."""
    import SentenceAttends
    from test_item17_places import minimal, model_for, nominate
    from test_item18_expect import read
    model = model_for(tmp_path, monkeypatch)
    # The looks are chosen among the legal operators: with learned legality
    # (item 1.2, on by default) the untaught chooser takes no look.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    try:
        one, two, lesson = minimal()
        nominate(model, one + two + lesson)
        asked, scored = [], []
        original, activity = model.inputSpace.look_network.look, SentenceAttends.word_activity
        def requested(encoded, rows=None):
            request = original(encoded, rows)
            request.retain_grad()
            asked.append(request)
            return request
        def word_activity(*args):
            words = activity(*args)
            if words.requires_grad:
                words.retain_grad()
            scored.append(words)
            return words
        monkeypatch.setattr(model.inputSpace.look_network, 'look', requested)
        monkeypatch.setattr(SentenceAttends, 'word_activity', word_activity)
        optimizer = model.getOptimizer(lr=.01)
        reached = []
        for presentation in range(3):
            asked.clear(); scored.clear()
            read(model, 'This is Felix.', training=True, optimizer=optimizer)
            model.End()
            grad = lambda t: 0. if t.grad is None else float(t.grad.abs().sum())
            print(dict(presentation=presentation, request=[round(grad(t), 6) for t in asked],
                       words=[round(grad(t), 6) for t in scored]))
            if presentation:
                reached.append(max(grad(t) for t in asked[:2]))
        assert max(reached) > 0.
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('grammar', (True, False), ids=('sentence', 'grammar-free'))
@predictors
@pytest.mark.usefixtures('serial_loop')
def test_two_observed_fixations_train_the_shared_request(tmp_path, monkeypatch, eager_reading, grammar, sigma_pi):
    from LookForecast import OccurrenceCredit
    from test_item17_places import model_for, nominate
    from test_item18_expect import read
    from test_item17_one_reconstruction import _grammar_free_text_model
    build = model_for if grammar else _grammar_free_text_model
    model = build(tmp_path, monkeypatch, architecture_overrides={'sigmaPiPredictors': sigma_pi})
    try:
        assert model.inputSpace.look_network.use_sigma_pi is sigma_pi
        nominate(model, ('This', 'is', 'This is'))
        # The budget counts all operations. Schedule two look rounds so a
        # retain or done choice cannot consume the second observation. The
        # model still requests and selects both fixation locations itself.
        from test_item14_single_output import forced_looks
        forced_looks(monkeypatch).update(looks=2, push=False)
        model.attention_budget = 2
        recorded = []
        register = OccurrenceCredit.register

        def capture(credit, registry):
            register(credit, registry)
            if 'attention.next_observation' in registry._terms:
                recorded.append(len(credit.terms))

        monkeypatch.setattr(OccurrenceCredit, 'register', capture)
        ask = model.inputSpace.look_network.ask
        before = head_state(ask)
        # A Sigma/Pi head learns locally (InverseLearning): the optimizer
        # owns no part of it, and the read still changes it.
        optimizer = model.getOptimizer(lr=.01)
        read(model, 'This is', training=True, optimizer=optimizer)
        assert recorded == [2]
        after = head_state(ask)
        assert any(not torch.equal(after[name], before[name]) for name in before)
    finally:
        model.End()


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
