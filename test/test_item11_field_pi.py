import torch

from Symbols import FieldPi


def test_shared_coordinate_and_joint_product():
    pi = FieldPi(torch.tensor([[1., 0., 0.], [0., 1., 1.]]))
    codes = torch.tensor([[1., 1., -1.], [1., 0., 1.]])
    lanes = torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 1.]]])
    expected = torch.tensor([[[1., 1.], [1., 1.]], [[0., 0.], [0., 1.]]])
    assert torch.equal(pi(codes, lanes), expected)


def test_equal_fields_and_bounded_overlap():
    pi = FieldPi(torch.ones(1, 2))
    one = pi(torch.tensor([[.75, .5]]), torch.tensor([[1., 0.]]))
    two = pi(torch.tensor([[.5, .5], [.5, 0.]]), torch.tensor([[1., 0.], [1., 0.]]))
    assert torch.equal(one, two)
    torch.testing.assert_close(one, torch.tensor([[.375, 0.]]))
    two.sum().backward()
    assert torch.all(pi.field_exponents.grad < 0)
    restored = FieldPi(torch.zeros(1, 2))
    restored.load_state_dict(pi.state_dict())
    assert torch.equal(restored.field_exponents, pi.field_exponents)


def _coordinate_chart(monkeypatch):
    """The Pi over a concept's coordinates is the dense graph's: the sparse
    graph's Pi (``sparseGraph``, the default) reads concept activations."""
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        False if key == 'architecture.sparseGraph' else get(key, *args, **kwargs)))


def test_promoted_field_reads_drive_the_next_order_and_survive_reload(monkeypatch):
    from test_item17_symbols import _small_space
    from symbol_fixtures import weigh
    _coordinate_chart(monkeypatch)
    cs, store, _, (word, a, b, green, _) = _small_space()
    weigh(cs, cs.add_concept_edge(green, a), 1.)
    pi = store.field_pi[1]
    width = cs.outputShape[1]
    assert pi.candidate_weight.shape[1] == width
    codes = torch.zeros(store.nOutput, width)
    codes[a, :2] = 1.
    codes[b, [0, 2]] = 1.
    codes[word, :3] = 1.
    monkeypatch.setattr(cs.similarity_codebook, 'lookup_rows', lambda rows, **kw: codes[rows])
    local = a - cs.order_slice(1)[0]
    with torch.no_grad():
        pi.candidate_weight.zero_()
        pi.candidate_weight[0, 0] = 1.
    assert pi.promote_candidates([local])
    addresses = torch.tensor([word, a, b, green])
    field = torch.zeros(4, 3, 1, 2)
    field[0, :, 0, 0] = 1.
    field[1, [0, 2], 0, 0] = .5
    field[2, [1, 2], 0, 0] = .5

    def read():
        return cs._concept_rung_presence(field, 3, 4, inventory_rows=addresses, target_order=2)[0, :, 0, 0]

    torch.testing.assert_close(read(), torch.tensor([.5, .5, .75]))
    with torch.no_grad():
        pi.coordinates.fill_(-1)
        pi.candidate_weight.zero_()
        pi.candidate_weight[0, 1:3] = 1.
    assert pi.promote_candidates([local])
    expected = torch.tensor([0., 0., .25])
    torch.testing.assert_close(read(), expected)
    read().sum().backward()
    assert pi.exponents.grad[local].abs().sum() > 0
    saved = {k: v.clone() for k, v in pi.state_dict().items()}
    with torch.no_grad():
        pi.coordinates.fill_(-1)
    pi.load_state_dict(saved)
    torch.testing.assert_close(read(), expected)
    codes[a, 2] = 1.
    torch.testing.assert_close(read()[0], expected[2])


def test_batch_specific_codes_are_pooled_per_stream_and_lane():
    codes = torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
    lanes = torch.tensor([[[.5, .1], [.5, .1]], [[.2, .6], [.2, .6]]])
    result = FieldPi(torch.eye(2))(codes, lanes)
    torch.testing.assert_close(result, torch.tensor([[[.5, .1], [.2, .6]], [[.2, .6], [.5, .1]]]))

def test_field_candidates_take_upper_loss_and_restore_without_address_conversion():
    from Layers import OrderFieldPi

    layer = OrderFieldPi(3, 3, 2)
    with torch.no_grad():
        layer.candidate_weight.copy_(torch.tensor([[1., 0., 0.], [0., 1., 1.]]))
        layer.candidate_gain.fill_(1.)
    pooled = torch.tensor([[[[.25, .5, .75], [.5, 0., 0.]]]])
    stated = torch.ones(3, 1, 1, 2)
    actual, dense = layer(pooled, stated)
    torch.testing.assert_close(actual, stated)
    torch.testing.assert_close(dense.flatten(), torch.tensor([.25, .5, .375, 0.]))
    dense.sum().backward()
    assert torch.all(layer.candidate_weight.grad[layer.candidate_weight > 0] < 0)
    restored = OrderFieldPi(3, 3, 2)
    restored.load_state_dict(layer.state_dict())
    torch.testing.assert_close(restored(pooled, stated)[1], dense)
    fresh = OrderFieldPi(3, 3, 2)
    fresh.load_state_dict({})
    assert not fresh.candidate_gain.any()
    torch.testing.assert_close(fresh(pooled, stated)[0], stated)

def test_upper_sigma_loss_reaches_field_candidate_on_a_packed_read(monkeypatch):
    from test_item17_symbols import _small_space
    from symbol_fixtures import weigh
    _coordinate_chart(monkeypatch)
    cs, store, _, (_, a, b, green, _) = _small_space()
    weigh(cs, cs.add_concept_edge(green, a), 1.)
    from Layers import OrderFieldPi
    # The packed reader sees the full product through b's ordinary
    # symbol, with the .25 coefficient on the upper Sigma edge.
    weigh(cs, cs.add_concept_edge(green, b), .25)
    original = store.field_pi[1]
    pi = store.field_pi[1] = OrderFieldPi(original.nInput, original.nOutput, 1)
    pi.seat_candidates(1, b)
    pi.full_start = b - cs.order_slice(1)[0]
    with torch.no_grad():
        pi.candidate_weight.zero_()
        pi.candidate_weight[0, 0] = 1.
    codes = torch.zeros(store.nOutput, pi.nInput)
    codes[a, 0] = codes[b, 0] = 1.
    monkeypatch.setattr(cs.similarity_codebook, 'lookup_rows', lambda rows, **kw: codes[rows])
    addresses = torch.tensor([[a, b], [b, a], [-1, -1], [green, green]])
    field = torch.zeros(4, 2, 1, 2)
    field[0, :, 0, 0] = .5
    field[2] = 1.
    output = cs._concept_rung_presence(field, 3, 4, inventory_rows=addresses, target_order=2)
    torch.testing.assert_close(output[0, :, 0, 0], torch.tensor([.625, .125]))
    output.sum().backward()
    assert pi.candidate_weight.grad[0, 0].abs() > 0
    sigma = store.sigma_of(green)[1]
    param = sigma.four_routes if sigma.four_routes is not None else sigma.value
    assert param.grad.abs().sum() > 0
