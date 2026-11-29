"""A fraction of the symbols pass (plan §9.17.5.18): of the symbols lit in a
stream, the greatest by their greater lane keep both lanes and the rest are
set to nothing (the k-sparse autoencoder, Makhzani and Frey 2013)."""
import torch

from Layers import symbol_pass, symbol_pass_mask


def _four_lit():
    # [B=1, T=6, 2]: four symbols lit, two not.
    return torch.tensor([[[.2, 0.], [0., 0.], [.9, .1], [.1, .5], [0., 0.], [.3, .3]]])


def test_at_one_every_symbol_passes_and_the_lanes_are_the_same_tensor():
    lanes = torch.rand(3, 5, 7, 2)
    assert symbol_pass_mask(lanes, 1.) is None
    assert symbol_pass(lanes, 1.) is lanes
    assert torch.equal(symbol_pass(lanes, 1.), lanes)


def test_at_one_half_of_four_lit_the_two_greatest_pass_with_both_lanes():
    lanes = _four_lit()
    out = symbol_pass(lanes, .5)
    # The greater lanes are .2, .9, .5, .3: symbols 2 and 3 pass.
    passed = (out.amax(-1) > 0)[0].nonzero().flatten().tolist()
    assert passed == [2, 3]
    assert torch.equal(out[0, 2], lanes[0, 2]) and torch.equal(out[0, 3], lanes[0, 3])
    assert torch.equal(out[0, [0, 5]], torch.zeros(2, 2))


def test_the_count_kept_is_the_ceiling_so_one_passes_where_any_is_lit():
    lanes = _four_lit()
    assert int((symbol_pass(lanes, .25).amax(-1) > 0).sum()) == 1
    assert int((symbol_pass(lanes, .125).amax(-1) > 0).sum()) == 1
    one = torch.tensor([[[0., .4], [0., 0.]]])
    assert torch.equal(symbol_pass(one, .125), one)


def test_a_strong_against_lane_passes_before_a_weaker_for_lane():
    lanes = torch.tensor([[[.6, 0.], [0., .8]]])
    out = symbol_pass(lanes, .5)
    assert torch.equal(out[0, 1], lanes[0, 1])
    assert torch.equal(out[0, 0], torch.zeros(2))


def test_each_stream_and_place_is_ranked_apart_and_a_stream_with_nothing_lit_is_unchanged():
    lanes = torch.stack((_four_lit()[0], torch.zeros(6, 2)))       # [B=2, T, 2]
    out = symbol_pass(lanes, .5)
    assert torch.equal(out[1], lanes[1])
    assert int((out[0].amax(-1) > 0).sum()) == 2
    places = torch.stack((_four_lit()[0], _four_lit()[0].flip(0)))[None]   # [1, L=2, T, 2]
    assert ((symbol_pass(places, .5).amax(-1) > 0).sum(-1) == 2).all()


def test_the_gradient_passes_through_what_is_kept_and_is_nothing_for_what_is_cut():
    lanes = _four_lit().requires_grad_()
    symbol_pass(lanes, .5).sum().backward()
    grad = lanes.grad[0]
    assert (grad[[2, 3]] != 0).all()
    assert (grad[[0, 5]] == 0).all()
    # A symbol not lit is not ranked: its gradient passes, as at one.
    assert (grad[[1, 4]] != 0).all()


def test_it_compiles():
    lanes = _four_lit()
    compiled = torch.compile(lambda x: symbol_pass(x, .5), backend='eager', fullgraph=True)
    assert torch.equal(compiled(lanes), symbol_pass(lanes, .5))


def test_the_read_of_a_rung_at_one_is_bit_identical_and_below_one_reads_only_what_passes():
    from FieldProjection import _symbols_passing, seated_rung
    torch.manual_seed(0)
    # Four concepts seated in one page at one place; four symbols, each of
    # one concept; one kind (row 4) reading all four symbols.
    S, B, L = 5, 1, 1
    field = torch.zeros(S, B, L, 2)
    field[:4, 0, 0] = torch.tensor([[.2, 0.], [.9, .1], [.1, .5], [.3, .3]])
    field.requires_grad_()
    addresses = torch.arange(S)
    members = torch.arange(4)[:, None]
    complete = torch.ones(4, dtype=torch.bool)
    edges = torch.arange(4)
    targets = torch.full((4,), 4)
    columns = torch.arange(4)
    weights = torch.full((4,), .5)
    topology = edges, targets, columns, members, complete
    args = field, addresses, weights, topology, S, 4, 5

    inverse = torch.arange(S)[None]
    inverse = torch.cat((inverse, torch.full((1, 1), -1)), 1)
    mask = _symbols_passing(field, inverse, members, complete, None, .5)
    assert mask[0, :, 0].tolist() == [False, True, True, False]
    assert _symbols_passing(field, inverse, members, complete, None, 1.) is None

    whole = seated_rung(*args)
    assert torch.equal(seated_rung(*args, symbol_pass=1.), whole)
    half = seated_rung(*args, symbol_pass=.5)
    # Only the symbols of concepts 1 and 2 are read: the same as a field
    # holding nothing at concepts 0 and 3.
    cut = field.detach().clone()
    cut[[0, 3]] = 0.
    assert torch.allclose(half, seated_rung(cut, *args[1:]))
    grad, = torch.autograd.grad(half.sum(), field)
    assert (grad[[0, 3]] == 0).all() and (grad[[1, 2]].abs().sum(-1) > 0).all()


def test_the_compiled_read_of_a_rung_agrees_with_the_eager_read():
    from FieldProjection import seated_rung
    S, B, L = 5, 2, 1
    field = torch.zeros(S, B, L, 2)
    field[:4, 0, 0] = torch.tensor([[.2, 0.], [.9, .1], [.1, .5], [.3, .3]])
    topology = (torch.arange(4), torch.full((4,), 4), torch.arange(4), torch.arange(4)[:, None],
                torch.ones(4, dtype=torch.bool))
    args = field, torch.arange(S), torch.full((4,), .5), topology, S, 4, 5
    for share in (1., .5, .25):
        compiled = torch.compile(lambda *a: seated_rung(*a, symbol_pass=share), backend='eager', fullgraph=True)
        assert torch.allclose(compiled(*args), seated_rung(*args, symbol_pass=share))
