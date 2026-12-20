"""Compact look and salience preserve occupied physical seats and gradients."""
from types import SimpleNamespace

import pytest
import torch

from ConceptGeometry import prepare_geometry
from LookNetwork import LookNetwork
from chooser_fixtures import module_weights, randomize_head

#: Both request heads: linear (``sigmaPiPredictors`` false) and Sigma/Pi.
predictors = pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))


def _fixture(sigma_pi=None):
    book = torch.nn.Module()
    book.register_buffer('W', torch.randn(41, 8))
    reader = LookNetwork(41, 6, concept_dim=8, codebook=book, sigma_pi=sigma_pi)
    randomize_head(reader.ask)
    randomize_head(reader.ask_against)
    layer = SimpleNamespace(_tensor_row_keys=dict.fromkeys((1, 5, 11, 30, 31, 32)))
    owner = SimpleNamespace(nVectors=41, similarity_codebook=book, _order_caps=lambda: (12, 18, 3, 8),
                            _concept_allocator=SimpleNamespace(_layers={0: layer}))
    return SimpleNamespace(inputSpace=SimpleNamespace(look_network=reader)), owner, layer


@predictors
def test_sparse_look_projection_and_centroid_fullgraph_gradients(sigma_pi):
    model, owner, layer = _fixture(sigma_pi)
    reader = model.inputSpace.look_network
    ids = torch.tensor(list(layer._tensor_row_keys))
    h = torch.randn(3, 6, requires_grad=True)
    evidence = torch.rand(3, len(ids), 2, requires_grad=True)
    field = evidence.new_zeros(3, reader.rows, 2).index_copy(1, ids, evidence)

    def read(units, present):
        return reader.request(units), reader.given(present, present[:, :18])

    def gradients(result):
        return torch.autograd.grad(sum(x.square().sum() for x in result),
                                   (h, evidence, *module_weights(reader.ask), *module_weights(reader.ask_against)),
                                   retain_graph=True)

    request, given = read(h, field)
    expected = request.index_select(0, ids), given
    dead = torch.ones(reader.rows, dtype=torch.bool)
    dead[ids] = False
    owner.similarity_codebook.W[dead] = float('nan')
    prepare_geometry(model, owner)
    # 3 -> 4, empty order, 3 capped at 3, empty order.
    assert reader._geometry.rows.numel() == 7
    assert reader._codebook_weights_and_inv_norm(h.device, h.dtype)[0].shape == (7, 8)
    for call in (read, torch.compile(read, fullgraph=True, backend='eager')):
        actual, summary = call(h, field)
        assert not actual[dead].count_nonzero()
        observed = actual.index_select(0, ids), summary
        torch.testing.assert_close(observed, expected)
        torch.testing.assert_close(gradients(observed), gradients(expected))


@predictors
def test_sparse_multi_order_encoding_matches_unpacked_per_order(sigma_pi):
    from LookNetwork import SharedEncoding
    _, owner, layer = _fixture(sigma_pi)
    caps = owner._order_caps()
    encoding = SharedEncoding(41, concept_dim=8, codebook=owner.similarity_codebook, order_caps=caps,
                              sigma_pi=sigma_pi)
    reader = LookNetwork(41, 6, concept_dim=8, codebook=owner.similarity_codebook, encoding=encoding,
                         sigma_pi=sigma_pi)
    ids = torch.tensor(list(layer._tensor_row_keys))
    evidence = torch.rand(3, len(ids), 2, requires_grad=True)
    field = evidence.new_zeros(3, reader.rows, 2).index_copy(1, ids, evidence)
    expected = encoding.given(field, field[:, :18])
    expected_grad = torch.autograd.grad(expected.square().sum(), evidence, retain_graph=True)
    dead = torch.ones(reader.rows, dtype=torch.bool)
    dead[ids] = False
    owner.similarity_codebook.W[dead] = float('nan')
    prepare_geometry(SimpleNamespace(inputSpace=SimpleNamespace(look_network=reader)), owner)
    assert reader._geometry.order_widths == (4, 0, 3, 0)
    actual = encoding.given(field, field[:, :18])
    actual_grad = torch.autograd.grad(actual.square().sum(), evidence)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)


@predictors
def test_empty_inventory_then_equal_count_reseat_rebinds_cached_projection(sigma_pi):
    model, owner, layer = _fixture(sigma_pi)
    reader = model.inputSpace.look_network
    h = torch.rand(1, reader.width)
    field = torch.rand(1, reader.rows, 2)
    layer._tensor_row_keys.clear()
    prepare_geometry(model, owner)
    assert not reader.request(h).count_nonzero()
    assert not reader.given(field, field).count_nonzero()
    for seat in (7, 40):
        layer._tensor_row_keys.clear()
        layer._tensor_row_keys[seat] = 1
        prepare_geometry(model, owner)
        assert reader.request(h).any(dim=(1, 2)).nonzero().flatten().tolist() == [seat]
        torch.testing.assert_close(reader.given(field, field)[:, -2:], torch.log1p(field[:, seat]))
        torch.testing.assert_close(reader._inv_norm_cache[1], owner.similarity_codebook.W[[seat]])


def test_upper_order_salience_matches_dense_values_and_gradients():
    import Salience
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import weigh

    owner = _cs(nS=32, order=3)
    word, cat, dog, green = [_mint_row(owner, order, owner.new_concept()) for order in (0, 1, 1, 2)]
    weigh(owner, owner.add_concept_edge(cat, word), 0.7, negated=True)
    weigh(owner, owner.add_concept_edge(green, cat), 0.6)
    reader = LookNetwork(owner.nVectors, 6, concept_dim=16, codebook=owner.similarity_codebook)
    prepare_geometry(SimpleNamespace(inputSpace=SimpleNamespace(look_network=reader)), owner)
    geometry = reader._geometry
    values = torch.rand(4, 2, 1, 2, requires_grad=True)
    dense = values.new_zeros(owner.nVectors, 2, 1, 2).index_copy(0, torch.tensor([word, cat, dog, green]), values)
    expected = Salience.descend_orders(owner, dense, charted=True)
    compact = Salience.descend_orders(owner, geometry.take(dense), charted=True, geometry=geometry)
    actual = geometry.expand_rows(compact, owner.nVectors)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), values, retain_graph=True),
                               torch.autograd.grad(expected.sum(), values))


def test_look_salience_over_physical_rows_and_an_upper_order():
    import Salience
    from basic_fixtures import feature
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import weigh

    owner = _cs(nS=64, order=3)
    word, cat, green = [_mint_row(owner, order, owner.new_concept()) for order in (0, 1, 2)]
    feature(owner, word, 'ps', 17, size=1.)
    weigh(owner, owner.add_concept_edge(cat, word), 0.7, negated=True)
    weigh(owner, owner.add_concept_edge(green, cat), 0.6)
    reader = LookNetwork(owner.nVectors, 6, concept_dim=16, codebook=owner.similarity_codebook)
    ids = torch.tensor([word, cat, green])
    values = torch.rand(3, 2, 2, requires_grad=True)
    request = values.new_zeros(owner.nVectors, 2, 2).index_copy(0, ids, values * 0.2)
    field = torch.rand(16, 2, 3, 2) * 0.02
    rows = torch.tensor([0, 1, 2, 3])
    expected = Salience.asked_rows_lanes(owner, rows, request, field)
    prepare_geometry(SimpleNamespace(inputSpace=SimpleNamespace(look_network=reader)), owner)
    actual = Salience.asked_rows_lanes(owner, rows, request, field)
    assert actual.count_nonzero()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), values, retain_graph=True),
                               torch.autograd.grad(expected.sum(), values))


def _dense_placement(x, delta, edges):
    """Pre-indexing oracle, including simultaneous crossings and the final sweep."""
    x = x.clamp(0., 1.)
    edges = edges & ~torch.eye(len(x), dtype=torch.bool)
    adjacency = (edges | edges.T).float()
    degree = adjacency.sum(1, keepdim=True)
    center = (adjacency @ x) / degree.clamp_min(1.)
    target = x + .1 * delta
    target = torch.where(degree > 0, .9 * target + .1 * center, target).clamp(0., 1.)

    def bounds(value):
        return (torch.where(edges[..., None], value[None], 0.).amax(1),
                torch.where(edges.T[..., None], value[None], 1.).amin(1))

    lo, hi = bounds(x)
    result = torch.where(lo <= hi, target.clamp(lo, hi), .5 * (lo + hi))
    for _ in range(8):
        lo, hi = bounds(result)
        below, above = result < lo - 1e-7, result > hi + 1e-7
        result = torch.where(below, .5 * (result + lo), result)
        result = torch.where(above, .5 * (result + hi), result)
    for _ in range(8):
        result = torch.maximum(result, bounds(result)[0])
    return result


def test_placement_indexed_and_static_tiles_match_dense():
    from ConceptPlacement import em_placement_step
    from torch._dynamo.testing import CompileCounter
    counter = CompileCounter()
    compiled = torch.compile(em_placement_step, fullgraph=True, backend=counter)
    x = torch.rand(64, 16)
    delta = torch.randn_like(x)
    pairs = torch.zeros(64, 64, dtype=torch.bool)
    pairs[32:, :32] = torch.eye(32, dtype=torch.bool)
    for mask in (pairs, pairs | pairs.T, torch.rand(64, 64) < .0625,
                 torch.rand(64, 64) < .5, torch.zeros_like(pairs)):
        expected = _dense_placement(x, delta, mask)
        for fn in (em_placement_step, compiled):
            actual = fn(x, delta=delta, parts=mask, wholes=mask.T)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert counter.frame_count == 1


def test_placement_sparse_chain_never_expands_the_relation_by_code_width():
    from ConceptPlacement import em_placement_step
    from torch.utils._python_dispatch import TorchDispatchMode

    class Limit(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            for item in result if isinstance(result, tuple) else (result,):
                if torch.is_tensor(item):
                    assert item.numel() <= 512 ** 2, (func, item.shape)
            return result

    chain = torch.eye(512, dtype=torch.bool).roll(1, 0)
    chain[0] = False
    codes = torch.rand(512, 16).sort(0).values
    with Limit():
        out = em_placement_step(codes, parts=chain)
    assert (out[1:] >= out[:-1]).all()
