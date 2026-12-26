"""The explicit measurement boundary on open evidence."""
import pytest
import torch

from ClauseRow import Clause
from Language import GRAMMAR_LAYER_CLASSES
from Meaning import ConceptualMeaning
from MeaningCodes import compose
from architecture import WHERE_WIRES, WHEN_WIRES


def test_measuring_scoped_poles_matches_meaning_and_thought():
    from ThoughtFaces import measure
    from FieldLogic import reduce
    layer = GRAMMAR_LAYER_CLASSES['measure'](representation='poles')
    pairs = torch.tensor([[.8, .5], [.5, .8], [1., 1.], [0., 0.], [0., 1.]],
                         requires_grad=True)
    target = torch.tensor([[.8-.5, 0.], [0., .8-.5], [0., 0.], [0., 0.], [0., 1.]])
    torch.testing.assert_close(layer(pairs), target)
    torch.testing.assert_close(reduce(pairs, operation='measure'), target)
    torch.testing.assert_close(compose('measure', pairs.T.flatten()), target.T.flatten())
    for poles, expected in zip(pairs.tolist(), target.tolist()):
        result = measure(None, {'argin1': tuple(poles)})
        assert [result['support_true'], result['support_false']] == pytest.approx(expected)
    layer(pairs).sum().backward()
    assert pairs.grad.isfinite().all()
    with pytest.raises(NotImplementedError):
        layer.reverse(target)


def test_durable_root_uses_one_measured_row_and_preserves_its_content():
    from part_fixtures import native_store
    width = WHERE_WIRES + WHEN_WIRES + 4
    store, _ = native_store(width=width, percept_width=width, capacity=1)
    point = torch.linspace(0., .8, width)
    clause = Clause(ConceptualMeaning.from_description(point), point=point, evidence=(.5, .8))
    row = store.write_clause(clause)
    assert len(store) == 1
    assert float(store.trust[row]) == pytest.approx(-.5)
    torch.testing.assert_close(store.slots[row, :4], point[:4])
    assert clause.evidence == (.5, .8)


def test_modal_diagnostics_partition_independent_graded_evidence():
    from ConceptEvidence import corners
    pair = torch.tensor([[.75, .4], [1., 1.], [0., 0.]])
    expected = torch.tensor([[.45, .1, .3, .15], [0., 0., 1., 0.], [0., 0., 0., 1.]])
    torch.testing.assert_close(corners(pair), expected)
    torch.testing.assert_close(corners(pair).sum(-1), torch.ones(len(pair)))


def test_unsigned_static_routes_and_normalized_transpose():
    from Sigma4 import Sigma4
    sigma = Sigma4(1, 1)
    with torch.no_grad():
        sigma.weight.copy_(torch.eye(2).reshape_as(sigma.weight))
    x = torch.tensor([[.2], [.2]])
    torch.testing.assert_close(sigma.back_sums(sigma.sums(x)), x)
    with torch.no_grad():
        sigma.weight.copy_(torch.tensor([[1., .5], [.5, 1.]]).reshape_as(sigma.weight))
    torch.testing.assert_close(sigma.back_sums(sigma.sums(x)), torch.full_like(x, .36))
    torch.testing.assert_close(torch.linalg.pinv(sigma.routes().view(2, 2)) @ sigma.sums(x), x)
    # A cold observation can tell against hot; hearing 'not hot' need not
    # tell for cold. Grammatical negation still exchanges exactly one pair.
    pair = Sigma4(2, 2)
    with torch.no_grad():
        pair.weight.zero_()
        pair.weight[0, 0, 0, 0] = 1.
        pair.weight[1, 1, 0, 0] = 1.
        pair.weight[1, 1, 1, 1] = 1.
    cold = torch.tensor([[1., 0.], [0., 0.]])
    not_hot = torch.tensor([[0., 0.], [0., 1.]])
    torch.testing.assert_close(pair.sums(cold), torch.tensor([[1., 0.], [0., 1.]]))
    torch.testing.assert_close(pair.sums(not_hot), not_hot)


def test_unary_stm_result_keeps_its_operand_open():
    from FieldLogic import TRUTH_ACTION
    from Memory import STMChunks as Tree
    from OperatorStores import OperatorStores, UNARY
    for name, expected in (('measure', (.7333333333-.2, 0.)), ('not', (.2, .7333333333)), ('non', (0., 0.))):
        poles = torch.tensor([[.7333333333, .2]])
        tree = Tree.empty(1, 4, 3)
        rows = torch.ones(1, dtype=torch.bool)
        value = torch.zeros(1, 3)
        tree, leaf = Tree.deposit(tree, value, rows, truth=poles)
        stores = OperatorStores()
        stores.open(tree)
        stores.write(value, UNARY, present=rows, arity=1, truth_action=TRUTH_ACTION[name])
        tree = stores.close()
        torch.testing.assert_close(tree[Tree.TRUTH][0, leaf], poles)
        torch.testing.assert_close(tree[Tree.TRUTH][0, Tree.at(tree)], torch.tensor([expected]))


def test_percept_salience_recovers_both_piles_and_excludes_a_known_input():
    from Layers import SelectedSigma
    from Salience import rows_asked
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    sigma = SelectedSigma(3, 1, 3)
    sigma.negation.scale = 0.
    sigma.select([0], [[0, 4, 2]])
    for i in range(3):
        sigma.set_w(i, 1.)
    values = torch.tensor([.2, .2, .3])
    lanes = torch.stack((values, values * 0.), -1)
    sums = sigma.sums(lanes, torch.arange(3), [0], piles=True)
    torch.testing.assert_close(sums, torch.tensor([[.5, .2]]))
    actual = rows_asked(sigma, [0, 1, 2, -1], sums.tanh(), charted=True,
                        known=(values[2:], [2]))
    torch.testing.assert_close(actual, torch.tensor([.2, .2, 0., 0.]))
    actual.sum().backward()
    assert sigma.value.grad.isfinite().all()


def test_higher_order_transpose_preserves_conflicting_input_lanes():
    from Layers import SelectedSigma
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    sigma = SelectedSigma(2, 1, 2)
    sigma.negation.scale = 0.
    sigma.select([0], [[0, 1]])
    sigma.set_w(0, 1.)
    sigma.set_w(1, 0.)
    source = torch.tensor([[[.4, .4]], [[.1, .8]]])
    rows = torch.tensor([0])
    target = sigma.sums(source, torch.arange(2), rows, piles=True)
    cols, answer = sigma.back_lanes(target, rows)
    torch.testing.assert_close(answer[cols == 0], source[:1])
    torch.testing.assert_close(answer[cols == 1], torch.zeros_like(source[1:]))


def test_selected_sigma_has_no_common_or_pivotless_and_keeps_nonneg_positive_reads():
    from Layers import SelectedSigma
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    layer = SelectedSigma(2, 1, 2)
    assert not hasattr(layer, 'common')
    assert not hasattr(layer, 'pivotless')
    layer.negation.scale = 0.
    layer.select([0], [[0, 1]])
    layer.set_w(0, 1.)
    layer.set_w(1, .3)
    with torch.no_grad():
        layer.contrary[1] = torch.tensor([.7, 0.])
    impulses = torch.eye(2)[None]
    actual = layer.sums(impulses, [1], [0], piles=True)[0]
    expected = torch.tensor([[.3, 0.], [.4, 0.]])
    torch.testing.assert_close(actual, expected)
    state = layer.state_dict()
    assert not any(k.endswith('common') for k in state)
    other = SelectedSigma(2, 1, 2)
    other.negation.scale = 0.
    other.load_state_dict(state)
    torch.testing.assert_close(other.sums(impulses, [1], [0], piles=True)[0], expected)


def test_square_wiring_keeps_one_symbol_for_each_column_across_statements():
    from Layers import ConceptStore
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    store = ConceptStore(4, 4, blocks=(2, 2))
    before = torch.arange(store.nInput)
    torch.testing.assert_close(store.owners, before)
    store.state(2, 0)
    store.state(3, 0)
    assert store.stated[2, 0] == store.stated[3, 0]
    torch.testing.assert_close(store.owners, before)


def test_symbol_pi_log_transpose_is_the_adjoint_with_crossed_lanes():
    from Layers import SparsePiLDU
    pi = SparsePiLDU(2, 2, 6)
    pi.add(0, 0, 1.)
    pi.add(1, 1, 1.)
    entry = pi.add(0, 1, .4)
    pi.lane_sources[entry] = torch.tensor([1, 0])
    x = torch.tensor([[[.4, -.2]], [[-.3, .8]]], requires_grad=True)
    demand = torch.tensor([[[.4, .6]], [[.5, -.2]]])
    expected, = torch.autograd.grad((pi.up(x) * demand).sum(), x)
    torch.testing.assert_close(pi.transpose_logs(demand), expected)
    rows, compact = pi.back_logs_at(torch.arange(2), demand, transpose=True)
    torch.testing.assert_close(compact, expected[rows])


def test_selected_sigma_keeps_nonneg_positive_reads_without_contrary_common():
    from Layers import SelectedSigma
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    sigma = SelectedSigma(2, 1, 2).enable_stated()
    chosen = sigma.draw_sides([0], [[0, 1]])
    torch.testing.assert_close(chosen, torch.tensor([[0, 1]]))
    sigma.select([0], chosen)
    with torch.no_grad():
        sigma.value[1] = .2
    source = torch.tensor([[[1., 0.]]])
    sigma.negation.scale = 0.
    torch.testing.assert_close(sigma.sums(source, [1], [0], piles=True), torch.tensor([[[.2, 0.]]]))
    sigma.negation.scale = 1.
    torch.testing.assert_close(sigma.sums(source[..., 0], [1], [0], presence=True), torch.tensor([[.2]]))


def test_higher_order_pivot_free_four_route_sigma4_and_round_trip():
    from Layers import ConceptStore, SelectedSigma
    from SigmaPi4 import SparseSigma4
    from test_basicmodel import _populate_test_config
    _populate_test_config()

    sigma = SparseSigma4(2, 2, 2, naive=False).enable_four_route()
    assert bool((sigma.held < 0).all()) and not sigma._any_held
    sigma.select([0, 1], [[0, 1], [1, 0]])
    # Row 0 reads col 0 with simultaneous (w_ff=1.0, w_fa=0.8) and col 1 with (0.5, 0.2).
    sigma.set_routes(0, [[1.0, 0.8], [0.0, 0.0]])
    sigma.set_routes(1, [[0.5, 0.2], [0.0, 0.0]])
    sigma.set_routes(2, [[0.0, 0.0], [0.4, 0.9]])
    sigma.set_routes(3, [[0.0, 0.0], [0.0, 0.0]])
    assert (sigma._pile_routes() >= 0).all()

    piles = sigma.sums(torch.tensor([[[1., 0.]], [[0., 1.]]]), [0, 1], [0, 1], piles=True)
    torch.testing.assert_close(piles, torch.tensor([[[1.0, 0.8]], [[0.4, 0.9]]]))
    # Disputed BOTH input (0.2, 0.2) preserves both lanes through pivot-free back_lanes_4 / back_rows.
    both_sigma = SparseSigma4(2, 2, 2, naive=False).enable_four_route()
    both_sigma.select([0, 1], [[0, -1], [1, -1]])
    both_sigma.set_routes(0, [[1.0, 0.0], [0.0, 1.0]])
    both_sigma.set_routes(2, [[1.0, 0.0], [0.0, 1.0]])
    x = torch.tensor([[[0.2, 0.2]], [[0.3, 0.1]]])
    out = both_sigma.negation.from_sums(both_sigma.sums(x, [0, 1], [0, 1], piles=True))
    recovered = both_sigma.back_lanes_4(out, torch.tensor([0, 1]), charted=True)
    torch.testing.assert_close(recovered, x, atol=1e-5, rtol=0.)
    recovered.sum().backward()
    assert both_sigma.four_routes.grad is not None and both_sigma.four_routes.grad.isfinite().all()

    # ConceptStore higher orders support enable_four_route + orders_state round-trip without pivots.
    store = ConceptStore(4, 4, blocks=(2, 2))
    store.enable_four_route()
    store.state(2, 0)
    store.state(3, 1)
    assert all(bool((s.held < 0).all()) for s in store.orders)
    place = store.order_sigma(1).find(0, 0)
    store.order_sigma(1).set_routes(place, [[0.7, 0.4], [0.1, 0.6]])
    saved = store.orders_state()
    again = ConceptStore(4, 4, blocks=(2, 2))
    again.load_orders_state(saved)
    torch.testing.assert_close(again.order_sigma(1).four_routes, store.order_sigma(1).four_routes)
