"""Structural compaction must preserve holes, disconnected rows and gradients."""
import torch
from HostReads import HostReads, accelerator_rules


def test_sparse_products_reuse_only_live_coordinates():
    from Layers import OrderFieldPi
    layer = OrderFieldPi(7, 11, 0)
    field = torch.rand(3, 1, 2, 7, requires_grad=True)
    stated = torch.rand(11, 3, 1, 2, requires_grad=True)
    grad = torch.randn_like(stated)

    def run():
        result = layer(field, stated)[0]
        return (result, *torch.autograd.grad(result, (field, layer.exponents, stated), grad))

    for row in (None, 7, 3):
        if row is not None:
            with torch.no_grad():
                layer.coordinates[row, :2] = torch.tensor([2, 6])
                layer.exponents[row, :2] = torch.rand(2)
        # Force the unprepared dense path for the reference.
        with accelerator_rules():
            expected = run()
        layer.prepare_routes()
        with accelerator_rules(), HostReads() as census:
            actual = run()
        census.assert_boundary()
        for value, reference in zip(actual, expected, strict=True):
            assert torch.equal(value, reference)


def test_candidate_transpose_restricts_columns_without_changing_the_adjoint():
    from test_item11_joint_candidates import student
    model = student()
    try:
        sigma = model._concept_owner()._concept_allocator.layer(0).orders[0]
        rows = sigma.candidate_indices() + sigma.full_start
        ids = torch.arange(sigma.nInput)
        slots = torch.tensor([0, -1, 2, sigma._bias_column - 1])
        values = torch.rand(len(rows), 3, 1, 2, requires_grad=True)
        # The model comes with its parameters out of autograd, the local
        # session's rule (4011121613). The adjoint is still a derivative, so
        # the candidate weights are recorded here for this measurement alone.
        weights = sigma.candidate_weight
        assert not weights.requires_grad
        weights.requires_grad_(True)
        def run(compact):
            routes = sigma._full_weights_lanes(ids)
            cols, out = sigma.back_lanes(values, rows, full_routes=routes,
                                          products=slots if compact else None)
            if compact:
                assert cols is slots
            else:
                out = out.index_select(0, slots.clamp_min(0))
            out = torch.where((slots >= 0)[:, None, None, None], out, 0.)
            return out, *torch.autograd.grad(out.sum(), (values, weights))
        expected = run(False)
        with accelerator_rules(), HostReads() as census:
            result = run(True)
        census.assert_boundary()
        assert all(reference.ne(0).any() for reference in expected)
        for a, b in zip(result, expected, strict=True):
            torch.testing.assert_close(a, b)
    finally:
        model.End()


def test_observed_membership_is_independent_of_evidence_and_repeated_handles():
    from Expectation import symbol_activations
    keys = torch.eye(3).expand(2, -1, -1)
    values = keys[:, [0, 1, 1, 2]]
    occupied = torch.tensor([[True, True, True, False], [False, True, False, True]])
    lanes = torch.zeros(2, 4, 2)
    lanes[:, 1, 1] = .8
    ids = torch.tensor([0, -1, 1, 2]).expand(2, -1)
    args = dict(identities=ids, bank_ids=torch.arange(3))
    source, known = symbol_activations(keys, values, occupied, lanes, **args, with_known=True)
    assert torch.equal(source, symbol_activations(keys, values, occupied, lanes, **args))
    assert torch.equal(known, symbol_activations(keys, values, occupied, **args)[..., 0] > 0)
    assert known.tolist() == [[True, True, False], [False, True, True]]


def test_sparse_anticipation_routes_only_scheduled_streams():
    from types import SimpleNamespace
    from Expectation import ActivationPredictor
    from SymbolField import _anticipate_core

    keys = torch.rand(7, 4)
    orders = torch.arange(7) % 2
    owner = SimpleNamespace(_inter_predictor=ActivationPredictor(4, hidden=8),
        _bank_keys=keys, _bank_order_count=2, _bank_orders=orders,
        _bank_addresses=torch.arange(7), _prediction_inputs=lambda inputs, orders: (*inputs, orders))
    ids = torch.tensor([[0, 3], [1, 5], [2, 4]])
    values, lanes = keys[ids], torch.rand(3, 2, 2)
    live = torch.tensor([True, False, True])
    with accelerator_rules(), HostReads() as census:
        full = _anticipate_core(owner, lanes, values, orders[ids], ids)
        sparse = _anticipate_core(owner, lanes, values, orders[ids], ids, sparse=True, command_rows=live)
        idle = _anticipate_core(owner, lanes, values, orders[ids], ids, sparse=True, command_rows=~live & live)
    census.assert_boundary()
    for expected, actual in zip(full, sparse, strict=True):
        assert torch.equal(expected[live], actual[live])
    for read in sparse, idle:
        assert not read[-1][~live].any()
        assert not read[-2][~live].any()
    assert not idle[-1].any()


def test_shared_sigma_gathers_each_stream_and_preserves_gradient():
    from types import SimpleNamespace
    from Layers import SelectedSigma
    from Spaces import ConceptualSpace

    sigma = SelectedSigma(4, 3, 4)
    sigma.select([0, 1, 2], torch.tensor([[0, 4, 1, 6], [1, 4, 3, 2], [2, 5, 3, 7]]))
    owner = SimpleNamespace(order_zero=sigma, percept_delay=False, install_order_zero=lambda: sigma)
    calls = []

    def read(values, inputs, rows):
        calls.append(values.shape[1])
        return ConceptualSpace.order_zero_field(owner, values, inputs, rows)

    owner.order_zero_field = read
    values = torch.rand(4, 3, 2, 2, requires_grad=True)
    rows = torch.tensor([[0, 2, 1], [1, -1, 0]])
    grad = torch.randn(2, 3, 2, 2)

    def run():
        out = ConceptualSpace._read_percept_lanes(owner, values, torch.arange(4), rows,
                                                  publish=False, keep=False)
        return out, *torch.autograd.grad(out, (values, sigma.value), grad)

    reference = run()
    # A Sigma that learns locally is read for all streams together.
    sigma._inverse_local = True
    with accelerator_rules(), HostReads() as census:
        actual = run()
    census.assert_boundary()
    assert calls == [1, 1, 1, 3]
    for a, b in zip(actual, reference, strict=True):
        torch.testing.assert_close(a, b)


def test_work_report_counts_overlapping_commands_once_per_lane():
    from RoundProfile import work_report
    empty = torch.tensor([False, False])
    missing = torch.full((2,), -1)
    command = (torch.tensor([True, False]), torch.tensor([0, -1]), empty, missing,
               torch.tensor([False, True]), missing, None)
    idle = (empty, missing, empty, missing, ~empty, missing, None)
    report = work_report(([command, idle], [(2., 3.), (5., 6.)], 0., 7.))
    assert report['lane_turns_with_command'] == 1 and report['lane_slots'] == 4
    assert report['turns_with_command'] == 1 and report['turns'] == 2
    assert report['issued'] == dict(look=1, rule=1, push=0, tree=0, reverse=0, stroke=0)
    assert report['failed'] == 3
    assert (report['forward_s'], report['backward_s'], report['tail_s']) == (4., 2., 1.)


def test_occupied_match_uses_handles_or_same_order_coordinates():
    """Run directly on Metal as well as through the portable implementation."""
    from Expectation import symbol_activations
    from util import TheDevice
    device = TheDevice.get()
    bank = torch.eye(4, device=device)
    keys = bank.expand(3, -1, -1)
    values = bank[[0, 1, 2, 3, 0, 1]].repeat(3, 1, 1)
    values[:, 2, 0] = 5.e-6
    values[:, 3, 0] = 2.e-5
    names = torch.tensor([11, 23, -1, -1, -1, -1], device=device).expand(3, -1)
    occupied = torch.ones(3, 6, dtype=torch.bool, device=device)
    occupied[1] = False
    occupied[2, :2] = False
    args = dict(identities=names, bank_ids=torch.arange(10, 14, device=device),
                key_orders=torch.tensor([0, 0, 1, 1], device=device),
                value_orders=torch.tensor([1, 0, 1, 1, 1, 1], device=device).expand(3, -1),
                with_known=True)
    expected = symbol_activations(keys, values, occupied, **args)
    actual = symbol_activations(keys, values, occupied, sparse=True, **args)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)
    assert actual[1].tolist() == [[False, True, True, False], [False] * 4, [False, False, True, False]]


def test_frozen_sigma_reuses_full_routes_until_either_lane_changes():
    from SigmaPi4 import SparseSigma4
    from RoundTensors import index_range
    layer = SparseSigma4(16, 8, 2, n_candidates=3)
    layer.full_start, layer.source_range, layer._bias_column = 5, (3, 7), 12
    layer.requires_grad_(False)
    ids = index_range(16, layer.candidate_weight.device)
    for lane in (layer.candidate_weight, layer.candidate_against):
        full = layer._full_weights_lanes(ids)
        repeated = layer._full_weights_lanes(ids)
        assert all(a is b for a, b in zip(full, repeated))
        lane[:, 5].add_(1)
        new = layer._full_weights_lanes(ids)
        assert not all(torch.equal(a, b) for a, b in zip(full, new))
        torch.testing.assert_close(new, layer._full_weights_lanes(ids.clone()), rtol=0, atol=0)
    layer.requires_grad_(True)
    sum(v.sum() for v in layer._full_weights_lanes(ids)).backward()
    assert layer.candidate_weight.grad.any() and layer.candidate_against.grad.any()


def test_empty_indexed_sigma_preserves_autocast_promotion():
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(16, 8, 2, n_candidates=3)
    layer.full_start, layer.source_range, layer._bias_column = 5, (3, 7), 12
    x = torch.rand(16, 2, 3, 2)
    ids = torch.arange(16)
    rows = torch.arange(8)
    assert not layer.live_places.numel()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        for options in (dict(piles=True), dict(reduce_lanes=True)):
            actual = layer._sums(x, ids, rows, False, **options)
            indexed = super(SparseSigma4, layer)._sums(x, ids, rows, False, **options)
            def project(v, w):
                return torch.nn.functional.linear(v.movedim(0, -1), w).movedim(-1, 0)
            if options.get('piles'):
                pos, neg = layer._full_weights_lanes(ids)
                full = project(x, pos) + project(x.flip(-1), neg)
            else:
                full = project(x[..., 0] - x[..., 1], layer._full_weights(ids))
            expected = torch.cat((indexed[:5], full))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert actual.dtype == x.dtype
            assert not actual[:5].any()
