"""Two receptive fields, one signed map and a paired inverse per order."""
import torch
from HostReads import HostReads, accelerator_rules
from SparseGraph import Operator, Pi, Sigma, product_support


def test_rectangular_svd_handles_dependent_rows():
    w = torch.tensor([[2., 0., 1.], [4., 0., 2.]])
    op = Operator(w, torch.arange(2))
    y = torch.randn(2, 7)
    with accelerator_rules(), HostReads() as census:
        x = op.inverse(y)
        again = op.inverse(op.apply(x))
    census.assert_boundary()
    torch.testing.assert_close(x, torch.linalg.pinv(w) @ y)
    torch.testing.assert_close(again, x)


def test_sigma_pairs_share_one_signed_map_and_prune_in_place(monkeypatch):
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(7, 5, 2, n_candidates=2)
    layer.normalized = False
    layer.negation.scale = 0.
    layer.enable_four_route(init_existing=False)
    layer.seat_candidates(1, 3)
    layer.full_start, layer.source_range, layer._bias_column = 3, (0, 4), 5
    k = layer.add_read(0, 2)
    with torch.no_grad():
        layer.four_routes[k].copy_(torch.tensor([[.4, .1], [.2, .6]]))
        layer.candidate_weight[0, 3] = 1.
    op = Sigma(layer)
    values = torch.rand(7, 2, 3, 2)
    ids = torch.arange(7)
    slots = torch.tensor([[0, 3], [1, 4], [4, -1]])
    # Project asymmetric legacy lanes onto one signed coefficient.
    assert torch.isclose(op.op.weight[0, 2], torch.tensor(.35))
    pos, neg = layer._full_weights_lanes(ids)
    w = torch.zeros(5, 7)
    w[0, 2] = .35
    w[3:] = pos - neg
    dense = torch.einsum('rs,sbtl->rbtl', w.relu(), values) + torch.einsum(
        'rs,sbtl->rbtl', (-w).relu(), values.flip(-1))
    expected = dense[slots.clamp_min(0), torch.arange(2)[None]] * (slots >= 0)[..., None, None]
    monkeypatch.setattr(torch.sparse, 'mm', forbidden)
    with accelerator_rules(), HostReads() as census:
        actual = op.forward(values, ids, slots, True)
    census.assert_boundary()
    assert op.op.narrow == 1
    torch.testing.assert_close(actual, expected)
    assert not actual[1, 0].any()
    with torch.no_grad():
        layer.candidate_weight[0, 3] = layer.candidate_against[0, 3] = 0.
    pruned = Sigma(layer)
    assert torch.equal(pruned.op.rows, op.op.rows)
    assert pruned.op.weight[1, 3] == 0


def test_pi_uses_one_sparse_chart_for_established_and_candidate_rows(monkeypatch):
    from Layers import OrderFieldPi
    layer = OrderFieldPi(5, 6, 2)
    layer.seat_candidates(0, 4)
    layer.full_start = 4
    with torch.no_grad():
        layer.coordinates[1, :2] = torch.tensor([1, 3])
        layer.exponents[1, :2] = torch.tensor([.3, 1.])
        layer.candidate_weight[0] = torch.tensor([0., .3, 0., 1., 0.])
        layer.candidate_weight[1].zero_()
    field = torch.rand(2, 4, 2, 5)
    field[0, 0, :, 3] = 0
    field[1, 2, :, 1] = 0
    stated = torch.rand(6, 2, 4, 2)
    expected = layer(field, stated)[0]
    layer._graph_matrix = Pi(layer)
    monkeypatch.setattr(torch.sparse, 'mm', forbidden)
    with accelerator_rules(), HostReads() as census:
        actual = layer(field, stated)[0]
    census.assert_boundary()
    assert layer._graph_matrix.op.narrow == 1
    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual[0], stated[0])
    assert not actual[5].any()


def test_known_delay_is_subtracted_and_excluded_from_inverse():
    from SigmaPi4 import SparseSigma4
    layer = SparseSigma4(4, 2, 2, n_candidates=2)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    with torch.no_grad():
        layer.candidate_weight.copy_(torch.tensor([[1., 0., .5, 0.], [0., 1., 0., .5]]))
        layer.candidate_against.zero_()
    matrix = Sigma(layer, delay=2)
    ids = torch.arange(4)
    rows = torch.arange(2)
    x = torch.rand(4, 3, 1, 2)
    with accelerator_rules(), HostReads() as reads:
        sums = matrix.forward(x, ids, rows, False)
        known = x[2:], ids[2:]
        restored = matrix.reverse(sums, rows, ids, known)
    reads.assert_boundary()
    torch.testing.assert_close(restored[:2], x[:2])
    assert not restored[2:].any()


def test_log_credit_uses_inverse_of_the_same_pi():
    from Layers import OrderFieldPi
    layer = OrderFieldPi(3, 2, 1)
    layer.seat_candidates(0, 1)
    layer.full_start = 1
    layer._inverse_local = True
    with torch.no_grad():
        layer.coordinates[0, 0] = 0
        layer.exponents[0, 0] = 2.
        layer.candidate_weight[0] = torch.tensor([0., .5, 0.])
    layer._graph_matrix = Pi(layer)
    field = torch.full((1, 1, 2, 3), .25, requires_grad=True)
    out, _ = layer(field, field.new_zeros(2, 1, 1, 2))
    out.log().sum().backward()
    torch.testing.assert_close(field.grad * field, torch.tensor([.5, 2., 0.]).expand_as(field))


def test_ordinary_backward_uses_dense_adjoint_without_coo(monkeypatch):
    matrix = torch.tensor([[.3, 0., .7], [0., .1, .5]])
    op = Operator(matrix, torch.arange(2))
    values = torch.rand(3, 4, requires_grad=True)
    incoming = torch.rand(2, 4)
    monkeypatch.setattr(torch.sparse, 'mm', forbidden)
    op.apply(values).backward(incoming)
    torch.testing.assert_close(values.grad, matrix.T @ incoming)


def forbidden(*args, **kw):
    raise AssertionError("a host factorization or COO kernel was invoked")


def test_oja_and_newton_schulz_keep_both_thin_frames_orthonormal(monkeypatch):
    monkeypatch.setattr(torch.linalg, 'svd', forbidden)
    monkeypatch.setattr(torch.sparse, 'mm', forbidden)
    w = torch.randn(5, 11)
    x = torch.randn(11, 18)
    with accelerator_rules(), HostReads() as census:
        op = Operator(w, torch.arange(5))
        initial = op.weight.clone()
        for _ in range(12):
            op.oja(x, w @ x, .03)
    census.assert_boundary()
    assert not torch.equal(initial, op.weight)
    for q in (op.U, op.V):
        torch.testing.assert_close(q.T @ q, torch.eye(5))
    torch.testing.assert_close((op.U * op.sigma) @ op.V.T, op.weight)


def test_signed_poles_are_monotone_and_disputes_survive_both_maps():
    w = torch.tensor([[1., -1., 0.], [1., 1., -2.]])
    op = Operator(w, torch.arange(2), narrow=1)
    for read, width in ((op.forward, 3), (op.reverse, 2)):
        same = torch.rand(width, 7, 1) + .25
        dispute = read(same.expand(-1, -1, 2))
        assert (dispute > 0).all()
        torch.testing.assert_close(dispute[..., 0], dispute[..., 1])
        x = torch.rand(width, 7, 2)
        for pole in (0, 1):
            more = x.clone()
            more[..., pole] += torch.rand_like(more[..., pole])
            assert (read(more) >= read(x)).all()
    # W^+ W projects onto the input row space, including mixed signs.
    signed = w.T @ torch.randn(2, 7)
    both = torch.rand(3, 7, 1)
    inputs = torch.stack((signed.relu(), (-signed).relu()), -1) + both
    restored = op.reverse(op.forward(inputs))
    torch.testing.assert_close(restored[..., 0] - restored[..., 1], signed)


def test_exact_binary_net_roundtrip_and_rank_cutoff():
    w = torch.tensor([[0., -2.], [.5, 0.]])
    op = Operator(w, torch.arange(2))
    x = torch.tensor([[[1., .25]], [[.5, 1.]]])
    y = op.reverse(op.forward(x))
    assert torch.equal(y[..., 0] - y[..., 1], x[..., 0] - x[..., 1])
    small = Operator(torch.diag(torch.tensor([2., 2.**-16])), torch.arange(2))
    assert torch.equal(small.M, torch.diag(torch.tensor([.5, 0.])))


def test_projection_narrows_stable_active_candidate_and_recycles_only_its_slot():
    from SigmaPi4 import SparseSigma4
    from SparseGraph import reserve, adopt, K
    layer = SparseSigma4(32, 4, 2, n_candidates=2)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    reserve(layer, 2, 2)
    with torch.no_grad():
        layer.candidate_weight.zero_()
        layer.candidate_against.zero_()
        layer.candidate_weight[0, :K] = 1.
        layer.candidate_weight[0, K:] = .15
    history = []
    for _ in range(2):
        bank = Sigma(layer)
        bank.op.forward(torch.ones(32, 1, 2))
        with accelerator_rules(), HostReads() as census:
            adopt([bank], .1)
        census.assert_boundary()
        history.append((layer.rf_live.clone(), layer.candidate_weight.clone()))
    assert not history[0][0].any() and history[1][0].any()
    assert not history[0][1][0, K:].any()
    assert layer.rf_live.tolist() == [True, False]
    assert torch.equal(layer.rf_indices[0].sort().values, torch.arange(K))
    assert layer.rf_weights[0].gt(0).all()
    assert not torch.equal(history[0][1][0], history[1][1][0])
    assert not layer.candidate_weight[1].any()
    promoted = Sigma(layer)
    assert promoted.op.rows[0] == 2
    assert promoted.op.weights.size(1) == K
    assert promoted.op.forward(torch.ones(32, 1, 2))[0].gt(0).all()


def test_wide_stable_active_candidate_graduates_on_second_read_only():
    from SigmaPi4 import SparseSigma4
    from SparseGraph import reserve, adopt, K
    width = 8709
    layer = SparseSigma4(width, 4, 2, n_candidates=2)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    reserve(layer, 2, 2)
    with torch.no_grad():
        layer.candidate_weight.fill_(1.e-5)
        layer.candidate_against.zero_()
        layer.candidate_weight[0, :K] = torch.linspace(.02, .1, K)
    for observation in range(2):
        bank = Sigma(layer)
        bank.op.record_sample(torch.zeros(width, 1), torch.tensor([[0.], [0.], [1.], [0.]]))
        with accelerator_rules(), HostReads() as census:
            adopt([bank], .01)
        census.assert_boundary()
        if not observation:
            assert not layer.rf_live.any()
            assert layer.rf_stability.tolist() == [1, 0]
            assert layer.candidate_weight[0].count_nonzero() == K
            previous = layer.candidate_weight[0].clone()
    assert layer.rf_live.tolist() == [True, False]
    assert torch.equal(layer.rf_indices[0].sort().values, torch.arange(K))
    assert layer.rf_weights[0].gt(0).all()
    assert not torch.equal(previous, layer.candidate_weight[0])
    assert layer.candidate_weight[1].count_nonzero() == width
    promoted = Sigma(layer)
    assert promoted.op.rows[0] == 2
    assert promoted.op.weights.size(1) == K
    assert promoted.op.forward(torch.ones(width, 1, 2))[0].gt(0).all()


def test_window_sigma_matches_full_read_and_inverse_with_shared_delay():
    from types import SimpleNamespace
    from SparseGraph import _WindowRead
    from SigmaPiOperator import paired
    op = Operator(torch.randn(4, 11), record=True)
    ids = torch.tensor([3, 1, 5])
    bank = SimpleNamespace(op=op, ids=ids, layer=SimpleNamespace(nInput=11, _bias_column=6),
                           current_weight=op.weight[:, ids], suffix_weight=op.weight[:, 6:])
    x = torch.rand(3, 2, 5, 2, requires_grad=True)
    delay = torch.rand(5, 2, 1, 2, requires_grad=True)
    dense = torch.zeros(11, 2, 5, 2)
    dense[ids] = x.detach()
    dense[6:] = delay.detach()
    expected = op.forward(dense)
    error = torch.randn_like(expected)
    with accelerator_rules(), HostReads() as census:
        actual = _WindowRead.apply(x, delay, bank)
        dx, dd = torch.autograd.grad(actual, (x, delay), error)
    census.assert_boundary()
    torch.testing.assert_close(actual, expected)
    for a, b in zip(*op.samples):
        torch.testing.assert_close(a, b)
    inverse = paired(op.M, error)
    torch.testing.assert_close(dx, inverse[ids])
    torch.testing.assert_close(dd, inverse[6:].sum(2, keepdim=True))


def test_shared_instant_matches_interval_union_including_empty_lanes_and_ties():
    from ConceptEvidence import coincidence, simultaneous
    when = torch.tensor([[[3, 4], [0, 0], [3, 4]], [[0, 0]] * 3])
    x = torch.ones(2, 2, 3, 2, requires_grad=True)
    full = simultaneous(x, coincidence(when))
    actual = simultaneous(x, (when[..., 1:] > when[..., :1]))
    torch.testing.assert_close(actual, full)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(full.sum(), x))


def test_stream_bound_includes_overlapping_runs_crossing_both_edges():
    from BasicPercepts import window_capacity, run_capacity
    patterns = (b'aa', b'aaa')
    surface = b'a' * 100
    overlaps = sum(i < 54 and i + len(p) > 50 for p in patterns
                   for i in range(len(surface) - len(p) + 1))
    assert overlaps <= window_capacity(patterns, len(surface), 4) < run_capacity(patterns, len(surface))


def test_delivery_bounds_overlaps_without_double_counting_spelled_native_runs():
    from BasicPercepts import delivery_capacity, extra_capacity
    rows = list(range(256))
    # Two overlapping runs and a longer form can start on the same pair.
    # Repeated nominations of the same native span consume just one seat.
    staged = delivery_capacity(['aaaa', 'banana'], rows)
    patterns = [tuple(b'aa'), tuple(b'ana')]
    forms = (b'aa', b'aaa', b'ana', b'ban')
    bound = extra_capacity(staged, patterns, forms)
    assert bound == 6
    assert extra_capacity(staged, [], [b'zz']) == 0
    assert extra_capacity(staged, [], [b'a\x00']) is None
    rows[0] = rows[1]
    assert delivery_capacity(['aa'], rows) is None


def test_delivery_bound_covers_every_binary_input_with_masking():
    import itertools
    from BasicPercepts import delivery_capacity, extra_capacity
    forms = (b'ab', b'aa', b'aaa', b'bab')
    native = (b'aba', b'aa')
    for letters in itertools.product(b'ab', repeat=6):
        raw = bytes(letters)
        staged = delivery_capacity([raw.decode()], list(range(256)))
        bound = extra_capacity(staged, [tuple(p) for p in native], forms)
        for i in range(len(raw)+1):
            surface = raw[:i] + (b'\x00' if i < len(raw) else b'') + raw[i+1:]
            intervals = {(j, j+len(pattern)) for pattern in (*forms, *native)
                         for j in range(len(raw)) if surface.startswith(pattern, j)}
            assert len(intervals) <= bound


def test_candidate_growth_extends_published_frame_without_refactor(monkeypatch):
    import SigmaPiOperator as maps
    w = torch.tensor([[2., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 0.]])
    op = Operator(w, torch.tensor([5, 9, 11]), narrow=1, held=slice(1, 2))
    old_v = op.V
    original = op.weight.clone()
    monkeypatch.setattr(maps, 'factors', forbidden)
    with accelerator_rules(), HostReads() as census:
        op.append_candidates(torch.tensor([17, 21]))
        op.append_candidates(torch.tensor([30]))
        inverse = op.M
    census.assert_boundary()
    assert op.rows.tolist() == [5, 9, 11, 17, 21, 30]
    assert op.V is old_v and op.rank == 3
    assert torch.equal(op.weight[:3], original)
    assert op.weight[3:].abs().sum(1).gt(0).all()
    assert op.U[3:].abs().amax() <= .01
    torch.testing.assert_close(op.U.T @ op.U, torch.eye(op.rank))
    torch.testing.assert_close((op.U * op.sigma) @ op.V.T, op.weight)
    torch.testing.assert_close(inverse, torch.linalg.pinv(op.weight))
    free = op.weight.clone()
    free[:, 1] = 0
    torch.testing.assert_close(op.free_inverse, torch.linalg.pinv(free))
    x = torch.rand(4, 8)
    torch.testing.assert_close(op.apply(x), op.weight @ x)


def test_new_candidate_learns_in_old_subspace(monkeypatch):
    import SigmaPiOperator as maps
    op = Operator(torch.eye(3, 6))
    monkeypatch.setattr(maps, 'factors', forbidden)
    with accelerator_rules(), HostReads() as census:
        op.append_candidates(2)
        before = op.weight.clone()
        x = torch.eye(6)
        y = op.apply(x)
        y[-1, :3] += .25
        op.oja(x, y, .05)
    census.assert_boundary()
    assert not torch.equal(before[-1], op.weight[-1])
    torch.testing.assert_close(op.U.T @ op.U, torch.eye(3))
    torch.testing.assert_close(op.M @ op.weight, op.V @ op.V.T)


def test_promoted_slot_recruits_from_existing_frame_without_changing_other_slots():
    from SigmaPi4 import SparseSigma4
    from SparseGraph import reserve, adopt
    layer = SparseSigma4(8, 3, 2, n_candidates=2)
    layer.negation.scale = 0.
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    reserve(layer, 2, 1)
    with torch.no_grad():
        layer.candidate_weight.zero_()
        layer.candidate_against.zero_()
        layer.candidate_weight[0, 3] = 1.
        layer.rf_previous[0, -1] = 3
        layer.rf_stability[0] = 1
    bank = Sigma(layer)
    bank.op.record_sample(torch.zeros(8, 1), torch.tensor([[0.], [1.], [0.]]))
    with accelerator_rules(), HostReads() as census:
        adopt([bank], .1)
    census.assert_boundary()
    assert layer.rf_live[0]
    signed = layer.candidate_weight - layer.candidate_against
    assert 0 < signed[0, 3].abs() < .01
    assert torch.count_nonzero(signed) == 1


def test_recycled_pi_keeps_initial_exponent_mass():
    from Layers import OrderFieldPi
    from SparseGraph import reserve, adopt
    layer = OrderFieldPi(8, 2, 1)
    layer.seat_candidates(0, 0)
    layer.full_start = 0
    reserve(layer, 1, 1)
    with torch.no_grad():
        layer.candidate_weight.zero_()
        layer.candidate_weight[0, 1] = .5
        layer.rf_previous[0, -1] = 1
        layer.rf_stability[0] = 1
    bank = Pi(layer)
    bank.op.record_sample(torch.zeros(8, 1), torch.tensor([[0.], [1.]]))
    with accelerator_rules(), HostReads() as census:
        adopt([bank], .1)
    census.assert_boundary()
    assert layer.rf_live[0]
    assert (layer.candidate_weight >= 0).all()
    torch.testing.assert_close(layer.candidate_weight.sum(), torch.tensor(.25))


def test_held_rank_loss_does_not_corrupt_frame_before_or_after_growth(monkeypatch):
    import SigmaPiOperator as maps
    # Six rows but only five free columns. A numerical remnant of the
    # sixth direction must not be normalized into a duplicate column.
    w = torch.arange(48.).reshape(6, 8).sin() + torch.eye(6, 8)
    op = Operator(w, held=slice(1, 4))
    free = op.weight.clone()
    free[:, 1:4] = 0
    _, _, v = maps.factors(free)
    torch.testing.assert_close(v.T @ v, torch.eye(6))
    torch.testing.assert_close(op.free_inverse, torch.linalg.pinv(free))
    monkeypatch.setattr(maps, 'factors', forbidden)
    op.append_candidates(3)
    free = op.weight.clone()
    free[:, 1:4] = 0
    torch.testing.assert_close(op.free_inverse, torch.linalg.pinv(free))


@torch.no_grad()
def test_same_order_symbol_slots_keep_conceptual_hypercones_and_occurrences():
    from SparseGraph import _pi_eval_core, principal_window, write_products
    from Symbols import FieldPi
    # A concept can move inside a cone without changing its principal address.
    # One cone replaces principal 2, the other has no principal.
    principal = torch.tensor([2, 4, 6])
    replace = torch.tensor([0, 3])
    output_slot = torch.tensor([-1, -1, 0, -1, 1, -1, 2])
    addresses = torch.tensor([[2, 4], [4, 2]])
    field = torch.rand(2, 2, 3, 2)
    before = field.clone()
    codes = torch.tensor([[1., 0.], [0., 1.]])
    coordinates = FieldPi.field(codes, field)
    cones = torch.eye(2)
    narrow = torch.empty(0, 1, dtype=torch.long)
    y = _pi_eval_core(coordinates, cones, narrow, narrow.float(), cones, cones, None, False)[0]
    torch.testing.assert_close(y, field)
    page = principal_window(field, addresses, principal, False, output_slot, 2)
    storage = page.data_ptr()
    with accelerator_rules(), HostReads() as reads:
        actual = write_products(page, y, replace, torch.tensor([.5, .25]))
    reads.assert_boundary()
    assert actual.data_ptr() == storage
    assert not actual[[0, 2]].any()
    stated = principal_window(field, addresses, principal, False)
    torch.testing.assert_close(actual[1], stated[1])
    torch.testing.assert_close(actual[3], torch.lerp(y[0], stated[0], .5))
    torch.testing.assert_close(actual[4], y[1] * .75)
    assert torch.equal(before, field)


@torch.no_grad()
def test_concept_orders_write_to_one_page(monkeypatch):
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import weigh
    cs = _cs(nS=256, order=4)
    ids = [_mint_row(cs, i, 9000+i) for i in range(5)]
    for src, dst in zip(ids, ids[1:]):
        weigh(cs, cs.add_concept_edge(dst, src), .8)
    addresses = torch.tensor(ids)[:, None].expand(-1, 2)
    zero = torch.rand(1, 2, 3, 2)
    expected = cs._compose_at_rows(zero, (1,)*5, addresses, packed=True)[0]
    pages = []
    original = cs._concept_rung_presence
    def read(field, start, end, **kwargs):
        pages.append(field)
        assert torch.equal(field[:start], expected[:start])
        return original(field, start, end, **kwargs)
    monkeypatch.setattr(cs, '_concept_rung_presence', read)
    actual = cs._compose_at_rows(zero, (1,)*5, addresses, packed=True)[0]
    assert len(pages) == 4 and all(page is actual for page in pages)
    assert torch.equal(actual, expected)


@torch.no_grad()
def test_existing_pi_edges_survive_lane_repacking():
    from SparseGraph import principal_window
    source = torch.rand(4, 2, 5, 2)
    principal = torch.tensor([0, 2, 3, 5])
    edges = torch.tensor([0, -1, 1, 2, -1, 3, -1])
    read = torch.compile(principal_window, backend='eager', fullgraph=True)
    for ids in (torch.tensor([[2, 0], [0, -1], [3, 2], [6, 5]]),
                torch.tensor([5, 2, -1, 3])):
        expected = principal_window(source, ids, principal, True)
        with accelerator_rules(), HostReads() as reads:
            actual = read(source, ids, principal, True, edges, 2)
        reads.assert_boundary()
        assert torch.equal(actual[:-2], expected)
        assert not actual[-2:].any()


@torch.no_grad()
def test_compiled_symbol_page_preserves_sigma_learning_and_inverse_receipts():
    from SparseGraph import principal_window, _window_core
    from SigmaPiOperator import paired
    principal = torch.tensor([0, 3, -1, 1])
    edges = torch.tensor([0, 3, -1, 1])
    replace = torch.tensor([0, 3, 4])
    addresses = torch.tensor([[0, 1], [1, 3], [2, 0]])
    concepts = torch.rand(3, 2, 4, 2)
    page = principal_window(concepts, addresses, principal, True, edges, 3)
    y = torch.rand(3, 2, 5, 2)
    gain = torch.tensor([.4, .2])
    w = torch.randn(2, 7)
    delayed = torch.rand(2, 2, 1, 2)
    wd = torch.randn(2, 2)
    slots = torch.arange(2)[:, None].expand(2, 2)
    symbols = torch.zeros_like(page)
    symbols[1, 1, :-1] = concepts[1, 1]
    symbols[1, 1, -1] = concepts[1, 1].amax(0)
    symbols[4] = y[0]
    x = torch.stack((concepts[1, 0], concepts[0, 1]))
    symbols[5] = torch.lerp(y[1], torch.cat((x, x.amax(1, keepdim=True)), 1), gain[0])
    symbols[6] = torch.lerp(y[2], torch.zeros_like(y[2]), gain[1])
    sums = paired(w, symbols) + paired(wd, delayed)
    read = torch.compile(_window_core, backend='eager', fullgraph=True)
    selected, mean, totals, held, last = read(
        page, y, replace, gain, w, wd, delayed, slots, slots >= 0, True)
    assert torch.equal(page, symbols)
    assert torch.equal(selected, sums[:, :, :-1])
    assert torch.equal(mean, symbols[:, :, :-1].mean((1, 2)))
    assert torch.equal(totals, sums[:, :, :-1].mean((1, 2)))
    assert torch.equal(held, symbols[:, :, -1:])
    assert torch.equal(last, sums[:, :, -1:])


def test_eight_is_a_limit_not_a_required_arity():
    from SparseGraph import K, activation_products
    from Symbols import SymbolTable
    assert K == SymbolTable.ENTRIES_PER_ROW == 8
    # A singleton, a two-way conjunction, eight operands, a silent row
    # and a wide candidate. Seat order is different in each lane.
    weights = torch.zeros(5, 12)
    weights[0, 0] = 1
    weights[1, [0, 2]] = 1
    weights[2, :8] = 1
    weights[4] = .25 / 12
    x = torch.rand(12, 2, 3, 2)
    x[2, 0, 1] = 0.
    ids = torch.stack((torch.arange(12), torch.arange(11, -1, -1)), 1)
    gather = x[ids, torch.arange(2)]
    run = torch.compile(activation_products, fullgraph=True, backend='eager')
    y, xm, ym = run(gather, ids, weights, 4, False)
    torch.testing.assert_close(y[0], x[0])
    torch.testing.assert_close(y[1], x[0]*x[2])
    torch.testing.assert_close(y[2], x[:8].prod(0))
    assert not y[1, 0, 1].any() and not y[3].any()
    assert y[4].gt(0).all()
    assert xm.shape == (12, 2) and ym.shape == (5, 2)
    ids[2, 0] = -1
    y, _, _ = run(gather, ids, weights, 4, False)
    assert not y[1:3, 0].any()
    torch.testing.assert_close(y[0], x[0])


def test_activation_pi_sparse_page_matches_full_order_with_missing_seats():
    from SparseGraph import activation_products, _pi_eval_core
    weights = torch.rand(5, 20) / 20
    weights[:2, 3:] = 0
    weights[2, 12] = 1
    x = torch.rand(4, 2, 3, 2)
    ids = torch.tensor([[0, 0], [1, 1], [2, -1], [12, 8]])
    field = x.new_zeros(21, 2, 3, 2)
    field[ids, torch.arange(2)] = x
    wide = weights[2:]
    vals, idx = weights[:2].topk(8)
    reference = _pi_eval_core(field[:-1].movedim(0, -1), wide, idx, vals,
                             wide.sign(), wide.ge(1).float(), None, True, True)
    actual = activation_products(x, ids, weights, 2, True)
    for got, expected in zip(actual, reference[:3], strict=True):
        torch.testing.assert_close(got, expected)


def test_activation_pi_reserves_unused_input_mass_and_shares_output_budget(monkeypatch):
    from Layers import OrderFieldPi
    from SigmaPi4 import SparseSigma4
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *a, **kw:
                        True if key == 'architecture.NormalizePercepts' else get(key, *a, **kw))
    pi = OrderFieldPi(100, 15, 2, activations=True)
    assert pi.coordinates.shape == (15, 8)
    assert pi.candidate_weight.shape == (2, 15)
    assert SparseSigma4(30, 4, 12).K == 8
    pi.seat_candidates(0, 13)
    pi.full_start = 13
    with torch.no_grad():
        pi.coordinates[1, 0] = 0
        pi.exponents[1, 0] = .75
        pi.candidate_weight.zero_()
        pi.candidate_weight[:, 0] = .5
        pi.candidate_weight[:, 1] = .125
    op = Pi(pi).op
    torch.testing.assert_close(op.weight.sum(0) + op.unknown, torch.ones(15))
    assert op.weight[0, 0] == .75
    assert op.unknown[1] == 1 - pi.receptive_weights()[:, 1].sum()
    assert 0 < op.unknown[1] < 1 and op.unknown[2] == 1.
    stated = torch.ones(15, 2, 1, 2)
    result = pi.merge_candidates(stated, stated[-2:], stated)
    assert (result.sum((0, -1)) <= 1).all()
    assert not pi.merge_candidates(stated*0, stated[-2:]*0, stated*0).any()


@torch.no_grad()
def test_sparse_pump_never_pools_conceptual_coordinates(tmp_path, monkeypatch):
    from pathlib import Path
    from Models import BaseModel
    from data import Data
    from Symbols import FieldPi
    from test_item10_sentence_bricks import _install_space_cut
    config = tmp_path / 'direct.xml'
    base = Path(__file__).resolve().parents[1] / 'data' / 'BasicModel_dev4096.xml'
    config.write_text(base.read_text().replace('<architecture>',
        '<architecture><singlePump>true</singlePump>'
        '<NormalizePercepts>true</NormalizePercepts>').replace('<training>',
        '<training><noBackprop>true</noBackprop>'
        '<localBoundaryCut>true</localBoundaryCut>'))
    data = Data()
    data.load('math_chain')
    data.refresh_math_chain(answer_line=False)
    model, _ = BaseModel.from_config(str(config), data=data)
    try:
        model._batch_size_calibrated = True
        model._install_unit_span_fn()
        _install_space_cut(monkeypatch, model)
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        assert all(layer.activations and layer.nInput == layer.nOutput for layer in store.field_pi)
        assert all(layer.K <= 8 and layer.normalized for layer in (owner.order_zero, *store.orders))
        before = [layer.candidate_weight.clone() for layer in store.field_pi if layer.n_candidates]
        def forbidden_pool(*a, **kw):
            raise AssertionError('the sparse pump re-entered coordinate pooling')
        monkeypatch.setattr(FieldPi, 'field', staticmethod(forbidden_pool))
        monkeypatch.setattr(FieldPi, 'order_fields', staticmethod(forbidden_pool))
        # SentenceField.publish still preserves each concept's own code.
        # Guard every pooling implementation, including the compiled helper.
        monkeypatch.setattr('Symbols._field_pool_core', forbidden_pool)
        monkeypatch.setattr('Symbols._pool_field_nograd', forbidden_pool)
        monkeypatch.setattr(owner, '_compiled_field_pool_up', forbidden_pool, raising=False)
        monkeypatch.setattr(owner, '_compiled_field_pool_down', forbidden_pool, raising=False)
        with accelerator_rules():
            model.runEpoch(optimizer=model.getOptimizer(), batchSize=2, max_batches=1)
        after = [layer.candidate_weight for layer in store.field_pi if layer.n_candidates]
        assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
    finally:
        model.End()


@torch.no_grad()
def test_order_boundary_scale_matches_explicit_partition_and_reverse():
    from types import SimpleNamespace
    from GraphPump import HeldOrder
    from SigmaPiOperator import paired, partition
    from SparseGraph import _window_core, write_products

    # First two readings are silent and weak. The third is disputed,
    # the fourth is the separate aggregate for the reverse pass.
    base = torch.rand(5, 2, 4, 2)
    base[:3, :, 0] = 0
    base[:3, :, 1] *= .05
    base[:3, 0, 2] = 1
    base[3:] = 0
    products = torch.rand(2, 2, 4, 2)
    products[:, :, 0] = 0
    products[:, :, 1] *= .05
    replace = torch.tensor([1, 3])
    gain = torch.tensor([.25])
    w = torch.tensor([[.25, -.2, .1, -.3, .15], [-.3, .1, -.25, .1, .25]])
    suffix = torch.rand(3, 2, 1, 2)
    suffix[0] = torch.tensor([1., 0.])
    wd = torch.rand(2, 3) - .5
    slots = torch.tensor([[0, 1], [1, 0]])
    valid = torch.tensor([[True, False], [True, True]])
    raw = write_products(base.clone(), products, replace, gain)
    norm = partition(raw, (0, -1))
    delay = paired(wd, suffix)
    full = paired(w, norm) + delay
    selected = full[slots, torch.arange(2)] * valid[..., None, None]
    compiled = torch.compile(_window_core, backend='eager', fullgraph=True)
    for capture in (False, True):
        stop = 3 if capture else 4
        for read in (_window_core, compiled):
            page = base.clone()
            result = read(page, products, replace, gain, w, wd, suffix, slots, valid,
                          capture=capture, normalized=True)
            assert torch.equal(page, raw)
            torch.testing.assert_close(result[0], selected[:, :, :stop])
            torch.testing.assert_close(result[1], norm[:, :, :stop].mean((1, 2)))
            torch.testing.assert_close(result[2], full[:, :, :stop].mean((1, 2)))
            if capture:
                torch.testing.assert_close(result[3], norm[:, :, -1:])
                torch.testing.assert_close(result[4], full[:, :, -1:])

    # A later ascent can no longer revise the observation used by the
    # inverse. Re-evaluate the changed input in its own window.
    held = HeldOrder(result[3].clone(), result[4], None, result[3])
    new = base.clone()
    new[:3, 0, -1] = torch.rand_like(new[:3, 0, -1])
    y = products.clone()
    y[:, 0, -1] = torch.rand_like(y[:, 0, -1])
    target = partition(write_products(new.clone(), y, replace, gain), (0, -1))
    fresh = _window_core(new, y, replace, gain, w, wd, suffix, slots, valid,
                         capture=True, normalized=True)
    torch.testing.assert_close(fresh[4][:, 0], (paired(w, target) + delay)[:, 0, -1:])
    assert torch.equal(fresh[4][:, 1], held.sums[:, 1])
    assert torch.equal(held.sums, result[4])


@torch.no_grad()
def test_sigma_projects_the_raw_page_before_applying_the_reading_budget(monkeypatch):
    import SparseGraph
    from SigmaPiOperator import paired
    page = torch.ones(3, 1, 1, 2)
    page[-1] = 0
    weight = torch.eye(3)
    seen = []

    def observe(w, x):
        if w is weight:
            seen.append(x.clone())
        return paired(w, x)

    monkeypatch.setattr(SparseGraph, 'paired', observe)
    output, mean, _ = SparseGraph._window_core(
        page, torch.ones(1, 1, 1, 2), torch.tensor([2]), None, weight,
        torch.zeros(3, 1), torch.zeros(1, 1, 1, 2), torch.arange(3)[:, None],
        torch.ones(3, 1, dtype=torch.bool), normalized=True)
    assert len(seen) == 1 and torch.equal(seen[0], torch.ones_like(page))
    assert output.sum() <= 1
    torch.testing.assert_close(output[:, 0, 0], mean)


@torch.no_grad()
def test_held_sums_remain_observations_after_an_attention_edit():
    from SigmaPiOperator import paired
    from SparseGraph import _window_core
    w = torch.rand(2, 4) - .5
    current = torch.rand(4, 8, 2, 2)
    slots = torch.arange(2)[:, None].expand(-1, 8)
    def read(x):
        return _window_core(x.clone(), x[-1:], torch.tensor([3]), None, w,
                            torch.zeros(2, 1), torch.zeros(1, 8, 1, 2), slots,
                            slots >= 0, capture=True)
    held = read(current)
    dirty = torch.arange(8) == 3
    raw = torch.where(dirty[None, :, None, None], torch.rand_like(current), current)
    fresh = read(raw)
    assert torch.equal(fresh[3][:, ~dirty], held[3][:, ~dirty])
    assert torch.equal(fresh[4][:, ~dirty], held[4][:, ~dirty])
    assert torch.equal(held[4], paired(w, current)[:, :, -1:])
    assert torch.equal(fresh[4], paired(w, raw)[:, :, -1:])


@torch.no_grad()
def test_direct_established_products_masks_stats_and_packed_addresses():
    from SparseGraph import activation_products, _pi_eval_core
    weights = torch.tensor([[.25, 2., 0., 0.], [0., 0., 1., 0.],
                            [0., 0., 0., 0.], [.5, 0., 0., 1.]])
    ids = torch.tensor([[1, 2], [0, 0], [2, -1]])
    x = torch.rand(3, 2, 4, 2)
    x[0, 0, 0] = 1.
    x[1, 0, 0] = 1.
    x[1, 0, 1] = 0.
    x[2, 0, 2] = 1.
    w, idx = weights[:3].topk(4)
    idx[:, -1] = -1
    connected = (w > 0) & (idx >= 0)
    rf = (*product_support(weights, 3), False)
    run = torch.compile(activation_products, fullgraph=True, backend='eager')
    expected = activation_products(x, ids, weights, 3, True)
    actual = run(x, ids, weights, 3, True, rf)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    y, xm, ym = actual
    assert y[0, 0, 0].eq(1).all() and y[1, 0, 2].eq(1).all()
    assert not y[0, 1].any() and not y[0, 0, 1].any() and not y[2].any()
    assert xm.isfinite().all() and ym.isfinite().all()
    field = x.new_zeros(5, 2, 4, 2)
    field[ids, torch.arange(2)] = x
    pool = weights[3:]
    args = (field[:-1].movedim(0, -1), pool, idx, w, pool.sign(), pool.ge(1).float(), None, True, True)
    ref = _pi_eval_core(*args)
    out = _pi_eval_core(*args, (connected, connected.any(1)))
    torch.testing.assert_close(out[:3], ref[:3], rtol=0, atol=0)
    for candidate, full in zip(out[3:], ref[3:], strict=True):
        assert torch.equal(candidate, full[3:])


def test_direct_pi_readjusts_missing_edges_and_keeps_gradients_finite():
    from types import SimpleNamespace
    from Layers import OrderFieldPi
    layer = OrderFieldPi(5, 6, 1)
    layer.seat_candidates(0, 5)
    layer.full_start = 5
    with torch.no_grad():
        layer.coordinates[1, :2] = torch.tensor([1, 3])
        layer.exponents[1, :2] = torch.tensor([.25, 2.])
        layer.candidate_weight[0] = torch.tensor([0., .3, 0., 1., 0.])
    pi = Pi(layer)
    x = torch.rand(2, 4, 2, 5)
    x[0, -1, :, 1] = 0.
    with torch.no_grad():
        pi.op.samples = []
        old, witness = pi.evaluate(x, x, aggregate=True)
        assert pi.op.samples and all(t.isfinite().all() for t in pi.op.samples[0])
        assert old[0, 0, -1].eq(0).all()
        now = x[:, -1:].clone()
        now[0, :, :, 1] = 1.
        now[1, :, :, 3] = 0.
        held = SimpleNamespace(product=witness, pooled=x[:, -1:])
        actual = pi.adjust(held, now)
        expected = pi.evaluate(now, now, record_sample=False)
        torch.testing.assert_close(actual, expected)
        assert torch.equal(actual[0], expected[0])
        assert actual[0, 0].gt(0).all() and not actual[0, 1].any()
    x.requires_grad_()
    pi.evaluate(x, x).sum().backward()
    assert x.grad.isfinite().all()


@torch.no_grad()
def test_direct_pi_only_established_cache_and_silent_empty_slots():
    from SparseGraph import _pi_eval_core
    x = torch.rand(2, 4, 2, 10)
    x[0, 0, :, :8] = 1.
    x[1, 0, :, 5] = 0.
    idx = torch.arange(8).repeat(3, 1)
    w = torch.rand(3, 8) + .25
    w[1].zero_()
    idx[2, 1:] = -1
    w[2, 0] = 1.
    mask = (idx >= 0) & (w > 0)
    empty = x.new_empty(0, 10)
    args = x, empty, idx, w, empty, empty, None, True, True
    before = _pi_eval_core(*args)
    after = _pi_eval_core(*args, (mask, mask.any(1)))
    torch.testing.assert_close(before[:3], after[:3], rtol=0, atol=0)
    assert all(t.shape[0] == 0 for t in after[3:])
    assert after[0][0, 0, 0].eq(1.).all()
    assert after[0][0, 1, 0].eq(0.).all()
    assert not after[0][1].any()


@torch.no_grad()
def test_direct_pi_normalized_sigma_in_one_graph():
    """Probe the fusion boundary with both Pi and Sigma learning receipts."""
    from SparseGraph import activation_products, _window_core

    def combined(x, addresses, weights, rf, current, delayed):
        y, xm, ym = activation_products(x, addresses, weights, 2, True, rf)
        page = torch.cat((x, torch.zeros_like(y)))
        slots = torch.arange(2)[:, None].expand(2, 2)
        suffix = x.new_ones(1, 2, 1, 2)
        window = _window_core(page, y, torch.tensor([0, 1, 2]), None, current,
                              delayed, suffix, slots, slots >= 0, True, True)
        return xm, ym, *window

    source = torch.rand(4, 2, 5, 2)
    source[0, 0, 0] = 0.
    ids = torch.arange(4)[:, None].expand(4, 2)
    weights = torch.tensor([[.5, 1., 0., 0.], [0., 0., .25, 2.], [.1, .2, .3, .4]])
    w, indices = weights[:2].topk(2)
    connected = w > 0
    rf = (*product_support(weights, 2), False)
    current, delayed = torch.rand(2, 7), torch.rand(2, 1)
    reference = combined(source, ids, weights, None, current, delayed)
    run = torch.compile(combined, backend='eager', fullgraph=True)
    result = run(source, ids, weights, rf, current, delayed)
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_direct_routes_never_enter_absorbing_log_with_live_gradients():
    from SparseGraph import activation_products
    weights = torch.tensor([[.25, 2.], [0., 0.]], requires_grad=True)
    ids = torch.arange(2)[:, None]
    x = torch.tensor([[[[0., 1.]]], [[[.5, .5]]]], requires_grad=True)
    idx = torch.arange(2).expand(2, 2)
    connected = weights > 0
    rf = (*product_support(weights, 2), False)
    out, xm, ym = activation_products(x, ids, weights, 2, False, rf)
    assert out[0, 0, 0].tolist() == [0., .25]
    assert not out[1].any()
    (out.sum() + xm.sum() + ym.sum()).backward()
    assert weights.grad.isfinite().all() and x.grad.isfinite().all()


@torch.no_grad()
def test_empty_bank_fast_path_preserves_candidate_support_and_receipts():
    from SparseGraph import activation_products
    # Soft-only candidates need any present factor. A mandatory candidate
    # also requires the absent third seat, even if its soft factor is lit.
    weights = torch.tensor([[0., 0., 0.], [0., 0., 0.],
                            [.25, 0., 0.], [.25, 0., 1.]])
    ids = torch.tensor([[0, 1], [-1, -1]])
    x = torch.ones(2, 2, 3, 2)
    args = x, ids, weights, 2, True
    ref = activation_products(*args)
    fast = activation_products(*args, (*product_support(weights, 2), True))
    torch.testing.assert_close(fast, ref, rtol=0, atol=0)
    assert fast[0][2, 0].eq(1).all()
    assert not fast[0][2, 1].any() and not fast[0][3].any()
    assert not fast[0][:2].any() and not fast[2][:2].any()


def test_background_and_changed_candidates_need_two_matching_active_reads():
    from types import SimpleNamespace
    from SparseGraph import K, narrow_pool
    state = SimpleNamespace(rf_previous=torch.full((1, K), -1), rf_stability=torch.zeros(1, dtype=torch.long))
    weight = torch.full((1, 200), 1. / (256 * 200))
    active = torch.ones(1, dtype=torch.bool)
    def observe(mask):
        return narrow_pool(state, weight, mask, .01)[-1].item()
    assert not observe(active) and not state.rf_stability.any()
    weight[0, :K] = .25
    assert not observe(active)
    weight[0, 0], weight[0, K] = 0., .5
    assert not observe(active)
    assert not observe(~active) and state.rf_stability.item() == 1
    weight[0, 1] = .75
    assert observe(active) and state.rf_stability.item() == 2


def _promote_modalities(tmp_path, monkeypatch, required):
    from test_item18_expect import lesson
    from ImagePercepts import perceive_level
    from SparseGraph import K, adopt
    model = lesson(tmp_path, monkeypatch, 'look done act',
                   dict(candidateNodes=4, requireWhatWhere=required))
    try:
        owner = model._concept_owner()
        basic, layer = owner.basic_percepts, owner.order_zero
        assert owner.require_what_where is layer.require_what_where is required
        assert not any(getattr(s, 'require_what_where', False)
                       for s in owner._concept_allocator.layer(0).orders)
        what = [perceive_level(owner, i / K) for i in range(K)]
        assert len(set(what)) == K
        stamps = model.where_registry.encode('motor', torch.arange(2))
        places = [basic.reserve_place(w, 1-w) for w in stamps]
        layer.train()
        with torch.no_grad():
            layer.candidate_weight.zero_()
            layer.candidate_against.zero_()
            layer.candidate_weight[0, what[0]] = 1.
            layer.candidate_weight[1, places[0]] = 1.
            layer.candidate_weight[2, what] = torch.linspace(1., .6, K)
            # The best dorsal edge is separated but below the unconstrained top K.
            layer.candidate_weight[2, places] = torch.tensor([.4, .3])
            layer.candidate_weight[3, what[0]] = 1.
            layer.candidate_weight[3, places[1]] = .5
        for _ in range(2):
            bank = Sigma(layer)
            y = torch.zeros(len(bank.op.weight), 1)
            y[-4:] = 1.
            bank.op.record_sample(torch.zeros(layer.nInput, 1), y)
            with accelerator_rules(), HostReads() as census:
                adopt([bank], .1)
            census.assert_boundary()
        return [set(row[row >= 0].tolist()) for row in layer.rf_indices[layer.rf_live]], what, places
    finally:
        model.End()


def test_order_zero_allows_independent_or_bound_modalities(tmp_path, monkeypatch):
    rows, what, places = _promote_modalities(tmp_path, monkeypatch, False)
    assert rows == [{what[0]}, {places[0]}, set(what), {what[0], places[1]}]


def test_order_zero_requires_both_and_reserves_best_place_outside_top_k(tmp_path, monkeypatch):
    rows, what, places = _promote_modalities(tmp_path, monkeypatch, True)
    assert rows == [set(what[:-1]) | {places[0]}, {what[0], places[1]}]


def test_wide_gaussian_noise_does_not_promote_before_separated_signal():
    from types import SimpleNamespace
    from SparseGraph import K, narrow_pool
    n_rows, n_cols = 16, 8709
    state = SimpleNamespace(
        rf_previous=torch.full((n_rows, K), -1),
        rf_stability=torch.zeros(n_rows, dtype=torch.long),
    )
    noise = torch.randn(n_rows, n_cols) * 1.e-4
    active = torch.ones(n_rows, dtype=torch.bool)
    for _ in range(2):
        _, _, _, promoted = narrow_pool(state, noise, active, .01)
        assert not promoted.any()
        assert not state.rf_stability.any()
    signal = noise.clone()
    signal[0, 17] = 1.e-3 * 1.5
    _, indices, values, promoted = narrow_pool(state, signal, active, .01)
    assert not promoted.any() and state.rf_stability[0].item() == 1
    assert not state.rf_stability[1:].any()
    _, indices, values, promoted = narrow_pool(state, signal, active, .01)
    assert promoted[0].item() and not promoted[1:].any()
    kept = indices[0][indices[0] >= 0].tolist()
    assert kept == [17]
    assert values[0][indices[0] == 17].item() > 0.
