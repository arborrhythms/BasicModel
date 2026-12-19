"""End-to-end contracts for intension-only attention, equal Euclidean L1-ball
budgets, two-channel non-negative Sigma monotonicity, and [0, 1]^d mereology."""
from types import SimpleNamespace

import torch

from BasicPercepts import POINT_WIRES, WHERE_WIRES, WHEN_WIRES
from CandidateBudget import l1_ball, project
from ConceptEvidence import coincidence, colocate, simultaneous
from LookNetwork import LookNetwork
from MereologicalCodes import MereologicalCodes
from Salience import salience
from SigmaPi4 import SparseSigma4
from WhereRegistry import WhereRegistry


def test_intension_attention_discriminates_concurrent_stimuli_before_pooling():
    """Shifting only LookNetwork's two-lane intension selects left vs right
    concurrent objects and illuminates both (sought, avoided) .state lanes."""
    pw = 4
    band_w = WHERE_WIRES + WHEN_WIRES
    concept_dim = pw + band_w + 4
    n_concepts = 4
    registry = WhereRegistry([('scene', 8)])
    # Two equally active objects at disjoint spatial locations in the same instant.
    spans = torch.tensor([[[0, 1], [6, 7]]])
    activity = torch.ones(1, 2)
    bank = SimpleNamespace(
        rows=[0], row_ids=torch.tensor([0]),
        span=spans, where=spans, registry=registry,
        activity=activity, place_axes=None, table=None, width=pw,
    )
    sigma0 = SparseSigma4(4, n_concepts, 2, nonlinear=False, n_candidates=2)
    sigma0.full_start = 2
    sigma0.candidate_start = 2
    sigma0.negation.scale = 0.
    with torch.no_grad():
        sigma0.candidate_weight.zero_()
        sigma0.candidate_against.zero_()
        sigma0.candidate_weight[0, 0] = 1.
    cb = torch.nn.Module()
    cb.register_buffer('W', torch.zeros(n_concepts, concept_dim))
    cb.W[2, :pw] = 0.5
    cb.mereology = SimpleNamespace(
        percept_width=pw, percept_event_width=pw + band_w, meaning_pairs=2,
        placement=torch.zeros(n_concepts, 2),
    )
    basic = SimpleNamespace(
        rows_read_val=torch.ones(1, 1, 2),
        conjunctions={}, place_rows={},
    )
    store = SimpleNamespace(_thing_columns=False, orders=[], field_pi=[])
    owner = SimpleNamespace(
        nVectors=n_concepts,
        order_zero=sigma0,
        similarity_codebook=cb,
        basic_percepts=basic,
        _order_caps=lambda: (n_concepts,),
        _concept_allocator=SimpleNamespace(layer=lambda _: store),
    )
    reader = LookNetwork(n_concepts, 4, concept_dim=concept_dim, codebook=cb, sigma_pi=False)
    assert not hasattr(reader, 'where')
    assert not hasattr(reader, 'where_end')
    assert not hasattr(reader, 'when')

    # Monkeypatch Salience.rows_read locally via a clean wrapper bank read:
    import Salience as _Sal
    orig_read = _Sal.rows_read
    _Sal.rows_read = lambda b, bk: torch.ones(1, 1, 2)
    try:
        axes = __import__('LookNetwork').place_axes(bank)[0][0]  # [1, 2, WHERE_WIRES]
        left_dir = axes[0, 0]   # points to left object
        right_dir = axes[0, 1]  # points to right object

        h = torch.tensor([[1., 0., 0., 0.]])
        # Point intension .where band LEFT (sought) and RIGHT (avoided).
        with torch.no_grad():
            reader.ask.weight.zero_()
            reader.ask_against.weight.zero_()
            reader.ask.weight[pw:pw + POINT_WIRES, 0].copy_(3. * left_dir)
            reader.ask_against.weight[pw:pw + POINT_WIRES, 0].copy_(3. * right_dir)
        intent_left = reader.intension(h)
        req_left = reader.request(h, intension=intent_left)
        sal_left = salience(owner, bank, req_left, intension=intent_left, activity=activity)
        assert sal_left.state[0, 0, 0] > sal_left.state[0, 1, 0] + 0.5   # left sought > right sought
        assert sal_left.state[0, 1, 1] > sal_left.state[0, 0, 1] + 0.5   # right avoided > left avoided

        # Shift intension .where band RIGHT (sought) and LEFT (avoided).
        with torch.no_grad():
            reader.ask.weight[pw:pw + POINT_WIRES, 0].copy_(3. * right_dir)
            reader.ask_against.weight[pw:pw + POINT_WIRES, 0].copy_(3. * left_dir)
        intent_right = reader.intension(h)
        req_right = reader.request(h, intension=intent_right)
        sal_right = salience(owner, bank, req_right, intension=intent_right, activity=activity)
        assert sal_right.state[0, 1, 0] > sal_right.state[0, 0, 0] + 0.5  # right sought > left sought
        assert sal_right.state[0, 0, 1] > sal_right.state[0, 1, 1] + 0.5  # left avoided > right avoided

        # Live gradients reach both ask and ask_against from salience output.
        loss = (sal_right.state[0, 1, 0] - sal_right.state[0, 0, 0]) + sal_right.state[0, 0, 1]
        g_for, g_against = torch.autograd.grad(loss, (reader.ask.weight, reader.ask_against.weight))
        assert g_for[pw:pw + POINT_WIRES].abs().sum() > 0
        assert g_against[pw:pw + POINT_WIRES].abs().sum() > 0
    finally:
        _Sal.rows_read = orig_read


def test_cross_modal_coincident_pooling_binds_shared_time_and_isolates_disjoint_times():
    """Simultaneous pooling before OrderFieldPi lets a joint word+pixel candidate
    fire when coincident, while remaining zero across disjoint times or streams."""
    from Layers import OrderFieldPi
    # 2 streams, 3 readings:
    # Stream 0: reading 0 (word at [0,1)), reading 1 (pixel at [0,1)), reading 2 (pixel at [5,6))
    # Stream 1: reading 0 (word at [0,1)), reading 1 (pixel at [5,6)), reading 2 (empty [-1,-1])
    when = torch.tensor([
        [[0, 1], [0, 1], [5, 6]],
        [[0, 1], [5, 6], [-1, -1]],
    ])
    support = coincidence(when)
    # Pooled field [B=2, E=3, lanes=2, D=4]: dim 0 = word, dim 2 = pixel
    pooled = torch.zeros(2, 3, 2, 4)
    pooled[0, 0, 0, 0] = 0.8  # stream 0 word at [0,1)
    pooled[0, 1, 0, 2] = 0.7  # stream 0 pixel at [0,1)
    pooled[0, 2, 0, 2] = 0.9  # stream 0 pixel at [5,6)
    pooled[1, 0, 0, 0] = 0.8  # stream 1 word at [0,1)
    pooled[1, 1, 0, 2] = 0.7  # stream 1 pixel at [5,6) (disjoint!)

    merged = simultaneous(pooled.permute(3, 0, 1, 2), support).permute(1, 2, 3, 0)
    pi = OrderFieldPi(4, 2, 2)
    pi.full_start = 0
    with torch.no_grad():
        pi.candidate_weight.zero_()
        pi.candidate_weight[0, 0] = 1.0  # strict conjunctive word + pixel candidate
        pi.candidate_weight[0, 2] = 1.0
        pi.candidate_weight[1, 0] = 1.0  # word-only candidate
    out, _ = pi(merged, torch.zeros(2, 2, 3, 2))
    # Stream 0 at t=0 (readings 0 & 1 coincide): joint fires 0.8 * 0.7 = 0.56!
    torch.testing.assert_close(out[0, 0, 0, 0], torch.tensor(0.8 * 0.7))
    # Stream 0 at t=5 (only pixel): joint is 0, word-only is 0!
    assert out[0, 0, 2, 0] == 0. and out[1, 0, 2, 0] == 0.
    # Stream 1 (word at [0,1), pixel at [5,6)): joint NEVER fires, word-only still fires at t=0!
    assert (out[0, 1, :, 0] == 0.).all()
    torch.testing.assert_close(out[1, 1, 0, 0], torch.tensor(0.8))


def test_two_channel_nonneg_sigma_is_strictly_monotone_and_inverts_both_lanes():
    """Non-negative (w⁺, w⁻) SparseSigma4 is strictly monotone on both lanes and
    its inverse maps w⁺ to sought and w⁻ to avoided without for - against collapse."""
    sigma = SparseSigma4(4, 2, 2, nonlinear=True, n_candidates=2)
    sigma.full_start = 0
    sigma.candidate_start = 0
    sigma.negation.scale = 0.
    with torch.no_grad():
        sigma.candidate_weight.copy_(torch.tensor([[0.8, 0.2, 0., 0.], [0., 0., 0.6, 0.4]]))
        sigma.candidate_against.copy_(torch.tensor([[0., 0., 0.7, 0.1], [0.5, 0.3, 0., 0.]]))

    # Raising any input (for or against) must never lower either output lane.
    base = torch.tensor([[[[0.2, 0.1]]], [[[0.3, 0.0]]], [[[0.4, 0.2]]], [[[0.1, 0.3]]]])
    y0 = sigma(base, range(4), range(2), paired=True)
    for col in range(4):
        for lane in (0, 1):
            raised = base.clone()
            raised[col, 0, 0, lane] += 0.35
            y1 = sigma(raised, range(4), range(2), paired=True)
            assert (y1 >= y0 - 1e-7).all()

    # Reverse pass on asking FOR concept 0 lights inputs 0,1 on sought and 2,3 on avoided!
    ask = torch.zeros(2, 1, 2)
    ask[0, 0, 0] = 1.0
    back = sigma.back_rows_lanes(ask, torch.arange(4))
    assert back[0, 0, 0] > 0 and back[1, 0, 0] > 0 and back[2, 0, 0] == 0 and back[3, 0, 0] == 0
    assert back[2, 0, 1] > 0 and back[3, 0, 1] > 0 and back[0, 0, 1] == 0 and back[1, 0, 1] == 0


def test_colocate_is_monotone_across_zero():
    """Increasing a coincident reading from 0 -> 0.25 -> 0.50 never drops colocate."""
    when = torch.tensor([[[0, 2], [0, 2]]])
    support = coincidence(when)
    vals = []
    for v in (0.0, 0.25, 0.50):
        x = torch.tensor([[[[0.8, 0.0], [v, 0.0]]]])
        vals.append(float(colocate(x, support)[0, 0, 0, 0]))
    torch.testing.assert_close(torch.tensor(vals), torch.tensor([0.0, 0.2, 0.4]))
    assert vals[0] <= vals[1] <= vals[2]


def test_euclidean_l1_ball_sparsifies_wide_candidates_and_preserves_interior():
    """Wide full rows outside the L1 ball soft-threshold to sparse supports while
    interior rows keep exact entries."""
    wide = torch.full((1, 512), 0.01)
    wide[0, :4] = torch.tensor([1.0, 0.9, 0.8, 0.7])
    projected = l1_ball(wide, nonneg=True)
    assert int((projected > 0).sum()) == 4
    torch.testing.assert_close(projected.sum(), torch.tensor(1.0))
    interior = torch.tensor([[0.15, 0.25, 0.0, 0.1]])
    torch.testing.assert_close(l1_ball(interior, nonneg=True), interior)


def test_mereological_cube_preserves_asymmetric_graded_parthood():
    """Codes in [0, 1]^d support strict coordinate containment a <= b (impossible
    on a unit sphere) and pass MereologicalCodes._validate_placement."""
    part = torch.tensor([0.3, 0.4, 0.0, 0.0])
    whole = torch.tensor([0.7, 0.8, 0.5, 0.0])
    # Exact coordinatewise inclusion without equal-norm collapse:
    assert bool((part <= whole).all()) and not bool((whole <= part).all())
    # Graded parthood degree:
    deg_pw = torch.minimum(part, whole).sum() / part.sum()
    deg_wp = torch.minimum(whole, part).sum() / whole.sum()
    torch.testing.assert_close(deg_pw, torch.tensor(1.0))
    assert float(deg_wp) < 0.5
    MereologicalCodes._validate_placement(torch.stack((part, whole)), torch.tensor([1, 1]))


def test_em_placement_step_preserves_parthood_under_simultaneous_opposing_forces():
    """em_placement_step moves toward neighborhood targets while strictly
    preserving c(part) <= c(whole) even when part and whole are pushed toward
    each other simultaneously or start inverted."""
    from ConceptPlacement import em_placement_step

    # 1. Opposite moves on (part, whole): part pushed up, whole pushed down.
    codes = torch.tensor([[0.50, 0.50], [0.50, 1.00]])
    parts = torch.tensor([[False, False], [True, False]])
    delta = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    out = em_placement_step(codes, delta=delta, parts=parts, rate=0.35)
    assert bool((out >= 0.).all() and (out <= 1.).all())
    assert bool((out[0] <= out[1]).all())

    # 2. Three-level chain a <= b <= c under mixed opposite deltas.
    chain = torch.tensor([[0.15, 0.25, 0.20], [0.40, 0.50, 0.45], [0.80, 0.85, 0.90]])
    chain_parts = torch.tensor([
        [False, False, False],
        [True, False, False],
        [False, True, False],
    ])
    chain_delta = torch.tensor([[1.0, 1.0, 1.0], [0.5, -0.5, 0.5], [-1.0, -1.0, -1.0]])
    chain_out = em_placement_step(chain, delta=chain_delta, parts=chain_parts, rate=0.4)
    assert bool((chain_out[0] <= chain_out[1]).all())
    assert bool((chain_out[1] <= chain_out[2]).all())

    # 3. Inverted initial seed resolves into feasible [0, 1]^d ordering.
    inverted = torch.tensor([[0.8, 0.2], [0.3, 0.9]])
    fixed = em_placement_step(inverted, parts=parts, rate=0.2)
    assert bool((fixed >= 0.).all() and (fixed <= 1.).all())
    assert bool((fixed[0] <= fixed[1]).all())


def test_cross_order_codes_option_a_recovers_part_whole_across_orders(monkeypatch):
    """Option A cross_order_codes projects Order-0 and Order-1 concepts down to
    their shared basic-percept basis without coupling per-order Sigma spaces."""
    import CodeMereology as CM
    from basic_fixtures import feature as basic_feature
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import weigh

    cs = _cs(nS=16, order=3)
    ids = [cs.new_concept() for _ in range(4)]
    wheel = _mint_row(cs, 0, ids[0])
    axle = _mint_row(cs, 0, ids[1])
    stone = _mint_row(cs, 0, ids[2])
    car = _mint_row(cs, 1, ids[3])
    # Connect Order-0 concepts to disjoint promoted basic percepts.
    basic_feature(cs, wheel, 'ps', 100, size=1.0)
    basic_feature(cs, axle, 'ps', 101, size=1.0)
    basic_feature(cs, stone, 'ps', 102, size=1.0)
    # Connect Order-1 'car' to 'wheel' and 'axle' (excluding 'stone').
    weigh(cs, cs.add_concept_edge(car, wheel), 0.5)
    weigh(cs, cs.add_concept_edge(car, axle), 0.5)

    codes = CM.cross_order_codes(cs, [wheel, axle, stone, car])
    assert codes.shape == (4, 3)
    from ConceptPlacement import positions
    from StructureRead import structural_witnesses
    # Publish a legal within-order antichain, then disable the decoder.
    with torch.no_grad():
        native = positions(cs)
        native[[wheel, axle, stone, car]] = torch.eye(4, native.shape[1]).to(native)
    domain = CM.CodeDomain.snapshot(cs, [wheel, axle, stone, car])
    import Salience, StructureRead
    expected = torch.eye(4, dtype=torch.bool)
    for i, cid in enumerate(ids):
        for entry in StructureRead.parts(cs, cid):
            kind, child = entry.reference
            if kind == 'sym' and child in ids:
                expected[i, ids.index(child)] = True
    assert expected[3].tolist() == [True, True, False, True]
    monkeypatch.setattr(Salience, 'reverse_lanes', None)
    monkeypatch.setattr(StructureRead, '_direct', None)
    assert torch.equal(structural_witnesses(domain, domain.ids, downward=True), expected)
    assert torch.equal(structural_witnesses(domain, domain.ids, downward=False), expected.T)
    c_wheel, c_axle, c_stone, c_car = codes
    assert bool(CM.part(c_wheel, c_car))
    assert bool(CM.part(c_axle, c_car))
    assert not bool(CM.part(c_stone, c_car))
    assert not bool(CM.part(c_car, c_wheel))
    torch.testing.assert_close(CM.degree(c_wheel, c_car), torch.tensor(1.0))
    assert float(CM.degree(c_car, c_wheel).detach()) < 1.0
    torch.testing.assert_close(CM.degree(c_stone, c_car), torch.tensor(0.0))


def test_sparse_sigma4_candidate_init_stays_inside_unit_l1_ball():
    """Wide non-negative SparseSigma4 candidates start inside the Euclidean L1 ball
    with unsaturated tanh outputs on uniform mid-level input."""
    sigma = SparseSigma4(4096, 32, 8, nonlinear=True, n_candidates=16)
    sigma.negation.scale = 0.
    assert bool((sigma.candidate_weight >= 0.).all())
    assert bool((sigma.candidate_against >= 0.).all())
    total_l1 = (sigma.candidate_weight.detach().sum(1) + sigma.candidate_against.detach().sum(1))
    assert float(total_l1.mean()) <= 1.0
    x = torch.full((4096, 1, 1, 2), 0.5)
    sigma.full_start = 0
    sigma.candidate_start = 0
    out = sigma(x, range(4096), range(16), paired=True, presence=True)
    assert float(out.detach().abs().amax()) < 0.9


def test_upper_negation_and_order_zero_gate_vs_imagination():
    from BasicPercepts import attended_presence
    from Salience import rows_asked_lanes
    sigma = SparseSigma4(2, 1, 2, nonlinear=False, n_candidates=1)
    sigma.full_start = 0
    sigma.seat_candidates(0, 0)
    sigma.negation.scale = 0.
    with torch.no_grad():
        sigma.candidate_weight.copy_(torch.tensor([[1., 0.]]))
        sigma.candidate_against.copy_(torch.tensor([[0., 1.]]))
    rows = torch.arange(2)
    request = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]], requires_grad=True)
    imagined = rows_asked_lanes(sigma, rows, request)
    assert torch.equal(imagined[0], request[0])
    assert torch.equal(imagined[1], request[0].flip(-1))
    gate = rows_asked_lanes(sigma, rows, request, gate=True)
    assert torch.equal(gate, request * torch.eye(2)[:, None])
    observed = torch.full((2, 3, 1, 1), .75)
    admitted = attended_presence(gate[:, :, None], observed)
    piles = sigma._sums(admitted, rows, [0], False, piles=True, filtered_presence=True)
    assert torch.equal(piles[0, :, 0], request[0] * .75)
    sigma.source_range = (0, 2)
    sigma._bias_column = 1
    cols, upper = sigma.back_lanes(request, torch.tensor([0]))
    assert torch.equal(upper[cols == 1, 0, 0], torch.zeros(1))
    assert (upper[cols == 1, 0, 1] > 0).all() and (cols == 1).any()


def test_indexed_look_uses_only_the_requested_pole():
    from Salience import reverse_lanes
    from symbol_fixtures import write_place

    sigma = SparseSigma4(2, 2, 3)
    sigma.negation.scale = 0.
    sigma.select([0, 1], torch.tensor([[0, 1, -1], [0, 1, -1]]))
    write_place(sigma, 0, 0, 1., negated=True)
    write_place(sigma, 1, 1, 1.)
    owner = SimpleNamespace(order_zero=sigma, _concept_allocator=SimpleNamespace(layer=lambda _: sigma))
    demand = torch.tensor([[[[1., 0.]], [[0., 1.]]],
                           [[[1., 0.]], [[0., 1.]]]])
    gate = reverse_lanes(owner, demand, [0, 1], gate=True)
    image = reverse_lanes(owner, demand, [0, 1])
    assert not gate[0, 0].any() and not gate[1, 1].any()
    assert gate[0, 1, 0, 1] > 0 and gate[1, 0, 0, 0] > 0
    assert image[0, 0, 0, 1] > 0 and image[0, 0, 0, 0] == 0
