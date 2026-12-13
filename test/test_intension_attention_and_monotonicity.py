"""End-to-end contracts for intension-only attention, equal Euclidean L1-ball
budgets, two-channel non-negative Sigma monotonicity, and [0, 1]^d mereology."""
from types import SimpleNamespace

import torch

from BasicPercepts import WHERE_WIRES, WHEN_WIRES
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
    reader = LookNetwork(n_concepts, 4, concept_dim=concept_dim, codebook=cb)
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
            reader.ask.weight[pw:pw + WHERE_WIRES, 0].copy_(3. * left_dir)
            reader.ask_against.weight[pw:pw + WHERE_WIRES, 0].copy_(3. * right_dir)
        intent_left = reader.intension(h)
        req_left = reader.request(h, intension=intent_left)
        sal_left = salience(owner, bank, req_left, intension=intent_left, activity=activity)
        assert sal_left.state[0, 0, 0] > sal_left.state[0, 1, 0] + 0.5   # left sought > right sought
        assert sal_left.state[0, 1, 1] > sal_left.state[0, 0, 1] + 0.5   # right avoided > left avoided

        # Shift intension .where band RIGHT (sought) and LEFT (avoided).
        with torch.no_grad():
            reader.ask.weight[pw:pw + WHERE_WIRES, 0].copy_(3. * right_dir)
            reader.ask_against.weight[pw:pw + WHERE_WIRES, 0].copy_(3. * left_dir)
        intent_right = reader.intension(h)
        req_right = reader.request(h, intension=intent_right)
        sal_right = salience(owner, bank, req_right, intension=intent_right, activity=activity)
        assert sal_right.state[0, 1, 0] > sal_right.state[0, 0, 0] + 0.5  # right sought > left sought
        assert sal_right.state[0, 0, 1] > sal_right.state[0, 1, 1] + 0.5  # left avoided > right avoided

        # Live gradients reach both ask and ask_against from salience output.
        loss = (sal_right.state[0, 1, 0] - sal_right.state[0, 0, 0]) + sal_right.state[0, 0, 1]
        g_for, g_against = torch.autograd.grad(loss, (reader.ask.weight, reader.ask_against.weight))
        assert g_for[pw:pw + WHERE_WIRES].abs().sum() > 0
        assert g_against[pw:pw + WHERE_WIRES].abs().sum() > 0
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
