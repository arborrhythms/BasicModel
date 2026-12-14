"""Promoted word vocabulary views and radial inverse recommenders.

The optional wordStore routing and slot-kind path were retired in item 6.9
§15.6. These tests retain the native Radix vocabulary and the independently
used radial recommendation behavior; radialStmReduce remains supported.
"""

import pytest

pytestmark = pytest.mark.usefixtures('eager_reading')

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
_BIN = os.path.join(_PROJECT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

import torch
from PrependedSymbols import word_view, lookup_view
from nomination_fixtures import recurrent_interpretation

_DATA = os.path.join(_PROJECT, "data")
_SMOKE = os.path.join(_DATA, "MM_ladder.xml")
_DEFAULTS = os.path.join(_DATA, "model.xml")


# -- the label: RadixLayer's typed word view ---------------------------------

def _standalone_store():
    from Layers import RadixLayer
    ps = RadixLayer(8, promotion_threshold=2, promotion_min_length=2,
                    word_bounded=True)
    return ps


def test_word_ids_are_promoted_multibyte_entries():
    ps = _standalone_store()
    assert ps.WORDS_TYPE == "words"
    assert ps.word_ids().numel() == 0            # empty store: no words
    # Two sightings promote a word; spell_out seeds byte percepts.
    ps.observe_chunk(b"hello")
    ps.observe_chunk(b"hello")
    ps.flush_pending_promotions()
    ps.spell_out(b"hello")                       # one promoted percept now
    ps.spell_out(b"cat")                         # unpromoted: seeds c/a/t bytes
    ids = ps.word_ids().tolist()
    texts = {ps.word_text(i) for i in ids}
    assert texts == {"hello"}                    # no seeded byte percepts
    hello_id = ps.get_id(b"hello")
    assert hello_id in ids


def test_single_byte_word_needs_standalone_attestation():
    ps = _standalone_store()
    ps.spell_out(b"a")                           # seeds the 'a' byte percept
    assert ps.word_ids().numel() == 0            # seeded byte alone: not a word
    ids = ps.word_ids(standalone_bytes={ord("a")}).tolist()
    assert {ps.word_text(i) for i in ids} == {"a"}


def test_word_ids_index_the_shared_basis_rows():
    ps = _standalone_store()
    ps.observe_chunk(b"dog")
    ps.observe_chunk(b"dog")
    ps.flush_pending_promotions()
    ps.spell_out(b"dog")
    wid = int(ps.word_ids()[0])
    # percept id == row index of the store's codebook (the shared basis).
    assert 0 <= wid < int(ps.codebook.shape[0])
    assert ps.bytes_for(wid) == b"dog"


# -- the recommender's typed restriction (the machinery the unfold drives) ---

def test_radial_recommender_recovers_signed_pair():
    """Alec 2026-07-13: 'min should be a radial min to deal with signed
    activations' — the radial filters recover a SIGNED pair from its
    radmax fold, where the lattice filters degenerate to sentinels."""
    from Layers import Ops
    # Same-sign dims fold to the larger magnitude; the OPPOSITE-sign dim
    # (index 3) ANNIHILATES to zero — the wildcard the filters must honor.
    w1 = torch.tensor([-0.9, 0.2, 0.0, -0.1])
    w2 = torch.tensor([-0.3, 0.8, 0.1, 0.6])
    W = torch.stack([w1, w2])
    y = Ops._radmax(w1, w2).unsqueeze(0)         # the radial fold parent
    assert float(y[0, 3]) == 0.0                 # annihilated dim
    x1, x2 = Ops._binary_op_recommend(y, W, 'union', radial=True)
    got = {tuple(x1.reshape(-1).tolist()), tuple(x2.reshape(-1).tolist())}
    assert got == {tuple(w1.tolist()), tuple(w2.tolist())}


def test_recommender_row_restriction_recovers_stored_pair():
    from Layers import Ops
    w1 = torch.tensor([0.9, 0.9, 0.9, 0.0])
    w2 = torch.tensor([0.0, 0.9, 0.9, 0.9])
    decoy = torch.tensor([0.9, 0.9, 0.9, 0.9])   # would win unrestricted
    W = torch.stack([decoy, w1, w2])
    y = torch.maximum(w1, w2).unsqueeze(0)
    rows = torch.tensor([1, 2])
    x1, x2 = Ops._binary_op_recommend(y, W, 'union',
                                      left_rows=rows, right_rows=rows)
    got = {tuple(x1.reshape(-1).tolist()), tuple(x2.reshape(-1).tolist())}
    assert got == {tuple(w1.tolist()), tuple(w2.tolist())}


# -- model fixture ------------------------------------------------------------

_CACHE = {}


def _build(tmp_path_factory):
    key = "meronomy"
    import Models
    import Language
    from util import init_config, TheXMLConfig
    from configuration_fixtures import small_retained
    with small_retained('MM_ladder.xml') as path:
        xml = Path(path).read_text()
    # Anchor on the REAL element (line-start indent) — the header
    # comment also mentions <synthesis>meronomy</synthesis>.
    anchor = "\n    <synthesis>meronomy</synthesis>"
    assert anchor in xml
    assert xml.count('<chunkPromotionThreshold>2</chunkPromotionThreshold>') == 1
    d = tmp_path_factory.mktemp("word_store")
    p = os.path.join(str(d), f"MM_word_store_{key}.xml")
    with open(p, "w") as f:
        f.write(xml)
    init_config(path=p, defaults_path=_DEFAULTS)
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        m, _ = Models.BasicModel.from_config(p)
    Models.TheData.load("xor")
    return m


def _train_forward(m):
    """One training-mode forward over one batch; returns the raw items."""
    loader = m.inputSpace.data.data_loader(split="train", num_streams=4)
    items, _ = next(iter(loader))
    x = m.inputSpace.prepInput(items)
    m.train()
    m.forward(x)
    m._flush_partspace_promotions()
    return items


# -- gating + the live collection ---------------------------------------------



@pytest.mark.slow
@pytest.mark.usefixtures("taught_models")
def test_reading_promotes_the_batch_words(tmp_path_factory):
    m = _build(tmp_path_factory)
    items = _train_forward(m)
    items = _train_forward(m)                    # 2 sightings >= threshold
    store = m.perceptualSpace.percept_store
    texts = {store.word_text(i) for i in store.word_ids().tolist()}
    expected = {w for s in items for w in str(s).split() if len(w) >= 2}
    assert expected and expected.issubset(texts)


# -- the unfold consumes the words --------------------------------------------

def _basis_op_index(reducer):
    """First reducer op whose host layer takes the recommender basis."""
    for i, ad in enumerate(reducer.ops):
        gl = getattr(ad, "gl", None)
        rev = getattr(gl, "reverse", None)
        if rev is not None and "basis" in rev.__code__.co_varnames:
            return i, gl
    return None, None


@pytest.mark.slow
def test_one_to_one_recognition_registers_under_words(tmp_path_factory):
    """Refined 1:1 (Alec): the part-aggregation (ONE promoted percept — the
    trie's created word) must be EQUAL IN SPAN to the WS word-property
    span. Multi-part runs and span mismatches do not register; first
    sighting suffices."""
    m = _build(tmp_path_factory)
    cs = m.conceptualSpace
    store = m.perceptualSpace.percept_store
    # 'zebra' promoted -> ONE pid; 'yak' unpromoted -> byte run; 'quix'
    # promoted but its tile span will NOT match any WS property span;
    # 'zebr' promoted -> a LETTERS-PART that is not the entire word
    # 'zebry' (its own extent, 4, cannot fill the 5-wide property span).
    store.observe_chunk(b"zebra")
    store.observe_chunk(b"zebra")
    store.flush_pending_promotions()
    zebra_pid = store.spell_out(b"zebra")
    assert len(zebra_pid) == 1
    # Supply the lexical premise. Recognition must still prove the span.
    cs.interpret.declare_word(zebra_pid, m.wholeSpace.property_rows_for_bytes(b"zebra"),
                              form=b"zebra", word_reading=True)
    yak_pids = store.spell_out(b"yak")
    assert len(yak_pids) > 1
    store.observe_chunk(b"quix")
    store.observe_chunk(b"quix")
    store.flush_pending_promotions()
    quix_pid = store.spell_out(b"quix")
    assert len(quix_pid) == 1
    store.observe_chunk(b"zebr")
    store.observe_chunk(b"zebr")
    store.flush_pending_promotions()
    zebr_pid = store.spell_out(b"zebr")
    assert len(zebr_pid) == 1 and len(store.bytes_for(zebr_pid[0])) == 4
    N = 3 + len(yak_pids)
    pid_2d = torch.tensor([zebra_pid + yak_pids + quix_pid + zebr_pid],
                          dtype=torch.long)
    groups = torch.tensor([[0] + [1] * len(yak_pids) + [2] + [3]],
                          dtype=torch.long)
    ws = getattr(cs, "terminalSymbolSpace_ref", None) or \
        getattr(cs, "wholeSpace_ref", None)
    assert ws is not None and getattr(ws, "_mereology_raise", False)
    D = int(ws.subspace.what.getW().shape[-1])
    vec = torch.rand(1, N, D) * 0.1
    # PS tile record: zebra (0,5); yak byte slots share the word tile
    # (6,9); quix (10,14); the 'zebr' part rides the word tile (15,20)
    # ('zebry') — the tile record stamps the WORD span on the slot even
    # though the part fills only 4 of its 5 bytes. WS property spans
    # stage (0,5), (6,9), (15,20) — quix's span has no twin.
    tile_spans = [[(0, 5)] + [(6, 9)] * len(yak_pids)
                  + [(10, 14)] + [(15, 20)]]
    saved_spans = getattr(ws, "_staged_analysis_spans", None)
    object.__setattr__(
        ws, "_staged_analysis_spans",
        torch.tensor([[[0, 5], [6, 9], [15, 20]]], dtype=torch.long))
    try:
        cs._maybe_autobind_words(
            pid_2d, vec, word_groups=groups, tokens=None,
            word_texts=[["zebra", "yak", "quix", "zebry"]],
            tile_spans=tile_spans, percept_store=store)
    finally:
        object.__setattr__(ws, "_staged_analysis_spans", saved_spans)
    reg = getattr(cs, "_recognized_words", {}) or {}
    assert reg.get("zebra") == zebra_pid[0]
    assert "yak" not in reg          # multi-part: the trie has no word yet
    assert "quix" not in reg         # span mismatch: no WS property twin
    assert "zebry" not in reg        # letters-part does not FILL the word
    # Recognition classifies the form; no observed object was supplied.
    # A_zebra rides Parts(WORDS); A_yak does not.
    A_zebra = cs.interpret.word_for_form("zebra")
    A_yak = cs.interpret.word_for_form("yak")
    words_cid = cs._words_concept_id
    parts = cs.concept_parts(words_cid)
    assert ("sym", A_zebra) in parts
    assert ("sym", A_yak) not in parts


@pytest.mark.slow
@pytest.mark.usefixtures('eager_reading')
def test_percept_extras_ride_the_checkpoint_envelope(tmp_path_factory):
    m = _build(tmp_path_factory)
    _train_forward(m)
    _train_forward(m)
    ps = m.perceptualSpace
    store = ps.percept_store
    assert len(store) > 0
    words_before = {store.word_text(i) for i in store.word_ids().tolist()}
    assert words_before
    blob = m._collect_vocab_extras()
    assert blob is not None and "ps_percept_extras" in blob
    # Restore into a FRESH store on the same shared basis (the reload path:
    # _restore_vocab_extras runs pre-state-dict on a fresh construction).
    from Layers import RadixLayer
    saved = store
    try:
        ps.subspace.percept_store = RadixLayer(
            int(saved.dim), word_bounded=True, basis=ps.subspace.what)
        from WordIdentity import WordIdentity
        ps.percept_store.identity = WordIdentity(ps.percept_store,
            pair_dim=saved.identity.pair_dim, ones=saved.identity.ones,
            property_width=saved.identity.property_width, basic_capacity=saved.identity.basic.capacity)
        assert len(ps.percept_store) == 0
        m._restore_vocab_extras(blob)
        got = ps.percept_store
        assert len(got) == len(saved)
        assert ({got.word_text(i) for i in got.word_ids().tolist()}
                == words_before)
        for w in words_before:
            assert got.get_id(w.encode()) == saved.get_id(w.encode())
    finally:
        ps.subspace.percept_store = saved


@pytest.mark.slow
def test_storeless_configs_emit_no_percept_key(tmp_path_factory):
    m = _build(tmp_path_factory)
    # The OFF smoke still has a radix/meronomy store; emptiness is what
    # gates the key. A fresh (unused) model's store is empty only before
    # any forward — emulate by swapping an empty store.
    from Layers import RadixLayer
    ps = m.perceptualSpace
    saved = ps.percept_store
    try:
        ps.subspace.percept_store = RadixLayer(
            int(saved.dim), word_bounded=True, basis=ps.subspace.what)
        blob = m._collect_vocab_extras()
        assert blob is None or "ps_percept_extras" not in blob
    finally:
        ps.subspace.percept_store = saved


# -- open-fronts Task B: word-bearing-fold filtering ---------------------------





# -- open-fronts Task C: the WS word-whole rows resolve for the SS driver ----





# -- cross-batch graph severing (LAST in file: builds a DIFFERENT config) ----

# -- the signed-space snap (Alec's design call, 2026-07-14) -------------------

def test_word_pair_snap_recovers_folded_pair():
    """Joint pair snap (Decision B): argmax over word-row PAIRS of
    <radmax(w_i, w_j), parent> recovers the exact folded pair. No
    feasibility filter — the radial order filter admitted no real row
    against trained composites, so EVERY free-derivation operand was the
    all-ones ⊤ sentinel (measured 2026-07-14; the 'structural 0.8711'
    was cos(⊤, nearest word row))."""
    from Layers import Ops

    torch.manual_seed(0)
    W = torch.randn(6, 16) * 0.5
    rows = torch.arange(6)
    parent = Ops._radmax(W[2], W[4]).unsqueeze(0)
    x1, x2 = Ops.word_pair_snap(parent, W, rows)
    got = {tuple(x1.reshape(-1).tolist()), tuple(x2.reshape(-1).tolist())}
    want = {tuple(W[2].tolist()), tuple(W[4].tolist())}
    assert got == want


def test_word_pair_snap_orders_by_side_dot():
    """The pair's x1 is the HIGHER one-sided-dot member (the documented
    deterministic tie-break — review finding: the swap branch had zero
    coverage while emission order feeds the where-stamp downstream)."""
    from Layers import Ops

    D = 12
    w_hi = torch.zeros(D)
    w_hi[:6] = 1.0                       # one-sided dot 6.0
    w_lo = torch.zeros(D)
    w_lo[6:9] = 0.5                      # one-sided dot 0.75
    W = torch.stack([w_lo, w_hi])        # store order must not matter
    parent = Ops._radmax(w_hi, w_lo).unsqueeze(0)
    x1, x2 = Ops.word_pair_snap(parent, W, torch.arange(2))
    assert torch.equal(x1.reshape(-1), w_hi)
    assert torch.equal(x2.reshape(-1), w_lo)


def test_intersection_snap_priming_recovers_present_words():
    """Conjunction's selection differs from disjunction's (Alec 2026-07-14:
    'we may want a different kind of codebook selection for conjunction as
    opposed to disjunction'). The meet is LOSSY — radmin(a, b) collapses to
    ``a`` whenever ``a`` is dominated, so the fold fit alone cannot recover
    the second operand (every candidate agrees on the parent's support).
    Priming (which words are present) selects the DISTINCT present pair —
    the information disjunction's join never loses and so never needs."""
    from Layers import Ops

    a = torch.tensor([1., 1, 0, 0, 0, 0])        # the shared core (== meet)
    b = torch.tensor([1., 1, 1, 0, 0, 0])        # dominates a (extra dim 2)
    c = torch.tensor([1., 1, 0, 1, 0, 0])        # dominates a (extra dim 3)
    W = torch.stack([a, b, c])
    rows = torch.arange(3)
    parent = Ops._radmin(a, b).unsqueeze(0)
    assert torch.equal(parent.reshape(-1), a)    # the meet destroyed b's dim 2
    x1, x2 = Ops.word_pair_snap(parent, W, rows, op_name='intersection',
                                priming=torch.tensor([1., 1., 0.]))
    assert {tuple(x1.reshape(-1).tolist()), tuple(x2.reshape(-1).tolist())} \
        == {tuple(a.tolist()), tuple(b.tolist())}
    # Flip priming to c -> the meet-aware selection follows the present set.
    y1, y2 = Ops.word_pair_snap(parent, W, rows, op_name='intersection',
                                priming=torch.tensor([1., 0., 1.]))
    assert {tuple(y1.reshape(-1).tolist()), tuple(y2.reshape(-1).tolist())} \
        == {tuple(a.tolist()), tuple(c.tolist())}


def test_grammar_layer_reverse_snap_is_op_respecting():
    """The snap lives INSIDE the grammar layers (Alec 2026-07-14): recovery
    is owned by each GrammarLayer's reverse() and dispatched by WHICH layer —
    UnionLayer does the join snap, IntersectionLayer the meet-aware snap — not
    a union-for-all imposed at the un-fold driver."""
    from Language import UnionLayer, IntersectionLayer
    from Layers import Ops

    class _Basis:
        def __init__(self, W):
            self._W = W

        def getW(self):
            return self._W

    a = torch.tensor([1., 1, 0, 0, 0, 0])
    b = torch.tensor([1., 1, 1, 0, 0, 0])
    W = torch.stack([a, b, torch.tensor([1., 1, 0, 1, 0, 0])])
    rows = torch.arange(3)
    # Union: radmax(a, b) recovered from the fit alone.
    up = Ops._radmax(a, b).unsqueeze(0)
    ux1, ux2 = UnionLayer().reverse(up, basis=_Basis(W),
                                    left_rows=rows, right_rows=rows, snap=True)
    assert {tuple(ux1.reshape(-1).tolist()), tuple(ux2.reshape(-1).tolist())} \
        == {tuple(a.tolist()), tuple(b.tolist())}
    # Intersection: radmin(a, b) == a (lossy meet) — priming selects (a, b).
    ip = Ops._radmin(a, b).unsqueeze(0)
    ix1, ix2 = IntersectionLayer().reverse(
        ip, basis=_Basis(W), left_rows=rows, right_rows=rows,
        left_priming=torch.tensor([1., 1., 0.]), snap=True)
    assert {tuple(ix1.reshape(-1).tolist()), tuple(ix2.reshape(-1).tolist())} \
        == {tuple(a.tolist()), tuple(b.tolist())}


def test_union_snap_needs_no_priming():
    """Disjunction's join is well-determined: the folded pair is recovered
    from the fit alone (priming is an accepted no-op refinement, not a
    requirement — the asymmetry with conjunction above)."""
    from Layers import Ops

    torch.manual_seed(0)
    W = torch.randn(6, 16) * 0.5
    rows = torch.arange(6)
    parent = Ops._radmax(W[1], W[4]).unsqueeze(0)
    bare = Ops.word_pair_snap(parent, W, rows)                 # no priming
    primed = Ops.word_pair_snap(parent, W, rows,
                                priming=torch.zeros(6))         # neutral
    want = {tuple(W[1].tolist()), tuple(W[4].tolist())}
    for got in (bare, primed):
        assert {tuple(got[0].reshape(-1).tolist()),
                tuple(got[1].reshape(-1).tolist())} == want


def test_word_side_snap_support_match_beats_l2():
    """Decision A's rationale (Alec): recovering N from ADJ(N) — the
    modifier attenuates dims of the noun, so the true noun is L2-FAR
    from the parent (its unmodified support is missing there) yet
    dot-CLOSE (absent dims contribute nothing). Raw dot must pick the
    noun over an L2-closer low-magnitude decoy."""
    from Layers import Ops

    D = 16
    noun = torch.zeros(D)
    noun[:8] = 1.0                       # broad support (cat over 𝟙 domain)
    parent = torch.zeros(D)
    parent[:4] = 1.0                     # ADJ kept dims 0-3 only
    # L2-closer decoy (||p-decoy|| = 1.0 < ||p-noun|| = 2.0) whose PATTERN
    # over the visible support differs — a uniform rescale of the parent
    # is genuinely indistinguishable from it, so the discriminating decoy
    # must mismatch in shape, not just scale.
    decoy = torch.zeros(D)
    decoy[:4] = torch.tensor([0.9, 0.9, 0.3, 0.3])
    # Big-norm decoy: raw dot picks it (10.0 > 4.0) — pins the support-
    # restricted DENOMINATOR (10/√50 ≈ 1.41 < noun's 2.0), the measured
    # large-row-dominance fix a raw-dot mutant would silently drop.
    big = torch.zeros(D)
    big[:2] = 5.0
    W = torch.stack([decoy, noun, big])
    w_star, _ = Ops.word_side_snap(parent.unsqueeze(0), W, torch.arange(3))
    assert torch.equal(w_star.reshape(-1), noun)


def test_word_side_snap_minimal_residual():
    """word∧other steps: the residual carries the parent EXACTLY on the
    dims the snapped word does not radially dominate and zero elsewhere
    (minimal residual — biases the next backward step toward the
    UNEXPLAINED content), so radmax(word, residual) reconstitutes the
    parent on every non-annihilated dim."""
    from Layers import Ops

    torch.manual_seed(1)
    W = torch.randn(5, 12) * 0.3
    # The word row is a sparse STRONG mask (Alec's model: a word is an
    # adjective pre-applied to the 𝟙 domain) so the fold retains its
    # support against the composite co-operand. Dim 4 PARTIALLY overlaps
    # the composite (0 < |w*| < |parent|) — the case that separates the
    # minimal radial residual from plain subtraction (review finding:
    # disjoint supports made a subtractive mutant byte-identical).
    W[3] = 0.0
    W[3, :4] = torch.tensor([1.0, -1.0, 1.0, -1.0])
    W[3, 4] = 0.1
    rows = torch.arange(5)
    comp = torch.zeros(12)
    comp[4:] = torch.randn(8) * 0.5
    comp[4] = 0.6
    parent = Ops._radmax(W[3], comp).unsqueeze(0)
    w_star, resid = Ops.word_side_snap(parent, W, rows)
    assert torch.equal(w_star.reshape(-1), W[3])
    # THE minimal-residual contract in one line (review finding: the old
    # reconstitution checks passed a parent-echo residual too).
    p = parent.reshape(-1)
    want = torch.where(p.abs() > w_star.reshape(-1).abs(), p,
                       torch.zeros_like(p))
    assert torch.equal(resid.reshape(-1), want)


@pytest.mark.slow
def test_grammar_reverse_ops_from_generate_section(tmp_path_factory):
    """Trace-free reverse (Alec 2026-07-14): the reverse operation set is
    determined from the grammar's <generate> section, symmetric to how the
    forward reducer is built from <compose>. Enumerates the arity-2
    snap-capable reverse ops (union / intersection at minimum)."""
    m = _build(tmp_path_factory)
    ops = m._grammar_reverse_ops()
    names = {n for n, _ in ops}
    # The SS lattice pair (radmax / radmin under radialStmReduce) is what the
    # STM reducer folds with on this config; the reverse set mirrors it.
    assert "disjunction" in names and "conjunction" in names, names
    for _n, host in ops:
        assert int(getattr(host, "arity", 1)) == 2
        assert "left_rows" in host.reverse.__code__.co_varnames


@pytest.mark.slow
def test_reverse_chooser_picks_fold_op_by_roundtrip(tmp_path_factory):
    """The reverse derivation finds its OWN op — no forward record: it scores
    each grammar reverse op by ROUND-TRIP fit (op.compose(op.reverse(parent))
    vs parent) and picks the best. A mean(w1, w2) root is explained by
    disjunction, and recovers the exact word pair."""
    from Layers import Ops

    m = _build(tmp_path_factory)
    _train_forward(m)
    _train_forward(m)
    cs_list = (list(getattr(m, "conceptualSpaces", []) or [])
               or [m.conceptualSpace])
    for c in cs_list:
        object.__setattr__(c, "_recognized_words", None)
    store = m.perceptualSpace.percept_store
    wid = store.word_ids()
    assert int(wid.numel()) >= 2
    W = m.perceptualSpace.subspace.what.getW().detach()
    r1, r2 = int(wid[0]), int(wid[1])
    basis = m.perceptualSpace.subspace.what
    parent = Ops._disjunction_kernel(W[r1], W[r2])
    ops = m._grammar_reverse_ops()
    (name, _host), (x1, x2), _fit = m._reverse_choose_op(
        parent, ops, basis, wid.to(W.device))
    assert name == "disjunction"          # mean fold, discovered by fit
    got = {tuple(x1.reshape(-1)[:W.shape[1]].tolist()),
           tuple(x2.reshape(-1)[:W.shape[1]].tolist())}
    assert got == {tuple(W[r1].tolist()), tuple(W[r2].tolist())}


# -- step 3: Method-1 -> Method-2 distillation (root separability) -----------





@pytest.mark.slow
def test_percept_concept_reverse_index_and_row(tmp_path_factory):
    """Step (b) substrate (snap design doc §ontology): wholes and parts
    co-occurring at one `.where`/`.when` form a concept's SUPPORT; the
    concept, once formed, is location-independent. The PARALLEL path forms
    the word/object pair (``interpret_word``); the SERIAL path
    RESOLVES and lights it up — it does not mint. The forward folds the
    OBJECT concept ``B``; Method-2 un-folds into object concepts and
    TRANSLATES them back to word concepts (the exact reverse). Pins:
    percept -> (A, B) reverse tie -> B's order-0 ``similarity_codebook``
    row, and the B -> A translation."""
    m = _build(tmp_path_factory)
    cs = m.conceptualSpace
    store = m.perceptualSpace.percept_store
    store.identity.admit(b'hello')
    pid = store.identity.word_rows[b'hello']
    A, _ = recurrent_interpretation(cs, [pid], word_whole=None, key='hello')
    from definition_fixtures import witness_object
    B = witness_object(cs, A)
    # The full native percept resolves to the unary word/object pair ...
    assert cs.concept_of_percept(pid) == A
    assert cs.object_concept_of_percept(pid) == B
    assert cs.concept_of_percept(99) is None          # untied percept
    assert cs.object_concept_of_percept(99) is None
    # ... the fold target is the OBJECT concept's order-0 row ...
    row = cs.concept_codebook_row_of_percept(pid)
    assert row is not None and row == cs._csw_concept_row(0, B)
    W = cs.similarity_codebook.getW()
    assert 0 <= int(row) < int(W.shape[0])
    # ... and the decode-side translation recovers the word concept.
    assert cs.word_concept_of_object(B) == A
    assert cs.word_concept_of_object(A) is None       # not an object concept


@pytest.mark.slow
def test_concept_row_content_lights_up_the_resolved_row(tmp_path_factory):
    """Resolve the exact, unconstrained object code; untied percepts are zero."""
    m = _build(tmp_path_factory)
    cs = m.conceptualSpace
    store = m.perceptualSpace.percept_store
    store.identity.admit(b"hello")
    pid = store.identity.word_rows[b"hello"]
    A1, _ = recurrent_interpretation(cs, [pid], word_whole=None, key="hello")
    from definition_fixtures import witness_object
    witness_object(cs, A1)
    content, mask = cs.concept_row_content(torch.tensor([pid, len(store) + 1]))
    assert mask.tolist() == [True, False]
    assert not bool(content[1].detach().ne(0).any())       # untied -> zero row
    W = cs.similarity_codebook.getW()
    r1 = cs.concept_codebook_row_of_percept(pid)
    assert torch.allclose(content[0], W[r1],
                          atol=1e-6)


@pytest.mark.slow
def test_concept_index_read_sizes_inventory_by_explicit_nvectors(
        tmp_path_factory):
    """The serial arm sizes per-stage CS inventories by the tower's TILE
    count (vocabulary-blind: 4 words collided onto caps0=2 rows and the
    concept read HURT — 2026-07-15 pre-flight). Under
    ``<conceptIndexRead>`` an EXPLICIT ``<ConceptualSpace><nVectors>`` is
    honored as a floor so the inventory seats the word/object concepts
    (~2x distinct words at order 0); without the gate every existing
    config keeps byte-identical shapes."""
    import Models
    import Language
    from util import init_config

    from configuration_fixtures import small_retained
    import xml.etree.ElementTree as ET
    with small_retained('MM_ladder.xml') as cfg:
        root = ET.parse(cfg).getroot()
    arch = root.find('architecture')
    ET.SubElement(arch, 'conceptIndexRead').text = 'true'
    root.find('ConceptualSpace/nVectors').text = '16'
    root.find('ConceptualSpace/activeVectors').text = '16'
    xml = ET.tostring(root, encoding='unicode')
    d = tmp_path_factory.mktemp("cir_sizing")
    p = os.path.join(str(d), "wordstore_cir.xml")
    with open(p, "w") as f:
        f.write(xml)
    init_config(path=p, defaults_path=_DEFAULTS)
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        m, _ = Models.BaseModel.from_config(p)
    try:
        assert getattr(m, "concept_index_read", False) is True
        for c in (list(getattr(m, "conceptualSpaces", [])) or []):
            assert int(c.nVectors) >= 16, \
                f"stage CS starved: nVectors={c.nVectors}"
            caps = c._order_caps()
            assert caps and int(caps[0]) >= 8            # seats 4x(A+B)
    finally:
        # Restore the kept configuration for subsequent tests.
        init_config(path=_SMOKE, defaults_path=_DEFAULTS)
        Language.TheGrammar._configured = False


@pytest.mark.slow
def test_two_epoch_training_severs_cross_batch_graph(monkeypatch):
    """Cross-epoch training pin (the ladder5 relaunch crash, 2026-07-13):
    epoch 1 on the wordstore config broke the pending backward
    ("[1016] at version 1") — the serial arcs' persistent carriers
    (STM ``_live_buffer``, ``routing_state.rule_probs``,
    ``_stm_single_S``, ``_intent_boosts``) are plain attributes, so
    ``_detach_persistent_state`` never severed them and epoch N+1's
    forward chained epoch N's (already-stepped) graph into its loss.
    Two epochs must run; the named carriers must EXIST and be graph-free
    after. Runs LAST in this file (recon_bench re-inits the process
    config/data to the matrix wordstore variant — the smoke-config
    ``_CACHE`` tests above must not run after that repoint)."""
    import recon_bench
    from configuration_fixtures import small_retained
    with small_retained('MM_ladder.xml') as cfg:
        m, dev, lr, batch_size = recon_bench._build_model(cfg)
    import Models
    Models.TheData.load('xor')
    batch_size = 4
    opt = m.getOptimizer(lr=lr)
    from SentenceAttends import Attends
    rounds = []
    root_sizes = []
    reset = m.dispatch_per_row_reset
    end = Attends.end

    def closing(*args, **kwargs):
        root = getattr(m, "_stm_single_S", None)
        if torch.is_tensor(root):
            root_sizes.append(root.numel())
            assert root.grad_fn is None
        return reset(*args, **kwargs)

    def observe(path, *args, **kwargs):
        result = end(path, *args, **kwargs)
        history = path._compose_rounds
        if path.model is m and history is not None:
            rounds.append((history.history.action.clone(), history.turn.clone()))
        return result

    monkeypatch.setattr(m, 'dispatch_per_row_reset', closing)
    monkeypatch.setattr(Attends, 'end', observe)
    for _ in range(2):                     # epoch 1 crashed pre-fix
        m.runEpoch(optimizer=opt, batchSize=batch_size, split="train", max_batches=1)

    def graph_free(t):
        return not (torch.is_tensor(t) and t.grad_fn is not None)

    # Key carriers must EXIST (a missing carrier would make the
    # graph-free checks vacuous) ...
    stm_buf = m.conceptualSpace.stm._buffer
    root = getattr(m, "_stm_single_S", None)
    # The packed grammar writes RoundHistory, while the old chart
    # trace is empty. Every attempted round has an action, including done.
    assert rounds
    for actions, turn in rounds:
        attempted = torch.arange(len(actions), device=actions.device) < turn
        assert attempted.any()
        assert torch.equal(actions >= 0, attempted[:, None].expand_as(actions))
    closed_trace = m._reconstruction_stack()
    assert torch.is_tensor(closed_trace._choice_actions)
    assert not bool((closed_trace._choice_actions >= 0).any())
    assert not bool(closed_trace._choice_attempted.any())
    assert torch.is_tensor(stm_buf) and stm_buf.numel() > 0
    assert root_sizes and all(root_sizes)
    assert root is None  # All streams closed, so even a detached root must be released.
    # ... and carry NO graph across the tick boundary.
    assert graph_free(stm_buf)
    assert graph_free(root)
    assert graph_free(getattr(m.perceptualSpace, "_intent_boosts", None))
    rs = getattr(m.symbolSpace.subspace, "routing_state", None)
    assert rs is None or graph_free(getattr(rs, "rule_probs", None))


def _surface_snapshot_model():
    from test_output_walk import _model
    from test_compiled_word_chunk import _stage_fullgraph_tensor_peer
    m = _model()
    m._tensor_peer_while_eager = True
    m._chart_compose_per_word = lambda: None
    from nomination_fixtures import nominated_forms
    nominated_forms(m, ["12 plus 1", "3 plus 4"])
    _stage_fullgraph_tensor_peer(m, ["12 plus 1", "3 plus 4"])
    # These inverse-surface certificates exercise supplied object definitions.
    # Bare admission now retains a form until such an object is witnessed.
    from reading_fixtures import supply_object
    for word in sorted(m._concept_owner().interpret.objectless()):
        supply_object(m._concept_owner(), word)
    _stage_fullgraph_tensor_peer(m, ["12 plus 1", "3 plus 4"])
    # The helper pads P after lexical staging; compare snapshots at that
    # same fixed shape so changed byte values are the only perturbation.
    m._stage_snapshot_bytes()
    return m


def _surface_byte_cost(m, reference, target):
    ready, atoms, values, valid = m._snapshot_tables(reference)
    target_ready, target_bytes, target_valid = target
    return m._byte_word_cost(
        reference[:, 0], torch.tensor(0, device=reference.device),
        atoms, values, valid, target_bytes, target_valid, ready and target_ready)


def test_dictionary_surface_snapshot_is_independent_of_staged_input_bytes():
    m = _surface_snapshot_model()
    try:
        isp = m.inputSpace
        before, valid = isp._ar_bank_bytes.clone(), isp._ar_bank_valid.clone()
        reference = isp._ar_word_object_atoms
        target = m._byte_tables(*reference.shape[:2])
        cost = _surface_byte_cost(m, reference, target)
        table = m.perceptualSpace._pid_byte_table
        replacement = (table == ord("4")).nonzero().flatten()
        assert replacement.numel()
        isp._ar_word_part_ids = torch.full_like(isp._ar_word_part_ids,
                                              int(replacement[0]))
        m._stage_snapshot_bytes()
        assert torch.equal(isp._ar_bank_bytes, before)
        assert torch.equal(isp._ar_bank_valid, valid)
        torch.testing.assert_close(_surface_byte_cost(m, reference, target), cost,
                                   rtol=0, atol=0)
    finally:
        m.End()
        m.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
def test_surface_bytes_belong_to_words_and_objects_follow_their_association():
    m = _surface_snapshot_model()
    try:
        isp, owner = m.inputSpace, m._concept_owner()
        row = int(word_view(isp, 'object_rows')[0, 0])
        obj = int(word_view(isp, 'object_ids')[0, 0])
        word = int(word_view(isp, 'concept_ids')[0, 0])
        # Delimiters also occupy slots in the staged tensor.
        words = word_view(isp, 'concept_ids')[0]
        second = int(((words >= 0) & (words != words[0])).nonzero()[0, 0])
        other_word = int(words[second])
        other_row = int(word_view(isp, 'object_rows')[0, second])
        assert row != other_row
        assert owner._concept_row_of(word) is not None
        reference = isp._ar_word_object_atoms
        target = m._byte_tables(*reference.shape[:2])
        before = _surface_byte_cost(m, reference, target)
        from definition_fixtures import forget_definition, forget_definitions
        forget_definition(owner, word, obj)
        owner.interpret.define(other_word, obj)
        m._stage_snapshot_bytes()
        bank = lookup_view(isp, 'lookup_rows')[0]
        object_col = int((bank == row).nonzero()[0])
        expected = owner.word_surface_for_row(other_row)
        assert bytes(isp._ar_bank_bytes[0, object_col, :len(expected)].tolist()) == expected
        # An identified row's bytes are exact. Reassociation changes the
        # inverse surface, not a learned byte likelihood.
        fresh_reference = reference.clone()
        # The object's form is read through its word's row.
        fresh_reference[0, 0] = owner.similarity_codebook.lookup_rows(owner._concept_row_of(word))
        assert _surface_byte_cost(m, fresh_reference, target)[0] == 0
        assert before[0] == 0
        forget_definitions(owner)
        m._stage_snapshot_bytes()
        assert not bool(isp._ar_bank_valid[0, object_col].any())
    finally:
        m.End()
        m.symbolSpace.soft_reset()


@pytest.mark.usefixtures('taught_models')
def test_word_surface_and_reassociated_object_survive_strict_checkpoint(tmp_path):
    from test_output_walk import _model
    m = _surface_snapshot_model()
    fresh = None
    try:
        isp, owner = m.inputSpace, m._concept_owner()
        word_row = int(word_view(isp, 'concept_rows')[0, 0])
        obj = int(word_view(isp, 'object_ids')[0, 0])
        # Delimiters also occupy slots in the staged tensor.
        words = word_view(isp, 'concept_ids')[0]
        second = int(((words >= 0) & (words != words[0])).nonzero()[0, 0])
        other_word = int(words[second])
        word = int(word_view(isp, 'concept_ids')[0, 0])
        from definition_fixtures import forget_definition, forget_definitions
        forget_definition(owner, word, obj)
        owner.interpret.define(other_word, obj)
        m._stage_snapshot_bytes()
        expected_bytes = isp._ar_bank_bytes.clone()
        expected_valid = isp._ar_bank_valid.clone()
        bank = lookup_view(isp, 'lookup_rows').clone()
        m._materialize_answer_path()
        with torch.no_grad():
            owner.chunk_prior.fill_(0.375)
        checkpoint = tmp_path / "word_surfaces.ckpt"
        m.save_weights(str(checkpoint))
        fresh = _model()
        assert not hasattr(fresh._concept_owner(), "_row_surfaces")
        assert not hasattr(fresh._concept_owner(), "chunk_prior")
        assert fresh.load_weights(str(checkpoint), strict=True, require_match=True)
        restored = fresh._concept_owner()
        assert float(restored.chunk_prior.detach()) == 0.375
        assert dict(restored.definitions._forms) == dict(owner.definitions._forms)
        assert not hasattr(restored, '_row_surfaces')
        assert restored.word_concept_of_object(obj) == other_word
        # Decode immediately after loading, with deliberately unrelated input
        # byte values. Only the bank row IDs and bounded P shape are supplied.
        fresh.inputSpace._ar_concept_lookup_rows = bank
        fresh.inputSpace._ar_word_part_ids = torch.zeros_like(isp._ar_word_part_ids)
        fresh._stage_snapshot_bytes()
        torch.testing.assert_close(fresh.inputSpace._ar_bank_bytes, expected_bytes)
        torch.testing.assert_close(fresh.inputSpace._ar_bank_valid, expected_valid)
    finally:
        for model in (m, fresh):
            if model is not None:
                model.End()
                model.symbolSpace.soft_reset()


def test_missing_surface_snapshot_is_a_staging_error_without_input_fallback():
    import math
    m = _surface_snapshot_model()
    try:
        isp, owner = m.inputSpace, m._concept_owner()
        reference = isp._ar_word_object_atoms
        B, W = reference.shape[:2]
        target_ready, target_bytes, target_valid = m._byte_tables(B, W)
        assert target_ready and bool(target_valid[:, 0].any())
        from definition_fixtures import forget_definitions
        forget_definitions(owner)
        # A word that names no object still spells its own form
        # (``Interpret.objectless``); its surface is missing once its
        # description is.
        owner._concept_allocator.word_descriptions.clear()
        m._stage_snapshot_bytes()
        ready, bank, values, valid = m._snapshot_tables(reference)
        assert ready and not bool(valid.any())
        cost = m._byte_word_cost(reference[:, 0], torch.tensor(0),
                                 bank, values, valid,
                                 target_bytes, target_valid, ready)
        # No admitted candidate is an absent reconstruction term, counted
        # separately. A structurally absent bank remains a staging error.
        torch.testing.assert_close(cost, torch.zeros_like(cost))
        m._validate_reconstruction_bank()
        assert int(isp._reconstruction_missing_sentence_count) == B
        assert not bool(isp._reconstruction_sentence_available.any())
        isp._ar_bank_bytes = None
        isp._ar_bank_valid = None
        isp._ar_concept_lookup_atoms = None
        with pytest.raises(RuntimeError, match="staged WORD surface bank"):
            m._snapshot_tables(reference)
    finally:
        m.End()
        m.symbolSpace.soft_reset()
