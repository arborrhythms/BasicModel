"""Item 1.25 tests: mereology boundary, Eqs. 3.12-3.14 identity, luminosity, .state, Erasmus, and personas."""
from pathlib import Path
import sys
import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'bin'
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))
if str(ROOT / 'test') not in sys.path:
    sys.path.insert(0, str(ROOT / 'test'))

from test_cs_sparse_weights import _cs, _mint_row
from test_item17_places import model_for
from test_query_vp_boundaries import _context, _signature
from symbol_fixtures import readable, weigh


def test_boundary_thought_finds_contiguous_whole_and_rejects_intruder():
    from Queries import THOUGHT_EXECUTORS
    assert 'boundary' in THOUGHT_EXECUTORS

    # Whole w = a + b contains both disjoint positive parts a and b without any third part.
    cs = _cs(nS=64, order=2)
    a, b, w = 101, 102, 201
    ra = _mint_row(cs, 0, a)
    rb = _mint_row(cs, 0, b)
    rw = _mint_row(cs, 1, w)
    readable(cs, ra, rb, rw)

    D = cs.nDim
    v_a = torch.zeros(D); v_a[0] = 1.0
    v_b = torch.zeros(D); v_b[1] = 1.0
    v_w = torch.zeros(D); v_w[0] = 1.0; v_w[1] = 1.0
    with torch.no_grad():
        codes = cs.similarity_codebook.getW()
        codes.zero_()
        codes[ra, :D] = v_a
        codes[rb, :D] = v_b
        codes[rw, :D] = v_w

    sig = _signature('boundary', 'argin1', 'argin2')
    res_clean = sig.invoke(_context(cs), ('sym', a), ('sym', b))
    assert res_clean['support_true'] > 0.45
    assert res_clean['support_false'] < 0.05
    assert w in res_clean['witnesses']

    # Introduce a third distinct part c also inside w (dim 2 shared with w, disjoint from a and b).
    c = 103
    rc = _mint_row(cs, 0, c)
    readable(cs, rc)
    with torch.no_grad():
        v_c = torch.zeros(D); v_c[2] = 1.0
        v_w2 = torch.zeros(D); v_w2[0] = 1.0; v_w2[1] = 1.0; v_w2[2] = 1.0
        codes[rc, :D] = v_c
        codes[rw, :D] = v_w2

    res_intruder = sig.invoke(_context(cs), ('sym', a), ('sym', b))
    assert res_intruder['support_false'] > 0.3
    assert res_intruder['support_true'] < res_clean['support_true']


def test_identity_equations_compare_external_isomorphic_and_referential_identity():
    from Extension import ConceptSet, restrict
    from Queries import THOUGHT_EXECUTORS

    for name in ('internalIdentity', 'externalIdentity', 'isomorphicIdentity', 'referentialIdentity'):
        assert name in THOUGHT_EXECUTORS

    cs = _cs(nS=64, order=2)
    a, b, c, p = 101, 102, 103, 104
    w1, w2, w3 = 201, 202, 203
    ra, rb, rc, rp = [_mint_row(cs, 0, cid) for cid in (a, b, c, p)]
    rw1, rw2, rw3 = [_mint_row(cs, 1, cid) for cid in (w1, w2, w3)]
    readable(cs, ra, rb, rc, rp, rw1, rw2, rw3)

    # w1 contains (a, b, p); w3 contains c.
    for part_row in (ra, rb, rp):
        weigh(cs, cs.add_concept_edge(rw1, part_row), 1.0)
    weigh(cs, cs.add_concept_edge(rw3, rc), 1.0)
    # w2 also contains p; w1 and w2 sit under super-whole or test direct isomorphic comparison.
    weigh(cs, cs.add_concept_edge(rw2, ra), 1.0)
    weigh(cs, cs.add_concept_edge(rw2, rb), 1.0)
    weigh(cs, cs.add_concept_edge(rw2, rp), 1.0)

    def cset(cid):
        return ConceptSet(torch.tensor([cid], dtype=torch.long), torch.tensor([[1.0, 0.0]]))

    ext_same = restrict(cs, cset(a), cset(b), 'externalIdentity')
    ext_diff = restrict(cs, cset(a), cset(c), 'externalIdentity')
    assert float(ext_same.values[:, 0].amax().detach()) > 0.9
    assert float(ext_same.values[:, 1].amax().detach()) < 0.1
    assert float(ext_diff.values[:, 0].amax().detach()) < 0.3
    assert float(ext_diff.values[:, 1].amax().detach()) > 0.7
    assert float(ext_diff.values[:, 1].amax().detach()) > float(ext_diff.values[:, 0].amax().detach())

    # w1 and w2 hold the same parts (a, b, p); w3 holds c alone.
    int_same = restrict(cs, cset(w1), cset(w2), 'internalIdentity')
    int_diff = restrict(cs, cset(w1), cset(w3), 'internalIdentity')
    assert float(int_same.values[:, 0].amax().detach()) > 0.9
    assert float(int_same.values[:, 1].amax().detach()) < 0.1
    assert float(int_diff.values[:, 1].amax().detach()) > float(int_diff.values[:, 0].amax().detach())

    iso_self = restrict(cs, cset(a), cset(a), 'isomorphicIdentity')
    iso_same_whole = restrict(cs, cset(a), cset(b), 'isomorphicIdentity')
    iso_diff_whole = restrict(cs, cset(a), cset(c), 'isomorphicIdentity')
    assert float(iso_self.values[:, 0].amax().detach()) > 0.9
    assert float(iso_diff_whole.values[:, 1].amax().detach()) > 0.9
    assert float(iso_same_whole.values[:, 1].amax().detach()) > 0.9  # distinct basic atoms a != b internally

    # Referential identity via resolve_identities + ConceptSet.
    alloc = cs._concept_allocator
    alloc.identity[p] = (a, w1)
    alloc.identity[b] = (a, w1)
    ref_same = restrict(cs, cset(p), cset(b), 'referentialIdentity')
    ref_diff = restrict(cs, cset(p), cset(c), 'referentialIdentity')
    assert float(ref_same.values[:, 0].amax().detach()) > float(ref_diff.values[:, 0].amax().detach())

    # Thought signatures work end-to-end.
    res_ext = _signature('externalIdentity', 'argin1', 'argin2').invoke(_context(cs), ('sym', a), ('sym', b))
    assert res_ext['support_true'] > 0.9
    res_int = _signature('internalIdentity', 'argin1', 'argin2').invoke(_context(cs), ('sym', w1), ('sym', w2))
    assert res_int['support_true'] > 0.9
    res_int_diff = _signature('internalIdentity', 'argin1', 'argin2').invoke(_context(cs), ('sym', w1), ('sym', w3))
    assert res_int_diff['support_false'] > res_int_diff['support_true']
    res_iso = _signature('isomorphicIdentity', 'argin1', 'argin2').invoke(_context(cs), ('sym', a), ('sym', a))
    assert res_iso['support_true'] > 0.9
    res_ref = _signature('referentialIdentity', 'argin1', 'argin2').invoke(_context(cs), ('sym', p), ('sym', b))
    assert res_ref['support_true'] > 0.9


def test_luminous_conceptual_space_reading_distinguishes_clarity_contradiction_and_silence():
    from FieldLogic import field_luminosity

    cs = _cs(nS=64, order=1)
    clear_for = torch.tensor([[0.9, 0.0], [0.85, 0.05]])
    contradicted = torch.tensor([[0.8, 0.8], [0.7, 0.7]])
    silent = torch.tensor([[0.0, 0.0], [0.0, 0.0]])

    r_clear = cs.luminous_read(clear_for)
    r_contra = cs.luminous_read(contradicted)
    r_silent = cs.luminous_read(silent)
    r_direct = field_luminosity(clear_for)

    assert r_clear == r_direct
    assert r_clear.luminosity > 0.7
    assert r_clear.clarity > r_contra.clarity
    assert r_contra.luminosity < 0.0
    assert r_contra.contradiction > 0.65
    assert r_silent.luminosity == 0.0
    assert r_silent.neither == 1.0


def test_state_quadrature_encoding_roundtrips_half_circle_and_stm_field():
    import architecture
    from Memory import LTM0, STMChunks
    from Meaning import ConceptualMeaning
    from Spaces import StateEncoding, state_ordinates

    assert architecture.STATE_WIRES == 2
    enc = StateEncoding()
    ords = state_ordinates(5)
    assert torch.allclose(ords, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    encoded = enc.encode(ords)
    decoded = enc.decode(encoded)
    torch.testing.assert_close(decoded, ords, atol=1e-5, rtol=1e-5)
    # 0.0 and 1.0 are antipodal on the half-circle (cos = +1 vs cos = -1).
    assert not torch.allclose(encoded[0], encoded[-1], atol=0.5)

    state = STMChunks.empty(2, 4, 8, percepts=2)
    assert len(state) == len(STMChunks.FIELDS) == 24
    assert STMChunks.STATE == 21
    assert STMChunks.RECENCY == 22
    assert STMChunks.REMEMBERED == 23
    assert state[STMChunks.STATE].shape == (2, 8, 2)
    st_list = list(state)
    st_list[STMChunks.STACK] = st_list[STMChunks.STACK].clone()
    st_list[STMChunks.STACK][0, 0] = 0
    st_list[STMChunks.DEPTH] = torch.tensor([1, 0], dtype=torch.long)
    stamped = STMChunks.set_state(tuple(st_list), encoded[3])  # state=0.75
    flat = STMChunks.flat_view(stamped)
    torch.testing.assert_close(flat.state[0, 0], encoded[3])

    # No row is reused: a repeated write is a new row, and no label beside
    # the store tells two readings apart.
    ltm = LTM0(16, 16, percept_width=16)
    vec = torch.zeros(16); vec[0] = 0.8; vec[2] = 0.4
    m = ConceptualMeaning.from_description(vec)
    other = ConceptualMeaning.from_description(vec.roll(1))
    r0 = ltm.append_meaning(m, trust=0.7)
    r1 = ltm.append_meaning(m, trust=0.7)
    r2 = ltm.append_meaning(other, trust=0.7)
    assert (r0, r1, r2) == (0, 1, 2)
    assert len(ltm) == 3
    import inspect
    assert 'by_content' not in inspect.signature(ltm.append_meaning).parameters
    assert not hasattr(ltm, '_state_codes')


def test_erasmus_reconstructs_discontiguous_basic_space_regions(tmp_path, monkeypatch):
    from util import XMLConfig
    profile = XMLConfig(path=ROOT / 'data/Erasmus.xml')
    model = model_for(tmp_path, monkeypatch, architecture_overrides={
        key: profile.data['architecture'][key]
        for key in ('collapseEveryOrder', 'eventLevelSpeech', 'conceptLayers')
        if key in profile.data['architecture']
    })
    try:
        cs = model._concept_owner()
        cs.install_order_zero()
        assert cs.order_zero.negation.scale == 0.0  # Erasmus independent lanes
        r_left = _mint_row(cs, 0, 501)
        r_gap = _mint_row(cs, 0, 502)
        r_right = _mint_row(cs, 0, 503)
        rw = _mint_row(cs, 1, 601)
        readable(cs, r_left, r_gap, r_right, rw)
        weigh(cs, cs.add_concept_edge(rw, r_left), 1.0)
        weigh(cs, cs.add_concept_edge(rw, r_right), 1.0)
        basic_ids, _field = cs.reconstruct_discontiguous_regions(601)
        assert 501 in basic_ids
        assert 503 in basic_ids
        assert 502 not in basic_ids
    finally:
        model.End()


@pytest.mark.parametrize('name', ['Basho', 'Heraclitus', 'Cloud', 'Shankar'])
def test_four_personalities_validate_xsd_and_exhibit_distinct_behavior(name, tmp_path, monkeypatch):
    from Meaning import ConceptualMeaning
    from util import XMLConfig
    from Memory import STMChunks

    profile = XMLConfig(path=ROOT / 'data' / f'{name}.xml', defaults_path=ROOT / 'data/model.xml')
    arch = profile.data['architecture']
    overrides = {
        key: arch[key]
        for key in ('collapseEveryOrder', 'eventLevelSpeech', 'conceptLayers',
                    'stmSentenceReset', 'inferenceExplorePaths', 'perspectiveExchange')
        if key in arch
    }
    model = model_for(tmp_path, monkeypatch, architecture_overrides=overrides)
    try:
        if name == 'Basho':
            assert model.event_level_speech is True
        elif name == 'Heraclitus':
            assert model.stm_sentence_reset is True
            stm = model.conceptualSpace.stm
            percepts = stm._live_chunk_percepts.shape[-1]
            stm.set_state(STMChunks.empty(1, stm._init_capacity, stm._init_concept_dim,
                                          percepts=percepts, nodes=stm._init_nodes))
            assert stm.state[STMChunks.STATE].shape[-1] == 2
        elif name == 'Cloud':
            assert model.inference_explore_paths >= 2
            model.eval()
            active = (model.explore_paths if (model.training or not model.inference_explore_paths)
                      else max(model.explore_paths, model.inference_explore_paths))
            assert active >= 2
        elif name == 'Shankar':
            assert model.perspective_exchange is True
            D = model.conceptualSpace.nDim
            alec = torch.zeros(D); alec[0] = 1.0
            helps = torch.zeros(D); helps[1] = 1.0
            bea = torch.zeros(D); bea[2] = 1.0
            roles = torch.stack((alec, helps, bea))
            meaning = ConceptualMeaning(
                roles=roles,
                role_mask=torch.ones(3, dtype=torch.bool),
                role_refs=(('sym', 1), ('sym', 2), ('sym', 3)),
            )
            wordlines = model.counterfactual_perspectives(meaning)
            assert len(wordlines) == 2
            assert wordlines[0][0] == 0.0 and wordlines[1][0] == 1.0
            assert wordlines[0][2].role_refs == (('sym', 1), ('sym', 2), ('sym', 3))
            assert wordlines[1][2].role_refs == (('sym', 3), ('sym', 2), ('sym', 1))
            torch.testing.assert_close(wordlines[1][2].roles[0], bea)
            torch.testing.assert_close(wordlines[1][2].roles[2], alec)
    finally:
        model.End()


def test_sentence_dual_replay_loss_continuous_wording_and_gradients(tmp_path, monkeypatch):
    from symbol_fixtures import only_stated, readable, weigh
    from test_item14_silence_cost import spoken
    from test_open_attend import _order_zero

    model = model_for(tmp_path, monkeypatch)
    try:
        owner = model._concept_owner()
        store = owner._concept_allocator.layer(0)
        owner.install_order_zero()
        store.negation.scale = 0.0
        owner.order_zero.negation.scale = 0.0
        for s in store.orders:
            s.negation.scale = 0.0

        b0 = _mint_row(owner, 0, 8101)
        b1 = _mint_row(owner, 0, 8102)
        u0 = _mint_row(owner, 1, 8201)
        readable(owner, b0, b1)
        _order_zero(owner, (b0, 0, 1.0), (b1, 1, 1.0))
        weigh(owner, owner.add_concept_edge(u0, b0), 1.0)
        weigh(owner, owner.link_delayed_concept(u0, b1), 1.0)
        only_stated(store, u0)
        owner.prepare_delay(1, torch.device("cpu"))

        op_a = torch.zeros(owner.nVectors, 1, 1, 2)
        op_b = torch.zeros(owner.nVectors, 1, 1, 2)
        op_a[b0, 0, 0, 0] = 0.9
        op_b[b1, 0, 0, 0] = 0.9
        target = torch.zeros(owner.nVectors, 1, 1, 2)
        target[u0, 0, 0, 0] = 0.6

        # Register ASCII bytes used in exact vs paraphrase targets.
        model.perceptualSpace.seat_bytes(("Alec helps Bea.", "Bea is helped by Alec."))

        exact_spoken = spoken("Alec helps Bea.")
        total_exact, sem_exact, word_exact, _ = model._sentence_dual_replay_loss(
            target, (op_a, op_b), spoken_amounts=exact_spoken, target_text="Alec helps Bea.", wording_weight=0.25
        )
        total_para, sem_para, word_para, _ = model._sentence_dual_replay_loss(
            target, (op_a, op_b), spoken_amounts=exact_spoken, target_text="Bea is helped by Alec.", wording_weight=0.25
        )
        torch.testing.assert_close(sem_exact, sem_para)
        assert float(word_exact.detach()) < float(word_para.detach())

        total_exact.backward()
        assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in store.parameters() if p.requires_grad)
    finally:
        model.End()


def test_single_event_multi_wordline_preserves_common_source_and_counts_evidence_once(tmp_path, monkeypatch):
    model = model_for(tmp_path, monkeypatch)
    try:
        owner = model._concept_owner()
        D = int(owner.nDim)
        vec_active = torch.zeros(D); vec_active[0] = 0.9; vec_active[1] = 0.2
        vec_passive = torch.zeros(D); vec_passive[0] = 0.9; vec_passive[2] = 0.2
        readings = (
            dict(what=vec_active, support_true=0.85, support_false=0.05, label="Alec helps Bea"),
            dict(what=vec_passive, support_true=0.85, support_false=0.05, label="Bea is helped by Alec"),
        )
        out = model.comprehend_superposition(readings, commit_ltm=True, source_event_id="event_42")
        assert len(out["ltm_rows"]) == 2
        assert out["source_event_id"] == "event_42"
        assert model.ltm.rows_for_source_event("event_42") == out["ltm_rows"]
        for row in out["ltm_rows"]:
            assert model.ltm.source_event_of(row) == "event_42"
        # Common source evidence is recorded once (0.80 net support), not doubled across 2 wordlines.
        ev_for, ev_against = model.ltm.source_event_evidence("event_42")
        assert ev_for == pytest.approx(0.80, abs=1e-6)
        assert ev_against == pytest.approx(0.0, abs=1e-6)
    finally:
        model.End()


def test_sentence_credit_modal_divergence_trains_on_divergent_wordlines():
    from SentenceCredit import path_comparison, score_function

    active = torch.tensor([True, True])
    # Parts shape [B=2, paths=2 (exploit, explore), components=3 (recon, exp, ans)].
    parts = torch.tensor([
        [[0.60, 0.0, 0.40], [0.45, 0.0, 0.25]],  # explore lower cost -> beats exploit
        [[0.50, 0.0, 0.30], [0.50, 0.0, 0.30]],  # exact tie -> exploit keeps
    ])
    cmp_out = path_comparison(parts, active)
    assert cmp_out["winner"].tolist() == [1, 0]
    assert cmp_out["wins"].tolist() == [True, False]

    logits = torch.tensor([[1.0, 1.0], [1.0, 1.0]], requires_grad=True)
    probs = logits.softmax(-1)[:, :1]
    scale = torch.tensor([[2.0], [2.0]])
    mask = torch.tensor([[True], [True]])
    surrogate, info = score_function(probs, scale, mask, cmp_out["costs"])
    assert float(surrogate[0].detach()) < 0.0
    assert float(surrogate[1].detach()) == 0.0
    surrogate.sum().backward()
    assert logits.grad is not None and bool(logits.grad[0].abs().sum() > 0)
    assert not bool(logits.grad[1].abs().sum() > 0)
