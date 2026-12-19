"""Graph-vs-Idea operators (`extend`, `intend`, graph `intersection`/`union`, idea `conjunction`/`disjunction`)
and the mereology-codebook homomorphism test (post-trial replication of graph structure onto taxonomic codes).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from BasicPercepts import attended_capacity
from Language import (
    ConjunctionLayer,
    DisjunctionLayer,
    Grammar,
    LanguageSpace,
    Ops,
)
from Memory import STMChunks as C
from SentenceAttends import AttendBuffer, Attends, LookInputs
from symbol_fixtures import only_stated, weigh
from taught_cut import install, taught_cut
from test_cs_sparse_weights import _cs, _mint_row
from test_item17_places import nominate
from test_item18_expect import lesson
from ValueOps import visualize_relation
import IntensionProcess


def _taxonomy_fixture():
    """Build a CS graph with shared and disjoint part-whole subtrees:

    Order 2: vehicle = {bicycle, airplane}
    Order 1: bicycle = {wheel, pedal}, airplane = {wheel, wing}, boat = {hull}
    Order 0: wheel, pedal, wing, hull
    """
    cs = _cs(nS=16, order=3, dim=64)
    wheel = _mint_row(cs, 0, 7001)
    pedal = _mint_row(cs, 0, 7002)
    wing = _mint_row(cs, 0, 7003)
    hull = _mint_row(cs, 0, 7004)

    bicycle = _mint_row(cs, 1, 7101)
    airplane = _mint_row(cs, 1, 7102)
    boat = _mint_row(cs, 1, 7103)

    vehicle = _mint_row(cs, 2, 7201)

    alloc0 = cs._concept_allocator.layer(0)
    for parent, children in (
        (bicycle, (wheel, pedal)),
        (airplane, (wheel, wing)),
        (boat, (hull,)),
        (vehicle, (bicycle, airplane)),
    ):
        for child in children:
            weigh(cs, cs.add_concept_edge(parent, child), 1.0)
        only_stated(alloc0, parent)

    return SimpleNamespace(
        cs=cs,
        wheel=wheel,
        pedal=pedal,
        wing=wing,
        hull=hull,
        bicycle=bicycle,
        airplane=airplane,
        boat=boat,
        vehicle=vehicle,
    )


def _positive_active_rows(field: torch.Tensor, threshold: float = 1e-4) -> set[int]:
    vals = (field[:, 0, 0, 0] - field[:, 0, 0, 1]).clamp_min(0.0)
    return {int(r) for r in (vals > threshold).nonzero().flatten().tolist()}


def test_extend_illuminates_parts_and_wholes_without_sibling_bleed():
    t = _taxonomy_fixture()
    ext = IntensionProcess.extend_row(t.cs, t.bicycle)
    lit = _positive_active_rows(ext)
    # Parts (reverse) and wholes (forward) both light up.
    assert {t.bicycle, t.wheel, t.pedal, t.vehicle} <= lit
    # Independent up/down passes prevent sideways sibling bleed through `vehicle`.
    assert t.airplane not in lit
    assert t.wing not in lit
    assert t.boat not in lit
    assert t.hull not in lit

    # Attends._field_step('extend', ...) works on live CognitiveState as well as an empty field + STM root.
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=t.cs, quantize_unidentified=False))
    sel = torch.tensor([True, False])
    cur = torch.zeros(2, int(t.cs.nVectors), 2)
    cur[0, t.bicycle, 0] = 1.0
    inputs = LookInputs.of(None, None, None, cur, None, None, None, None)
    out_inputs, _ = Attends._field_step(looks, "extend", sel, None, inputs, None)
    assert out_inputs.current[0, t.wheel, 0] > 0.0
    assert out_inputs.current[0, t.pedal, 0] > 0.0
    assert out_inputs.current[0, t.vehicle, 0] > 0.0
    assert float(out_inputs.current[0, t.airplane, 0].detach()) == 0.0
    # Unselected stream remains untouched.
    assert float(out_inputs.current[1].detach().abs().max()) == 0.0

    # Empty CognitiveState + named STM root seeds and extends that root.
    cap = attended_capacity()
    stm = C.empty(1, 8, int(t.cs.nDim), percepts=cap)
    vec = t.cs.similarity_codebook.lookup_rows([t.airplane])
    stm, _ = C.deposit(
        stm, vec, torch.tensor([True]),
        row=torch.tensor([t.airplane]), order=1, activation=1.0, named=True,
    )
    stm_inputs = LookInputs.of(None, None, None, torch.zeros(1, int(t.cs.nVectors), 2), None, None, None, None)
    stm_out, _ = Attends._field_step(looks, "extend", torch.tensor([True]), stm, stm_inputs, None)
    assert stm_out.current[0, t.wing, 0] > 0.0
    assert stm_out.current[0, t.wheel, 0] > 0.0
    assert stm_out.current[0, t.vehicle, 0] > 0.0
    assert float(stm_out.current[0, t.pedal, 0].detach()) == 0.0


def test_intend_triangulates_shared_whole_and_shared_part():
    t = _taxonomy_fixture()
    V = int(t.cs.nVectors)

    # Bottom-up triangulation: {wheel, pedal} -> bicycle (beats airplane and seed nodes).
    seed_parts = torch.zeros(V, 1, 1, 2)
    seed_parts[t.wheel, 0, 0, 0] = 1.0
    seed_parts[t.pedal, 0, 0, 0] = 1.0
    tri_whole = IntensionProcess.intend(t.cs, seed_parts)
    assert _positive_active_rows(tri_whole) == {t.bicycle}
    assert tri_whole[t.bicycle, 0, 0, 0] > 0.0

    # Top-down triangulation: {bicycle, airplane} -> wheel (shared part beats pedal, wing, and seeds).
    seed_wholes = torch.zeros(V, 1, 1, 2)
    seed_wholes[t.bicycle, 0, 0, 0] = 1.0
    seed_wholes[t.airplane, 0, 0, 0] = 1.0
    tri_part = IntensionProcess.intend(t.cs, seed_wholes)
    assert _positive_active_rows(tri_part) == {t.wheel}
    assert tri_part[t.wheel, 0, 0, 0] > 0.0

    # Empty field -> all zeros; single isolated node (`boat` is standalone wrt vehicle) keeps active peak.
    empty_out = IntensionProcess.intend(t.cs, torch.zeros_like(seed_parts))
    assert float(empty_out.detach().abs().max()) == 0.0

    grad_seed = seed_parts.clone().requires_grad_(True)
    loss = IntensionProcess.intend(t.cs, grad_seed).sum()
    loss.backward()
    assert grad_seed.grad is not None and bool(grad_seed.grad.abs().max() > 0)


@pytest.mark.usefixtures('serial_loop')
def test_graph_intersection_union_and_overlap_with_visualize(tmp_path, monkeypatch):
    t = _taxonomy_fixture()
    ext_bike = IntensionProcess.extend_row(t.cs, t.bicycle)
    ext_plane = IntensionProcess.extend_row(t.cs, t.airplane)
    ext_boat = IntensionProcess.extend_row(t.cs, t.boat)

    ov_bp = IntensionProcess.graph_overlap(ext_bike, ext_plane)
    ov_bb = IntensionProcess.graph_overlap(ext_bike, ext_boat)
    assert float(ov_bp["score"].item()) > 0.0
    assert float(ov_bb["score"].item()) == 0.0
    assert {t.vehicle, t.wheel} <= _positive_active_rows(ov_bp["field"])

    union_bb = IntensionProcess.graph_union(ext_bike, ext_boat)
    assert {t.bicycle, t.wheel, t.pedal, t.boat, t.hull} <= _positive_active_rows(union_bb)

    # ValueOps.visualize_relation("overlap", ...) aligns with graph_overlap on fields.
    viz_rel = visualize_relation("overlap", ext_bike[:, 0, 0], ext_plane[:, 0, 0])
    assert float(viz_rel["score"].item()) > 0.0

    # Via Attends._field_step + visualize() so cognition/LTM can read graph overlap back as input.
    rules = "look done enqueue act dequeue apply conceptualize visualize parts wholes cognize extend intend intersection union conjunction disjunction part"
    model = lesson(tmp_path, monkeypatch, rules)
    try:
        nominate(model, ("wheel", "pedal", "wing", "hull"))
        owner = model._concept_owner()
        rows_o0 = [owner.concept_of_basic_percept(i) for i in range(4)]
        c_wheel, c_pedal, c_wing, c_hull = rows_o0
        b_bike = _mint_row(owner, 1, 7301)
        b_plane = _mint_row(owner, 1, 7302)
        b_boat = _mint_row(owner, 1, 7303)
        alloc0 = owner._concept_allocator.layer(0)
        for p, chs in ((b_bike, (c_wheel, c_pedal)), (b_plane, (c_wheel, c_wing)), (b_boat, (c_hull,))):
            for ch in chs:
                weigh(owner, owner.add_concept_edge(p, ch), 1.0)
            only_stated(alloc0, p)

        looks = SimpleNamespace(model=model, _walk_state=SimpleNamespace(owner=owner, quantize_unidentified=False))
        sel = torch.tensor([True])
        cap = attended_capacity()

        def _deposit_concept(row_id):
            stm = C.empty(1, 8, int(owner.nDim), percepts=cap)
            vec = owner.similarity_codebook.lookup_rows([row_id])
            stm, _ = C.deposit(
                stm, vec, torch.tensor([True]),
                row=torch.tensor([row_id]), order=1, activation=1.0, named=True,
            )
            return stm

        # Seed field with extend(bicycle), then intersect with STM(airplane), then visualize() to percepts.
        empty_buf = AttendBuffer(
            torch.tensor([-1]),
            torch.full((1, cap), -1, dtype=torch.long),
            torch.zeros(1, cap),
            None,
        )
        inp = LookInputs.of(None, None, None, torch.zeros(1, int(owner.nVectors), 2), None, None, None, None)
        inp, empty_buf = Attends._field_step(looks, "extend", sel, _deposit_concept(b_bike), inp, empty_buf)
        inp_ov, _ = Attends._field_step(looks, "intersection", sel, _deposit_concept(b_plane), inp, empty_buf)
        _, viz_ov_buf = Attends._field_step(looks, "visualize", sel, None, inp_ov, empty_buf)

        # Intersect extend(bicycle) with disjoint extend(boat) -> empty field and lower/zero visual activity.
        inp_disj, _ = Attends._field_step(looks, "intersection", sel, _deposit_concept(b_boat), inp, empty_buf)
        assert float(inp_ov.current[0, c_wheel, 0].detach()) > 0.0
        assert float(inp_disj.current[0].detach().abs().max()) == 0.0
        assert float(viz_ov_buf.activity.detach().max()) > 0.0

        # Union brings boat back alongside bicycle without popping STM.
        inp_uni, _ = Attends._field_step(looks, "union", sel, _deposit_concept(b_boat), inp, empty_buf)
        assert float(inp_uni.current[0, c_wheel, 0].detach()) > 0.0
        assert float(inp_uni.current[0, c_hull, 0].detach()) > 0.0
    finally:
        model.End()


def test_conjunction_disjunction_on_ideas_in_complete_grammar(tmp_path, monkeypatch):
    grammar = Grammar()
    grammar.load_from_grammar_file("complete.grammar")
    compose_names = {r.method_name for r in grammar.rules_upward}
    generate_names = {r.method_name for r in grammar.rules_downward}
    assert {"conjunction", "disjunction"} <= compose_names
    assert {"conjunction", "disjunction"} <= generate_names
    assert "intersection" not in compose_names and "union" not in compose_names
    assert {"extend", "intend", "intersection", "union"} <= set(LanguageSpace.FIELD_OPERATORS)
    assert {"extend", "intend", "intersection", "union"} <= set(LanguageSpace.TREE_OPERATORS)

    # Full LanguageSpace construction compiles cleanly with conjunction/disjunction + graph field controls.
    model = lesson(
        tmp_path,
        monkeypatch,
        "look done enqueue act dequeue apply conceptualize visualize extend intend intersection union conjunction disjunction",
    )
    try:
        assert "conjunction" in model.languageSpace.rule_names
        assert "disjunction" in model.languageSpace.rule_names
        assert "intersection" in model.languageSpace.rule_names
        assert "union" in model.languageSpace.rule_names
        assert "extend" in model.languageSpace.rule_names
        assert "intend" in model.languageSpace.rule_names
        a = torch.tensor([[0.8, 0.2, 0.0, 0.4]])
        b = torch.tensor([[0.3, 0.6, 0.0, 0.5]])
        torch.testing.assert_close(ConjunctionLayer().compose(a, b), Ops._conjunction_kernel(a, b))
        torch.testing.assert_close(DisjunctionLayer().compose(a, b), Ops._disjunction_kernel(a, b))
    finally:
        model.End()


def test_taxonomic_codes_replicate_graph_mereology_after_placement_trials():
    """Verify MereologicalCodes placement trials impose graph mereology onto taxonomic codes:
    after N trials, ``extend(conjunction(A, B))`` and ``extend(disjunction(A, B))``
    converge toward ``intersection(extend(A), extend(B))`` and ``union(extend(A), extend(B))``.
    """
    import Spaces
    from test_basicmodel import _populate_test_config
    from definition_fixtures import with_definitions

    _populate_test_config(
        inputDim=64, perceptDim=64, conceptDim=128, symbolDim=128,
        wordDim=128, outputDim=128,
        nInput=4, nPercepts=4, nConcepts=16, nSymbols=16,
        nWords=16, nOutput=16,
    )
    cs = Spaces.ConceptualSpace(
        [4, 64], [16, 128], [16, 128],
        order_limit=3,
        derived_similarity_codebook=True,
    )
    object.__setattr__(cs, "_symbolic_order", 3)
    object.__setattr__(cs, "_serial", False)
    cs = with_definitions(cs)
    derived = cs.similarity_codebook.mereology
    assert derived is not None and derived.meaning_pairs > 0

    wheel = _mint_row(cs, 0, 8001)
    pedal = _mint_row(cs, 0, 8002)
    wing = _mint_row(cs, 0, 8003)
    hull = _mint_row(cs, 0, 8004)
    rows0 = [wheel, pedal, wing, hull]

    bicycle = _mint_row(cs, 1, 8101)
    airplane = _mint_row(cs, 1, 8102)
    wheeled = _mint_row(cs, 1, 8103)
    boat = _mint_row(cs, 1, 8104)
    vehicle = _mint_row(cs, 2, 8201)

    alloc0 = cs._concept_allocator.layer(0)
    for parent, members in (
        (bicycle, (wheel, pedal)),
        (airplane, (wheel, wing)),
        (wheeled, (wheel,)),
        (boat, (hull,)),
        (vehicle, (bicycle, airplane)),
    ):
        for child in members:
            weigh(cs, cs.add_concept_edge(parent, child), 1.0)
        only_stated(alloc0, parent)

    o1_rows = [bicycle, airplane, wheeled, boat]
    all_rows = rows0 + o1_rows + [vehicle]
    with torch.no_grad():
        # Pre-placement: give each order-1 concept an orthogonal direction with zero
        # shared coordinates between bicycle and airplane, so taxonomic codes do not
        # yet reflect the graph's shared-part (`wheel`) mereology.
        derived.placement.zero_()
        derived.placement_witnesses.zero_()
        derived.placement_dirty.fill_(True)
        for i, row in enumerate(rows0):
            vec = torch.zeros(derived.meaning_pairs, dtype=derived.placement.dtype)
            vec[i] = 1.0
            derived.placement[row].copy_(vec)
            derived.placement_witnesses[row] = 1
        for i, row in enumerate(o1_rows + [vehicle]):
            vec = torch.zeros(derived.meaning_pairs, dtype=derived.placement.dtype)
            vec[4 + i] = 1.0
            derived.placement[row].copy_(vec)
            derived.placement_witnesses[row] = 1
        cs.similarity_codebook.trust.lengths[all_rows, 0] = 1.0
        derived.begin_forward()

    pre_bp = IntensionProcess.check_mereological_homomorphism(cs, bicycle, airplane, order=1)
    pre_bb = IntensionProcess.check_mereological_homomorphism(cs, bicycle, boat, order=1)
    assert pre_bp["idea_conjunction_support"] == 0.0

    # Run placement trials driven by the graph's own `extend()` activations of each
    # basic part (`wheel`, `pedal`, `wing`, `hull`): when `wheel` extends,
    # `{bicycle, airplane, wheeled}` co-activate and `place_rows` pulls their
    # same-order taxonomic codes together while leaving `boat` orthogonal.
    part_contexts = []
    for part_row in rows0:
        ext_part = IntensionProcess.extend_row(cs, part_row).detach()[:, 0, 0, 0].clamp_min(0.0)
        part_contexts.append(ext_part)

    with torch.no_grad():
        for trial in range(40):
            for idx_p, ctx in enumerate(part_contexts):
                start_o1, end_o1 = cs.order_slice(1)
                active_o1 = [
                    r for r in (ctx[start_o1:end_o1] > 0.05).nonzero().flatten().add(start_o1).tolist()
                    if r in o1_rows
                ]
                if len(active_o1) >= 2:
                    key = f"mereology-trial-{trial}-p{idx_p}".encode()
                    derived.place_rows(active_o1, ctx, key)
        derived.placement_dirty.fill_(True)
        derived.begin_forward()

    post_bp = IntensionProcess.check_mereological_homomorphism(cs, bicycle, airplane, order=1)
    post_bb = IntensionProcess.check_mereological_homomorphism(cs, bicycle, boat, order=1)

    # After trials, taxonomic codes replicate graph intersection/union on both conjunction & disjunction.
    assert post_bp["conjunction_cosine"] > pre_bp["conjunction_cosine"]
    assert post_bp["conjunction_cosine"] >= 0.80
    assert post_bp["disjunction_cosine"] >= 0.85
    assert post_bp["parts_conjunction_cosine"] >= 0.85
    assert post_bp["parts_disjunction_cosine"] >= 0.85
    assert post_bp["conjunction_l1"] < pre_bp["conjunction_l1"]

    # Both paths cleanly distinguish overlapping (bicycle, airplane) from disjoint (bicycle, boat).
    assert post_bp["graph_overlap_score"] > post_bb["graph_overlap_score"] == 0.0
    assert post_bp["idea_conjunction_support"] > post_bb["idea_conjunction_support"] == 0.0


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_fullgraph_compile_extend_intend_intersection_union(dtype):
    t = _taxonomy_fixture()
    dev = t.cs.similarity_codebook.W.device
    IntensionProcess.prepare_compiled(t.cs, device=dev)
    V = int(t.cs.nVectors)
    a = torch.zeros(V, 1, 1, 2, dtype=dtype, device=dev)
    a[t.bicycle, 0, 0, 0] = 1.0
    b = torch.zeros(V, 1, 1, 2, dtype=dtype, device=dev)
    b[t.airplane, 0, 0, 0] = 1.0
    pair = torch.zeros(V, 1, 1, 2, dtype=dtype, device=dev)
    pair[t.wheel, 0, 0, 0] = 1.0
    pair[t.pedal, 0, 0, 0] = 1.0

    def step(f_a, f_b, f_pair):
        ea = IntensionProcess.extend(t.cs, f_a)
        eb = IntensionProcess.extend(t.cs, f_b)
        inter = IntensionProcess.graph_intersection(ea, eb)
        uni = IntensionProcess.graph_union(ea, eb)
        tri = IntensionProcess.intend(t.cs, f_pair)
        return inter, uni, tri

    eager = step(a, b, pair)
    compiled = torch.compile(step, backend="eager", fullgraph=True)
    got = compiled(a, b, pair)
    for exp_t, got_t in zip(eager, got):
        torch.testing.assert_close(got_t, exp_t)
