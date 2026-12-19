"""Item 1.15 Phase 1 tests: decaying STM, reserved CognitiveState seats,
BindSymbolLinks high-order temporary Sigmas, ValueOps, LTM remember(), and 1-time/2-time concepts.
"""

from __future__ import annotations

import torch
import pytest

from CognitiveState import CognitiveState
from Memory import LTM0, WHERE_WIRES
from STMWorkspace import DecayingSTM
from TemporaryPools import BindSymbolLinks
from ValueOps import remember_clause, visualize_ask, visualize_part, visualize_relation


def _make_where(val: float, wires: int = 12) -> torch.Tensor:
    out = torch.zeros(wires)
    out[0] = val
    return out


def _make_when(tick: int, wires: int = 4) -> torch.Tensor:
    out = torch.zeros(wires)
    out[0] = float(tick)
    return out


def _occ(occ_id: int, intension: torch.Tensor, *, tick: int, where_val: float,
         evidence=(1.0, 0.0), predicate=None) -> dict:
    return {
        "occ_id": occ_id,
        "intension": intension,
        "evidence": torch.tensor(evidence, dtype=torch.float32),
        "where": _make_where(where_val),
        "when": _make_when(tick),
        "tick": tick,
        "predicate": predicate,
    }


def test_check1_enqueue_look_vs_enqueue_dequeue_look():
    """Check 1: both advance 1 tick; dequeue is inverse of enqueue and transfers head symbol back to CognitiveState."""
    B, V_base, K_bind, D = 1, 16, 4, 8
    opened = torch.zeros(B, V_base, 2)
    opened[0, 3, 0] = 1.0  # active symbol in cognition
    cog0 = CognitiveState.from_open(opened, bind_slots=K_bind)
    stm0 = DecayingSTM.empty(B, width=D)

    leaf = torch.ones(B, D) * 0.5
    ev = torch.tensor([[0.85, 0.15]])
    sym3 = torch.tensor([3])
    stm_a, slot_a = DecayingSTM.enqueue(stm0, None, intension=leaf, evidence=ev, symbol=sym3, tick=torch.tensor([1]))
    assert int(slot_a[0]) >= 0

    # Branch A: enqueue -> look (chunk stays in STM and decays by 1/8; base cognition unchanged)
    stm_after_a = DecayingSTM.tick_decay(stm_a)
    assert float(stm_after_a.recency[0, slot_a[0]]) == pytest.approx(0.875)
    assert float(cog0.bind_slice.abs().sum()) == 0.0

    # Branch B: enqueue -> dequeue -> look (head symbol transfers back into darkened CognitiveState, no Pi pool)
    dark_cog = CognitiveState.from_open(torch.zeros(B, V_base, 2), bind_slots=K_bind)
    stm_after_dq, cog_after_dq, desc = DecayingSTM.dequeue_to_cognitive(stm_a, dark_cog)
    assert bool(desc["valid"][0]) and not bool(DecayingSTM.roots_mask(stm_after_dq).any())
    torch.testing.assert_close(cog_after_dq.symbols[0, 3], ev[0])
    assert cog_after_dq.bind_slots == K_bind
    stm_after_b = DecayingSTM.tick_decay(stm_after_dq)
    assert not bool(stm_after_b.valid.any())


def test_check2_look_two_occurrences_enqueue_reverse_order():
    """Check 2: attending o1 then o2 and enqueuing in reverse order preserves each occurrence's .when and .where."""
    B, D = 1, 8
    stm = DecayingSTM.empty(B, width=D)
    # Attend at tick 2 (where=10) and tick 5 (where=25), enqueue reverse order (o2 then o1).
    stm, slot2 = DecayingSTM.enqueue(
        stm, None,
        intension=torch.ones(B, D) * 2.0,
        symbol=torch.tensor([2]),
        where=_make_where(25.0).unsqueeze(0),
        when=_make_when(5).unsqueeze(0),
        tick=torch.tensor([5]),
        occurrence=torch.tensor([202]),
    )
    stm, slot1 = DecayingSTM.enqueue(
        stm, None,
        intension=torch.ones(B, D) * 1.0,
        symbol=torch.tensor([1]),
        where=_make_where(10.0).unsqueeze(0),
        when=_make_when(2).unsqueeze(0),
        tick=torch.tensor([2]),
        occurrence=torch.tensor([101]),
    )
    s1, s2 = int(slot1[0]), int(slot2[0])
    assert int(stm.tick[0, s1]) == 2 and float(stm.where[0, s1, 0]) == 10.0 and float(stm.when[0, s1, 0]) == 2.0
    assert int(stm.tick[0, s2]) == 5 and float(stm.where[0, s2, 0]) == 25.0 and float(stm.when[0, s2, 0]) == 5.0


def test_check3_box_bricks_move_transitive_bind_and_timeline():
    """Check 3: bind(box, it1) + bind(it1, it2) unifies into one flat Sigma symbol with time-ordered retrieval."""
    B, V_base, K_bind, D = 1, 12, 4, 8
    pools = BindSymbolLinks(B, bind_slots=K_bind, width=D)
    box_vec = torch.tensor([1., 0., 0., 0., 0., 0., 0., 0.])
    empty_pred = torch.tensor([0., 1., 0., 0., 0., 0., 0., 0.])
    filled_pred = torch.tensor([0., 0., 1., 0., 0., 0., 0., 0.])
    moved_pred = torch.tensor([0., 0., 0., 1., 0., 0., 0., 0.])

    o_box = _occ(10, box_vec, tick=0, where_val=1.0, predicate=empty_pred)
    o_it1 = _occ(11, box_vec * 0.5, tick=1, where_val=4.0, predicate=filled_pred)
    o_it2 = _occ(12, box_vec * 0.5, tick=2, where_val=9.0, predicate=moved_pred)

    seat1, slot1 = pools.bind(0, o_box, o_it1, base_symbols=V_base)
    seat2, slot2 = pools.bind(0, o_it1, o_it2, base_symbols=V_base)
    assert slot1 == slot2 and seat1 == seat2 == V_base + slot1

    # Sync into CognitiveState reserved tail and verify flat equivalence class.
    cog = CognitiveState.from_open(torch.zeros(B, V_base, 2), bind_slots=K_bind)
    cog = pools.sync_to_cognitive_state(cog)
    assert float(cog.symbols[0, seat1, 0]) == pytest.approx(1.0)

    # All three retain immutable observation ticks & places; retrieval at tick 2 recovers filled while tick 0 preserves empty.
    hist = pools.query_timeline(0, slot1, at_tick=2)
    assert [m["tick"] for m in hist["occurrences"]] == [0, 1, 2]
    assert [float(m["where"][0]) for m in hist["occurrences"]] == [1.0, 4.0, 9.0]
    torch.testing.assert_close(hist["occurrences"][0]["predicate"], empty_pred)
    at_t1 = pools.query_timeline(0, slot1, at_tick=1)
    torch.testing.assert_close(at_t1["latest_predicate"]["predicate"], filled_pred)
    at_t0 = pools.query_timeline(0, slot1, at_tick=0)
    torch.testing.assert_close(at_t0["latest_predicate"]["predicate"], empty_pred)


def test_check4_ambiguous_antecedent_isolated_across_understandings():
    """Check 4: cat vs dog bindings for 'it bit me' stay isolated across two understandings of the sentence."""
    B, V_base, K_bind, D = 1, 10, 4, 6
    pools = BindSymbolLinks(B, bind_slots=K_bind, width=D)
    cat_v = torch.tensor([1., 0., 0., 0., 0., 0.])
    dog_v = torch.tensor([0., 1., 0., 0., 0., 0.])
    it_v = torch.tensor([0.5, 0.5, 0., 0., 0., 0.])

    o_cat = _occ(20, cat_v, tick=0, where_val=2.0)
    o_dog = _occ(21, dog_v, tick=0, where_val=3.0)
    o_it = _occ(22, it_v, tick=1, where_val=7.0)

    base_snap = pools.snapshot()

    # One understanding binds cat -> it
    seat_cat, slot_cat = pools.bind(0, o_cat, o_it, base_symbols=V_base)
    cat_tl = pools.query_timeline(0, slot_cat)
    assert [m["occ_id"] for m in cat_tl["occurrences"]] == [20, 22]

    # Restored, the other understanding binds dog -> it (nothing of the first is left)
    pools.restore(base_snap)
    assert pools.binding_slot_of(0, 20) == -1
    assert pools.binding_slot_of(0, 22) == -1
    seat_dog, slot_dog = pools.bind(0, o_dog, o_it, base_symbols=V_base)
    dog_tl = pools.query_timeline(0, slot_dog)
    assert [m["occ_id"] for m in dog_tl["occurrences"]] == [21, 22]
    assert pools.binding_slot_of(0, 20) == -1
    assert seat_cat == V_base + slot_dog  # same clean pool allocation without leftover bindings


def test_check5_two_boxes_same_look_only_moved_box_binds_motion():
    """Check 5: two boxes observed in one look both fit containment, while move binds only the moved box."""
    B, V_base, K_bind, D = 1, 8, 4, 6
    pools = BindSymbolLinks(B, bind_slots=K_bind, width=D)
    box_proto = torch.tensor([1., 0., 0., 0., 0., 0.])
    moved_pred = torch.tensor([0., 0., 1., 0., 0., 0.])

    box_left = _occ(30, box_proto, tick=0, where_val=1.0)
    box_right = _occ(31, box_proto, tick=0, where_val=5.0)
    move_ref = _occ(32, moved_pred, tick=1, where_val=5.0, predicate=moved_pred)

    # Bind only box_right to the motion occurrence (leaves box_left unbound to motion).
    _, slot_moved = pools.bind(0, box_right, move_ref, base_symbols=V_base)
    assert pools.binding_slot_of(0, 31) == slot_moved
    assert pools.binding_slot_of(0, 32) == slot_moved
    assert pools.binding_slot_of(0, 30) == -1


def test_check6_eight_tick_decay_release_and_look_refresh():
    """Check 6: unattended chunk releases at 8th tick; attending at 4th tick refreshes for 8 ticks more."""
    B, D = 1, 6
    stm0, slot_t = DecayingSTM.enqueue(
        DecayingSTM.empty(B, width=D), None,
        intension=torch.ones(B, D),
        where=_make_where(42.0).unsqueeze(0),
        when=_make_when(3).unsqueeze(0),
        tick=torch.tensor([3]),
        occurrence=torch.tensor([99]),
    )
    slot = int(slot_t[0])

    # Part A: advance 8 ticks unattended -> released at tick 8.
    s = stm0
    for tick_num in range(1, 8):
        s = DecayingSTM.tick_decay(s)
        assert bool(s.valid[0, slot]), f"should still be alive after {tick_num} ticks"
    s = DecayingSTM.tick_decay(s)
    assert not bool(s.valid[0, slot])

    # Part B: advance 4 ticks, then look -> becomes head with recency 1.0, .where/.when unchanged, lasts 8 more ticks.
    s = stm0
    for _ in range(4):
        s = DecayingSTM.tick_decay(s)
    assert float(s.recency[0, slot]) == pytest.approx(0.5)
    s = DecayingSTM.attend_chunk(s, None, slot_t)
    assert int(DecayingSTM.head(s)[0]) == slot
    assert float(s.recency[0, slot]) == pytest.approx(1.0)
    assert float(s.where[0, slot, 0]) == 42.0 and int(s.tick[0, slot]) == 3

    for _ in range(7):
        s = DecayingSTM.tick_decay(s)
        assert bool(s.valid[0, slot])
    s = DecayingSTM.tick_decay(s)
    assert not bool(s.valid[0, slot])


def test_check7_nine_ticks_holds_eight_releases_first_single_parent():
    """Check 7: enqueue on each of 9 ticks holds 8, releases the oldest, and never gives any node 2 parents."""
    B, D = 1, 6
    stm = DecayingSTM.empty(B, max_chunks=8, width=D)
    enqueued_slots = []
    for tick in range(9):
        stm = DecayingSTM.tick_decay(stm)
        stm, sl = DecayingSTM.enqueue(
            stm, None,
            intension=torch.full((B, D), float(tick + 1)),
            symbol=torch.tensor([tick + 10]),
            tick=torch.tensor([tick]),
            occurrence=torch.tensor([tick + 100]),
            max_chunks=8,
        )
        enqueued_slots.append(int(sl[0]))
        # Single-parent invariant: every held node has at most 1 parent entry pointing to it across children.
        valid_mask = stm.valid[0]
        children = stm.children[0][valid_mask].reshape(-1)
        children = children[children >= 0].tolist()
        assert len(children) == len(set(children)), "No node may have two parents"
        assert int(DecayingSTM.roots_mask(stm).sum()) <= 8

    assert int(DecayingSTM.roots_mask(stm).sum()) == 8
    held_ticks = set(stm.tick[0][DecayingSTM.roots_mask(stm)[0]].tolist())
    assert held_ticks == set(range(1, 9))  # tick 0 was released


def test_check8_cat_jumped_rooted_tree_grounded_at_order0():
    """Check 8: 'The cat jumped' root holds result beside application with grounded order-0 leaves."""
    B, D = 1, 6
    stm = DecayingSTM.empty(B, width=D)
    cat_v = torch.tensor([[1., 0., 0., 0., 0., 0.]])
    the_v = torch.tensor([[0., 1., 0., 0., 0., 0.]])
    jumped_v = torch.tensor([[0., 0., 1., 0., 0., 0.]])

    stm, cat_slot = DecayingSTM.enqueue(
        stm, None, intension=cat_v, symbol=torch.tensor([1]), order=torch.tensor([0]),
        where=_make_where(2.0).unsqueeze(0), when=_make_when(1).unsqueeze(0),
        tick=torch.tensor([1]), occurrence=torch.tensor([1]),
    )
    the_cat_res = cat_v + 0.5 * the_v
    stm, np_root = DecayingSTM.apply_operator(
        stm, None,
        op_intension=the_v, op_symbol=torch.tensor([2]), op_order=torch.tensor([1]),
        op_where=_make_where(1.0).unsqueeze(0), op_when=_make_when(0).unsqueeze(0),
        op_tick=torch.tensor([0]), op_occurrence=torch.tensor([2]),
        result_intension=the_cat_res, result_order=torch.tensor([0]),
    )
    sent_res = the_cat_res + jumped_v
    stm, s_root = DecayingSTM.apply_operator(
        stm, None,
        op_intension=jumped_v, op_symbol=torch.tensor([3]), op_order=torch.tensor([1]),
        op_where=_make_where(3.0).unsqueeze(0), op_when=_make_when(2).unsqueeze(0),
        op_tick=torch.tensor([2]), op_occurrence=torch.tensor([3]),
        result_intension=sent_res, result_order=torch.tensor([1]),
        operand_root=np_root,
    )
    assert int(DecayingSTM.head(stm)[0]) == int(s_root[0])
    assert int(DecayingSTM.roots_mask(stm).sum()) == 1
    torch.testing.assert_close(stm.intension[0, s_root[0]], sent_res[0])
    # Children of s_root are jumped_leaf (slot) and np_root; cat_slot is grounded order-0 leaf with .where=2, tick=1.
    l_child, r_child = stm.children[0, s_root[0]].tolist()
    assert r_child == int(np_root[0]) and l_child >= 0
    assert int(stm.parent[0, r_child]) == int(s_root[0])
    assert int(stm.tick[0, cat_slot[0]]) == 1 and float(stm.where[0, cat_slot[0], 0]) == 2.0


def test_check9_decrement_one_holds_one_chunk_disallows_cross_tick_join():
    """Check 9: decay_step=1.0 leaves at most one chunk held and disallows binary joins across ticks."""
    B, D = 1, 6
    stm = DecayingSTM.empty(B, width=D)
    stm, slot_a = DecayingSTM.enqueue(stm, None, intension=torch.ones(B, D), tick=torch.tensor([0]))
    # Tick with decay_step=1.0 releases prior chunk before new chunk enters -> 1 chunk held.
    stm = DecayingSTM.tick_decay(stm, decay_step=1.0)
    assert int(DecayingSTM.roots_mask(stm).sum()) == 0
    stm, slot_b = DecayingSTM.enqueue(stm, None, intension=torch.ones(B, D) * 2.0, tick=torch.tensor([1]))
    assert int(DecayingSTM.roots_mask(stm).sum()) == 1
    # Binary cross-chunk join is refused when decay_step >= 1.0.
    stm2, joined = DecayingSTM.apply_operator(
        stm, None,
        op_intension=torch.zeros(B, D),
        result_intension=torch.zeros(B, D),
        operand_root=slot_b,
        second_root=slot_a,
        decay_step=1.0,
    )
    assert int(joined[0]) == -1 and int(DecayingSTM.roots_mask(stm2).sum()) == 1


def test_value_ops_part_and_ask_and_remember_clause():
    """Verify visualization-valued part/ask, remember_clause reconstruction loss, and compiled DecayingSTM."""
    # 1. visualize_part matches Equation 2.1 (1 where in b, 0 where only in a)
    a = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    b = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
    res_part = visualize_part(a, b)
    torch.testing.assert_close(res_part["visual"], torch.tensor([[0.0, 1.0, 1.0, 0.0]]))
    torch.testing.assert_close(res_part["absent"], torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert float(res_part["proportion"][0]) == pytest.approx(2.0 / 3.0, abs=1e-5)

    # 2. visualize_ask over two-lane field
    field = torch.tensor([[[0.8, 0.1], [0.2, 0.6], [0.0, 0.0]]])
    q = torch.tensor([[1.0, 0.0, 0.0]])
    asked = visualize_ask(field, q)
    assert float(asked["truth_for"][0]) == pytest.approx(0.8)
    assert float(asked["net"][0]) == pytest.approx(0.7)

    # 3. remember_clause charges the cover of the field with a reconstruction
    # gradient, and the clause is written to LTM0 as its tree
    D = 8
    ltm = LTM0(D + WHERE_WIRES + 4, capacity=16, percept_width=WHERE_WIRES + 4, content_width=D)
    idea = torch.randn(1, D, requires_grad=True)
    target_field = torch.rand(1, D, 2)
    out = remember_clause(torch.zeros(1, D, 2), idea, target_field)
    out["loss"].sum().backward()
    assert idea.grad is not None and torch.isfinite(idea.grad).all() and float(idea.grad.norm()) > 0
    clause = dict(held=torch.ones(1, dtype=torch.bool), root=0, nodes=idea.detach(),
                  children=torch.full((1, 2), -1), orders=torch.zeros(1, dtype=torch.long), truth=torch.zeros(1, 2))
    written = ltm.write_wff([clause], trust=0.75)
    assert set(written) == {"roots"} and len(written["roots"]) == 1 and len(ltm) == 1
    assert float(ltm.trust[written["roots"][0]]) == pytest.approx(0.75)

    # 4. DecayingSTM core operations trace with fullgraph=True
    def step_fn(state, vec):
        state = DecayingSTM.tick_decay(state)
        state, _ = DecayingSTM.enqueue(state, None, intension=vec)
        state, _ = DecayingSTM.dequeue_head(state)
        return state.valid, state.recency

    compiled = torch.compile(step_fn, backend="eager", fullgraph=True)
    stm_init = DecayingSTM.empty(2, width=4)
    v = torch.ones(2, 4)
    val_out, rec_out = compiled(stm_init, v)
    assert not bool(val_out.any()) and float(rec_out.sum()) == 0.0


def test_concept_temporal_arity_identifies_one_time_nouns_and_two_time_verbs():
    """Verify ConceptualSpace.concept_temporal_arity distinguishes present-only nouns vs delayed verbs."""
    import Spaces
    from definition_fixtures import with_definitions
    from symbol_fixtures import wire_percepts
    from test_basicmodel import _populate_test_config
    from test_cs_sparse_weights import _mint_row
    from util import TheXMLConfig

    nP, nS, dim = 4, 64, 16
    _populate_test_config(
        inputDim=dim, perceptDim=dim, conceptDim=dim, symbolDim=dim,
        wordDim=dim, outputDim=dim,
        nInput=nP, nPercepts=nP, nConcepts=nS, nSymbols=nS,
        nWords=nS, nOutput=nS, nWhere=0, nWhen=0,
    )
    TheXMLConfig.data["architecture"]["training"]["batchSize"] = 1
    TheXMLConfig.data["architecture"]["perceptDelay"] = True
    cs = with_definitions(
        Spaces.ConceptualSpace([nP, dim], [nS, dim], [nS, dim], order_limit=2)
    )
    object.__setattr__(cs, "_symbolic_order", 2)
    object.__setattr__(cs, "_serial", False)

    noun_row = _mint_row(cs, 0, 9101)
    verb_row = _mint_row(cs, 0, 9102)
    higher_noun = _mint_row(cs, 1, 9103)
    higher_verb = _mint_row(cs, 1, 9104)

    cs.install_order_zero()
    bp_cap = int(cs.basic_percepts.capacity)
    # Noun reads only present basic percept column 0; verb also reads delayed column bp_cap + 0.
    wire_percepts(cs, noun_row, 0)
    wire_percepts(cs, verb_row, 0)
    wire_percepts(cs, verb_row, bp_cap)

    alloc = cs._concept_allocator
    ly = alloc.layer(0)
    # higher_noun reads noun_row's pass-through; higher_verb reads verb_row's pass-through (transitively 2-time)
    ly.state(higher_noun, ly.column_of_row(noun_row))
    ly.state(higher_verb, ly.column_of_row(verb_row))

    arity = cs.concept_temporal_arity()
    assert int(arity[noun_row]) == 1
    assert int(arity[verb_row]) == 2
    assert int(arity[higher_noun]) == 1
    assert int(arity[higher_verb]) == 2
    assert bool(cs.is_noun_concept_mask()[noun_row]) and not bool(cs.is_verb_concept_mask()[noun_row])
    assert bool(cs.is_verb_concept_mask()[verb_row]) and bool(cs.is_verb_concept_mask()[higher_verb])

    # ``noun`` and ``verb`` isolate the one strongest active concept of the kind.
    from types import SimpleNamespace
    from SentenceAttends import Attends, LookInputs
    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=cs))
    selected = torch.tensor([True, False])
    field = torch.zeros(2, cs.nVectors, 2)
    for row, strength in ((noun_row, .6), (higher_noun, .8), (verb_row, .9), (higher_verb, .5)):
        field[:, row, 0] = strength
    field[:, noun_row, 1] = .2
    inputs = LookInputs.of(None, None, None, field, None, None, None, None)
    for name, kept in (('noun', higher_noun), ('verb', verb_row)):
        result, _ = Attends._field_step(looks, name, selected, None, inputs, None)
        lit = result.current[0, :, 0].nonzero().flatten().tolist()
        assert lit == [kept]
        torch.testing.assert_close(result.current[0, kept], field[0, kept])
        assert not result.current[0, :, 1].count_nonzero()
        torch.testing.assert_close(result.current[1], field[1])
    # Nothing of the kind active: the field goes dark, and no seat is invented.
    only_verbs = torch.zeros(2, cs.nVectors, 2)
    only_verbs[:, verb_row, 0] = .9
    dark, _ = Attends._field_step(looks, 'noun', selected, None,
                                  LookInputs.of(None, None, None, only_verbs, None, None, None, None), None)
    assert not dark.current[0].count_nonzero()


@pytest.mark.parametrize("sigma_pi", (False, True), ids=("linear", "sigma_pi"))
def test_live_basic_model_loop_dequeue_compile_decay_and_bind_tail(tmp_path, monkeypatch, sigma_pi):
    """End-to-end live-loop check on BasicModel: look 1/8 recency decay,
    dequeue() returning STM concept directly back to CognitiveState (after nothing() darkens),
    and bind() -> BindSymbolLinks refcount/scheduled-delete + CognitiveState.bind_slice -> AttentionNetwork."""
    from Language import LanguageSpace
    from SentenceAttends import Attends
    from reading_fixtures import push_action, pushing, use_eager_reading
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_item17_places import nominate
    from test_item18_expect import read

    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=1,
        concept_rows=64,
        dimension=16,
        ltm_capacity=64,
        language_overrides={"rulesAvailable": "look done enqueue dequeue apply cognize nothing everything"},
        architecture_overrides={"stmSentenceReset": True, "sigmaPiPredictors": sigma_pi},
    )
    try:
        nominate(model, ("alpha", "beta"))
        owner = model._concept_owner()
        assert hasattr(owner.mtm, "bind_links")
        assert not hasattr(owner.mtm, "pools") and not hasattr(owner.mtm, "objects")

        chooser = model._stm_reducer()
        choose_look = chooser.choose_look
        names = LanguageSpace.TREE_OPERATORS
        deq_idx = names.index("dequeue")
        nothing_idx = names.index("nothing")
        cog_idx = names.index("cognize")
        script = ["enqueue", "nothing", "dequeue", "cognize"]
        pushed_once = False
        seen_recency = []

        orig_choose = Attends._choose_round

        def spy_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                      pool_carry=None, rem_carry=None, cur_live=None, **options):
            if held_stack is not None and int(held_stack[0].shape[0]) > 0:
                from Memory import STMChunks
                if len(held_stack) > STMChunks.RECENCY:
                    seen_recency.append(float(held_stack[STMChunks.RECENCY][0].max().item()))
            return orig_choose(
                self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                pool_carry=pool_carry, rem_carry=rem_carry, cur_live=cur_live, **options,
            )

        def scripted(key, can_look, **options):
            nonlocal pushed_once
            push = pushing(chooser, options, can_look)
            push_col = int(push_action(chooser, options))
            tree_open = options["tree_open"]
            if bool(push.any()) and not pushed_once:
                pushed_once = True
                action = can_look.long().new_full(can_look.shape, push_col)
            elif pushed_once and "nothing" in script:
                script.remove("nothing")
                action = can_look.long().new_full(can_look.shape, push_col + 1 + nothing_idx)
            elif pushed_once and "dequeue" in script and bool(tree_open[0, deq_idx]):
                script.remove("dequeue")
                action = can_look.long().new_full(can_look.shape, push_col + 1 + deq_idx)
            elif pushed_once and "cognize" in script:
                script.remove("cognize")
                action = can_look.long().new_full(can_look.shape, push_col + 1 + cog_idx)
            elif not script:
                action = torch.ones_like(can_look, dtype=torch.long)
            elif bool(can_look.any()):
                action = torch.zeros_like(can_look, dtype=torch.long)
            else:
                action = torch.ones_like(can_look, dtype=torch.long)
            options["replay_action"] = action
            return choose_look(key, can_look, **options)

        monkeypatch.setattr(Attends, "_choose_round", spy_round)
        monkeypatch.setattr(chooser, "choose_look", scripted)

        with torch.no_grad():
            read(model, "alpha beta")

        assert len(seen_recency) >= 1
        cog = model.conceptualSpace.stm.proprioception.cognitive_state
        # dequeue() restored STM's symbol activation directly into base CognitiveState after nothing() darkened it.
        assert float(cog.symbols[0, :cog.effective_base].abs().sum()) > 0.0

        # bind() surfaces directly in CognitiveState.bind_slice, shifts AttentionNetwork, and releases/sweeps via BindSymbolLinks.
        seat, slot = owner.mtm.bind_links.bind(
            0,
            {"occ_id": 10, "intension": torch.ones(int(owner.concept_dim)), "tick": 1},
            {"occ_id": 11, "intension": torch.ones(int(owner.concept_dim)), "tick": 2},
            base_symbols=int(owner.nVectors),
        )
        assert seat >= int(owner.nVectors)
        tail = owner.mtm.bind_links.tail_activations(1, device=cog.symbols.device, dtype=cog.symbols.dtype)
        with torch.no_grad():
            if not model.attention_network.use_sigma_pi:
                # Open the linear network's zero-start tail projection. The
                # Sigma/Pi encoder reads the tail beside its other inputs,
                # live from the start.
                model.attention_network.tail_proj.weight.fill_(0.2)
            h_before = model.attention_network.units(model.attention_network.encoding(cog))
            cog_bound = owner.mtm.bind_links.sync_to_cognitive_state(cog)
            assert float(cog_bound.bind_slice.abs().sum()) > 0.0
            h_after = model.attention_network.units(model.attention_network.encoding(cog_bound))
            assert not torch.allclose(h_before, h_after)
            assert owner.mtm.bind_links.release_ref(0, slot) == 0
            assert bool(owner.mtm.bind_links.sigma_scheduled_delete[0, slot])
            owner.mtm.bind_links.sweep_deleted(0)
            assert not bool(owner.mtm.bind_links.sigma_active[0, slot])
            _ = tail
    finally:
        model.End()


def test_unified_temporary_concepts_allocate_for_novel_apply_dequeue_without_quantizing():
    """Novel STM ideas allocate temporary concepts at order + pass-through symbols in CognitiveState."""
    from TemporaryPools import TemporaryConceptLinks

    B, V_base, K_bind, D = 1, 16, 4, 8
    links = TemporaryConceptLinks(B, bind_slots=K_bind, width=D)
    unquantized = torch.tensor([0.3, -0.7, 0.25, 0.9, -0.1, 0.4, 0.0, 0.6])
    ev = torch.tensor([[0.75, 0.10]])

    # Direct temporary concept allocation at order=2 shares the BindSymbolLinks table & refcounting.
    seat, slot = links.allocate_concept(0, intension=unquantized, order=2, evidence=ev[0], base_symbols=V_base)
    assert seat == V_base + slot and int(links.sigma_kind[0, slot]) == TemporaryConceptLinks.KIND_IDEA
    assert int(links.sigma_order[0, slot]) == 2
    rec = links.concept_at(0, slot)
    assert rec is not None and rec["order"] == 2
    torch.testing.assert_close(rec["intension"], unquantized)
    assert links.release_ref(0, slot) == 0 and links.sweep_deleted(0) == 1
    assert links.concept_at(0, slot) is None

    # DecayingSTM.dequeue_to_cognitive on a novel (symbol=-1, order=2) head lights ONLY the pass-through symbol.
    stm0 = DecayingSTM.empty(B, width=D)
    stm1, _ = DecayingSTM.enqueue(stm0, None, intension=unquantized.unsqueeze(0), evidence=ev,
                                  symbol=torch.tensor([-1]), order=torch.tensor([2]), tick=torch.tensor([5]))
    dark_cog = CognitiveState.from_open(torch.zeros(B, V_base, 2), bind_slots=K_bind)
    stm2, cog_after, desc = DecayingSTM.dequeue_to_cognitive(stm1, dark_cog, bind_links=links)
    assert bool(desc["valid"][0]) and not bool(DecayingSTM.roots_mask(stm2).any())
    assert float(cog_after.symbols[0, :cog_after.effective_base].abs().sum()) == 0.0
    torch.testing.assert_close(cog_after.bind_slice[0, 0], ev[0])
    rec2 = links.concept_at(0, 0)
    assert rec2 is not None and rec2["order"] == 2 and rec2["kind"] == TemporaryConceptLinks.KIND_IDEA
    torch.testing.assert_close(rec2["intension"], unquantized)


@pytest.mark.usefixtures('serial_loop')  # the pump's field holds what it reads
def test_live_loop_novel_apply_lights_pass_through_symbol_without_base_quantization(tmp_path, monkeypatch):
    """On a novel composed STM idea (root_row=-1), nothing() -> apply() activates ONLY its temporary
    concept + pass-through symbol in CognitiveState.bind_slice (no forced base-concept quantization)."""
    from Language import LanguageSpace
    from Memory import STMChunks
    from SentenceAttends import Attends
    from TemporaryPools import BindSymbolLinks
    from reading_fixtures import use_eager_reading
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_item17_places import nominate
    from test_item18_expect import read

    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=1,
        concept_rows=64,
        dimension=16,
        ltm_capacity=64,
        language_overrides={"rulesAvailable": "look done apply nothing"},
        architecture_overrides={"stmSentenceReset": True},
    )
    try:
        nominate(model, ("alpha",))
        owner = model._concept_owner()
        chooser = model._stm_reducer()
        choose_look = chooser.choose_look
        names = LanguageSpace.TREE_OPERATORS
        nothing_idx = names.index("nothing")
        apply_idx = names.index("apply")
        novel_vec = torch.linspace(-0.5, 0.5, int(owner.concept_dim)).unsqueeze(0)
        novel_truth = torch.tensor([[0.8, 0.2]])
        orig_body = Attends._run_compose_loop_body
        script = ["nothing", "apply"]

        def wrapped_body(self):
            orig_open = self.compose_state[0]

            def seeded_open():
                grammar, report = orig_open()
                stm_t = grammar[2][0]
                if stm_t is not None:
                    gate = torch.ones((stm_t[0].shape[0],), dtype=torch.bool, device=stm_t[0].device)
                    vec = novel_vec.expand(stm_t[0].shape[0], -1).to(device=stm_t[0].device, dtype=stm_t[STMChunks.BUFFER].dtype)
                    tr = novel_truth.expand(stm_t[0].shape[0], -1).to(device=stm_t[0].device, dtype=stm_t[STMChunks.TRUTH].dtype)
                    stm_t, _ = STMChunks.deposit(stm_t, vec, gate, named=False, truth=tr)
                    grammar = (*grammar[:2], (stm_t, *grammar[2][1:]), *grammar[3:])
                return grammar, report

            self.compose_state = (seeded_open, *self.compose_state[1:])
            return orig_body(self)

        def scripted(key, can_look, **options):
            from reading_fixtures import push_action
            push_col = int(push_action(chooser, options))
            if "nothing" in script:
                script.remove("nothing")
                action = can_look.long().new_full(can_look.shape, push_col + 1 + nothing_idx)
            elif "apply" in script:
                script.remove("apply")
                action = can_look.long().new_full(can_look.shape, push_col + 1 + apply_idx)
            elif not script:
                action = torch.ones_like(can_look, dtype=torch.long)
            elif bool(can_look.any()):
                action = torch.zeros_like(can_look, dtype=torch.long)
            else:
                action = torch.ones_like(can_look, dtype=torch.long)
            options["replay_action"] = action
            return choose_look(key, can_look, **options)

        monkeypatch.setattr(Attends, "_run_compose_loop_body", wrapped_body)
        monkeypatch.setattr(chooser, "choose_look", scripted)

        with torch.no_grad():
            read(model, "alpha")

        cog = model.conceptualSpace.stm.proprioception.cognitive_state
        # Base concepts remain darkened (no soft quantization); only the pass-through symbol is lit.
        assert float(cog.symbols[0, :cog.effective_base].abs().sum()) == 0.0
        assert float(cog.bind_slice[0, 0, 0]) == pytest.approx(0.8, abs=1e-4)
        assert float(cog.bind_slice[0, 0, 1]) == pytest.approx(0.2, abs=1e-4)
        rec = owner.mtm.bind_links.concept_at(0, 0)
        # An unseated expression has no native order. Its temporary
        # sentence symbol occupies the highest constructed order.
        assert rec is not None and rec["kind"] == BindSymbolLinks.KIND_IDEA
        assert rec["order"] == len(owner._order_caps()) - 1
        torch.testing.assert_close(rec["intension"].cpu(), novel_vec[0].to(rec["intension"].dtype).cpu(), atol=1e-4, rtol=1e-4)
    finally:
        model.End()
