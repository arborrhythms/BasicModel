"""Verification suite for IntensionProcess (apply/process and unapply/unprocess)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

import IntensionProcess as IP
from Memory import STMChunks as C
from SentenceField import answer_charge
from SentenceAttends import LookInputs, Attends
from symbol_fixtures import only_stated, readable, weigh
from test_cs_sparse_weights import _cs, _mint_row
from test_item14_silence_cost import admit, spoken
from test_item17_places import model_for
from test_open_attend import _order_zero


def _set_not_scale(owner, not_scale=0.0):
    store = owner._concept_allocator.layer(0)
    store.negation.scale = float(not_scale)
    if getattr(owner, "order_zero", None) is not None:
        owner.order_zero.negation.scale = float(not_scale)
    for sigma in store.orders:
        sigma.negation.scale = float(not_scale)


def _make_cs(*, nS=64, order=3, not_scale=0.0):
    owner = _cs(nS=nS, order=order)
    _set_not_scale(owner, not_scale)
    return owner


def _build_two_order_world(*, not_scale=0.0, weight=1.0):
    """Four upper concepts, each a noun and a verb read at ``weight``."""
    owner = _make_cs(nS=64, order=2, not_scale=not_scale)
    store = owner._concept_allocator.layer(0)
    basic = [_mint_row(owner, 0, 9001 + i) for i in range(4)]
    upper = [_mint_row(owner, 1, 9101 + i) for i in range(4)]
    readable(owner, *basic)
    _order_zero(owner, *((row, i, 1.0) for i, row in enumerate(basic)))
    _set_not_scale(owner, not_scale)
    idx = 0
    for noun in range(2):
        for verb in (2, 3):
            row = upper[idx]
            idx += 1
            weigh(owner, owner.add_concept_edge(row, basic[noun]), weight)
            weigh(owner, owner.link_delayed_concept(row, basic[verb]), weight)
    only_stated(store, *upper)
    owner.prepare_delay(1, torch.device("cpu"))
    return owner, store, basic, upper


def test_two_pass_conjunctive_sigma4_recovers_noun_and_verb():
    owner, _, basic, upper = _build_two_order_world(not_scale=0.0)
    percepts = list(range(4))

    events = {}
    traces = {}
    order1_start = owner.order_slice(1)[0]
    with torch.no_grad():
        for noun in range(2):
            for verb in (2, 3):
                n_vec = torch.zeros(owner.nVectors, 1, 1, 2)
                v_vec = torch.zeros(owner.nVectors, 1, 1, 2)
                n_vec[basic[noun], 0, 0, 0] = 0.8
                v_vec[basic[verb], 0, 0, 0] = 0.8
                composed, _ = IP.compose_curried(owner, (n_vec, v_vec))
                assert composed[upper[noun * 2 + (verb - 2)], 0, 0, 0] > 0.2
                # Isolate the order-1 composed event representation (no order-0 hint).
                event = torch.zeros_like(composed)
                event[order1_start:] = composed[order1_start:]
                events[(noun, verb)] = event
                steps = IP.decompose_curried(owner, event, steps=2, percept_rows=percepts)
                assert len(steps) == 2
                (_, _, p1, trace1), (_, _, p2, _) = steps
                assert int(p1[:, 0, 0].argmax()) == noun
                assert int(p2[:, 0, 0].argmax()) == verb
                assert float(p2[verb, 0, 0]) > 0.0
                traces[(noun, verb)] = trace1

        # Control: cleared trace produces no verb signal; exchanged trace swaps the verb.
        for noun in range(2):
            for verb in (2, 3):
                other = (noun, 5 - verb)
                _, cleared_p = IP.unapply(owner, torch.zeros_like(events[(noun, verb)]), percept_rows=percepts)
                assert float(cleared_p.max()) == 0.0
                ex_concepts, _ = IP.unprocess(owner, traces[other], charted=True, present_only=True)
                _, ex_p = IP.unapply(owner, ex_concepts, percept_rows=percepts)
                assert int(ex_p[2:, 0, 0].argmax()) + 2 == other[1]


def test_two_pass_held_ldu_recovers_noun_and_verb_without_patching():
    owner = _make_cs(nS=64, order=2, not_scale=1.0)
    store = owner._concept_allocator.layer(0)
    basic = [_mint_row(owner, 0, 9001 + i) for i in range(4)]
    upper = [_mint_row(owner, 1, 9101 + i) for i in range(4)]
    readable(owner, *basic)
    _order_zero(owner, *((row, i, 1.0) for i, row in enumerate(basic)))
    for i, row in enumerate(upper):
        add = owner.add_concept_edge if i < 2 else owner.link_delayed_concept
        weigh(owner, add(row, basic[i]), 1.0)
    only_stated(store, *upper)
    _set_not_scale(owner, 1.0)
    owner.prepare_delay(1, torch.device("cpu"))
    percepts = list(range(4))

    traces = {}
    order1_start = owner.order_slice(1)[0]
    with torch.no_grad():
        for noun in range(2):
            for verb in (2, 3):
                n_vec = torch.zeros(owner.nVectors, 1, 1, 2)
                v_vec = torch.zeros(owner.nVectors, 1, 1, 2)
                n_vec[basic[noun], 0, 0, 0] = 0.8
                v_vec[basic[verb], 0, 0, 0] = 0.8
                composed, _ = IP.compose_curried(owner, (n_vec, v_vec))
                event = torch.zeros_like(composed)
                event[order1_start + noun] = composed[order1_start + noun]
                event[order1_start + verb] = composed[order1_start + verb]
                steps = IP.decompose_curried(owner, event, steps=2, percept_rows=percepts)
                (_, _, p1, trace1), (_, _, p2, _) = steps
                assert int(p1[:2, 0, 0].argmax()) == noun
                assert int(p2[2:, 0, 0].argmax()) + 2 == verb
                traces[(noun, verb)] = trace1

        for noun in range(2):
            for verb in (2, 3):
                other = (noun, 5 - verb)
                _, cleared_p = IP.unapply(owner, torch.zeros_like(traces[(noun, verb)]), percept_rows=percepts)
                assert float(cleared_p.max()) == 0.0
                ex_concepts, _ = IP.unprocess(owner, traces[other], charted=True, present_only=True)
                _, ex_p = IP.unapply(owner, ex_concepts, percept_rows=percepts)
                assert int(ex_p[2:, 0, 0].argmax()) + 2 == other[1]


def test_three_level_curried_composition_and_role_exchange():
    owner = _make_cs(nS=64, order=3, not_scale=0.0)
    store = owner._concept_allocator.layer(0)
    # basic: 0=alec, 1=bea, 2=helps, 3=avoids
    basic = [_mint_row(owner, 0, 9001 + i) for i in range(4)]
    readable(owner, *basic)
    _order_zero(owner, *((row, i, 1.0) for i, row in enumerate(basic)))
    _set_not_scale(owner, 0.0)

    # Order-1 seats: subject pass-throughs (0..1) and VPs helps_bea(2), helps_alec(3)
    subj1 = [_mint_row(owner, 1, 9101 + i) for i in range(2)]
    vp_helps_bea = _mint_row(owner, 1, 9103)
    vp_helps_alec = _mint_row(owner, 1, 9104)
    for s in range(2):
        weigh(owner, owner.add_concept_edge(subj1[s], basic[s]), 1.0)
    weigh(owner, owner.add_concept_edge(vp_helps_bea, basic[1]), 1.0)
    weigh(owner, owner.link_delayed_concept(vp_helps_bea, basic[2]), 1.0)
    weigh(owner, owner.add_concept_edge(vp_helps_alec, basic[0]), 1.0)
    weigh(owner, owner.link_delayed_concept(vp_helps_alec, basic[2]), 1.0)

    # Order-2 clauses: alec_helps_bea and bea_helps_alec
    cl_alec_helps_bea = _mint_row(owner, 2, 9201)
    cl_bea_helps_alec = _mint_row(owner, 2, 9202)
    weigh(owner, owner.add_concept_edge(cl_alec_helps_bea, subj1[0]), 1.0)
    weigh(owner, owner.link_delayed_concept(cl_alec_helps_bea, vp_helps_bea), 1.0)
    weigh(owner, owner.add_concept_edge(cl_bea_helps_alec, subj1[1]), 1.0)
    weigh(owner, owner.link_delayed_concept(cl_bea_helps_alec, vp_helps_alec), 1.0)

    only_stated(store, *subj1, vp_helps_bea, vp_helps_alec, cl_alec_helps_bea, cl_bea_helps_alec)
    owner.prepare_delay(1, torch.device("cpu"))

    def one_hot(row):
        t = torch.zeros(owner.nVectors, 1, 1, 2)
        t[row, 0, 0, 0] = 0.85
        return t

    alec, bea, helps = one_hot(basic[0]), one_hot(basic[1]), one_hot(basic[2])
    order2_start = owner.order_slice(2)[0]
    percepts = list(range(4))

    with torch.no_grad():
        c_ab, _ = IP.compose_curried(owner, (alec, bea, helps))
        c_ba, _ = IP.compose_curried(owner, (bea, alec, helps))
        assert c_ab[cl_alec_helps_bea, 0, 0, 0] > c_ab[cl_bea_helps_alec, 0, 0, 0]
        assert c_ba[cl_bea_helps_alec, 0, 0, 0] > c_ba[cl_alec_helps_bea, 0, 0, 0]

        ev_ab = torch.zeros_like(c_ab)
        ev_ab[order2_start:] = c_ab[order2_start:]
        ev_ba = torch.zeros_like(c_ba)
        ev_ba[order2_start:] = c_ba[order2_start:]

        dec_ab = IP.decompose_curried(owner, ev_ab, steps=3, percept_rows=percepts)
        dec_ba = IP.decompose_curried(owner, ev_ba, steps=3, percept_rows=percepts)
        assert [int(step[2][:, 0, 0].argmax()) for step in dec_ab] == [0, 1, 2]
        assert [int(step[2][:, 0, 0].argmax()) for step in dec_ba] == [1, 0, 2]


def test_apply_additive_accumulation_is_order_independent():
    a = torch.zeros(8, 2, 1, 2)
    b = torch.zeros(8, 2, 1, 2)
    a[1, 0, 0] = torch.tensor([0.6, 0.1])
    b[1, 0, 0] = torch.tensor([0.2, 0.5])
    a[2, 1, 0] = torch.tensor([0.3, 0.0])
    b[3, 1, 0] = torch.tensor([0.0, 0.4])

    ab = IP.apply(None, IP.apply(None, None, a), b)
    ba = IP.apply(None, IP.apply(None, None, b), a)
    torch.testing.assert_close(ab, ba)
    torch.testing.assert_close(ab[1, 0, 0], torch.tensor([0.8, 0.6]))


def test_unprocess_and_replay_gradients_train_sigma_and_wording(tmp_path, monkeypatch):
    owner = _make_cs(nS=64, order=2, not_scale=0.0)
    store = owner._concept_allocator.layer(0)
    basic = [_mint_row(owner, 0, 9001 + i) for i in range(4)]
    upper = [_mint_row(owner, 1, 9101 + i) for i in range(2)]
    readable(owner, *basic)
    _order_zero(owner, *((row, i, 1.0) for i, row in enumerate(basic)))
    _set_not_scale(owner, 0.0)
    for i, verb in enumerate((2, 3)):
        weigh(owner, owner.add_concept_edge(upper[i], basic[0]), 0.1)
        weigh(owner, owner.link_delayed_concept(upper[i], basic[verb]), 0.1)
    only_stated(store, *upper)
    # model_for initializes the separate wording model on CPU and changes
    # the allocation default. Keep semantic replay on the Sigma's device.
    sigma1 = store.sigma_of(upper[0])[1]
    owner.prepare_delay(1, sigma1.value.device)

    model = model_for(tmp_path, monkeypatch)
    pstore = model.perceptualSpace.percept_store
    pstore.ensure_atomic_bytes([bytes([b]) for b in set(b"Alec rests.")])
    for form in (b"Alec", b"rests."):
        admit(pstore, form)

    try:
        # A Sigma with four routes reads and trains them in place of ``value``.
        weights = sigma1.four_routes if sigma1.four_routes is not None else sigma1.value
        opt = torch.optim.SGD([weights], lr=0.25)

        n_vec = sigma1.value.new_zeros(owner.nVectors, 1, 1, 2)
        v_vec = sigma1.value.new_zeros(owner.nVectors, 1, 1, 2)
        n_vec[basic[0], 0, 0, 0] = 0.8
        v_vec[basic[2], 0, 0, 0] = 0.8

        target_event = sigma1.value.new_zeros(owner.nVectors, 1, 1, 2)
        target_event[upper[0], 0, 0, 0] = 0.65

        # Continuous wording error from a trainable spoken tensor alongside semantic replay.
        wording_logits = spoken("Alec rests.", grade=0.7).clone().requires_grad_(True)
        w_opt = torch.optim.SGD([wording_logits], lr=0.1)

        losses = []
        for _ in range(4):
            opt.zero_grad()
            w_opt.zero_grad()
            total, semantic, wording, _ = IP.dual_replay_loss(
                owner,
                target_event,
                (n_vec, v_vec),
                model=model,
                spoken_amounts=wording_logits.clamp(0.0, 1.0),
                target_text="Alec rests.",
                wording_weight=0.25,
            )
            steps = IP.decompose_curried(owner, target_event, steps=2, percept_rows=[0, 1, 2, 3])
            inv_loss = -steps[0][2][0, 0, 0]
            loss = total + 0.1 * inv_loss
            loss.backward()
            assert weights.grad is not None and torch.isfinite(weights.grad).all()
            assert float(weights.grad.abs().sum()) > 0.0
            assert wording_logits.grad is not None and torch.isfinite(wording_logits.grad).all()
            assert float(wording_logits.grad.abs().sum()) > 0.0
            assert float(semantic.detach()) > 0.0 and float(wording.detach()) >= 0.0
            opt.step()
            w_opt.step()
            losses.append(float(total.detach()))
        assert losses[-1] < losses[0]
    finally:
        model.End()


def _run_compiled_check(device_name):
    owner, _, basic, upper = _build_two_order_world(not_scale=0.0)
    owner = owner.to(device_name)
    dev = torch.device(device_name)
    IP.prepare_compiled(owner, dev)
    percepts = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.long)
    n_vec = torch.zeros(owner.nVectors, 1, 1, 2, device=dev)
    v_vec = torch.zeros(owner.nVectors, 1, 1, 2, device=dev)
    n_vec[basic[0], 0, 0, 0] = 0.8
    v_vec[basic[2], 0, 0, 0] = 0.8
    order1_start = owner.order_slice(1)[0]

    def fn(noun_in, verb_in):
        composed, _ = IP.compose_curried(owner, (noun_in, verb_in))
        event = torch.cat((torch.zeros_like(composed[:order1_start]), composed[order1_start:]), 0)
        (_, _, p1, _), (_, _, p2, _) = IP.decompose_curried(owner, event, steps=2, percept_rows=percepts)
        return composed, p1, p2

    with torch.no_grad():
        eager_out = fn(n_vec, v_vec)
        torch._dynamo.reset()
        backend = "aot_eager" if device_name == "cpu" else "inductor"
        compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)
        comp_out = compiled_fn(n_vec, v_vec)
        torch._dynamo.reset()
        for e, c in zip(eager_out, comp_out):
            torch.testing.assert_close(c.cpu(), e.cpu(), atol=1e-4, rtol=1e-4)
        assert int(comp_out[1][:, 0, 0].argmax()) == 0
        assert int(comp_out[2][:, 0, 0].argmax()) == 2


def test_intension_process_compiles_fullgraph_cpu():
    _run_compiled_check("cpu")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_intension_process_compiles_fullgraph_mps():
    if os.environ.get("BASICMODEL_DEVICE", "cpu") != "mps":
        pytest.skip("run with BASICMODEL_DEVICE=mps to test MPS inductor fullgraph")
    _run_compiled_check("mps")


def test_think_additive_and_cognize_curried_step_in_field_step():
    owner = _make_cs(nS=64, order=2, not_scale=0.0)
    store = owner._concept_allocator.layer(0)
    rows = [_mint_row(owner, 0, 9001 + i) for i in range(2)]
    combined = _mint_row(owner, 1, 9101)
    readable(owner, *rows)
    weigh(owner, owner.add_concept_edge(combined, rows[0]), 1.0)
    weigh(owner, owner.link_delayed_concept(combined, rows[1]), 1.0)
    only_stated(store, combined)
    owner.prepare_delay(1, torch.device("cpu"))

    looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))
    field = torch.zeros(1, owner.nVectors, 2)
    gate = torch.tensor([True])
    val0 = owner.similarity_codebook.lookup_rows([rows[0]])
    val1 = owner.similarity_codebook.lookup_rows([rows[1]])
    tree0, _ = C.deposit(C.empty(1, 2, val0.shape[-1]), val0, gate, order=0, row=rows[0], named=True,
                         truth=torch.tensor([0.7, 0.1]))
    tree1, _ = C.deposit(C.empty(1, 2, val1.shape[-1]), val1, gate, order=0, row=rows[1], named=True,
                         truth=torch.tensor([0.6, 0.2]))
    opened = LookInputs.of(None, None, None, field, None, None, None, None)

    after0, _ = Attends._field_step(looks, "apply", gate, tree0, opened, None)
    after1, _ = Attends._field_step(looks, "apply", gate, tree1, after0, None)
    torch.testing.assert_close(after1.current[0, rows[0]], torch.tensor([0.7, 0.1]))
    torch.testing.assert_close(after1.current[0, rows[1]], torch.tensor([0.6, 0.2]))

    # Next cognize pump carries delayed rows[1] from entering current while rows[0] arrives now.
    now_in = torch.zeros(1, owner.nVectors, 2)
    now_in[0, rows[0], 0] = 0.8
    # Place entering rows[1] directly in previous via current, then cognize.
    prev_and_now = torch.zeros(1, owner.nVectors, 2)
    prev_and_now[0, rows[1], 0] = 0.8
    prev_and_now[0, rows[0], 0] = 0.8
    pumped, _ = Attends._field_step(looks, "cognize", gate, tree0,
                                  LookInputs.of(None, None, None, prev_and_now, None, None, None, None), None)
    assert float(pumped.current[0, combined, 0].detach()) > 0.2


def test_implies_and_pending_reverse_on_graph():
    from Language import ImpliesLayer, PendingLayer

    owner, _, basic, upper = _build_two_order_world(not_scale=0.0)
    n_vec = torch.zeros(owner.nVectors, 1, 1, 2)
    v_vec = torch.zeros(owner.nVectors, 1, 1, 2)
    n_vec[basic[0], 0, 0, 0] = 0.8
    v_vec[basic[2], 0, 0, 0] = 0.8
    order1_start = owner.order_slice(1)[0]
    with torch.no_grad():
        composed, _ = IP.compose_curried(owner, (n_vec, v_vec))
        event = torch.cat((torch.zeros_like(composed[:order1_start]), composed[order1_start:]), 0)

    left, right = ImpliesLayer().reverse(event, owner=owner)
    # Distinct antecedent vs consequent (subject vs delayed predicate), never (parent, parent).
    assert not torch.allclose(left, right)
    assert int(left[:order1_start, 0, 0, 0].argmax()) == basic[0]
    assert int(right[:order1_start, 0, 0, 0].argmax()) == basic[2]

    pending = PendingLayer()
    assert getattr(pending, "meaning_kernel", None) is None
    cue = torch.rand(2, 6)
    torch.testing.assert_close(pending.forward(cue), cue)
    torch.testing.assert_close(pending.reverse(cue), cue)


def test_reduced_np_preorder_replay_without_stm_address():
    """Reduced NP with no STM operand address (row=-1, named=False) transfers cleanly across nouns with fixed verb."""
    # A presented root lights every noun by its likeness to the code, so a
    # noun and the verb together pass one at unit weights, where the Sigma's
    # sum is held (it is linear below one, d52838df88). At half weights the
    # sum of a noun and a verb stays where the Sigma tells them apart.
    owner, _, basic, upper = _build_two_order_world(not_scale=0.0, weight=0.5)
    n0_code = owner.similarity_codebook.lookup_rows([basic[0]])
    n1_code = owner.similarity_codebook.lookup_rows([basic[1]])
    v_field = torch.zeros(owner.nVectors, 1, 1, 2)
    v_field[basic[2], 0, 0, 0] = 0.9

    stm0 = C.empty(1, 2, n0_code.shape[-1])
    stm0, _ = C.deposit(stm0, n0_code, torch.tensor([True]), order=0, row=-1, named=False)
    stm1 = C.empty(1, 2, n1_code.shape[-1])
    stm1, _ = C.deposit(stm1, n1_code, torch.tensor([True]), order=0, row=-1, named=False)

    f0 = IP.present_stm_root(owner, stm0, torch.zeros(1, owner.nVectors, 2))
    f1 = IP.present_stm_root(owner, stm1, torch.zeros(1, owner.nVectors, 2))
    out0, _ = IP.compose_curried(owner, (f0, v_field))
    out1, _ = IP.compose_curried(owner, (f1, v_field))
    # Distinct upper concepts light up for swapped reduced NPs under the same fixed verb.
    assert int(out0[owner.order_slice(1)[0]:, 0, 0, 0].argmax()) != int(out1[owner.order_slice(1)[0]:, 0, 0, 0].argmax())
    rec0 = IP.decompose_curried(owner, out0, steps=2)
    rec1 = IP.decompose_curried(owner, out1, steps=2)
    assert int(rec0[0][0][:owner.order_slice(1)[0], 0, 0, 0].argmax()) == basic[0]
    assert int(rec1[0][0][:owner.order_slice(1)[0], 0, 0, 0].argmax()) == basic[1]


def test_transitive_syntax_role_bindings_and_stm_ltm_boundary_compose_generate(tmp_path, monkeypatch):
    """Independently composed transitive roles and STM<->LTM compose()/generate() boundary round-trip."""
    from Meaning import ConceptualMeaning
    from Memory import LTM0

    owner, _, basic, upper = _build_two_order_world(not_scale=0.0)
    subj = torch.zeros(owner.nVectors, 1, 1, 2)
    subj[basic[0], 0, 0, 0] = 0.85
    obj = torch.zeros(owner.nVectors, 1, 1, 2)
    obj[basic[1], 0, 0, 0] = 0.85
    verb = torch.zeros(owner.nVectors, 1, 1, 2)
    verb[basic[2], 0, 0, 0] = 0.85

    forward_event, _ = IP.compose_curried(owner, (subj, verb))
    swapped_event, _ = IP.compose_curried(owner, (obj, verb))
    assert not torch.allclose(forward_event[owner.order_slice(1)[0]:], swapped_event[owner.order_slice(1)[0]:])
    left_a, right_a = IP.decompose_pair(owner, forward_event)
    left_b, right_b = IP.decompose_pair(owner, swapped_event)
    assert int(left_a[:owner.order_slice(1)[0], 0, 0, 0].argmax()) == basic[0]
    assert int(left_b[:owner.order_slice(1)[0], 0, 0, 0].argmax()) == basic[1]
    assert int(right_a[:owner.order_slice(1)[0], 0, 0, 0].argmax()) == basic[2]

    model = model_for(tmp_path, monkeypatch)
    try:
        m_owner = model._concept_owner()
        cb = m_owner.similarity_codebook
        D = int(cb.W.shape[-1])
        c0 = m_owner.new_concept(order=0)
        c1 = m_owner.new_concept(order=0)
        r0, r1 = [int(r) for r in m_owner._concept_allocator.layer(0).concept_rows(torch.tensor([c0, c1])).tolist()]
        with torch.no_grad():
            c_left = cb.W[r0].detach().clone()
            c_right = cb.W[r1].detach().clone()
        stm = C.empty(1, 3, D)
        gate = torch.tensor([True])
        stm, _ = C.deposit(stm, c_left[None], gate, order=0, row=r0, activation=torch.tensor([0.9]), named=True)
        stm, _ = C.deposit(stm, c_right[None], gate, order=0, row=r1, activation=torch.tensor([0.8]), named=True)
        composed = model.compose_stm_to_ltm(stm, trust=0.85, commit=True)
        assert composed['ltm_row'] is not None
        assert composed['intension'].shape == (1, D)
        recalled = model.generate_from_ltm(int(composed['ltm_row']), emit_motor=True)
        assert len(recalled['parts']) == 2
        assert recalled['parts'][0].shape[-1] == D
        assert recalled['percepts'] is not None
    finally:
        model.End()
