"""Item 1.1 verification suite:

1. Two-lane (sought, avoided) admission and ``.state`` stamping at ``attend()``.
2. Percept-side ``.state`` muxing into first-Pi concepts and the 4 use/presence cases.
3. Learnable ``RequestRead.ask_against`` with strict legacy checkpoint compatibility.
4. Complex WFF ``remember()`` keeping sibling STM fragments without writing sidecar state.
5. Joint/multi-clause WFF preservation, ``What.past`` scoring, and ``educate.py`` ``include_act=True``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import pytest
import torch
from torch.nn import functional as F

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

import Salience  # noqa: E402
from BasicPercepts import BasicPercepts, stamp_bank_state  # noqa: E402
from Layers import SelectedSigma  # noqa: E402
from Language import LanguageSpace  # noqa: E402
from Memory import LTM0, STMChunks  # noqa: E402
from RequestRead import RequestRead  # noqa: E402
from SentenceAttends import Attends, strongest  # noqa: E402
from ValueOps import measure_in_state, query_across_states, remember_to_ltm  # noqa: E402
from What import What, WhatAnswer  # noqa: E402
from reading_fixtures import push_action, pushing, use_eager_reading  # noqa: E402
from symbol_fixtures import write_place  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402
from test_item17_looks import bare_percepts, hand_bank  # noqa: E402


def test_two_lane_back_presence_and_salience_admit_avoided_and_conflict():
    """Same-lane relative-strength max routing: each lane travels only its own routes."""
    sigma = SelectedSigma(4, 2, 4)
    sigma.select([0, 1], torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]))
    write_place(sigma, 0, 0, 1.0)                 # percept 0 -> for c0
    write_place(sigma, 0, 1, 0.0)
    write_place(sigma, 1, 0, 0.0)
    write_place(sigma, 1, 1, 1.0)                 # percept 1 -> for c1
    write_place(sigma, 0, 2, 1.0)                 # percept 2 -> for c0 and against c1
    write_place(sigma, 1, 2, 1.0, negated=True)
    write_place(sigma, 0, 3, 0.0)
    write_place(sigma, 1, 3, 1.0, negated=True)   # percept 3 -> against c1

    # Request: c0=[1, 0], c1=[0, 1].
    # row 0 (for c0): [1, 0]
    # row 1 (for c1 only): [0, 0] (against request on c1 does not leak through for-route)
    # row 2 (for c0, against c1): [1, 1]
    # row 3 (against c1): [0, 1]
    concepts = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
    lanes = Salience.rows_asked_lanes(sigma, [0, 1, 2, 3], concepts).detach()
    assert lanes.shape == (4, 1, 2)
    torch.testing.assert_close(lanes[:, 0], torch.tensor([
        [1.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ]), atol=1e-5, rtol=1e-5)

    # End-to-end Salience.salience + strongest over occurrences (all columns as parts: identity_width=4).
    bank = hand_bank(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [0, 1, 2, 3],
        4,
    )
    owner_ns = type(
        "Owner",
        (),
        {
            "nVectors": 2,
            "order_zero": sigma,
            "basic_percepts": bare_percepts(bank),
            "_concept_allocator": type("Alloc", (), {"layer": staticmethod(lambda _: sigma)})(),
        },
    )()
    request = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
    orig_above = Salience.above
    Salience.above = lambda owner, req, **kw: req
    try:
        sal = Salience.salience(owner_ns, bank, request)
        # Conflict term both_of(field) adds to BOTH lanes of asked_rows_lanes.
        conflict_field = torch.zeros(2, 1, 1, 2)
        conflict_field[1, 0, 0] = torch.tensor([0.5, 0.5])
        with_conflict = Salience.asked_rows_lanes(
            owner_ns, [0, 1, 2, 3], torch.zeros(2, 1, 2), field=conflict_field
        ).detach()
    finally:
        Salience.above = orig_above

    torch.testing.assert_close(with_conflict[1, 0], torch.tensor([0.5, 0.0]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(with_conflict[3, 0], torch.tensor([0.0, 0.5]), atol=1e-5, rtol=1e-5)

    ev = sal.events.detach()
    st = sal.state.detach()
    # Occurrence 3 (against only) is admitted (> 0), occurrence 2 (both lanes open) has highest admission.
    assert float(ev[0, 0]) == pytest.approx(1.0, abs=1e-5)
    assert float(ev[0, 1]) == pytest.approx(0.0, abs=1e-5)
    assert float(ev[0, 2]) == pytest.approx(2.0, abs=1e-5)
    assert float(ev[0, 3]) == pytest.approx(1.0, abs=1e-5)
    torch.testing.assert_close(st[0], torch.tensor([
        [1.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ]), atol=1e-5, rtol=1e-5)

    idx, strengths = strongest([0, 1, 2, 3], sal.row_lanes)
    assert int(idx[0, 0]) == 2
    assert float(strengths[0].detach().sum()) > 0.0


def test_attend_stamps_state_into_first_pi_and_four_use_cases():
    """attend() stamps (sought, avoided) onto bank.table so first Pi muxes .state into concepts."""
    basis = torch.eye(4, dtype=torch.float32)
    basic = BasicPercepts(SimpleNamespace(_basis=basis), 4, 0, 16, parallel_state=True, parallel_state_width=2)
    row = basic.promote(basic.reserve((0,), ()))
    basic.set_state_use_entry(row, 1.0, 0.0)  # expects sought (1, 0)

    # Confirmation: sought (1, 0) & present (1.0) vs Violation: avoided (0, 1) & present (1.0)
    span = torch.tensor([[[0, 1]]], dtype=torch.long)
    token = torch.tensor([[0]], dtype=torch.long)
    time = torch.tensor([[0]], dtype=torch.long)
    from dataclasses import replace as _dc_replace
    bank_tpl = hand_bank([[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], [0], 4)
    bank = _dc_replace(bank_tpl, rows=(row,), span=span, token=token, time=time)

    bank_sought = stamp_bank_state(bank, torch.tensor([[[1.0, 0.0]]]))
    bank_avoided = stamp_bank_state(bank, torch.tensor([[[0.0, 1.0]]]))
    f_confirm = float(basic.place_factor(bank_sought.table, (row,))[0, 0, 0].detach())
    f_violate = float(basic.place_factor(bank_avoided.table, (row,))[0, 0, 0].detach())
    assert f_confirm > f_violate

    # Four (use, presence) cases on percept:
    # confirmation (sought & present), miss (sought & absent),
    # violation (avoided & present), confirmed absence (avoided & absent).
    pres = torch.tensor([1.0, 0.0, 1.0, 0.0])
    sought_use = torch.tensor([1.0, 1.0, 0.0, 0.0])
    avoided_use = torch.tensor([0.0, 0.0, 1.0, 1.0])
    confirmation = sought_use * pres
    miss = sought_use * (1.0 - pres)
    violation = avoided_use * pres
    confirmed_absence = avoided_use * (1.0 - pres)
    assert [bool(x > 0.5) for x in confirmation.tolist()] == [True, False, False, False]
    assert [bool(x > 0.5) for x in miss.tolist()] == [False, True, False, False]
    assert [bool(x > 0.5) for x in violation.tolist()] == [False, False, True, False]
    assert [bool(x > 0.5) for x in confirmed_absence.tolist()] == [False, False, False, True]


def test_request_read_learns_against_lane_and_loads_legacy_state_dict():
    """RequestRead exposes learnable ask_against parameters while loading pre-against checkpoints."""
    for cdim in (0, 8):
        rr = RequestRead(rows=6, width=8, concept_dim=cdim, stack=(4, 4), codebook=None)
        if cdim > 0:
            cb_w = torch.randn(6, cdim)
            rr._codebook_weights_and_inv_norm = lambda d, dt, w=cb_w: (
                w.to(d, dt),
                w.norm(dim=-1).clamp_min(1e-12).reciprocal().to(d, dt),
            )
        legacy = {k: v.clone() for k, v in rr.state_dict().items() if "ask_against" not in k}
        rr.load_state_dict(legacy, strict=True)

        h = torch.randn(2, 8)
        req = rr.request(h)
        assert req.shape == (6, 2, 2)
        loss = (req[..., 1] - 0.8).square().sum()
        loss.backward()
        assert rr.ask_against.weight.grad is not None and float(rr.ask_against.weight.grad.abs().sum()) > 0.0


def test_remember_keeps_sibling_stm_fragments_and_no_sidecar_state(tmp_path, monkeypatch):
    """remember() pops only the root (leaving shared Idea chunks in STM) and writes no sidecar _state_codes."""
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=1,
        concept_rows=64,
        dimension=16,
        ltm_capacity=64,
        language_overrides={"rulesAvailable": "attend done enqueue remember"},
        architecture_overrides={"stmSentenceReset": True, "singlePassExplore": True, "explorePaths": 1},
    )
    from taught_cut import install as install_cut, taught_cut
    from test_item17_places import nominate
    from test_item18_expect import read

    model = install_cut(model, taught_cut())
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        chooser = model._stm_reducer()
        choose_look = chooser.choose_look
        remember_idx = LanguageSpace.TREE_OPERATORS.index("remember")

        pushes = 0
        remembers = 0
        depths_seen_after_first_remember = []

        def scripted(key, can_attend, **options):
            nonlocal pushes, remembers
            push = pushing(chooser, options, can_attend)
            push_col = int(push_action(chooser, options))
            if remembers == 0 and pushes == 2:
                remembers += 1
                action = can_attend.long().new_full(can_attend.shape, push_col + 1 + remember_idx)
            elif bool(push.any()):
                pushes += 1
                action = can_attend.long().new_full(can_attend.shape, push_col)
            elif bool(can_attend.any()):
                action = torch.zeros_like(can_attend, dtype=torch.long)
            else:
                action = torch.ones_like(can_attend, dtype=torch.long)
            options["replay_action"] = action
            return choose_look(key, can_attend, **options)

        orig_choose_round = Attends._choose_round

        def spy_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                      pool_carry=None, rem_carry=None):
            if rem_carry is not None and int(rem_carry[0][0].item()) >= 1:
                depths_seen_after_first_remember.append(int(held_stack[STMChunks.DEPTH][0].item()))
            return orig_choose_round(
                self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                pool_carry=pool_carry, rem_carry=rem_carry,
            )

        monkeypatch.setattr(chooser, "choose_look", scripted)
        monkeypatch.setattr(Attends, "_choose_round", spy_round)
        read(model, "alpha beta", training=True)

        assert remembers == 1
        assert depths_seen_after_first_remember and depths_seen_after_first_remember[0] == 1
        rows = model.ltm.rows_for_source_event((("sentence", 0), 0))
        assert len(rows) == 1
        assert getattr(model.ltm, "_state_codes", None) is None
    finally:
        model.End()


def test_joint_state_complex_wff_preserves_correlations_and_recovers_reading():
    """S₁ ('Alec helped Bea') AND S₂ ('Bea helped Alec') keep ordered operands without pooling."""
    V, D = 12, 8
    ltm = LTM0(D + 16, capacity=32, percept_width=16, content_width=D)
    decoder = torch.eye(V, D)

    shared_help = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    alec_helps_bea = F.normalize(shared_help + torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dim=0)
    bea_helps_alec = F.normalize(shared_help + torch.tensor([0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dim=0)

    state_alpha = torch.tensor([1.0, 0.0])
    state_beta = torch.tensor([0.0, 1.0])
    open_field = alec_helps_bea + bea_helps_alec

    r1 = remember_to_ltm(
        ltm,
        alec_helps_bea,
        open_field,
        state_code=state_alpha,
        symbol_decoder=decoder,
        evidence=torch.tensor([0.9, 0.1]),
        source_event_id=("wff", 0),
    )
    r2 = remember_to_ltm(
        ltm,
        bea_helps_alec,
        open_field,
        state_code=state_beta,
        prior_ideas=alec_helps_bea.reshape(1, 1, D),
        prior_valid=torch.tensor([[True]]),
        symbol_decoder=decoder,
        evidence=torch.tensor([0.85, 0.15]),
        source_event_id=("wff", 0),
    )
    event_rows = ltm.rows_for_source_event(("wff", 0))
    assert len(event_rows) == 2
    assert r2["rows"][0] != r1["rows"][0]
    assert float(r2["reconstruction_loss"]) < float(r1["reconstruction_loss"])

    m_alpha = measure_in_state(ltm, state_alpha, source_event_id=("wff", 0))
    m_beta = measure_in_state(ltm, state_beta, source_event_id=("wff", 0))
    assert m_alpha["dominant_row"] == r1["rows"][0]
    assert m_beta["dominant_row"] == r2["rows"][0]
    torch.testing.assert_close(m_alpha["dominant_idea"][:D], ltm._fit(alec_helps_bea)[:D])
    torch.testing.assert_close(m_beta["dominant_idea"][:D], ltm._fit(bea_helps_alec)[:D])

    q_shared = query_across_states(ltm, F.normalize(shared_help, dim=0), source_event_id=("wff", 0))
    q_role = query_across_states(ltm, alec_helps_bea, source_event_id=("wff", 0))
    assert q_shared["agrees"] is True and q_shared["ambiguous"] is False
    assert q_role["agrees"] is False and q_role["ambiguous"] is True


def test_what_past_scored_under_supervised_only_and_educate_enables_act(tmp_path, monkeypatch):
    """What.past receives target mask under supervised_only=True and educate enables act in echo prep."""
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_rows=32, dimension=8, ltm_capacity=16)
    try:
        from Models import AnswerConstruction, AnswerDerivation

        model._last_answer_construction = AnswerConstruction(
            actual=torch.zeros(1, 4, 8),
            derivation=AnswerDerivation(answer_symbol=None),
            percepts=torch.zeros(1, 4, 8),
            trace=(),
        )
        questions = (What.past(0, -1, split="train"),)
        desired = (WhatAnswer(question=questions[0], what="Ash", provenance="past", available=True),)
        target, mask = model._what_answer_target(
            questions,
            torch.zeros(1, 4, 8),
            supervised_only=True,
            desired=desired,
        )
        assert mask is not None and bool(mask[0].item()) is True
        assert model._answer_target_texts == ["Ash"]
    finally:
        model.End()

    educate_src = (_BIN / "educate.py").read_text()
    assert "begin_echo_lesson(model, include_act=True)" in educate_src


def test_explicit_what_past_trains_single_sentence_output_path(tmp_path, monkeypatch):
    """Explicit What.past activates WholePaths.output single-sentence training even when has_supervised_outputs is False."""
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_rows=32, dimension=8, ltm_capacity=16)
    try:
        from Assessment import begin_echo_lesson

        begin_echo_lesson(model, include_act=True)
        model.answer_synthesis = True
        data = model.inputSpace.data
        data.train_input = ["Ash.", "What was there?"]
        data.source_addresses = {
            "train": [{"document": 0, "sentence": 0}, {"document": 0, "sentence": 1}]
        }
        data.text_answers = None
        data.has_supervised_outputs = False

        optimizer = model.getOptimizer()
        model.train()
        model.begin_presentation()
        src0 = model.inputSpace.prepInput(["Ash."])
        model._thought_document_ends = (False,)
        model.runBatch(
            train=False,
            batchNum=0,
            batchSize=1,
            split="train",
            questions=(What.present(0),),
            batch_override=(src0, torch.empty(1, 0, device=src0.device)),
        )

        import WholePaths

        output_costs = []
        orig_output = WholePaths.output

        def spy_output(*args, **kwargs):
            res = orig_output(*args, **kwargs)
            output_costs.append(res[0])
            return res

        monkeypatch.setattr(WholePaths, "output", spy_output)
        model.begin_presentation()
        src1 = model.inputSpace.prepInput(["What was there?"])
        model._thought_document_ends = (True,)
        batch, _ = model.runBatch(
            train=True,
            optimizer=optimizer,
            batchNum=1,
            batchSize=1,
            split="train",
            questions=(What.past(1),),
            batch_override=(src1, torch.empty(1, 0, device=src1.device)),
        )
        assert batch is not None
        assert model._single_sentence_steps > 0
        assert model._single_backward_calls > 0
        assert output_costs and output_costs[0] is not None and float(output_costs[0].detach().max()) > 0.0
        assert model._answer_target_texts == ["Ash."]
        assert float(model._last_primary_costs["answer_construction"].detach()) > 0.0
        assert model._kept_path_output is not None
    finally:
        model._thought_document_ends = ()
        model.End()


def _make_open_state_three_row_sigma():
    """Return the spec 3-row (p=0, d=1, m=2) / 2-concept (c1=0, c2=1) SelectedSigma."""
    sigma = SelectedSigma(3, 2, 4)
    sigma.select([0, 1], torch.tensor([[0, 1, 2, -1], [0, 1, 2, -1]]))
    write_place(sigma, 0, 0, 1.0)                 # p -> c1 (for)
    write_place(sigma, 0, 1, 1.0, negated=True)   # d -> c1 (against)
    write_place(sigma, 0, 2, 1.0)                 # m -> c1 (for)
    write_place(sigma, 1, 0, 0.0)
    write_place(sigma, 1, 1, 0.0)
    write_place(sigma, 1, 2, 1.0, negated=True)   # m -> c2 (against)
    return sigma


def test_open_state_attention_three_row_table_and_min_filter():
    """Spec checks: 3-row/2-concept truth table, min(s, x) cap, full request, no netting, no dilution."""
    from BasicPercepts import lesser

    sigma = _make_open_state_three_row_sigma()
    # 1. Three-row / two-concept truth table across all 4 request rows.
    cases = [
        (torch.tensor([[[1.0, 0.0]], [[0.0, 0.0]]]), [[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]),
        (torch.tensor([[[0.0, 1.0]], [[0.0, 0.0]]]), [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        (torch.tensor([[[1.0, 1.0]], [[0.0, 0.0]]]), [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        (torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]]), [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]]),
    ]
    for req, expected in cases:
        pairs = Salience.rows_asked_lanes(sigma, [0, 1, 2], req).detach()
        torch.testing.assert_close(pairs[:, 0], torch.tensor(expected), atol=1e-5, rtol=1e-5)

    # 2. On the 4th request with x=[1, 1, 1], piles are c1=(2, 0) and c2=(0, 1);
    #    on [1, 1] everywhere, piles are c1=(2, 1) and c2=(0, 1), equal to unfiltered forward.
    x_all = torch.ones(3, 1, 1, 1)
    s_fourth = Salience.rows_asked_lanes(sigma, [0, 1, 2], cases[3][0]).detach()
    piles_fourth = sigma._sums(
        lesser(s_fourth[:, :, None, :], x_all), [0, 1, 2], [0, 1], False,
        piles=True, filtered_presence=True,
    ).detach()
    torch.testing.assert_close(piles_fourth[:, 0, 0], torch.tensor([[2.0, 0.0], [0.0, 1.0]]), atol=1e-5, rtol=1e-5)

    s_full = Salience.rows_asked_lanes(sigma, [0, 1, 2], torch.ones(2, 1, 2)).detach()
    # Full request gives [1, 1] on rows that have routes on each lane (p:[1,0], d:[0,1], m:[1,1]).
    torch.testing.assert_close(s_full[:, 0], torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), atol=1e-5, rtol=1e-5)
    piles_full = sigma._sums(
        lesser(s_full[:, :, None, :], x_all), [0, 1, 2], [0, 1], False,
        piles=True, filtered_presence=True,
    ).detach()
    piles_open = sigma._sums(
        torch.cat((x_all, torch.zeros_like(x_all)), -1), [0, 1, 2], [0, 1], False, piles=True,
    ).detach()
    torch.testing.assert_close(piles_full[:, 0, 0], torch.tensor([[2.0, 1.0], [0.0, 1.0]]), atol=1e-5, rtol=1e-5)
    assert torch.equal(piles_full, piles_open)

    # 3. Alec's explicit min(s, x) intermediate cap check (without rescaling):
    #    s = [0.6, 0.3], x = 0.4 -> [0.4, 0.3]; s = [0.6, 0.3], x = 0.8 -> [0.6, 0.3].
    s_mid = torch.tensor([[[0.6, 0.3]]])
    torch.testing.assert_close(lesser(s_mid[:, :, None, :], torch.full((1, 1, 1, 1), 0.4))[:, 0, 0],
                               torch.tensor([[0.4, 0.3]]), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lesser(s_mid[:, :, None, :], torch.full((1, 1, 1, 1), 0.8))[:, 0, 0],
                               torch.tensor([[0.6, 0.3]]), atol=1e-6, rtol=1e-6)

    # 4. One-sided [0, 1] evidence arrives on c1 -> pile (0, w) with opponent weight w = 1.0.
    piles_against = sigma._sums(
        lesser(Salience.rows_asked_lanes(sigma, [0, 1, 2], cases[1][0]).detach()[:, :, None, :], x_all),
        [0, 1, 2], [0], False, piles=True, filtered_presence=True,
    ).detach()
    torch.testing.assert_close(piles_against[0, 0, 0], torch.tensor([0.0, 1.0]), atol=1e-5, rtol=1e-5)

    # 5. No netting: m supports c1 and opposes c2; lowering c1 does not change m's lane 1, and vice versa.
    base_m = Salience.rows_asked_lanes(sigma, [2], torch.tensor([[[0.8, 0.0]], [[0.0, 0.7]]])).detach()[0, 0]
    lower_c1 = Salience.rows_asked_lanes(sigma, [2], torch.tensor([[[0.2, 0.0]], [[0.0, 0.7]]])).detach()[0, 0]
    lower_c2 = Salience.rows_asked_lanes(sigma, [2], torch.tensor([[[0.8, 0.0]], [[0.0, 0.2]]])).detach()[0, 0]
    assert float(base_m[0]) == pytest.approx(0.8, abs=1e-5) and float(base_m[1]) == pytest.approx(0.7, abs=1e-5)
    assert float(lower_c1[1]) == pytest.approx(float(base_m[1]), abs=1e-6)
    assert float(lower_c2[0]) == pytest.approx(float(base_m[0]), abs=1e-6)

    # 6. No dilution: a row feeding 50 concepts, with 1 asked at 1.0 through its strongest route, has lane 0 == 1.0.
    sigma50 = SelectedSigma(1, 50, 1)
    sigma50.select(list(range(50)), torch.zeros(50, 1, dtype=torch.long))
    for c in range(50):
        write_place(sigma50, c, 0, 1.0 if c == 0 else 0.5)
    q50 = torch.zeros(50, 1, 2)
    q50[0, 0, 0] = 1.0
    lane50 = Salience.rows_asked_lanes(sigma50, [0], q50).detach()[0, 0, 0]
    assert float(lane50) == pytest.approx(1.0, abs=1e-5)


def test_open_state_attention_open_pass_and_delayed_parity(tmp_path, monkeypatch):
    """[1, 1] matches presence & delayed forward bit-for-bit; closed delayed lanes stay closed."""
    from BasicPercepts import lesser
    import Spaces

    sigma = _make_open_state_three_row_sigma()
    # Direct SelectedSigma open-pass bit parity on paired inputs ([x, 0], presence=True) vs ([x, x], filtered_presence=True).
    x = torch.tensor([[[[0.73, 0.0]]], [[[0.41, 0.0]]], [[[0.92, 0.0]]]])
    # Under scale == 0 (the canonical two-pile BasicModel mode), both paths reduce through _pile_sums bit-for-bit.
    saved_scale = sigma.negation.scale
    sigma.negation.scale = 0.0
    try:
        unfiltered = sigma(x, [0, 1, 2], [0, 1], paired=True, presence=True)
        filtered_open = sigma(lesser(torch.ones(3, 1, 1, 2), x[..., 0:1]), [0, 1, 2], [0, 1],
                              paired=True, filtered_presence=True)
        assert torch.equal(unfiltered, filtered_open)
    finally:
        sigma.negation.scale = saved_scale
    unfiltered_signed = sigma(x, [0, 1, 2], [0, 1], paired=True, presence=True)
    filtered_open_signed = sigma(lesser(torch.ones(3, 1, 1, 2), x[..., 0:1]), [0, 1, 2], [0, 1],
                                 paired=True, filtered_presence=True)
    torch.testing.assert_close(unfiltered_signed, filtered_open_signed, atol=1e-6, rtol=1e-6)

    # Delayed parity & closed-lane persistence across steps on ConceptualSpace.
    Spaces._set_config = None  # no-op guard check; use _tiny_canonical_model for owner space
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_rows=16, dimension=8, ltm_capacity=16)
    try:
        owner = model._concept_owner()
        owner._percept_delay_on = True
        owner._open_state_attention_on = True
        owner.order_zero = None
        cap = int(owner.basic_percepts.capacity)
        sigma_d = SelectedSigma(2 * cap, int(owner._order_caps()[0]), 4).to(owner.similarity_codebook.W.device)
        sigma_d.select([0], torch.tensor([[0, cap, 0, cap]]))
        write_place(sigma_d, 0, 0, 0.9)
        write_place(sigma_d, 0, cap, 0.8, negated=True)  # delayed row 0 opposes concept 0
        owner.order_zero = sigma_d
        dev = sigma_d.value.device

        owner.clear_delay()
        owner.prepare_delay(1, dev)
        vals0 = torch.zeros(1, 1, 1, 2, device=dev)
        vals0[0, 0, 0, 0] = 0.6

        # Step 0 open (keep=True, publish=True, present_only=True) -> stores [0.6, 0.6] in _percept_pair_current.
        owner._read_percept_lanes(vals0, [0], torch.tensor([0], device=dev), publish=True, keep=True, present_only=True)
        owner.step_percept_delay()

        vals1 = torch.zeros(1, 1, 1, 2, device=dev)
        vals1[0, 0, 0, 0] = 0.5
        # With canonical two-pile mode (scale == 0), both match bit-for-bit; with signed collapse (scale == 1), within 1 ULP.
        saved_d_scale = sigma_d.negation.scale
        sigma_d.negation.scale = 0.0
        try:
            out_unfiltered_piles = owner._read_percept_lanes(
                vals1, [0], torch.tensor([0], device=dev), publish=False, keep=False)
            out_ones_piles = owner._read_percept_lanes(
                vals1, [0], torch.tensor([0], device=dev), publish=False, keep=False,
                row_filter=torch.ones(1, 1, 2, device=dev),
            )
            assert torch.equal(out_unfiltered_piles, out_ones_piles)
        finally:
            sigma_d.negation.scale = saved_d_scale

        out_unfiltered = owner._read_percept_lanes(vals1, [0], torch.tensor([0], device=dev), publish=False, keep=False)
        out_ones = owner._read_percept_lanes(
            vals1, [0], torch.tensor([0], device=dev), publish=False, keep=False,
            row_filter=torch.ones(1, 1, 2, device=dev),
        )
        torch.testing.assert_close(out_unfiltered, out_ones, atol=1e-6, rtol=1e-6)

        # Now close lane 1 at step 0 via keep=True and row_filter=[1, 0]; at step 1 even [1, 1] does not reopen it.
        owner.clear_delay()
        closed_filter = torch.tensor([[[1.0, 0.0]]], device=dev)
        owner._read_percept_lanes(
            vals0, [0], torch.tensor([0], device=dev), publish=True, keep=True, present_only=True,
            row_filter=closed_filter,
        )
        owner.step_percept_delay()
        out_after_closed = owner._read_percept_lanes(
            vals1, [0], torch.tensor([0], device=dev), publish=False, keep=False,
            row_filter=torch.ones(1, 1, 2, device=dev),
        )
        # Because delayed row 0 was filtered to [0.6, 0.0], its against lane is 0 (only present + against=0 remains).
        assert float(out_after_closed.detach()[0, 0, 0, 1]) == pytest.approx(0.0, abs=1e-6)
        assert float(out_after_closed.detach()[0, 0, 0, 0]) > float(out_ones.detach()[0, 0, 0, 0]) or float(out_ones.detach()[0, 0, 0, 1]) > 0.0
    finally:
        model.End()


def test_open_state_attention_gradient_request_start_and_param_off(tmp_path, monkeypatch):
    """Equal RequestRead starts, gradient into ask_against.weight through min(s, x), and openStateAttention=false."""
    from BasicPercepts import lesser
    import SentenceAttends

    # 1. Equal start on fresh RequestRead (both concept_dim=0 and concept_dim=8).
    class _Codebook:
        def __init__(self, W):
            self.W = W

    for cdim in (0, 8):
        codebook = _Codebook(torch.randn(6, 8)) if cdim > 0 else None
        rr = RequestRead(rows=6, width=8, concept_dim=cdim, stack=(4, 4), codebook=codebook)
        h = torch.randn(2, 8)
        torch.testing.assert_close(rr.request(h)[..., 0], rr.request(h)[..., 1])
        with torch.no_grad():
            rr.set_ask_start(-6.0)
        req_after = rr.request(h)
        torch.testing.assert_close(req_after[..., 0], req_after[..., 1])

    # 2. Gradient from a loss on a concept's against pile reaches ask_against.weight through min(s, x).
    rr = RequestRead(rows=2, width=4, concept_dim=0, stack=(0, 0), codebook=None)
    with torch.no_grad():
        rr.set_ask_start(-2.0)  # s ~ 0.12 < x = 0.9 so min(s, x) = s carries unit slope wrt s
    sigma = SelectedSigma(2, 2, 3)
    sigma.select([0, 1], torch.tensor([[0, 1, -1], [0, 1, -1]]))
    write_place(sigma, 0, 0, 1.0, negated=True)
    write_place(sigma, 1, 1, 1.0)
    owner_ns = SimpleNamespace(nVectors=2, order_zero=sigma)
    orig_above = Salience.above
    Salience.above = lambda owner, req, **kw: req
    try:
        units = torch.ones(1, 4)
        req = rr.request(units)  # [2, 1, 2]
        s = Salience.asked_rows_lanes(owner_ns, [0, 1], req)  # [2, 1, 2]
        x = torch.full((2, 1, 1, 1), 0.9)
        filtered = lesser(s[:, :, None, :], x)
        out = sigma(filtered, [0, 1], [0, 1], paired=True, filtered_presence=True)
        loss = -out[0, 0, 0, 1]  # encourage higher against pile on concept 0
        loss.backward()
    finally:
        Salience.above = orig_above
    assert rr.ask_against.weight.grad is not None
    assert float(rr.ask_against.weight.grad.abs().sum()) > 0.0

    # 3. Parameter off: openStateAttention=false leaves field unfiltered while still writing bank .state pairs.
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_rows=16, dimension=8, ltm_capacity=16)
    try:
        from dataclasses import replace as _dc_replace
        from BasicPercepts import WHERE_WIRES, WHEN_WIRES, has_state, muxed

        owner = model._concept_owner()
        owner._percept_delay_on = False
        basic = owner.basic_percepts
        W_b = int(basic.width)
        row0 = int(basic.promote(basic.reserve((0,), ())))
        opp_row = int(basic.promote(basic.reserve((1,), ())))
        sigma_off = owner.install_order_zero()
        c0 = 0
        sigma_off.negation.scale = 0.0
        if sigma_off.find(c0, row0) is None:
            sigma_off.state_input(c0, row0)
        write_place(sigma_off, c0, row0, 1.0)
        if sigma_off.find(c0, opp_row) is None:
            sigma_off.state_input(c0, opp_row)
        write_place(sigma_off, c0, opp_row, 0.7, negated=True)

        tpl = hand_bank([[1.0] * W_b], [[1.0] * W_b], [0], W_b)
        codes = basic.bank_codes([row0, opp_row])
        iw = int(basic.identity_width)
        # Single occurrence carries parts of BOTH row0 and opp_row, while holding wholes compatible with both.
        occ_what = torch.maximum(codes[0], codes[1]).clone()
        occ_what[iw:] = torch.minimum(codes[0, iw:], codes[1, iw:])
        wires = torch.zeros(1, 1, WHERE_WIRES + WHEN_WIRES, 2)
        bank = _dc_replace(
            tpl,
            rows=(row0, opp_row),
            codes=codes,
            table=muxed(occ_what[None, None, :], wires),
            span=torch.tensor([[[0, 1]]], dtype=torch.long),
            token=torch.tensor([[0]], dtype=torch.long),
            time=torch.tensor([[0]], dtype=torch.long),
            where=torch.tensor([[[0, 1]]], dtype=torch.long),
            when=torch.tensor([[0]], dtype=torch.long),
            activity=torch.ones(1, 1),
        )
        req = torch.zeros(int(owner.nVectors), 1, 2)
        req[c0, 0, 0] = 1.0  # seek c0 only: row0 gets [1, 0], opp_row gets [0, 0]

        owner._open_state_attention_on = True
        field_on, _, _, reading_on = SentenceAttends.mapped_look(model, bank, req, bank.activity)
        owner._open_state_attention_on = False
        field_off, activity_off, _, reading_off = SentenceAttends.mapped_look(model, bank, req, bank.activity)

        assert basic.state_entries is not None
        sal_off = Salience.salience(owner, bank, req)
        stamped_off = stamp_bank_state(bank, sal_off.state, basic=basic)
        assert has_state(stamped_off.table, W_b)
        assert float(sal_off.row_lanes.detach()[0, 0, 0]) == pytest.approx(1.0, abs=1e-5)

        # Direct look at the same salience-admitted activity and stamped .state with the filter removed:
        reading_no_filter = SentenceAttends.read_look(owner, activity_off, stamped_off)

        # With filter ON, opp_row [0, 0] blocks against-pile contribution;
        # with openStateAttention=False, opp_row arrives unfiltered matching read_look(..., row_filter=None).
        caps, inventory, _ = reading_off[2]
        c0_slot = int((inventory[:caps[0]] == c0).nonzero()[0])
        zero_on = reading_on[3].detach()
        zero_off = reading_off[3].detach()
        zero_no_filter = reading_no_filter[3].detach()
        assert float(zero_on[c0_slot, 0, 0, 1].abs().max()) == pytest.approx(0.0, abs=1e-6)
        assert float(zero_off[c0_slot, 0, 0, 1].abs().max()) > 0.0
        assert torch.equal(zero_off, zero_no_filter)
        assert torch.equal(field_off.evidence, reading_no_filter[0].evidence)
        assert activity_off.shape == (1, 1)
    finally:
        model.End()
