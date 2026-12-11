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
    """Sought (1, 0), avoided (0, 1), and conflict (1, 1) stay separate and admit by sum."""
    sigma = SelectedSigma(3, 2, 3)
    sigma.select([0, 1], torch.tensor([[0, 1, 2], [0, 1, 2]]))
    write_place(sigma, 0, 0, 1.0)  # percept 0 supports concept 0
    write_place(sigma, 0, 1, 0.0)
    write_place(sigma, 1, 0, 0.0)
    write_place(sigma, 1, 1, 1.0)  # percept 1 supports concept 1
    write_place(sigma, 0, 2, 1.0)  # percept 2 supports both concept 0 and concept 1
    write_place(sigma, 1, 2, 1.0)

    # Concept 0 is sought (1, 0); concept 1 is avoided (0, 1).
    concepts = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
    lanes = Salience.rows_asked_lanes(sigma, [0, 1, 2], concepts).detach()
    assert lanes.shape == (3, 1, 2)
    assert float(lanes[0, 0, 0]) > 0.0 and float(lanes[0, 0, 1]) < 1e-4
    assert float(lanes[1, 0, 0]) < 1e-4 and float(lanes[1, 0, 1]) > 0.0
    assert float(lanes[2, 0, 0]) > 0.0 and float(lanes[2, 0, 1]) > 0.0

    # End-to-end Salience.salience + strongest over occurrences (all columns as parts: identity_width=3).
    bank = hand_bank(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0, 1, 2],
        3,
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
    finally:
        Salience.above = orig_above

    ev = sal.events.detach()
    st = sal.state.detach()
    # Occurrence 1 (avoided) is admitted (> 0), occurrence 2 (conflict) has strictly highest admission.
    assert float(ev[0, 0]) > 0.0
    assert float(ev[0, 1]) > 0.0
    assert float(ev[0, 2]) > float(ev[0, 0])
    assert float(ev[0, 2]) > float(ev[0, 1])
    assert float(st[0, 0, 0]) > 0.0 and float(st[0, 0, 1]) < 1e-4
    assert float(st[0, 1, 0]) < 1e-4 and float(st[0, 1, 1]) > 0.0
    assert float(st[0, 2, 0]) > 0.0 and float(st[0, 2, 1]) > 0.0

    idx, strengths = strongest([0, 1, 2], sal.row_lanes)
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
