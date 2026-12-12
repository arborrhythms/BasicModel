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
from ValueOps import clause_field, cover_loss, remember_clause, residual_field  # noqa: E402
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


def _stm_tree(values, children, vine, *, capacity=4, operators=None):
    """One stream's STM holding ``values`` as nodes, ``children`` their pairs
    of slots and ``vine`` the slots of the entries, the root first."""
    D = values[0].numel()
    state = list(STMChunks.empty(1, capacity, D))
    for slot, (value, pair) in enumerate(zip(values, children)):
        state[STMChunks.BUFFER][0, slot] = value
        state[STMChunks.CHILDREN][0, slot] = torch.tensor(pair)
        state[STMChunks.ORDERS][0, slot] = 0 if pair[0] < 0 else 1
        if operators is not None:
            state[STMChunks.OPERATOR][0, slot] = operators[slot]
    for place, slot in enumerate(vine):
        state[STMChunks.STACK][0, slot] = place
    state[STMChunks.DEPTH][0] = len(vine)
    return tuple(state)


def _clause_of(state):
    return {name: value[0] for name, value in STMChunks.clause(state).items()}


def _ideas(width, capacity=64):
    from Memory import Memory
    return Memory.Ideas(width, capacity, percept_width=0, relation_capacity=2 * capacity, address_domain='wff-test')


def _what(store, point):
    """A row's content without its time."""
    ws = getattr(store, 'when_start', None)
    return point if ws is None else torch.cat((point[:int(ws)], point[int(ws) + 4:]))


def _same_nodes(before, after):
    return all(torch.equal(a, b) for field, (a, b) in enumerate(zip(before, after))
               if field != STMChunks.REMEMBERED)


def test_remember_flag_marks_the_root_alone_and_leaves_stm_untouched():
    """STM untouched; no repeat; a root rebuilt from the same parts is new."""
    a, b, ab = torch.randn(8), torch.randn(8), torch.randn(8)
    state = _stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2])
    gate = torch.tensor([True])
    assert bool(STMChunks.closed(state)[0]) and not bool(STMChunks.remembered(state)[0])
    marked = STMChunks.mark_remembered(state, gate)
    assert _same_nodes(state, marked)
    assert marked[STMChunks.REMEMBERED][0].tolist()[:3] == [0, 0, 1]
    assert bool(STMChunks.remembered(marked)[0])
    # The root leaves and one built from the same parts takes its place: the
    # node is allocated afresh, so its flag is clear.
    rebuilt, slot = STMChunks.deposit(STMChunks.dequeue(marked, gate), ab[None], gate)
    assert int(slot[0]) >= 0 and not bool(STMChunks.remembered(rebuilt)[0])
    # An ungated row is not marked, and a row with no root is not remembered.
    assert not bool(STMChunks.remembered(STMChunks.mark_remembered(state, ~gate))[0])
    assert not bool(STMChunks.remembered(STMChunks.empty(1, 4, 8))[0])


def test_a_root_that_waits_for_an_operand_is_not_closed():
    a, op = torch.randn(8), torch.randn(8)
    leaf = _stm_tree([a], [(-1, -1)], vine=[0])
    waiting = _stm_tree([op], [(-1, -1)], vine=[0], operators=[3])
    under = _stm_tree([a, op, torch.randn(8)], [(-1, -1), (-1, -1), (0, 1)], vine=[2], operators=[-1, 3, 5])
    assert bool(STMChunks.closed(leaf)[0])
    assert not bool(STMChunks.closed(waiting)[0])
    assert not bool(STMChunks.closed(under)[0])
    assert not bool(STMChunks.closed(STMChunks.empty(1, 4, 8))[0])


def test_an_application_that_waits_for_its_operand_is_not_closed():
    """A pending node holds its cue as its child and still waits; it closes
    once a compound holds it beside its operand (review of 95c9d23a2b)."""
    cue, application, operand, whole = (torch.randn(8) for _ in range(4))
    pending, compound = torch.tensor(7), torch.tensor(9)
    waiting = _stm_tree([cue, application], [(-1, -1), (0, -1)], vine=[1], operators=[-1, 7])
    assert bool(STMChunks.closed(waiting)[0])                      # unseen without the grammar's operators
    assert not bool(STMChunks.closed(waiting, pending=pending, compound=compound)[0])
    assert not bool(STMChunks.closed(waiting, pending=pending)[0])
    taken = _stm_tree([cue, application, operand, whole], [(-1, -1), (0, -1), (-1, -1), (1, 2)],
                      vine=[3], operators=[-1, 7, -1, 9])
    assert bool(STMChunks.closed(taken, pending=pending, compound=compound)[0])
    # A compound with no operand on its right has taken nothing.
    alone = _stm_tree([cue, application, whole], [(-1, -1), (0, -1), (1, -1)], vine=[2], operators=[-1, 7, 9])
    assert not bool(STMChunks.closed(alone, pending=pending, compound=compound)[0])
    # A grammar without the operator sees nothing to wait for.
    assert bool(STMChunks.closed(waiting, pending=torch.tensor(-1))[0])


def test_clause_record_copies_the_tree_at_the_root_only():
    a, b, ab, c = (torch.randn(8) for _ in range(4))
    state = _stm_tree([a, b, ab, c], [(-1, -1), (-1, -1), (0, 1), (-1, -1)], vine=[2, 3])
    clause = _clause_of(state)
    assert clause['held'].tolist()[:4] == [True, True, True, False]
    assert int(clause['root']) == 2 and clause['children'][2].tolist() == [0, 1]
    torch.testing.assert_close(clause['nodes'][2], ab)
    assert float(clause['nodes'][3].abs().sum()) == 0.0 and clause['children'][3].tolist() == [-1, -1]


def test_two_clauses_write_one_wff_row_and_a_shared_part_is_one_row():
    """Two clauses, one WFF; shared part; "What else was said of this?"."""
    saw, man, scope, with_scope = (torch.randn(8) for _ in range(4))
    s1_root, s2_root, man_with = torch.randn(8), torch.randn(8), torch.randn(8)
    # S1: saw(the man) with the telescope.  S2: saw (the man with the telescope).
    s1 = _clause_of(_stm_tree([saw, man, with_scope, s1_root], [(-1, -1), (-1, -1), (-1, -1), (1, 2)], vine=[3]))
    s2 = _clause_of(_stm_tree([man, with_scope, man_with, saw, s2_root],
                              [(-1, -1), (-1, -1), (0, 1), (-1, -1), (3, 2)], vine=[4], capacity=4))
    ideas = _ideas(8)
    out = ideas.write_wff([s1, s2])
    r1, r2 = out['roots']
    wff = out['wff']
    assert wff is not None and r1 != r2
    # The join is AND over the two clauses: a node like any other, with
    # its two operands at their places and a ``.what`` of its own.
    assert ideas.operands_of(wff) == (r1, r2)
    assert ideas.holders_of(r1) == (wff,) and ideas.holders_of(r2) == (wff,)
    assert bool(_what(ideas, ideas.slots[wff]).any())
    from Layers import Ops
    torch.testing.assert_close(_what(ideas, ideas.slots[wff]),
        _what(ideas, Ops._conjunction_kernel(ideas.slots[r1], ideas.slots[r2])))
    # "The man" is one idea with two wholes.
    man_row = ideas.row_by_content(man)
    assert sum(bool(torch.allclose(ideas.slots[r], ideas._fit(man))) for r in range(len(ideas))) == 1
    wholes = ideas.parts.wholes(ideas.occurrence_reference(man_row))
    assert len(wholes) == 2
    # From one clause, its join leads to the other.
    assert set(ideas.operands_of(ideas.holders_of(r1)[0])) - {r1} == {r2}


def test_one_clause_writes_no_wff_row():
    a, b, ab = torch.randn(8), torch.randn(8), torch.randn(8)
    clause = _clause_of(_stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    ideas = _ideas(8)
    out = ideas.write_wff([clause])
    assert out['wff'] is None and len(out['roots']) == 1
    assert len(ideas) == 3 and len(ideas.parts) == 2
    assert ideas.holders_of(out['roots'][0]) == ()
    # Written again, it is held again: no row is reused.
    again = ideas.write_wff([clause])
    assert again['roots'] != out['roots'] and len(ideas) == 6 and len(ideas.parts) == 4


def test_one_idea_given_as_both_operands_holds_both_places():
    """(A, A): one idea, one relation, both places, read back as both."""
    a, aa = torch.randn(8), torch.randn(8)
    clause = _clause_of(_stm_tree([a, a.clone(), aa], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    ideas = _ideas(8)
    out = ideas.write_wff([clause])
    root, = out['roots']
    a_row = ideas.row_by_content(a)
    assert len(ideas) == 2 and len(ideas.parts) == 1
    assert ideas.operands_of(root) == (a_row, a_row)
    assert ideas.places_of(ideas.occurrence_reference(a_row), ideas.occurrence_reference(root)) == (0, 1)


def test_equal_roots_over_exchanged_operands_are_two_ideas():
    """Equal root vectors over A/B and B/A, in one WFF, are two ideas."""
    a, b, root = torch.randn(8), torch.randn(8), torch.randn(8)
    ab = _clause_of(_stm_tree([a, b, root], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    ba = _clause_of(_stm_tree([b, a, root], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    ideas = _ideas(8)
    out = ideas.write_wff([ab, ba])
    first, second = out['roots']
    assert first != second and out['wff'] is not None
    # A and B are each one idea of this WFF, with two wholes.
    assert len(ideas) == 5
    assert ideas.operands_of(first) == tuple(reversed(ideas.operands_of(second)))


def test_three_clauses_are_joined_left_to_right_and_forgotten_as_one():
    from Forgetting import forget, ForgettingConfig
    ideas = _ideas(8, capacity=16)
    clauses = [_clause_of(_stm_tree([torch.randn(8)], [(-1, -1)], vine=[0])) for _ in range(3)]
    out = ideas.write_wff(clauses)
    a, b, c = out['roots']
    inner, last = ideas.operands_of(out['wff'])
    assert last == c and ideas.operands_of(inner) == (a, b)
    assert len(ideas) == 5 and len(ideas.parts) == 4
    # The sentence has one head, its last join, and goes whole.
    assert ideas.holders_of(out['wff']) == ()
    names = set(ideas.row_names[:5].tolist())
    while len(ideas) < 13:
        ideas.write_wff(clauses[:1])
    forget(ideas, ForgettingConfig(high_water=.75, low_water=.5))
    assert not names & set(ideas.row_names[:len(ideas)].tolist())


def test_what_is_said_twice_is_held_twice_each_with_its_own_evidence():
    a, b, ab = torch.randn(8), torch.randn(8), torch.randn(8)
    def asserted(pair):
        state = list(_stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
        state[STMChunks.TRUTH][0, 2] = torch.tensor(pair)
        return _clause_of(tuple(state))
    ideas = _ideas(8)
    first, = ideas.write_wff([asserted((0.75, 0.))])['roots']
    second, = ideas.write_wff([asserted((0., 0.5))])['roots']
    assert first != second and len(ideas) == 6
    assert float(ideas.trust[first]) == pytest.approx(0.75) and float(ideas.trust[second]) == pytest.approx(-0.5)
    assert None not in ideas.operands_of(first) and None not in ideas.operands_of(second)
    assert set(ideas.operands_of(first)).isdisjoint(ideas.operands_of(second))


def test_a_write_the_store_has_no_room_for_changes_nothing():
    a, b, ab, c, d, cd = (torch.randn(8) for _ in range(6))
    first = _clause_of(_stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    other = _clause_of(_stm_tree([c, d, cd], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    ideas = _ideas(8, capacity=4)
    assert ideas.write_wff([first]) is not None
    before = len(ideas), len(ideas.parts), ideas.slots.clone(), ideas.parts.position.clone()
    assert ideas.write_wff([other]) is None
    assert ideas.write_wff([first, other]) is None
    assert (len(ideas), len(ideas.parts)) == before[:2]
    assert torch.equal(ideas.slots, before[2]) and torch.equal(ideas.parts.position, before[3])


def test_the_close_reads_a_record_by_its_named_places():
    """The clauses staged for the store are those the record marks valid,
    whatever the losses beside them hold (review of 95c9d23a2b)."""
    from SentenceAttends import REM_TREE, REM_VALID, REM_ROUND, REM_LOSS, staged_clauses
    B, K, N, D = 2, 2, 4, 8
    tree = dict(nodes=torch.randn(B, K, N, D), children=torch.full((B, K, N, 2), -1),
                operator=torch.full((B, K, N), -1), orders=torch.zeros(B, K, N, dtype=torch.long),
                truth=torch.zeros(B, K, N, 2), where=torch.zeros(B, K, N, 4), when=torch.zeros(B, K, N, 4),
                held=torch.zeros(B, K, N, dtype=torch.bool), root=torch.zeros(B, K, dtype=torch.long))
    tree['held'][..., 0] = True
    for losses in ([1., 0., 0.], [0., 1., 0.], [1., .5, .25], [0., 0., 0.]):
        for valid in ([[True, True], [False, False]], [[True, False], [True, True]], [[False, False]] * 2):
            valid = torch.tensor(valid)
            record = (valid.sum(-1), *(tree[name] for name in REM_TREE), valid,
                      torch.zeros(B, K, dtype=torch.long), torch.tensor([losses] * B),
                      torch.zeros(B, N, 2), torch.zeros(B))
            assert record[REM_VALID] is valid and record[REM_LOSS].shape == (B, K + 1) and REM_ROUND == REM_VALID + 1
            staged = staged_clauses(record[:REM_VALID + 1])
            assert [len(row) for row in staged] == valid.sum(-1).tolist()
            for b in range(B):
                slots = [k for k in range(K) if bool(valid[b, k])]
                for clause, k in zip(staged[b], slots):
                    assert set(clause) == set(REM_TREE)
                    assert torch.equal(clause['nodes'], tree['nodes'][b, k])
    # A record cut at the wrong place is refused, not read.
    with pytest.raises(ValueError):
        staged_clauses(record[:REM_VALID + 2][1:])


def _helping(ideas):
    alec, bea, helped = torch.randn(8), torch.randn(8), torch.randn(8)
    helped = F.normalize(helped, dim=0)
    # A clause's intension holds what was done; who did it to whom is in its tree.
    first = _clause_of(_stm_tree([alec, bea, helped + 0.25 * F.normalize(alec, dim=0)],
                                 [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    second = _clause_of(_stm_tree([bea, alec, helped + 0.25 * F.normalize(bea, dim=0)],
                                  [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    out = ideas.write_wff([first, second])
    return alec, bea, helped, out


def _who(ideas, clause_rows, *, helped_row):
    """Who helped the idea at ``helped_row``: from each clause whose second
    operand it is, the first operand with the clause's evidence."""
    answers = []
    for row in clause_rows:
        first, second = ideas.operands_of(row)
        if second == helped_row:
            answers.append((first, tuple(ideas.evidence[row].tolist())))
    return answers


def test_ordered_operands_tell_who_helped_whom():
    """Ordered operands: two roots; who helped Bea is Alec, from the first alone."""
    ideas = _ideas(8)
    alec, bea, helped, out = _helping(ideas)
    r1, r2 = out['roots']
    assert r1 != r2 and out['wff'] is not None
    alec_row, bea_row = ideas.row_by_content(alec), ideas.row_by_content(bea)
    assert ideas.operands_of(r1) == (alec_row, bea_row)
    assert ideas.operands_of(r2) == (bea_row, alec_row)
    assert [row for row, _ in _who(ideas, (r1,), helped_row=bea_row)] == [alec_row]
    assert _who(ideas, (r2,), helped_row=bea_row) == []
    # The two children exchanged at one node are different relations.
    whole = ideas.occurrence_reference(r1)
    assert ideas.position_of(ideas.occurrence_reference(alec_row), whole) == 0
    assert ideas.position_of(ideas.occurrence_reference(bea_row), whole) == 1


def test_a_query_every_clause_answers_alike_returns_one_answer():
    """Agreement: "Did someone help?" matches every clause of the WFF."""
    ideas = _ideas(8)
    _alec, _bea, helped, out = _helping(ideas)
    _scores, rows = ideas.recall_intension(helped, top_k=2, min_score=0.5, active_only=False)
    assert {int(r) for r in rows} == set(out['roots'])
    # Each clause says so with its own tree, and the two are one WFF.
    assert all(None not in ideas.operands_of(int(r)) for r in rows)
    assert ideas.holders_of(int(rows[0])) == ideas.holders_of(int(rows[1])) == (out['wff'],)


def test_a_query_the_clauses_answer_differently_returns_both_with_evidence():
    """Disagreement: "Who helped?" has two answers, each with its clause's evidence."""
    ideas = _ideas(8)
    alec, bea, _helped, _out = _helping(ideas)
    had, tele = torch.randn(8), torch.randn(8)
    s1 = _clause_of(_stm_tree([alec, tele, had], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    s2 = _clause_of(_stm_tree([bea, tele, had + 0.5], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    s1['truth'][2] = torch.tensor([0.75, 0.0])
    s2['truth'][2] = torch.tensor([0.25, 0.0])
    out = ideas.write_wff([s1, s2])
    tele_row = ideas.row_by_content(tele)
    answers = _who(ideas, ideas.operands_of(out['wff']), helped_row=tele_row)
    # Each answer is this WFF's own idea of who had it: no row of the
    # earlier WFF is reused.
    earlier = {ideas.row_by_content(alec), ideas.row_by_content(bea)}
    rows = [row for row, _ in answers]
    assert len(set(rows)) == 2 and earlier.isdisjoint(rows)
    assert sorted(bool(torch.allclose(ideas.slots[row], ideas._fit(who))) for row in rows for who in (alec, bea)) \
        == [False, False, True, True]
    assert sorted(ev[0] for _, ev in answers) == [0.25, 0.75]


def test_no_row_carries_a_state_code_and_no_row_is_reused():
    """No label."""
    ideas = _ideas(8)
    point = torch.randn(8)
    first = ideas.append_idea(point, trust=0.5)
    second = ideas.append_idea(point.clone(), trust=0.5)
    assert first != second and len(ideas) == 2
    assert not hasattr(ideas, '_state_codes')
    import inspect
    assert 'state_code' not in inspect.signature(ideas.append_meaning).parameters
    assert 'dedup_state' not in inspect.signature(ideas.append_meaning).parameters


def test_an_idea_that_carries_a_time_is_found_by_its_content_and_written_anew():
    """The store stamps the tick of the write over a row's time, so the time
    a node carried is no part of how it is found. Finding is a read: a
    write of the same content is a new row."""
    ltm = LTM0(24, capacity=8, percept_width=16, content_width=8)
    point = torch.randn(24)
    assert bool(point[ltm.when_start:ltm.when_start + 4].any())
    row = ltm.append_idea(point, trust=0.5)
    assert ltm.row_by_content(point) == row
    other = point.clone(); other[0] += 1.0
    assert ltm.row_by_content(other) is None
    clause = dict(held=torch.ones(1, dtype=torch.bool), root=0, nodes=point[None],
                  children=torch.full((1, 2), -1), orders=torch.zeros(1, dtype=torch.long), truth=torch.zeros(1, 2))
    assert ltm.write_wff([clause])['roots'] == (row + 1,) and len(ltm) == 2


def _cover_case():
    V = 8
    decoder = torch.eye(V)
    shared = torch.zeros(V); shared[0] = 1.0
    s1 = shared.clone(); s1[1] = 1.0
    s2 = shared.clone(); s2[2] = 1.0
    field = torch.zeros(1, V, 2)
    field[0, :3, 0] = 1.0
    return decoder, s1[None], s2[None], field


def test_cover_is_the_greatest_lane_by_lane_and_sharing_is_not_penalised():
    """Sharing is not penalised: ℓ_2 under the greatest is at or below ℓ_2 under the sum."""
    decoder, s1, s2, field = _cover_case()
    zero = torch.zeros_like(field)
    one = remember_clause(zero, s1, field, symbol_decoder=decoder)
    two = remember_clause(one['cover'], s2, field, symbol_decoder=decoder)
    summed = clause_field(s1, 8, decoder) + clause_field(s2, 8, decoder)
    assert float(two['loss']) <= float(cover_loss(summed, field))
    assert float(two['loss']) < float(one['loss']) < float(cover_loss(zero, field))
    assert float(two['loss']) == 0.0
    torch.testing.assert_close(two['cover'], torch.maximum(clause_field(s1, 8, decoder), clause_field(s2, 8, decoder)))
    # A clause that asserts against lights the other lane, and both stand.
    against = remember_clause(one['cover'], -s1, field, symbol_decoder=decoder)['cover']
    assert float(against[0, 1, 0]) == 1.0 and float(against[0, 1, 1]) == 1.0
    # An ungated row keeps its cover.
    kept = remember_clause(one['cover'], s2, field, symbol_decoder=decoder, gate=torch.tensor([False]))
    torch.testing.assert_close(kept['cover'], one['cover'])


def test_a_row_that_remembers_nothing_is_charged_and_the_loss_has_a_gradient():
    """Nothing is free: ℓ_0 is the field's own mean square."""
    decoder, s1, _s2, field = _cover_case()
    zero = torch.zeros_like(field)
    assert float(cover_loss(zero, field)) == pytest.approx(float(field.square().mean()))
    assert float(cover_loss(zero, field)) > 0.0
    idea = s1.clone().mul(0.5).requires_grad_()
    remember_clause(zero, idea, field, symbol_decoder=decoder)['loss'].sum().backward()
    assert idea.grad is not None and float(idea.grad.abs().sum()) > 0.0


def test_the_residual_is_what_the_cover_leaves_and_is_zero_once_covered():
    """Residual."""
    decoder, s1, s2, field = _cover_case()
    zero = torch.zeros_like(field)
    torch.testing.assert_close(residual_field(field, zero), field)
    one = remember_clause(zero, s1, field, symbol_decoder=decoder)
    assert one['residual'][0, :, 0].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    two = remember_clause(one['cover'], s2, field, symbol_decoder=decoder)
    assert float(two['residual'].abs().sum()) == 0.0
    # A cover beyond the field leaves no negative residual.
    assert float(residual_field(field, 2 * torch.ones_like(field)).abs().sum()) == 0.0


def _remember_model(tmp_path, monkeypatch, rules):
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=1,
        concept_rows=64,
        dimension=16,
        ltm_capacity=64,
        language_overrides={"rulesAvailable": rules},
        architecture_overrides={"stmSentenceReset": True, "explorePaths": 1},
    )
    # These rows are read with no answer supplied.
    model.inputSpace.data.has_supervised_outputs = False
    from taught_cut import install as install_cut, taught_cut
    return install_cut(model, taught_cut())


def _script_tree_ops(model, monkeypatch, plan):
    """Push both words, then choose the tree operators of ``plan`` in order.
    Returns the list the loop's rounds are recorded in: for each round, the
    count of clause records, STM as it stood and the cover."""
    chooser = model._stm_reducer()
    choose_look = chooser.choose_look
    seen, taken = [], []

    def scripted(key, can_attend, **options):
        push = pushing(chooser, options, can_attend)
        push_col = int(push_action(chooser, options))
        if len(taken) < 2 and bool(push.any()):
            taken.append('enqueue')
            action = can_attend.long().new_full(can_attend.shape, push_col)
        elif len(taken) >= 2 and len(taken) - 2 < len(plan):
            name = plan[len(taken) - 2]
            taken.append(name)
            action = can_attend.long().new_full(
                can_attend.shape, push_col + 1 + LanguageSpace.TREE_OPERATORS.index(name))
        elif bool(can_attend.any()):
            action = torch.zeros_like(can_attend, dtype=torch.long)
        else:
            action = torch.ones_like(can_attend, dtype=torch.long)
        options["replay_action"] = action
        return choose_look(key, can_attend, **options)

    orig_choose_round = Attends._choose_round

    def spy_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                  pool_carry=None, rem_carry=None):
        if rem_carry is not None:
            seen.append((int(rem_carry[0][0]), tuple(t.clone() for t in held_stack),
                         rem_carry[-1].clone(), int(slots[2][0])))
        return orig_choose_round(
            self, state, rounds, inputs, held_stack, slots, grammar, buffer,
            pool_carry=pool_carry, rem_carry=rem_carry,
        )

    monkeypatch.setattr(chooser, "choose_look", scripted)
    monkeypatch.setattr(Attends, "_choose_round", spy_round)
    return seen, taken


def test_loop_remember_leaves_stm_and_one_clause_writes_no_wff_row(tmp_path, monkeypatch):
    """STM untouched; one clause, no WFF row; the residual reaches the round."""
    model = _remember_model(tmp_path, monkeypatch, "attend done enqueue remember")
    from test_item17_places import nominate
    from test_item18_expect import read
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        seen, taken = _script_tree_ops(model, monkeypatch, ['remember'])
        before = len(model.ltm)
        read(model, "alpha beta", training=True)
        assert taken[:3] == ['enqueue', 'enqueue', 'remember']
        counts = [count for count, *_ in seen]
        at = counts.index(1)
        stm_before, stm_after = seen[at - 1][1], seen[at][1]
        assert _same_nodes(stm_before, stm_after)
        assert int(stm_after[STMChunks.DEPTH][0]) == 2
        assert bool(STMChunks.remembered(stm_after)[0]) and not bool(STMChunks.remembered(stm_before)[0])
        assert float(seen[at - 1][2].abs().sum()) == 0.0
        # One clause of one leaf: one idea, no relation to a WFF's row.
        root_vec = stm_after[STMChunks.BUFFER][0, int(STMChunks.root(stm_after)[0])]
        rows = [row for row in range(before, len(model.ltm))
                if torch.allclose(_what(model.ltm, model.ltm.slots[row]), _what(model.ltm, model.ltm._fit(root_vec)), atol=1e-4)]
        assert rows and len(model.ltm) >= before + 1
        assert all(model.ltm.holders_of(row) == () for row in rows)
        assert not hasattr(model.ltm, '_state_codes')
    finally:
        model.End()


def test_loop_repeat_fails_and_two_roots_write_one_wff(tmp_path, monkeypatch):
    """No repeat; two clauses, one WFF."""
    model = _remember_model(tmp_path, monkeypatch, "attend done enqueue remember dequeue")
    from test_item17_places import nominate
    from test_item18_expect import read
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        seen, taken = _script_tree_ops(model, monkeypatch, ['remember', 'remember', 'dequeue', 'remember'])
        read(model, "alpha beta", training=True)
        assert taken[2:6] == ['remember', 'remember', 'dequeue', 'remember']
        counts = [count for count, *_ in seen]
        first = counts.index(1)
        # The second remember on the same root wrote nothing and was charged.
        assert counts[first + 1] == 1
        assert seen[first + 1][3] == seen[first][3] + 1
        assert _same_nodes(seen[first][1], seen[first + 1][1])
        assert max(counts) == 2
        second = counts.index(2)
        roots = []
        for at in (first, second):
            stm = seen[at][1]
            vec = model.ltm._fit(stm[STMChunks.BUFFER][0, int(STMChunks.root(stm)[0])])
            # The clause's root is the row of its content that a WFF holds:
            # other rows of that content are other ideas (no row is reused).
            roots.append(next((row for row in range(len(model.ltm))
                               if torch.allclose(_what(model.ltm, model.ltm.slots[row]), _what(model.ltm, vec), atol=1e-4)
                               and model.ltm.holders_of(row)), None))
        assert None not in roots and roots[0] != roots[1]
        wffs = model.ltm.holders_of(roots[0])
        assert len(wffs) == 1 and model.ltm.holders_of(roots[1]) == wffs
        assert set(model.ltm.operands_of(wffs[0])) == set(roots)
    finally:
        model.End()


def test_segment_score_function_credits_each_round_with_its_own_difference():
    from SentenceCredit import segment_score_function
    logits = torch.zeros(2, 3, requires_grad=True)
    probabilities = logits.sigmoid()
    scale = torch.full((2, 3), 2.0)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    difference = torch.tensor([[-1.0, 0.5, 4.0], [0.0, 3.0, 3.0]])
    surrogate, record = segment_score_function(probabilities, scale, mask, difference)
    torch.testing.assert_close(surrogate, torch.tensor([0.5 * 2 * (-1.0 + 0.5), 0.0]))
    surrogate.sum().backward()
    # A round outside the mask, or with no difference, has no gradient.
    assert logits.grad[0, 2] == 0 and (logits.grad[1] == 0).all()
    assert logits.grad[0, 0] < 0 < logits.grad[0, 1]
    assert record['mask'].tolist() == [[True, True, False], [False, False, False]]


def test_loop_credits_each_segment_by_its_clause_pair(tmp_path, monkeypatch):
    """ΔC_k = (ℓ_k − ℓ_{k−1}) + the cost of the rounds of segment k; none after the last clause."""
    from SentenceAttends import REM_LOSS, REM_ROUND, REM_VALID
    model = _remember_model(tmp_path, monkeypatch, "attend done enqueue remember dequeue")
    from test_item17_places import nominate
    from test_item18_expect import read
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        _script_tree_ops(model, monkeypatch, ['remember', 'dequeue', 'remember'])
        kept = []
        orig = Attends.clause_credit

        def spy(self, round_cost):
            out = orig(self, round_cost)
            kept.append((self, round_cost, out))
            return out

        monkeypatch.setattr(Attends, "clause_credit", spy)
        from Layers import Error
        seen_terms, add = set(), Error.add

        def named(self, name, *args, **kwargs):
            seen_terms.add(name)
            return add(self, name, *args, **kwargs)

        monkeypatch.setattr(Error, "add", named)
        read(model, "alpha beta", training=True)
        assert kept
        looks, cost, (difference, mask) = kept[0]
        records = looks._remember_records
        valid, at, loss = records[REM_VALID][0], records[REM_ROUND][0], records[REM_LOSS][0]
        assert valid.tolist()[:3] == [True, True, False]
        first, second = int(at[0]), int(at[1])
        assert 0 <= first < second < looks._round_count
        for r in range(looks._round_count):
            if r <= first:
                want = float(loss[1] - loss[0]) + cost * (first + 1)
            elif r <= second:
                want = float(loss[2] - loss[1]) + cost * (second - first)
            else:
                assert not bool(mask[0, r])
                continue
            assert float(difference[0, r]) == pytest.approx(want, rel=1e-5, abs=1e-6)
        # The charge of the row is the loss after its last clause.
        assert float(records[-1][0].detach()) == pytest.approx(float(loss[2]), rel=1e-5, abs=1e-6)
        # A round is credited where it drew its choice, with one over the
        # chance of the draw as the correction. This reading was supplied:
        # no round of it drew, so none is credited by its policy's chance.
        details = model._last_clause_score_function
        chance = looks.round_column('probability').detach()
        drawn = looks.round_column('proposal').to(chance)
        assert bool((mask & difference.ne(0) & (chance > 0)).any())
        want = mask & difference.ne(0) & (chance > 0) & (drawn > 0)
        assert torch.equal(details['mask'], want)
        assert not bool(drawn.any()) and not bool(details['mask'].any())
        assert 'output.clause_score_function' in seen_terms
    finally:
        model.End()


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


def test_a_round_pays_its_share_of_the_budget():
    from Language import round_cost, configured_operator_cost
    from util import TheXMLConfig
    budget = int(TheXMLConfig.get('architecture.attentionBudget', default=64) or 0)
    assert budget > 0
    # A row that spends its whole budget pays operatorCost once.
    assert round_cost() * budget == pytest.approx(configured_operator_cost())


def test_forgetting_drops_a_remembered_sentence_whole():
    """A full store is brought down by sentences: a head goes with all that
    is under it, the least recently used first (Alec, 2026-12-11)."""
    from Forgetting import forget, ForgettingConfig
    from MemoryActivity import accessed
    ideas = _ideas(8, capacity=32)
    roots = []
    while True:
        a, b, ab = (torch.randn(8) for _ in range(3))
        out = ideas.write_wff([_clause_of(_stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))])
        if out is None:
            break
        roots.append(ideas.row_name(out['roots'][0]))
    assert len(ideas) == 30 and len(ideas.parts) == 20
    # The oldest sentence is used again.
    accessed(ideas, ideas.index_of_row(roots[0]))
    config = ForgettingConfig()
    report = forget(ideas, config)
    assert report['target_reached'] and len(ideas) <= int(config.low_water * ideas.capacity)
    # Three sentences of three ideas went, each with its two relations.
    assert len(ideas) == 21 and len(ideas.parts) == 14 and report['relations_dropped'] == 6
    names = set(ideas.row_names[:len(ideas)].tolist())
    for row in range(len(ideas)):
        operands = ideas.operands_of(row)
        whole = ideas.parts.wholes(ideas.occurrence_reference(row))
        # Every idea left is a head with both operands or an operand of one.
        assert (None not in operands) != bool(whole)
        assert all(name in names for _, name in whole)
    assert roots[0] in names and not {roots[1], roots[2], roots[3]} & names and roots[4] in names


def test_two_lane_evidence_is_forgotten_with_its_node():
    """A node held for and against is two rows. The against row is a part
    of the for row, so a pass that drops the sentence leaves neither."""
    from Forgetting import forget, ForgettingConfig
    ideas = _ideas(8, capacity=16)
    def sentence(pair):
        a, b, ab = (torch.randn(8) for _ in range(3))
        tree = _stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2])
        clause = _clause_of(tree)
        clause['truth'] = clause['truth'].clone()
        clause['truth'][int(clause['root'])] = torch.tensor(pair)
        return ideas.write_wff([clause])
    first = sentence((.6, .4))
    assert len(ideas) == 4 and len(ideas.parts) == 3
    root = first['roots'][0]
    against = next(row for row in range(len(ideas)) if float(ideas.trust[row]) < 0)
    assert list(ideas.parts.wholes(ideas.occurrence_reference(against))) == [ideas.occurrence_reference(root)]
    # The against row is no operand and no holder holds it.
    assert None not in ideas.operands_of(root) and against not in ideas.operands_of(root)
    assert ideas.holders_of(against) == ()
    names = {ideas.row_name(row) for row in range(4)}
    while len(ideas) < 13:
        sentence((1., 0.))
    forget(ideas, ForgettingConfig(high_water=.75, low_water=.5))
    assert len(ideas) <= 8
    assert not names & set(ideas.row_names[:len(ideas)].tolist())
    assert all(float(ideas.trust[row]) >= 0 for row in range(len(ideas)))


def test_a_wff_is_written_at_the_trust_it_is_given():
    ideas = _ideas(8, capacity=16)
    a, b, ab = (torch.randn(8) for _ in range(3))
    clause = _clause_of(_stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    served = ideas.write_wff([clause], trust=0.)
    assert all(ideas.row(row)['trust'] == 0. for row in range(len(ideas)))
    assert served is not None
