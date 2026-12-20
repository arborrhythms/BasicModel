"""Item 1.1 verification suite:

1. Two-lane (sought, avoided) admission and ``.state`` stamping at ``look()``.
2. Percept-side ``.state`` muxing into first-Pi concepts and the 4 use/presence cases.
3. Learnable ``LookNetwork.ask_against`` with strict legacy checkpoint compatibility.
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
from LookNetwork import LookNetwork  # noqa: E402
from chooser_fixtures import module_weights  # noqa: E402
from SentenceAttends import Attends, strongest  # noqa: E402
from ValueOps import clause_field, cover_loss, remember_clause, residual_field  # noqa: E402
from What import What, WhatAnswer  # noqa: E402
from reading_fixtures import push_action, pushing, use_eager_reading  # noqa: E402
from symbol_fixtures import write_place  # noqa: E402
from test_compiled_word_chunk import _tiny_canonical_model  # noqa: E402
from test_item17_looks import bare_percepts, hand_bank  # noqa: E402


def _inverse_lanes(weights, request):
    """What the way back owes: each lane of ``request`` ``[concepts, 2]``
    through the inverse of ``weights`` ``[concepts, rows]``, by magnitude."""
    return torch.stack([torch.linalg.solve(weights, request[:, lane]).abs() for lane in (0, 1)],
                       -1).clamp(0., 1.)


def _square_sigma():
    """Three concepts, each with its own row: ``c0 = x0 + x1 / 2``,
    ``c1 = x1``, ``c2 = -x2`` (row 2 counts against c2)."""
    sigma = SelectedSigma(3, 3, 2)
    sigma.select([0, 1, 2], torch.tensor([[0, 1], [1, -1], [2, -1]]))
    write_place(sigma, 0, 0, 1.0)
    write_place(sigma, 0, 1, 0.5)
    write_place(sigma, 1, 1, 1.0)
    write_place(sigma, 2, 2, 1.0, negated=True)
    return sigma, torch.tensor([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])


def test_the_way_back_is_the_sigmas_inverse_and_tallies_evidence_against():
    """Salience runs the Sigma backwards: a small square Sigma is inverted
    exactly, each lane alone, and a row that counts against a concept is
    opened on the lane the request used."""
    sigma, weights = _square_sigma()
    rows = [0, 1, 2]
    for request in ([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]],     # c0 sought: its own row
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]],     # c1 sought: row 1, and row 0 by half
                    [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]],     # c2 avoided: row 2 counts against it
                    [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]],     # c2 sought: row 2 on the for lane
                    [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]):
        request = torch.tensor(request)
        lanes = Salience.rows_asked_lanes(sigma, rows, request[:, None]).detach()
        assert lanes.shape == (3, 1, 2)
        torch.testing.assert_close(lanes[:, 0], _inverse_lanes(weights, request), atol=1e-5, rtol=1e-5)
    avoided = Salience.rows_asked_lanes(sigma, rows, torch.tensor([[[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 1.0]]]))[:, 0]
    torch.testing.assert_close(avoided, torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]]), atol=1e-5, rtol=1e-5)

    eye = torch.eye(3).tolist()
    bank = hand_bank(eye, eye, [0, 1, 2], 3)
    owner_ns = type("Owner", (), {
        "nVectors": 3, "order_zero": sigma, "basic_percepts": bare_percepts(bank),
        "_concept_allocator": type("Alloc", (), {"layer": staticmethod(lambda _: sigma)})(),
    })()
    # A look's request is a charted value: the chart is undone before the way back.
    from Layers import bounded_atanh, EPS_LOG
    request = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]])
    orig_above = Salience.descend_orders
    Salience.descend_orders = lambda owner, req, **kw: req
    try:
        sal = Salience.salience(owner_ns, bank, request[:, None])
    finally:
        Salience.descend_orders = orig_above
    uncharted = bounded_atanh(request, EPS_LOG) if sigma.nonlinear else request
    state = sal.state.detach()
    torch.testing.assert_close(state[0], _inverse_lanes(weights, uncharted), atol=1e-5, rtol=1e-5)
    # Occurrence 1 is opened to counting for, occurrence 2 to counting against.
    assert float(state[0, 1, 0]) > 0 and float(state[0, 1, 1]) == 0
    assert float(state[0, 2, 1]) > 0 and float(state[0, 2, 0]) == 0
    # Admission is the mean of the two lanes: both kinds of evidence count.
    torch.testing.assert_close(sal.events.detach(), state.mean(-1), atol=1e-6, rtol=1e-6)
    assert bool((sal.events.detach()[0, 1:] > 0).all())


def test_look_stamps_state_into_first_pi_and_four_use_cases():
    """look() stamps (sought, avoided) onto bank.table so first Pi muxes .state into concepts."""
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


@pytest.mark.parametrize('sigma_pi', (False, True), ids=('linear', 'sigma_pi'))
def test_look_network_learns_against_lane(sigma_pi):
    """LookNetwork exposes learnable ask_against parameters."""
    for cdim in (0, 8):
        rr = LookNetwork(rows=6, width=8, concept_dim=cdim, stack=(4, 4), codebook=None, sigma_pi=sigma_pi)
        if cdim > 0:
            cb_w = torch.randn(6, cdim)
            rr._codebook_weights_and_inv_norm = lambda d, dt, w=cb_w: (
                w.to(d, dt),
                w.norm(dim=-1).clamp_min(1e-12).reciprocal().to(d, dt),
            )
        h = torch.randn(2, 8)
        req = rr.request(h)
        assert req.shape == (6, 2, 2)
        loss = (req[..., 1] - 0.8).square().sum()
        loss.backward()
        # A Sigma/Pi head's weights are shared by every output: the
        # gradient reaches the head as a whole.
        grads = [p.grad for p in module_weights(rr.ask_against) if p.grad is not None]
        assert grads and sum(float(g.abs().sum()) for g in grads) > 0.0


def _stm_tree(values, children, vine, *, capacity=4, operators=None):
    """One stream's STM holding ``values`` as nodes, ``children`` their pairs
    of slots and ``vine`` the slots of the entries, the root first."""
    D = values[0].numel()
    state = list(STMChunks.empty(1, capacity, D))
    for slot, (value, pair) in enumerate(zip(values, children)):
        state[STMChunks.BUFFER][0, slot] = value
        state[STMChunks.CHILDREN][0, slot] = torch.tensor(pair)
        state[STMChunks.ROWS][0, slot] = slot if pair[0] < 0 else -1
        if operators is not None:
            state[STMChunks.OPERATOR][0, slot] = operators[slot]
    for place, slot in enumerate(vine):
        state[STMChunks.ROOTS][0, place] = slot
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
    assert not bool(STMChunks.closed(waiting, pending=pending, modifier=compound)[0])
    assert not bool(STMChunks.closed(waiting, pending=pending)[0])
    taken = _stm_tree([cue, application, operand, whole], [(-1, -1), (0, -1), (-1, -1), (1, 2)],
                      vine=[3], operators=[-1, 7, -1, 9])
    assert bool(STMChunks.closed(taken, pending=pending, modifier=compound)[0])
    # A compound with no operand on its right has taken nothing.
    alone = _stm_tree([cue, application, whole], [(-1, -1), (0, -1), (1, -1)], vine=[2], operators=[-1, 7, 9])
    assert not bool(STMChunks.closed(alone, pending=pending, modifier=compound)[0])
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


def test_a_sentence_is_written_as_its_own_tree_and_a_second_is_refused():
    a, b, ab = torch.randn(8), torch.randn(8), torch.randn(8)
    clause = _clause_of(_stm_tree([a, b, ab], [(-1, -1), (-1, -1), (0, 1)], vine=[2]))
    ideas = _ideas(8)
    out = ideas.write_wff([clause])
    assert set(out) == {'roots'} and len(out['roots']) == 1
    assert len(ideas) == 3 and len(ideas.parts) == 2
    # The root is the sentence's head: no row holds it.
    assert not list(ideas.parts.wholes(ideas.occurrence_reference(out['roots'][0])))
    # LTM joins nothing: two clauses are not one write.
    other = _clause_of(_stm_tree([torch.randn(8)], [(-1, -1)], vine=[0]))
    with pytest.raises(NotImplementedError):
        ideas.write_wff([clause, other])
    assert len(ideas) == 3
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
    assert (len(ideas), len(ideas.parts)) == before[:2]
    assert torch.equal(ideas.slots, before[2]) and torch.equal(ideas.parts.position, before[3])


def test_the_close_reads_a_record_by_its_named_places():
    """The clauses staged for the store are those the record marks valid,
    whatever the losses beside them hold (review of 95c9d23a2b)."""
    from SentenceAttends import REM_TREE, REM_VALID, REM_ROUND, REM_LOSS, staged_clauses
    B, K, N, D = 2, 2, 4, 8
    tree = dict(nodes=torch.randn(B, K, N, D), children=torch.full((B, K, N, 2), -1),
                operator=torch.full((B, K, N), -1), rows=torch.full((B, K, N), -1),
                rule=torch.full((B, K, N), -1), refs=torch.zeros(B, K, N, 2, 2, dtype=torch.long),
                identity=torch.full((B, K, N), -1), heads=torch.zeros(B, K, N, 2, dtype=torch.long),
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
    """A row is the idea it was given, its time with the rest: it is found
    by the whole of it. Finding is a read: a write of the same content is
    a new row."""
    ltm = LTM0(36, capacity=8, percept_width=28, content_width=8)
    point = torch.randn(36)
    assert bool(point[ltm.when_start:ltm.when_start + 4].any())
    row = ltm.append_idea(point, trust=0.5)
    assert torch.equal(ltm.slots[row], point)
    assert ltm.row_by_content(point) == row
    other = point.clone(); other[0] += 1.0
    assert ltm.row_by_content(other) is None
    later = point.clone(); later[ltm.when_start] += 1.0
    assert ltm.row_by_content(later) is None
    clause = dict(held=torch.ones(1, dtype=torch.bool), root=0, nodes=point[None],
                  children=torch.full((1, 2), -1), orders=torch.zeros(1, dtype=torch.long), truth=torch.zeros(1, 2))
    assert ltm.write_wff([clause])['roots'] == (row + 1,) and len(ltm) == 2


def test_one_tree_keeps_distinct_operand_times_and_seated_orders():
    from test_cs_sparse_weights import _cs, _mint_row
    from OrderContract import rule_id
    import weakref
    for difference in ('time', 'order'):
        store = LTM0(36, capacity=8, percept_width=28, content_width=8)
        a = torch.randn(36)
        b = a.clone()
        if difference == 'time':
            b[store.when_start] += 1
        clause = _clause_of(_stm_tree([a, b, a + b], [(-1, -1), (-1, -1), (0, 1)], [2]))
        owner = _cs(nS=64, order=3, dim=36)
        store._concept_owner = weakref.ref(owner)
        clause['rows'][0] = _mint_row(owner, 0, owner.new_concept())
        clause['rows'][1] = (_mint_row(owner, 2, owner.new_concept())
                             if difference == 'order' else clause['rows'][0])
        clause['operator'][2] = 17
        clause['rule'][2] = rule_id('part')
        root, = store.write_wff([clause])['roots']
        left, right = store.operands_of(root)
        assert left != right
        assert torch.equal(store.slots[left], a) and torch.equal(store.slots[right], b)
        assert store.order_of_row(left) == 0
        assert store.order_of_row(right) == (2 if difference == 'order' else 0)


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


def _remember_model(tmp_path, monkeypatch, rules, *, compiled=False, architecture=None):
    """The model of the remember tests. ``compiled``: the loop is left as a
    compiled run has it (the ``eager`` backend, ``torch.while_loop`` its
    own), for ``enable_compiled_step``; otherwise the same bodies run with
    no graph capture. ``architecture``: further overrides."""
    if compiled:
        import util
        monkeypatch.setattr(util, "TheCompileBackend", "eager")
    else:
        use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(
        tmp_path,
        monkeypatch,
        batch_size=1,
        concept_rows=64,
        dimension=16,
        ltm_capacity=64,
        language_overrides={"rulesAvailable": rules},
        architecture_overrides={"stmSentenceReset": True, **(architecture or {})},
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

    def scripted(key, can_look, **options):
        push = pushing(chooser, options, can_look)
        push_col = int(push_action(chooser, options))
        if len(taken) < 2 and bool(push.any()):
            taken.append('enqueue')
            action = can_look.long().new_full(can_look.shape, push_col)
        elif len(taken) >= 2 and len(taken) - 2 < len(plan):
            name = plan[len(taken) - 2]
            taken.append(name)
            action = can_look.long().new_full(
                can_look.shape, push_col + 1 + LanguageSpace.TREE_OPERATORS.index(name))
        elif bool(can_look.any()):
            action = torch.zeros_like(can_look, dtype=torch.long)
        else:
            action = torch.ones_like(can_look, dtype=torch.long)
        options["replay_action"] = action
        return choose_look(key, can_look, **options)

    orig_choose_round = Attends._choose_round

    def spy_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                  pool_carry=None, rem_carry=None, cur_live=None, **options):
        if rem_carry is not None:
            seen.append((int(rem_carry[0][0]), tuple(t.clone() for t in held_stack),
                         rem_carry[-1].clone(), int(slots[2][0])))
        return orig_choose_round(
            self, state, rounds, inputs, held_stack, slots, grammar, buffer,
            pool_carry=pool_carry, rem_carry=rem_carry, cur_live=cur_live, **options,
        )

    monkeypatch.setattr(chooser, "choose_look", scripted)
    monkeypatch.setattr(Attends, "_choose_round", spy_round)
    return seen, taken


def _read_and_remember_one_clause(model, monkeypatch):
    """Read "alpha beta", push both words and remember: STM is left as it
    stood, and the clause is persisted as the sentence's head. Returns what
    the store gained: its new rows, and which of them hold the root."""
    from test_item17_places import nominate
    from test_item18_expect import read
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
    # It is the sentence's head: no idea holds it as an operand.
    ltm = model.ltm
    assert all(ltm.position_of(ltm.occurrence_reference(row), whole) is None
               for row in rows for whole in ltm.parts.wholes(ltm.occurrence_reference(row)))
    assert not hasattr(model.ltm, '_state_codes')
    return dict(written=len(ltm) - before, root=[row - before for row in rows],
                operands=[len(tuple(ltm.parts.wholes(ltm.occurrence_reference(row))))
                          for row in range(before, len(ltm))])


def test_loop_remember_leaves_stm_and_one_clause_writes_no_wff_row(tmp_path, monkeypatch):
    """STM untouched; one clause, no WFF row; the residual reaches the round."""
    model = _remember_model(tmp_path, monkeypatch, "look done enqueue remember")
    try:
        _read_and_remember_one_clause(model, monkeypatch)
    finally:
        model.End()


def test_a_compiled_run_persists_the_same_wff_as_the_eager_loop(tmp_path, monkeypatch):
    """The sentence read under the compiled loop (``enable_compiled_step``
    on the ``eager`` backend: the sentence's regions are captured graphs)
    writes its remembered clause to memory as the eager loop does: the
    same rows, the root at the same place among them, each held by as many
    wholes."""
    import torch._dynamo
    eager = _remember_model(tmp_path, monkeypatch, "look done enqueue remember")
    try:
        expected = _read_and_remember_one_clause(eager, monkeypatch)
    finally:
        eager.End()
    monkeypatch.undo()
    model = _remember_model(tmp_path, monkeypatch, "look done enqueue remember", compiled=True)
    try:
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        model.enable_compiled_step()
        assert model._compiled_sentence_regions
        persisted = _read_and_remember_one_clause(model, monkeypatch)
        stats = dict(torch._dynamo.utils.counters.get("stats", {}))
        assert stats.get("unique_graphs", 0) > 0, f"the run captured no graph: {stats}"
        assert persisted == expected
    finally:
        model.End()
        torch._dynamo.reset()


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


def _concept_credit(looks, value):
    """One value a round. The pump credits its three stages side by side; the
    first two take the concept's, which is the sentence's credit."""
    return value.unflatten(1, (looks._round_count, -1))[..., 0]


def test_loop_credits_the_rounds_of_the_sentence_against_the_empty_wff(tmp_path, monkeypatch):
    """ΔC = (ℓ_1 − ℓ_0) + the cost of the rounds up to the remember; none after it. A second remember fails."""
    from SentenceAttends import REM_LOSS, REM_ROUND, REM_VALID
    # The clause credit's own formula: Bellman credit (viterbiCredit, the
    # default) backs it up through the rounds' values; test_viterbi_sigmapi.
    model = _remember_model(tmp_path, monkeypatch, "look done enqueue remember dequeue",
                            architecture={"viterbiCredit": False})
    from test_item17_places import nominate
    from test_item18_expect import read
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        seen, taken = _script_tree_ops(model, monkeypatch, ['remember', 'dequeue', 'remember'])
        kept = []
        orig = Attends.clause_credit

        def spy(self, round_cost, **options):
            out = orig(self, round_cost, **options)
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
        difference, mask = _concept_credit(looks, difference), _concept_credit(looks, mask)
        records = looks._remember_records
        valid, at, loss = records[REM_VALID][0], records[REM_ROUND][0], records[REM_LOSS][0]
        # The failed repeat keeps the first record and costs one failed action.
        assert taken[2:5] == ['remember', 'dequeue', 'remember']
        assert int(looks._failed_ops[0]) == seen[4][3] + 1
        assert valid.tolist() == [True] and int(records[0][0]) == 1
        first = int(at[0])
        assert 0 <= first < looks._round_count - 1
        for r in range(looks._round_count):
            if r <= first:
                want = float(loss[1] - loss[0]) + cost * (first + 1)
            else:
                assert not bool(mask[0, r])
                continue
            assert float(difference[0, r]) == pytest.approx(want, rel=1e-5, abs=1e-6)
        # The charge of the row is the loss after its last clause.
        assert float(records[-1][0].detach()) == pytest.approx(float(loss[1]), rel=1e-5, abs=1e-6)
        # A round is credited where it drew its choice, with one over the
        # chance of the draw as the correction. This reading was supplied:
        # no round of it drew, so none is credited by its policy's chance.
        details = model._last_clause_score_function
        chance = looks.round_column('probability').detach()
        drawn = looks.round_column('proposal').to(chance)
        # The pump holds a supplied command as its stage's only choice, so it
        # leaves nothing to credit there.
        assert bool((mask & difference.ne(0) & (chance > 0)).any()) == (looks._compose_rounds.stages is None)
        want = mask & difference.ne(0) & (chance > 0) & (drawn > 0)
        assert torch.equal(_concept_credit(looks, details['mask']), want)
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

    educate_src = (_BIN / "Teacher.py").read_text()
    assert "begin_echo_lesson(model, include_act=True)" in educate_src


def test_explicit_what_past_trains_single_sentence_output_path(tmp_path, monkeypatch):
    """Explicit What.past activates SentencePath.output single-sentence training even when has_supervised_outputs is False."""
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

        import SentencePath

        output_costs = []
        orig_output = SentencePath.output

        def spy_output(*args, **kwargs):
            res = orig_output(*args, **kwargs)
            output_costs.append(res[0])
            return res

        monkeypatch.setattr(SentencePath, "output", spy_output)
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


def test_open_state_attention_full_request_and_gain_filter():
    """The request of 1 on everything on a square Sigma, the filter
    ``s * x``, and one-sided evidence against."""
    from BasicPercepts import attended_presence

    sigma, _ = _square_sigma()
    rows, concepts = [0, 1, 2], [0, 1, 2]
    s_full = Salience.rows_asked_lanes(sigma, rows, torch.ones(3, 1, 2)).detach()
    # Row 0 is asked for less row 1's half; rows 1 and 2 are open both ways.
    torch.testing.assert_close(s_full[:, 0], torch.tensor([[0.5, 0.5], [1.0, 1.0], [1.0, 1.0]]),
                               atol=1e-5, rtol=1e-5)
    x_all = torch.ones(3, 1, 1, 1)
    # Open both ways, a row's presence reaches every pile as with no filter.
    piles_full = sigma._sums(attended_presence(torch.ones(3, 1, 1, 2), x_all), rows, concepts, False,
                             piles=True, filtered_presence=True).detach()
    piles_open = sigma._sums(torch.cat((x_all, torch.zeros_like(x_all)), -1), rows, concepts, False,
                             piles=True).detach()
    torch.testing.assert_close(piles_full, piles_open, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(piles_open[:, 0, 0], torch.tensor([[1.5, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                               atol=1e-5, rtol=1e-5)

    s_mid = torch.tensor([[[0.6, 0.3]]])
    for strength, expected in ((0.4, [0.24, 0.12]), (0.8, [0.48, 0.24])):
        read = attended_presence(s_mid[:, :, None, :], torch.full((1, 1, 1, 1), strength))
        torch.testing.assert_close(read[:, 0, 0], torch.tensor([expected]), atol=1e-6, rtol=1e-6)

    # Both poles retain contrast even when both stimuli exceed the gain.
    gain = torch.tensor([.25, .125], requires_grad=True)
    presence = torch.tensor([[.5], [1.]], requires_grad=True)
    admitted = attended_presence(gain, presence)
    assert torch.equal(admitted, torch.tensor([[.125, .0625], [.25, .125]]))
    admitted.sum().backward()
    assert torch.equal(gain.grad, torch.tensor([1.5, 1.5]))
    assert torch.equal(presence.grad, torch.full_like(presence, .375))
    # A loud, less attended stimulus outweighs a quiet fully attended one.
    assert (admitted[1] > attended_presence(torch.ones(2), .0625)).all()

    # One-sided [0, 1] evidence arrives on c2: its pile is (0, w) with opponent weight w = 1.
    only_against = Salience.rows_asked_lanes(
        sigma, rows, torch.tensor([[[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 1.0]]])).detach()
    piles_against = sigma._sums(attended_presence(only_against[:, :, None, :], x_all), rows, [2], False,
                                piles=True, filtered_presence=True).detach()
    torch.testing.assert_close(piles_against[0, 0, 0], torch.tensor([0.0, 1.0]), atol=1e-5, rtol=1e-5)


def test_open_state_attention_open_pass_and_delayed_parity(tmp_path, monkeypatch):
    """[1, 1] matches presence & delayed forward bit-for-bit; closed delayed lanes stay closed."""
    from BasicPercepts import attended_presence
    import Spaces

    sigma = _make_open_state_three_row_sigma()
    # Direct SelectedSigma open-pass bit parity on paired inputs ([x, 0], presence=True) vs ([x, x], filtered_presence=True).
    x = torch.tensor([[[[0.73, 0.0]]], [[[0.41, 0.0]]], [[[0.92, 0.0]]]])
    # Under scale == 0 (the canonical two-pile BasicModel mode), both paths reduce through _pile_sums bit-for-bit.
    saved_scale = sigma.negation.scale
    sigma.negation.scale = 0.0
    try:
        unfiltered = sigma(x, [0, 1, 2], [0, 1], paired=True, presence=True)
        filtered_open = sigma(attended_presence(torch.ones(3, 1, 1, 2), x[..., 0:1]), [0, 1, 2], [0, 1],
                              paired=True, filtered_presence=True)
        assert torch.equal(unfiltered, filtered_open)
    finally:
        sigma.negation.scale = saved_scale
    unfiltered_signed = sigma(x, [0, 1, 2], [0, 1], paired=True, presence=True)
    filtered_open_signed = sigma(attended_presence(torch.ones(3, 1, 1, 2), x[..., 0:1]), [0, 1, 2], [0, 1],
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

        # What is present stays through the sentence: a percept attention
        # does not mention is read as it was, and only a gain against it that
        # no gain for it answers takes it away.
        def filtered(supporting, opposing):
            return owner._read_percept_lanes(
                vals1, [0], torch.tensor([0], device=dev), publish=False, keep=False,
                row_filter=torch.tensor([[[supporting, opposing]]], device=dev))
        assert torch.equal(filtered(0., 0.), out_ones)
        denied = filtered(0., 1.)
        assert float(denied[0, 0, 0, 0].detach()) < float(out_ones[0, 0, 0, 0].detach())
        halfway = filtered(0., .5)[0, 0, 0, 0].detach()
        assert float(denied[0, 0, 0, 0].detach()) < float(halfway) < float(out_ones[0, 0, 0, 0].detach())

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


@pytest.mark.usefixtures('serial_loop')
def test_open_state_attention_gradient_request_start_and_param_off(tmp_path, monkeypatch):
    """Equal LookNetwork starts, gradient into ask_against.weight through s * x, and openStateAttention=false."""
    from BasicPercepts import attended_presence
    import SentenceAttends

    # 1. Equal start on fresh LookNetwork (both concept_dim=0 and concept_dim=8).
    class _Codebook:
        def __init__(self, W):
            self.W = W

    # Both request heads: linear (sigmaPiPredictors false) and Sigma/Pi.
    for sigma_pi in (False, True):
        for cdim in (0, 8):
            codebook = _Codebook(torch.randn(6, 8)) if cdim > 0 else None
            rr = LookNetwork(rows=6, width=8, concept_dim=cdim, stack=(4, 4), codebook=codebook,
                             sigma_pi=sigma_pi)
            h = torch.randn(2, 8)
            torch.testing.assert_close(rr.request(h)[..., 0], rr.request(h)[..., 1])
            with torch.no_grad():
                rr.set_ask_start(-6.0)
            req_after = rr.request(h)
            torch.testing.assert_close(req_after[..., 0], req_after[..., 1])

        # 2. Gradient from a loss on a concept's against pile reaches ask_against.weight through s * x.
        rr = LookNetwork(rows=2, width=4, concept_dim=0, stack=(0, 0), codebook=None, sigma_pi=sigma_pi)
        with torch.no_grad():
            rr.set_ask_start(-2.0)  # s ~ 0.12 < x = 0.9 so the request gradient is scaled by 0.9
        sigma = SelectedSigma(2, 2, 3)
        sigma.select([0, 1], torch.tensor([[0, 1, -1], [0, 1, -1]]))
        write_place(sigma, 0, 0, 1.0, negated=True)
        write_place(sigma, 1, 1, 1.0)
        owner_ns = SimpleNamespace(nVectors=2, order_zero=sigma)
        orig_above = Salience.descend_orders
        Salience.descend_orders = lambda owner, req, **kw: req
        try:
            units = torch.ones(1, 4)
            req = rr.request(units)  # [2, 1, 2]
            s = Salience.asked_rows_lanes(owner_ns, [0, 1], req)  # [2, 1, 2]
            x = torch.full((2, 1, 1, 1), 0.9)
            filtered = attended_presence(s[:, :, None, :], x)
            out = sigma(filtered, [0, 1], [0, 1], paired=True, filtered_presence=True)
            loss = -out[0, 0, 0, 1]  # encourage higher against pile on concept 0
            loss.backward()
        finally:
            Salience.descend_orders = orig_above
        # A Sigma/Pi head's weights are shared by every output: the
        # gradient reaches the head as a whole.
        grads = [p.grad for p in module_weights(rr.ask_against) if p.grad is not None]
        assert grads
        assert sum(float(g.abs().sum()) for g in grads) > 0.0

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
            when=torch.tensor([[[0, 1]]], dtype=torch.long),
            activity=torch.ones(1, 1),
        )
        req = torch.zeros(int(owner.nVectors), 1, 2)
        req[c0, 0, 0] = 1.0  # seek c0 only: opp_row is not mentioned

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

        # The input presents opp_row, and seeking c0 does not deny it: it
        # still speaks against c0 with the filter on. With openStateAttention=False, opp_row arrives unfiltered matching read_look(..., row_filter=None).
        caps, inventory, _ = reading_off[2]
        c0_slot = int((inventory[:caps[0]] == c0).nonzero()[0])
        zero_on = reading_on[3].detach()
        zero_off = reading_off[3].detach()
        zero_no_filter = reading_no_filter[3].detach()
        assert float(zero_on[c0_slot, 0, 0, 1].abs().max()) > 0.0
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
    assert list(ideas.parts.wholes(ideas.occurrence_reference(against))) == [ideas.occurrence_reference(root)]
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


def test_a_row_that_remembers_nothing_is_credited_against_the_batch(tmp_path, monkeypatch):
    """K = 0: no clause to leave out. Every round of the row is given its
    loss of the empty WFF less the batch's mean loss, and the cost of its
    rounds, so an early done is not without a gradient."""
    # The clause credit's own formula: Bellman credit (viterbiCredit, the
    # default) backs it up through the rounds' values; test_viterbi_sigmapi.
    model = _remember_model(tmp_path, monkeypatch, "look done enqueue remember dequeue",
                            architecture={"viterbiCredit": False})
    from test_item17_places import nominate
    from test_item18_expect import read
    try:
        nominate(model, ("alpha", "beta", "gamma"))
        kept = []
        orig = Attends.clause_credit

        def spy(self, round_cost, **options):
            out = orig(self, round_cost, **options)
            kept.append((self, round_cost, out))
            return out

        monkeypatch.setattr(Attends, "clause_credit", spy)
        _script_tree_ops(model, monkeypatch, [])
        read(model, "alpha beta", training=True)
        assert kept
        looks, cost, (difference, mask) = kept[0]
        difference, mask = _concept_credit(looks, difference), _concept_credit(looks, mask)
        records = looks._remember_records
        assert not bool(records[10].any())
        charge, present = records[-1], looks.present
        baseline = float((charge * present).sum() / present.sum())
        taken = looks.round_column('action').ge(0)
        assert bool(taken[0].any())
        want = float(charge[0]) - baseline + cost * int(taken[0].sum())
        for r in range(looks._round_count):
            assert float(difference[0, r]) == pytest.approx(want, rel=1e-5, abs=1e-6)
        stages = looks._compose_rounds.stages
        # The pump credits a stage only where that stage had an alternative.
        open_ = (torch.ones_like(taken) if stages is None else
                 stages.logits[:looks._round_count, :, 0].isfinite().sum(-1).gt(1).T)
        assert torch.equal(mask, taken & looks.round_column('eligible') & open_)
    finally:
        model.End()
