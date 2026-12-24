"""Capacity-safe admission for the aligned conceptual inventory."""

from __future__ import annotations
from order_fixtures import force_order

import os
import sys
import types
from pathlib import Path

os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_ROOT = Path(__file__).resolve().parent.parent
_BIN = _ROOT / "bin"
if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))

import pytest
import torch
from definition_fixtures import with_definitions

from Spaces import ConceptualSpace
from test_basicmodel import _populate_test_config
from nomination_fixtures import recurrent_interpretation


_D = 8


def _cs(n_vectors=16, *, allocation='geometric', reservations=()):
    n_slots = 4
    _populate_test_config(
        inputDim=_D, perceptDim=_D, conceptDim=_D, symbolDim=_D,
        wordDim=_D, outputDim=_D,
        nInput=n_slots, nPercepts=n_slots, nConcepts=n_vectors,
        nSymbols=n_vectors, nWords=n_vectors, nOutput=n_vectors,
        nWhere=0, nWhen=0,
    )
    from util import TheXMLConfig
    TheXMLConfig.set('ConceptualSpace.orderAllocation', allocation)
    cs = ConceptualSpace(
        [n_slots, _D], [n_vectors, _D], [n_slots, _D],
        order_reservations=reservations)
    object.__setattr__(cs, "_concept_binding", "aligned")
    object.__setattr__(cs, "_serial", True)
    return with_definitions(cs)


def test_declared_shares_seat_orders_without_changing_the_inventory():
    from util import TheXMLConfig
    cs = _cs(16, allocation='5 4 1', reservations=(2, 3, 1))
    assert cs.nVectors == 16 and cs._order_caps() == (7, 7, 2)
    for order, bounds in enumerate(((0, 7), (7, 14), (14, 16))):
        assert cs.order_slice(order) == bounds
        concept = cs.new_concept(order=order)
        row = cs._csw_concept_row(order, concept)
        assert bounds[0] <= row < bounds[1]
        assert cs._row_order(row) == order
    TheXMLConfig.set('ConceptualSpace.orderAllocation', '10 0 0')
    assert cs._order_caps() == (7, 7, 2)


@pytest.mark.parametrize('allocation', ['4 4', '8 8 0', '-1 17', '8.0 8'])
def test_invalid_declared_shares_fail_at_construction(allocation):
    with pytest.raises(ValueError, match='orderAllocation'):
        _cs(16, allocation=allocation)


def _property_ws(spans=None):
    return types.SimpleNamespace(
        nVectors=8,
        _staged_analysis_spans=spans,
        property_rows_for_bytes=lambda _value: (0,),
    )


def _allocator_snapshot(cs):
    alloc = cs._concept_allocator
    layer = alloc.layer()
    return {
        "next_id": int(alloc.next_id),
        "placement": dict(alloc.concepts),
        "definitions": {int(word): tuple(cs.definitions.objects(word))
                        for word in cs.definitions.word_ids},
        "relate_idx": dict(alloc.relate_idx),
        "constituents": {
            key: list(value) for key, value in layer._constituents.items()
        },
        "W": cs.similarity_codebook.getW().detach().clone(),
    }


def _assert_snapshot_equal(before, after):
    torch.testing.assert_close(after.pop("W"), before.pop("W"))
    assert after == before


def test_explicit_word_row_capacity_failure_is_atomic():
    cs = _cs(8)
    for row in range(cs._order_caps()[0]):
        force_order(cs, 1000 + row, 0)
        assert cs._csw_concept_row(0, 1000 + row) == row
    before = _allocator_snapshot(cs)
    with pytest.raises(RuntimeError, match='capacity'):
        recurrent_interpretation(cs, [10, 11], (0,), key='unseated')
    _assert_snapshot_equal(before, _allocator_snapshot(cs))




def test_automatic_capacity_mode_reuses_known_identity_without_recycling():
    cs = _cs(8)
    known = recurrent_interpretation(cs, [10], (0,), key='known')
    for row in range(1, cs._order_caps()[0]):
        force_order(cs, 1000 + row, 0)
        assert cs._csw_concept_row(0, 1000 + row) == row
    retained = 1000 + cs._order_caps()[0] - 1
    assert recurrent_interpretation(cs, [10], (0,), key='known') == known
    before = _allocator_snapshot(cs)
    with pytest.raises(RuntimeError, match='capacity'):
        recurrent_interpretation(cs, [20], (0,), key='unseen')
    _assert_snapshot_equal(before, _allocator_snapshot(cs))
    assert cs._concept_row_of(retained) is not None
    before = _allocator_snapshot(cs)
    with pytest.raises(RuntimeError, match='capacity'):
        recurrent_interpretation(cs, [10, 11], (0,), key='known')
    _assert_snapshot_equal(before, _allocator_snapshot(cs))


def finish_observation(cs, ids, ws, groups, spans=None):
    staged = dict(indices=ids, word_groups=groups, tile_spans=spans,
                  percept_where=torch.arange(ids.size(1))[None])
    object.__setattr__(cs, 'perceptualSpace_ref', types.SimpleNamespace(_forward_input=staged))
    object.__setattr__(cs, 'wholeSpace_ref', ws)
    cs._finish_percept_input()
    assert staged['_perception_finished']


def test_serial_property_autobind_does_not_persist_sentence_chain(monkeypatch):
    cs = _cs(32)
    object.__setattr__(cs, "_serial_object_meta", True)
    pid = torch.tensor([[10, 11, 20, 21]])
    groups = torch.tensor([[0, 0, 1, 1]])
    words = [["ab", "cd"]]
    # The serial reader must reuse both explicit forms without allocating a chain.
    from nomination_fixtures import short_of_nomination
    ws = _property_ws()
    declared = []
    for form, parts in (("ab", [10, 11]), ("cd", [20, 21])):
        wholes = ws.property_rows_for_bytes(form)
        short_of_nomination(cs.interpret, parts, wholes, form=form)
        declared.append(cs.interpret.declare_word(parts, wholes, form=form))
    assert None not in declared and len(set(declared)) == 2
    resolved = []
    interpret = cs.interpret.forward

    def record(word, *args, **kwargs):
        resolved.append(word)
        return interpret(word, *args, **kwargs)

    monkeypatch.setattr(cs.interpret, 'forward', record)
    finish_observation(cs, pid, ws, groups)
    assert resolved == []
    assert [cs.interpret.word_for_form(name) for name in words[0]] == declared
    alloc = cs._concept_allocator
    assert set(alloc.word_forms) == {"ab", "cd"}
    assert not cs.definitions.word_ids
    assert alloc.next_id == 3                    # two admitted forms, no invented objects
    assert not hasattr(alloc, "joint")
    assert not hasattr(alloc, "chain_idx")
    assert alloc.relate_idx == {}


@pytest.mark.parametrize("remaining", [1, 2])
def test_rejected_word_does_not_consume_location_fallback_rows(remaining):
    cs = _cs(8)
    for row in range(cs._order_caps()[0] - remaining):
        force_order(cs, 1000 + row, 0)
        cs._csw_concept_row(0, 1000 + row)
    # The observed form has no lexical name, and the definition store is full.
    from nomination_fixtures import short_of_nomination
    short_of_nomination(cs.interpret, [10, 11], (0,), form='new')
    alloc = cs._concept_allocator
    alloc.next_id = alloc.parts.capacity
    before = _allocator_snapshot(cs)
    spans = torch.tensor([[[0, 2]]])
    finish_observation(cs, torch.tensor([[10, 11]]), _property_ws(spans), torch.tensor([[0, 0]]))
    _assert_snapshot_equal(before, _allocator_snapshot(cs))
    assert cs.definitions.word(form='new') is None
    assert len(cs._concept_allocator.layer()._tensor_rows) == cs._order_caps()[0] - remaining


def test_rejected_mixed_type_word_suppresses_every_overlapping_ws_span():
    cs = _cs(8)
    for row in range(cs._order_caps()[0]):
        force_order(cs, 1000 + row, 0)
        cs._csw_concept_row(0, 1000 + row)
    # The observed form has no lexical name, and order zero has no row left.
    from nomination_fixtures import short_of_nomination
    short_of_nomination(cs.interpret, [10, 11, 12, 13], (0,), form='abc1')
    before = _allocator_snapshot(cs)
    ws = _property_ws(torch.tensor([[[0, 3], [3, 4]]]))
    finish_observation(cs, torch.tensor([[10, 11, 12, 13]]), ws,
                       torch.tensor([[0, 0, 0, 0]]), [[(0, 4)] * 4])
    _assert_snapshot_equal(before, _allocator_snapshot(cs))
    assert cs.definitions.word(form='abc1') is None
