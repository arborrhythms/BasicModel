"""All selected thought work consumes one shared allowance before its read."""
from Memory import Ideas

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from Memory import LTM0
from Meaning import ConceptualMeaning
from Queries import THOUGHT_EXECUTORS, ThoughtSignature
from Taxonomy import capture_taxonomy
from test_taxonomy_view import _ref, _world
from test_cs_symbol_table import _cs
from order_fixtures import force_order
from test_query_vp_boundaries import _context
from test_cs_sparse_weights import _D  # one percept band: .where and .when


def budget(limit):
    from QueryWork import QueryWorkBudget
    return QueryWorkBudget(limit)


def test_taxonomy_capture_and_expansion_share_one_meter(monkeypatch):
    cs, (a, b, c) = _world()
    cs.add_whole(a, _ref(b))
    cs.add_whole(b, _ref(c))
    owner = cs._concept_allocator.parts
    original = owner.row
    read = []

    def tracked(cid):
        item = original(cid)
        read.append(item)
        return item

    monkeypatch.setattr(owner, "row", tracked)
    meter = budget(2)
    view = capture_taxonomy(
        cs, max_nodes=50, max_records=50, focus=(_ref(a),), work=meter)
    result = view.part_of(_ref(a), _ref(b), max_expansions=50, work=meter)
    assert view.nodes_scanned == 1 and view.records_scanned == 1 and len(read) == 1
    assert result["edges_expanded"] == 0 and result["support_true"] == 0
    assert "work_budget" in result["incomplete"]
    assert meter.spent == 2 and meter.remaining == 0
    later = capture_taxonomy(cs, max_nodes=50, max_records=50, work=meter)
    assert later.nodes_scanned == later.records_scanned == 0
    assert len(read) == 1


def test_selected_operation_is_charged_before_its_executor():
    calls = []
    descriptor = replace(
        THOUGHT_EXECUTORS["recall"],
        executor=lambda context, arguments: calls.append(arguments) or {"value": None},
    )
    signature = ThoughtSignature(
        SimpleNamespace(semantic_id='recall', operand_roles=('argin1',)),
        descriptor, ('argin1',))
    question = ConceptualMeaning.from_description(torch.ones(_D))
    context = _context(_cs(), work=budget(0))
    result = signature.invoke(context, question)
    assert calls == [] and "work_budget" in result["incomplete"]
    assert context.work.spent == 0


def test_invalid_call_spends_no_work_and_never_executes():
    calls = []
    descriptor = replace(
        THOUGHT_EXECUTORS["part"],
        executor=lambda context, arguments: calls.append(arguments) or {},
    )
    signature = ThoughtSignature(
        SimpleNamespace(semantic_id='part', operand_roles=('argin1', 'argin2')),
        descriptor, ('argin1', 'argin2'))
    meter = budget(5)
    context = _context(_cs(), work=meter)
    with pytest.raises(TypeError):
        signature.invoke(context, 1, 2)
    assert calls == [] and meter.spent == 0


def test_addressed_truth_reads_share_one_budget_without_renewal(monkeypatch):
    from Queries import ThoughtLTMCapability
    from QueryWork import QueryWorkExhausted
    from index_fixtures import append_content
    cs = _cs()
    ref = ('sym', cs.new_concept())
    force_order(cs, ref[1], 0)
    cs._csw_concept_row(0, ref[1])
    meaning = replace(ConceptualMeaning.from_description(torch.ones(_D)),
                      role_refs=(ref, None, None))
    store = Ideas(_D, percept_width=0, capacity=1024, relation_capacity=8192, address_domain='stm-v1', working=True)
    append_content(store, meaning, trust=.6)
    append_content(store, meaning, trust=-.4)
    read, original = [], store.row
    def row(index):
        read.append(index)
        return original(index)
    monkeypatch.setattr(store, 'row', row)
    meter = budget(2)
    reader = ThoughtLTMCapability(store=lambda:store,equal=lambda *_:0.,tau_id=.5)
    against = reader.end_evidence(store.occurrence_of(1),max_records=2,work=meter)
    result = reader.end_evidence(store.occurrence_of(0),max_records=2,work=meter)
    with pytest.raises(QueryWorkExhausted):
        reader.end_evidence(store.occurrence_of(1),max_records=2,work=meter)
    assert read == [1, 0]
    assert result['records_scanned'] + against['records_scanned'] == 2
    assert against['support_false'] == pytest.approx(.4)
    assert result['trust'] == pytest.approx(.6) and result['support_false'] == 0.
    torch.testing.assert_close(result['value'].roles, meaning.roles)
    assert meter.spent == 2 and meter.remaining == 0


def test_taxonomy_executor_cannot_renew_node_record_and_expansion_allowances():
    cs, (a, b, c) = _world()
    del c
    cs.add_whole(a, _ref(b))
    meter = budget(3)
    context = _context(
        cs,
        max_nodes=99,
        max_records=99,
        max_expansions=99,
        work=meter,
    )
    from test_query_vp_boundaries import _signature
    result = _signature('isPart', 'argin1', 'argin2').invoke(context, _ref(a), _ref(b))
    assert (result["nodes_scanned"] + result["records_scanned"]
            + result["edges_expanded"] == 2)
    assert result["support_true"] == 0 and meter.spent == 3
    assert "work_budget" in result["incomplete"]


def test_budget_validation_and_overdraw_are_atomic():
    from QueryWork import QueryWorkBudget, QueryWorkExhausted

    for value in (-1, True, 1.5, float("inf")):
        with pytest.raises((ValueError, TypeError)):
            QueryWorkBudget(value)
    meter = QueryWorkBudget(3)
    meter.require("record", 2)
    with pytest.raises(QueryWorkExhausted):
        meter.require("record", 2)
    assert meter.spent == 2 and meter.remaining == 1
    assert dict(meter.counts) == {"record": 2}
    assert meter.consume("node") and not meter.consume("node")
    assert meter.spent == 3
