"""Public typed PartOf evaluation preserves polarity and avoids unrelated reads."""
from types import SimpleNamespace

import pytest

from reasoning import QuerySpec, TruthGroundedReasoner
from test_thought_model_fixture import model_for
from test_cs_symbol_table import _cs
from order_fixtures import force_order


def _chain():
    cs = _cs(order_limit=2)
    a, b, c = (("sym", cs.new_concept()) for _ in range(3))
    force_order(cs, a[1], 0)
    cs.add_whole(a[1], b)
    cs.add_whole(b[1], c)
    for ref in (a, b, c):
        cs._csw_concept_row(cs._concept_source_order(ref[1]), ref[1])
    return (a, b, c), TruthGroundedReasoner(model_for(cs))


def test_negated_partof_keeps_the_supported_proposition_and_evidence():
    (a, _b, c), reasoner = _chain()
    q = QuerySpec.from_surface("isPart", a, c, polarity=False)
    result = reasoner.evaluate(q)
    assert result["posture"] == "FALSE"
    assert result["support_true"] == 0 and result["support_false"] == 1
    assert result["path"][0].part == a and result["path"][-1].whole == c
    assert reasoner.evaluate(QuerySpec.from_surface("isPart", c, a, polarity=False))["posture"] == "UNKNOWN"
    # The public typed request runs the registered part relation: its
    # conceptual containment, refuting the negated proposition.
    from Layers import Ops
    registry = reasoner.model.grammatical_thoughts
    expected = float(Ops.part(registry._payload(a), registry._payload(c), scalar=True))
    selected = reasoner.model.reason_about(q)
    assert selected.support_false == pytest.approx(expected) and selected.support_true == 0
    assert selected.posture == ("FALSE" if expected >= .5 else "UNKNOWN")


def test_normal_result_retains_missing_reference_diagnostics():
    (a, _b, _c), reasoner = _chain()
    with pytest.raises(ValueError, match="unavailable|allocated|concept"):
        reasoner.model.reason_about(QuerySpec.from_surface("isPart", a, ("sym", 999999)))


def test_model_taxonomy_entries_skip_global_vector_proposal_setup(monkeypatch, tmp_path):
    from test_ltm_consolidation import _make_model
    from test_thought_model_fixture import thought_config
    model = _make_model(thought_config(tmp_path))
    from test_thought_model_fixture import force_requested_thought
    force_requested_thought(model)
    try:
        model.reasoning_iterations = model.attention_budget = 128
        cs = model.conceptualSpace
        a, b = (("sym", cs.new_concept()) for _ in range(2))
        for ref in (a, b):
            force_order(cs, ref[1], 0)
            cs._csw_concept_row(0, ref[1])
        from test_thought_model_fixture import trusted_premises
        trusted_premises(cs, a, b)
        cs.add_whole(a[1], b)
        def forbidden(*args, **kwargs):
            raise AssertionError("taxonomy query must not build/read the vector proposal route")
        monkeypatch.setattr(model, "_reasoning_spaces", forbidden)
        assert not hasattr(model, "_legacy_bridge_components")
        q = QuerySpec.from_surface("isPart", a, b)
        from Layers import Ops
        registry = model.grammatical_thoughts
        expected = float(Ops.part(registry._payload(a), registry._payload(b), scalar=True))
        posture = "TRUE" if expected >= .5 else "UNKNOWN"
        assert model.reason_about(q).support_true == pytest.approx(expected)
        assert model.reason_about(q).posture == posture
        assert model.think_about(q).posture == posture
    finally:
        model.End()


def test_open_taxonomy_reports_a_neighbor_without_a_payload_without_allocating(existence_grammar):
    cs = _cs()
    model = model_for(cs, grammar_file=existence_grammar)
    a, b = (("sym", cs.new_concept()) for _ in range(2))
    force_order(cs, a[1], 0)
    cs._csw_concept_row(0, a[1])
    cs.add_whole(a[1], b)
    registry = model.grammatical_thoughts
    # An open part role is a taxonomy neighbour read at the thought boundary.
    query = registry.form("exist", registry._payload(a))
    from Queries import _existing_row
    with pytest.raises(ValueError, match="no allocated payload"):
        _existing_row(cs, b)
    from QueryWork import QueryWorkBudget
    with model._query_boundary_scope((0,)):
        context = model._thought_grammar_context(query,
            row=0, work=QueryWorkBudget(128), continuation=None)
        result = context.taxonomy.neighbors(a, direction="up",
            max_nodes=context.max_nodes, max_records=context.max_records,
            max_expansions=context.max_expansions, work=context.work)
    assert not result["value"]
    assert "unavailable_concept_payload" in result["incomplete"]
    assert result["unavailable_references"] == (b,)
    assert result["edges_expanded"] >= 1
    with pytest.raises(ValueError, match="no allocated payload"):
        _existing_row(cs, b)
