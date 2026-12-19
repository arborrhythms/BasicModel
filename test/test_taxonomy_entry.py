from definition_fixtures import class_over
"""Public PartOf routes must use the conceptual taxonomy exclusively."""
from types import SimpleNamespace

import pytest
import torch

from Memory import LTM0
from reasoning import QuerySpec, TruthGroundedReasoner, TRUE, UNKNOWN
from test_thought_model_fixture import model_for
from test_cs_symbol_table import _cs
from order_fixtures import force_order
from test_cs_sparse_weights import _D  # one percept band: .where and .when


def _world():
    cs = _cs()
    bases = tuple(cs.new_concept() for _ in range(3))
    for base in bases:
        force_order(cs, base, 0)
    refs = tuple(('sym', class_over(cs, [('sym', base)]))
                 for base in bases)
    for ref in refs:
        cs._csw_concept_row(cs._concept_source_order(ref[1]), ref[1])
    cs._ltm_store = LTM0(_D, capacity=16)
    return cs, refs, TruthGroundedReasoner(model_for(cs, cs._ltm_store),
                                          store=cs._ltm_store)


def test_public_evaluate_follows_taxonomy_and_retains_record_provenance():
    cs, (a, b, c), reasoner = _world()
    relation = cs._concept_allocator.parts.add(a[1], b[1], truth_plus=1.)
    cs.add_whole(b[1], c)
    result = reasoner.evaluate(QuerySpec.from_surface("part", a, c))
    assert result["posture"] == TRUE
    assert result["domain"] == "conceptual-taxonomy"
    assert result["support_true"] == 1 and result["support_false"] == 0
    assert {edge.owner for edge in result["path"]} == {
        ("sym", relation), ("sym", cs._concept_allocator.parts.find(b[1], c[1]))}
    assert result["edges_expanded"] == 2
    assert len(cs._ltm_store) == 0
    cs._concept_allocator.parts.remove(a[1], b[1])
    assert reasoner.evaluate(QuerySpec.from_surface("part", a, c))["posture"] == UNKNOWN


def test_whole_interface_reverses_to_the_same_partof_query():
    cs, (a, b, _), reasoner = _world()
    cs.add_whole(a[1], b)
    forward = reasoner.evaluate(QuerySpec.from_surface("part", a, b))
    converse = reasoner.evaluate(QuerySpec.from_surface("whole", b, a))
    assert forward["path"] == converse["path"]
    assert converse["posture"] == TRUE
    assert reasoner.evaluate(QuerySpec.from_surface("whole", a, b))["posture"] == UNKNOWN


def test_public_queries_reject_an_unsupported_relation_domain():
    _cs, (a, b, _), reasoner = _world()
    with pytest.raises(ValueError, match="domain"):
        reasoner.evaluate(QuerySpec.from_surface("part", a, b, domain="world-facts"))


def test_normal_entry_does_not_verify_generated_vectors_as_taxonomy():
    cs, (a, b, _), reasoner = _world()
    cs.add_whole(a[1], b)
    class BadGenerator:
        def propose(self, *args, **kwargs):
            raise AssertionError("unnamed vector candidates cannot prove taxonomy")
    reasoner.model._intervening_generator = BadGenerator()
    result = reasoner.model.reason_about(QuerySpec.from_surface("part", a, b))
    # The public typed request runs the registered part relation.
    from Layers import Ops
    registry = reasoner.model.grammatical_thoughts
    expected = float(Ops.part(registry._payload(a), registry._payload(b), scalar=True))
    assert result.support_true == pytest.approx(expected)
    assert result.posture == (TRUE if expected >= .5 else UNKNOWN)
    assert result.result.domain == "conceptual-containment"
    edge = cs._ltm_store.parts.find(a[1], b[1])
    assert len(cs._ltm_store) == 0 and cs._ltm_store.parts.contains(edge)
    assert cs._ltm_store.parts.truth_plus[edge] == 1
    vectors = QuerySpec.from_surface("part", torch.eye(_D)[0], torch.ones(_D))
    anonymous = reasoner.model.reason_about(vectors)
    assert anonymous.result.domain == "conceptual-containment"
    assert anonymous.support_true == 1
    assert not anonymous.result.evidence.get("path")
    assert reasoner.evaluate(vectors)["posture"] == UNKNOWN


def test_normal_controller_does_not_certify_a_world_row_as_taxonomy():
    cs, (a, b, _), reasoner = _world()
    from Meaning import ConceptualMeaning
    cs._ltm_store.append_meaning(ConceptualMeaning.from_description(
        torch.eye(_D)[0]),  trust=1)
    result = reasoner.model.reason_about(QuerySpec.from_surface("part", a, b))
    # The registered part relation reads conceptual containment only; the
    # world row does not enter it.
    from Layers import Ops
    registry = reasoner.model.grammatical_thoughts
    expected = float(Ops.part(registry._payload(a), registry._payload(b), scalar=True))
    assert result.support_true == pytest.approx(expected) and result.support_false == 0
    assert result.result.domain == "conceptual-containment"


def test_budget_cutoff_and_missing_identity_are_unknown_with_diagnostics():
    cs, (a, b, c), reasoner = _world()
    cs.add_whole(a[1], b)
    cs.add_whole(b[1], c)
    result = reasoner.evaluate(QuerySpec.from_surface("part", a, c), max_steps=1)
    assert result["posture"] == UNKNOWN
    assert "traversal_limit" in result["incomplete"]
    result = reasoner.evaluate(QuerySpec.from_surface("part", torch.zeros(_D), torch.zeros(_D)))
    assert result["posture"] == UNKNOWN
    assert "unbound_concept_reference" in result["incomplete"]


@pytest.mark.large_memory
def test_actual_model_entry_and_checkpoint_keep_taxonomy_identity(tmp_path):
    from test_ltm_consolidation import _make_model
    from test_thought_model_fixture import thought_config
    import xml.etree.ElementTree as ET
    config = thought_config(tmp_path)
    # The base consolidation fixture has only order zero. Both native
    # endpoints here are classes over individuals and need order one.
    document = ET.parse(config)
    document.find('architecture/conceptLayers').text = '2'
    document.write(config)
    source = _make_model(config)
    from test_thought_model_fixture import force_requested_thought
    force_requested_thought(source)
    restored = None
    try:
        source.reasoning_iterations = source.attention_budget = 128
        cs = source.conceptualSpace
        assert source.symbolSpace.ltm_store.parts is cs._concept_allocator.parts
        bases = tuple(cs.new_concept() for _ in range(2))
        for base in bases:
            force_order(cs, base, 0)
        a, b = (('sym', class_over(cs, [('sym', base)]))
                for base in bases)
        for ref in (a, b):
            cs._csw_concept_row(cs._concept_source_order(ref[1]), ref[1])
        from test_thought_model_fixture import trusted_premises
        trusted_premises(cs, a, b)
        relation = cs._concept_allocator.parts.add(a[1], b[1], truth_plus=1.)
        spec = QuerySpec.from_surface("part", a, b)
        before = source.reason_about(spec, spaces=[])
        assert before.result.domain == 'conceptual-containment'
        assert TruthGroundedReasoner(source).evaluate(spec)['posture'] == TRUE
        path = str(tmp_path / "taxonomy.pt")
        source.save_weights(path)
        restored = _make_model(config)
        force_requested_thought(restored)
        restored.reasoning_iterations = restored.attention_budget = 128
        assert restored.load_weights(path, strict=True, require_match=True)
        assert restored.symbolSpace.ltm_store.parts.contains(relation)
        assert restored.symbolSpace.ltm_store.parts.truth_plus[relation] == 1
        # The geometric judgment survives independently of the native proof.
        after = restored.reason_about(spec, spaces=[])
        assert after.support_true == before.support_true
        assert after.support_false == before.support_false
        path = TruthGroundedReasoner(restored).evaluate(spec)["path"]
        assert path == TruthGroundedReasoner(source).evaluate(spec)["path"]
        assert path[0].owner == ('sym', relation)
        restored.symbolSpace.ltm_store.parts.remove(a[1], b[1])
        assert TruthGroundedReasoner(restored).evaluate(spec)['posture'] == UNKNOWN
        assert restored.reason_about(spec, spaces=[]).support_true == before.support_true
    finally:
        source.End()
        if restored is not None:
            restored.End()
