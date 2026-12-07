from definition_fixtures import class_over
"""Normal thought credit and evidence cannot regain world-vector shortcuts."""
import pytest
import torch
from Memory import LTM0
from Meaning import ConceptualMeaning
from reasoning import QuerySpec
from test_cs_symbol_table import _cs
from order_fixtures import force_order
from test_thought_model_fixture import model_for


def _part_support(model, x, y):
    from Layers import Ops
    registry = model.grammatical_thoughts
    return float(Ops.part(registry._payload(x), registry._payload(y), scalar=True))


def _setup():
    cs = _cs(nS=128)
    store = LTM0(16, capacity=32)
    model = model_for(cs, store)
    bases = tuple(cs.new_concept() for _ in range(3))
    for base in bases:
        force_order(cs, base, 0)
    refs = tuple(('sym', class_over(cs, [('sym', base)]))
                 for base in bases)
    for ref in refs:
        cs._csw_concept_row(cs._concept_source_order(ref[1]), ref[1])
    return cs, refs, store, model


def test_numeric_world_evidence_cannot_establish_taxonomic_inclusion():
    cs, (a, b, _), store, model = _setup()
    store.append_meaning(ConceptualMeaning.from_description(torch.eye(16)[0]), trust=1)
    # The registered part relation reads conceptual containment; the world
    # row neither supports nor refutes it.
    result = model.reason_about(QuerySpec.from_surface('isPart', a, b))
    assert result.support_true == pytest.approx(_part_support(model, a, b))
    assert result.support_false == 0
    assert len(store) == 1
    # The concluded part read keeps its own conceptual pair on the Part edge.
    assert store.row(('sym', store.parts.find(a[1], b[1])))['evidence'] == pytest.approx(
        (_part_support(model, a, b), 0.))


def test_unrelated_true_episode_cannot_establish_the_next_parent_relation():
    from index_fixtures import terminal_model_index
    cs, (a, b, _), store, model = _setup()
    fact = ConceptualMeaning.from_description(model.grammatical_thoughts._payload(a))
    order = terminal_model_index(model, fact.role_refs)
    row = store.append_meaning(fact, trust=1,
                         evidence=(1., 0.))
    from QueryWork import QueryWorkBudget
    with model._query_boundary_scope((0,)):
        context = model._thought_grammar_context(fact, row=0,
            work=QueryWorkBudget(32), continuation=None)
        # The addressed occurrence's truth is an LTM end read.
        addressed = context.ltm.end_evidence(store.occurrence_of(row),
            max_records=context.max_records, work=context.work)
    assert addressed['support_true'] == 1
    model.symbolSpace.ltm_store=LTM0(16,capacity=32)
    cs._concept_allocator.parts.remove(a[1], b[1])
    result = model.reason_about(QuerySpec.from_surface('isPart', a, b))
    # The true episode does not enter the conceptual part read.
    assert result.support_true == pytest.approx(_part_support(model, a, b))
    assert result.support_false == 0


def test_nested_taxonomy_result_keeps_each_record_source_and_premise_ablation():
    cs, (a, b, c), store, model = _setup()
    cs.add_whole(a[1], b)
    cs.add_whole(b[1], c)
    result = model.reason_about(QuerySpec.from_surface('isPart', a, c))
    assert result.support_true == 1
    path = result.result.evidence['path']
    assert {(edge.part, edge.whole) for edge in path} == {(a, b), (b, c)}
    assert len(store) == 0
    assert store.row(('sym', store.parts.find(a[1],c[1])))['evidence'] == (1.,0.)
    model.symbolSpace.ltm_store=LTM0(16,capacity=32)
    # Remove the derived conclusion as well as its shared-store premises.
    cs._concept_allocator.parts.remove(a[1],c[1])
    cs._concept_allocator.parts.remove(a[1],b[1])
    cs._concept_allocator.parts.remove(b[1],c[1])
    assert model.reason_about(QuerySpec.from_surface('isPart', a, c)).support_true == 0
