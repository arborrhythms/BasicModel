from definition_fixtures import class_over
"""Preserved evidence contracts from the retired 61 frame-kernel tests."""
from dataclasses import replace

import pytest
import torch

from Memory import LTM0
from test_cs_symbol_table import _cs
from order_fixtures import force_order
from test_thought_model_fixture import model_for


def _world():
    cs = _cs()
    bases = tuple(cs.new_concept() for _ in range(4))
    for index, base in enumerate(bases):
        force_order(cs, base, 0)
        row = cs._csw_concept_row(0, base)
        with torch.no_grad():
            cs.similarity_codebook.W[row].copy_(torch.eye(cs.nDim)[index])
    refs = tuple(('sym', class_over(cs, [('sym', base)]))
                 for base in bases)
    for index, ref in enumerate(refs):
        row = cs._csw_concept_row(cs._concept_source_order(ref[1]), ref[1])
        with torch.no_grad():
            cs.similarity_codebook.W[row].copy_(torch.eye(cs.nDim)[index])
    store = LTM0(16, capacity=32)
    model = model_for(cs, store)
    return model, model.grammatical_thoughts, store, refs


@pytest.mark.parametrize('hops', [1, 2, 3])
def test_direct_and_depth_one_two_chains_keep_native_premises(hops):
    from IntensionProcess import extend_row, graph_overlap
    from test_cs_sparse_weights import _cs, _mint_row
    from symbol_fixtures import only_stated, weigh
    cs = _cs(nS=16, order=hops + 1, dim=64)
    rows = [_mint_row(cs, level, 7000 + level) for level in range(hops + 1)]
    isolated = _mint_row(cs, 0, 7500)
    for child, parent in zip(rows, rows[1:]):
        weigh(cs, cs.add_concept_edge(parent, child), 1.)
        only_stated(cs._concept_allocator.layer(0), parent)
    upward = extend_row(cs, rows[0])
    downward = extend_row(cs, rows[-1])
    assert upward[rows[-1], 0, 0, 0] > 0 and downward[rows[0], 0, 0, 0] > 0
    assert graph_overlap(upward, downward)['score'].item() > 0
    assert graph_overlap(upward, extend_row(cs, isolated))['score'].item() == 0

    # The public proof adapter also retains the precise premise path.
    model, registry, store, refs = _world()
    for a, b in zip(refs[:hops], refs[1:hops + 1]):
        model.conceptualSpace.add_whole(a[1], b)
    from reasoning import QuerySpec, TruthGroundedReasoner
    reasoner = TruthGroundedReasoner(model)
    query = QuerySpec.from_surface('part', refs[0], refs[hops])
    proof = reasoner.evaluate(query)
    assert len(proof['path']) == hops
    assert proof['posture'] == 'TRUE' and proof['support_true'] == 1
    assert len(store) == 0
    assert (store.parts.find(refs[0][1], refs[hops][1]) is not None) == (hops == 1)
    store.parts.remove(refs[0][1], refs[1][1])
    assert reasoner.evaluate(query)['posture'] == 'UNKNOWN'


@pytest.mark.parametrize('cycle', [False, True])
def test_dead_end_and_cycle_terminate_unknown_without_speculative_ltm(cycle):
    from reasoning import QuerySpec, TruthGroundedReasoner
    model, registry, store, (a, b, c, _d) = _world()
    model.conceptualSpace.add_whole(a[1], b)
    if cycle:
        model.conceptualSpace.add_whole(b[1], a)
    result = TruthGroundedReasoner(model).evaluate(QuerySpec.from_surface('part', a, c))
    assert result['posture'] == 'UNKNOWN' and result['support_true'] == 0
    assert result['edges_expanded'] <= 2 and not result['path']
    assert len(store) == 0 and store.parts.find(a[1], c[1]) is None


def test_budget_exhaustion_is_bounded_unknown_with_diagnostic():
    model, registry, store, (a, b, _c, _d) = _world()
    model.conceptualSpace.add_whole(a[1], b)
    model.attention_budget = 1
    result = model.reason_about(registry.form('part', a, b))
    assert result.posture == 'UNKNOWN'
    assert 'work_budget' in result.evidence['incomplete']
    assert result.work.spent == 1 and len(store) == 0
    assert store.row(('sym', store.parts.find(a[1], b[1])))['evidence'] == (1., 0.)


def test_concluding_without_evidence_is_illegal_while_work_remains(monkeypatch):
    model,registry,store,(a,b,_,_)=_world()
    monkeypatch.setattr(model,'_choose_selected_thought_action',lambda *_a,**_k:None)
    # ``part`` has no open-role form: a part question with its whole open.
    from ThoughtReferences import with_slots
    closed = registry.form('part', a, b)
    opened = with_slots(replace(closed, role_refs=(a, closed.role_refs[1], None),
        role_mask=torch.tensor([True, True, False])), (('referent', 2),), pair=(0., 0.))
    with pytest.raises(ValueError,match='cannot conclude'):
        model.reason_about(opened)
    assert len(store)==0


@pytest.mark.parametrize('trusts', [(-.8,), (.8, -.7)])
def test_world_refutation_or_conflict_never_closes_taxonomy_false(trusts):
    model, registry, store, (a, b, _c, _d) = _world()
    for trust in trusts:
        from Meaning import ConceptualMeaning
        store.append_meaning(ConceptualMeaning.from_description(
            (registry._payload(a) + registry._payload(b)) / 2),  trust=trust)
    # The registered part relation reads conceptual containment only; the
    # world rows neither support nor refute it.
    from Layers import Ops
    expected = float(Ops.part(registry._payload(a), registry._payload(b), scalar=True))
    result = model.reason_about(registry.form('part', a, b))
    assert result.support_true == pytest.approx(expected)
    assert result.support_false == 0
    assert result.posture == ('TRUE' if expected >= .5 else 'UNKNOWN')


@pytest.mark.parametrize('positive,negative,posture', [(.8, .7, 'BOTH'), (.8, .1, 'TRUE'), (0, 0, 'UNKNOWN')])
def test_complete_fact_end_reads_preserve_conflicting_and_mixed_degrees(positive,negative,posture):
    from Meaning import ConceptualMeaning
    from QueryWork import QueryWorkBudget
    from Models import SelectedThoughtResult
    model,registry,store,(a,b,_,_)=_world()
    meaning=ConceptualMeaning.from_description(registry._payload(a))
    first=len(store)
    store.append_meaning(meaning,evidence=(positive,negative))
    # The same kept idea now has one immutable signed row per nonzero lane.
    # Read each addressed occurrence; an address alone is no region query.
    poles=[0.,0.]
    with model._query_boundary_scope((0,)):
        for index in range(first,len(store)):
            context=model._thought_grammar_context(meaning,row=0,work=QueryWorkBudget(32),continuation=None)
            # An addressed occurrence's poles are an LTM end read.
            result=context.ltm.end_evidence(store.occurrence_of(index),
                max_records=context.max_records,work=context.work)
            poles=[max(poles[0],result['support_true']),max(poles[1],result['support_false'])]
    assert poles == pytest.approx((positive,negative))
    result = SelectedThoughtResult(meaning=meaning,
        evidence=dict(support_true=poles[0], support_false=poles[1]),
        work=QueryWorkBudget(32), records=())
    assert result.posture == posture


def test_supplied_mechanism_walk_uses_one_controller_at_every_level(monkeypatch):
    model,registry,store,(a,b,_,_)=_world()
    model.conceptualSpace.add_whole(a[1],b)
    from test_thought_answer_adapters import _open_goal
    from meaning_fixtures import replay_thought_plan
    query=_open_goal(model, registry, a, b)
    from itertools import chain, repeat
    replay_thought_plan(model, monkeypatch, chain(['ask'], repeat('recall')))
    result=model.reason_about(registry.form('ask',query))
    operations = [(r.level,r.operation) for r in result.records if r.kind=='thought']
    assert operations[0] == (0,'ask')
    assert set(operations[1:]) == {(1,'recall')}
    assert any(r.kind == 'return' for r in result.records)
    assert not hasattr(model,'selected_thought_choosers')
    assert model._selected_thought_chooser(query) is model.shared_grammar


def test_public_disabled_budget_never_opens_an_episode():
    model, registry, store, (a, b, _c, _d) = _world()
    model.attention_budget = 0
    query = registry.form('part', a, b)
    assert model.reason_about(query) is model.think_about(query) is None
    assert not model._what_memory().thought_history()
    assert len(store) == 0
