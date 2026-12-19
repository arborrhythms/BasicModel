from definition_fixtures import class_over
"""Structural operator faces and boundary thought use the same native VP."""
from Memory import Ideas
from order_fixtures import force_order
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from Language import Grammar
from Memory import LTM0
from Meaning import ConceptualMeaning
from Queries import GrammaticalThoughtRegistry, ThoughtTaxonomyCapability
from test_cs_symbol_table import _cs
from test_query_vp_boundaries import _context


def _world(grammar_file='complete.grammar'):
    cs = _cs()
    grammar = Grammar()
    grammar.load_from_grammar_file(grammar_file)
    registry = GrammaticalThoughtRegistry.install(cs, grammar)
    base = cs.new_concept()
    force_order(cs, base, 0)
    a = ('sym', class_over(cs, [('sym', base)]))
    b = ('sym', cs.new_concept())
    cs._csw_concept_row(cs._concept_source_order(a[1]), a[1])
    force_order(cs, b[1], 0)
    cs._csw_concept_row(0, b[1])
    cs.add_whole(a[1], b)
    return cs, registry, a, b, _context(cs)


def test_compose_query_and_converse_faces_share_the_same_canonical_vp():
    from ClauseRow import predicate_identity
    from References import symbol_code
    cs, registry, a, b, context = _world()
    assertion = registry.form('part', a, b)
    question = registry.form('part', a, b)
    converse = registry.form('whole', b, a)
    assert isinstance(question, ConceptualMeaning)
    assert question.metadata() == assertion.metadata() and 'mode' not in question.metadata()
    assert question.role_mask.tolist() == [True, True, True]
    assert question.role_refs[0] == a and question.role_refs[2] == b
    assert question.role_refs == assertion.role_refs == converse.role_refs
    torch.testing.assert_close(question.roles, assertion.roles)
    torch.testing.assert_close(question.roles, converse.roles)
    vp = question.role_refs[1]
    assert vp[0] == 'sym'
    assert vp[1] == predicate_identity('part')
    assert cs._concept_row_of(vp[1]) is None
    torch.testing.assert_close(question.roles[1], symbol_code(vp[1], cs.outputShape[-1], 0, 0))


def test_execution_is_derived_from_middle_vp_and_retains_the_proposition():
    cs, registry, a, b, context = _world()
    question = registry.form('part', a, b, scope={'place': 'workshop'})
    result = registry.execute(question, context)
    from Layers import Ops
    expected = float(Ops.part(registry._payload(a), registry._payload(b), scalar=True))
    assert result.support_true == pytest.approx(expected)
    assert result.request.scope == (('place', 'workshop'),)
    assert registry.execute(registry.form('part', b, a), context).support_true == pytest.approx(float(Ops.part(registry._payload(b), registry._payload(a), scalar=True)))
    negated = registry.execute(replace(question, polarity=False), context)
    assert negated.support_false == pytest.approx(expected) and negated.support_true == 0


def test_assertive_or_unrecognized_vp_does_not_execute_a_query(monkeypatch):
    cs, registry, a, b, context = _world()
    # Surface mode does not control a permitted operation; VP identity does.
    assert registry.execute(registry.form('part', a, b), context).semantic_id == 'part'
    question = registry.form('part', a, b)
    monkeypatch.setattr(ThoughtTaxonomyCapability, 'evidence', lambda *a, **k: pytest.fail('executed'))
    with pytest.raises(ValueError, match='VP|relation|registered'):
        registry.execute(replace(question, role_refs=(a, a, b)), context)


def test_open_taxonomy_roles_use_the_same_vp_without_fabricating_an_operand():
    cs, registry, a, b, context = _world()
    # The two directions are read from the taxonomy at an open argument.
    limits = dict(max_nodes=context.max_nodes, max_records=context.max_records,
                  max_expansions=context.max_expansions, work=context.work)
    assert context.taxonomy.neighbors(b, direction='down', **limits)['value'][0]['reference'] == a
    assert context.taxonomy.neighbors(a, direction='up', **limits)['value'][0]['reference'] == b


def test_forming_candidates_does_not_mint_or_write_memory_after_setup():
    cs, registry, a, b, context = _world()
    placement = dict(cs._concept_allocator.concepts)
    named = dict(cs._frozen_named)
    records = tuple(cs._concept_allocator._layers[0].constituents(a[1]))
    registry.form('part', a, b)
    registry.form('whole', b, a)
    registry.form('recall', registry.form('part', a, b))
    assert cs._concept_allocator.concepts == placement
    assert cs._frozen_named == named
    assert tuple(cs._concept_allocator._layers[0].constituents(a[1])) == records


def test_unary_end_read_keeps_full_description_through_an_existing_occurrence():
    cs, registry, a, b, _ = _world()
    store = Ideas(cs.nDim, percept_width=0, capacity=1024, relation_capacity=8192, address_domain='stm-v1', working=True)
    description = ConceptualMeaning.from_description(torch.arange(1., cs.nDim + 1.) / cs.nDim)
    description = replace(description, scope={'place': 'workshop'}, role_refs=(a, None, None))
    index = store.append_meaning(description, trust=.75)
    context = _context(cs, store=store)
    reference = store.occurrence_of(index)
    # Addressed trust and its complete description belong to the LTM read.
    def read(reference):
        return context.ltm.end_evidence(reference, max_records=context.max_records, work=context.work)
    result = read(reference)
    assert result['trust'] == pytest.approx(.75)
    torch.testing.assert_close(result['value'].roles, description.roles)
    assert result['value'].scope == description.scope and len(store) == 1
    inline = registry.form('recall', description, context=context)
    assert inline.constituents[0] is description and len(store) == 1
    second = store.append_meaning(description, trust=0.)
    result = read(store.occurrence_of(second))
    assert result['occurrence'] == store.occurrence_of(second) and result['trust'] == 0
    assert read(reference)['trust'] == pytest.approx(.75)
    torch.testing.assert_close(result['value'].roles, description.roles)
    assert result['value'].scope == description.scope


def test_missing_vp_binding_fails_without_lazy_reinstallation(existence_grammar):
    cs, registry, a, b, context = _world(grammar_file=existence_grammar)
    question = registry.form('exist', a)
    # Simulate a missing native record in an incomplete structural restore.
    del cs._concept_allocator.concepts[question.role_refs[1][1]]
    placement = dict(cs._concept_allocator.concepts)
    with pytest.raises(ValueError, match='unavailable|retired|VP'):
        registry.form('exist', a)
    assert cs._concept_allocator.concepts == placement
