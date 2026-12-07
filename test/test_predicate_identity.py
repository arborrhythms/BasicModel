"""AK: closing and thought use the same row-free predicate identity and point."""
from reading_fixtures import application
import pytest
import torch
from order_fixtures import force_order

from ClauseRow import predicate_identity
from reading_fixtures import finish_reading
from Language import Grammar
from Queries import GrammaticalThoughtRegistry
from Understanding import Reading
from test_cs_symbol_table import _cs
from test_clause_acceptance import SentenceFixture
from test_sentence_identity import inventory


@pytest.mark.parametrize('relation', ['part', 'implies'])
@pytest.mark.parametrize('component', ['reference', 'point'])
def test_closing_and_registry_share_predicate(monkeypatch, relation, component):
    f = SentenceFixture(monkeypatch)
    tree = (('part', 'cat', 'animal') if relation == 'part' else
            ('implies', application('runs', 'cat'), application('sleeps', 'dog')))
    clause = f.clause(tree)
    written = {}
    row = f.store.write_clause(clause, written_rows=written)
    # The predicate belongs to the live grammatical view; the stored pair
    # has only its two tagged operands.
    stored = written['meaning', id(clause)]
    reference = f.registry.clause_reference(relation)
    if component == 'reference':
        assert stored.role_refs[1] == reference == ('sym', predicate_identity(relation))
    else:
        assert torch.equal(stored.roles[1], f.registry._payload(reference))
    if relation == 'part':
        question = f.registry.form('part', ('sym', f.noun('cat')), ('sym', f.noun('animal')))
        assert stored.role_refs == question.role_refs
        assert torch.equal(stored.roles[1], question.roles[1])
        assert f.registry.signature_for(question).operation.semantic_id == 'part'


def test_registry_allocates_no_inventory_rows_for_part_or_implies(monkeypatch):
    f = SentenceFixture(monkeypatch)
    for relation in ('part', 'implies'):
        reference = f.registry.clause_reference(relation)
        assert f.cs._concept_row_of(reference[1]) is None
        assert reference[1] not in f.cs._concept_allocator.concepts
    assert 'grammatical-vp:conceptual-taxonomy:part' not in f.cs._frozen_named
    assert 'clause:implies' not in f.cs._frozen_named


def test_full_inventory_still_installs_and_forms_part_question():
    cs = _cs()
    operands = []
    while True:
        try:
            cid = cs.new_concept()
            force_order(cs, cid, 0)
            cs._csw_concept_row(0, cid)
            operands.append(('sym', cid))
        except RuntimeError as error:
            assert 'concept order 0 capacity exhausted' in str(error)
            break
    assert len(operands) >= 2
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    before = inventory(cs)
    names = dict(getattr(cs, '_frozen_named', {}))
    registry = GrammaticalThoughtRegistry.install(cs, grammar)
    question = registry.form('part', *operands[:2])
    assert question.role_refs == (operands[0], ('sym', predicate_identity('part')), operands[1])
    assert registry.signature_for(question).operation.semantic_id == 'part'
    assert inventory(cs) == before
    assert getattr(cs, '_frozen_named', {}) == names


@pytest.mark.parametrize('relation', ['part', 'implies'])
@pytest.mark.parametrize('use_registry', [False, True])
def test_first_three_slot_predicate_occurrence(monkeypatch, relation, use_registry):
    f = SentenceFixture(monkeypatch)
    left = f.store.write_clause(f.clause(application('runs', 'cat')))
    right = f.store.write_clause(f.clause(application('sleeps', 'dog')))
    reference = f.registry.clause_reference(relation)
    point = f.registry._payload(reference)
    leaves = torch.stack((f.store.slots[left], point, f.store.slots[right]))
    from Occurrence import operand_name
    refs = torch.tensor([operand_name(f.store.row_name(left)), reference[1], operand_name(f.store.row_name(right))])
    entry = Reading(rows=torch.full((3,), -1), word_rows=torch.full((3,), -1),
        word_ids=torch.full((3,), -1), activations=torch.ones(3), leaves=leaves,
        actions=torch.tensor([[0, -1, 0], [0, -1, 1], [0, -1, 2]]),
        targets=torch.tensor([-1]), end_state=leaves, concept_ids=refs)
    before = dict(f.cs._csw_rows)
    clause = finish_reading(f.language, entry, registry=f.registry if use_registry else None)
    row = f.store.write_clause(clause)
    assert f.store.parts.refs.shape[-1] == 2
    arguments = f.store.row(row)['refs'].tolist()
    assert reference[1] not in arguments
    from Memory import OCCURRENCE
    assert f.store.parts.ref_kinds[row[1]].tolist() == [OCCURRENCE, OCCURRENCE]
    assert arguments == [f.store.row_name(source) for source in (left, right)]
    for role, source in zip((0, 2), (left, right)):
        torch.testing.assert_close(f.store.slots[source], leaves[role])
    assert dict(f.cs._csw_rows) == before
    assert f.cs._concept_row_of(reference[1]) is None
