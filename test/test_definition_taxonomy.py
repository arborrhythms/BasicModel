"""Language testimony and META use the native concept hierarchy."""
from order_fixtures import force_order
import copy
from dataclasses import replace

import pytest
import torch

from Spaces import _concept_alloc_of
from test_word_interpretation import _operator
from reading_fixtures import application, finish_reading
from test_clause_acceptance import SentenceFixture
from definition_fixtures import witness_object
from nomination_fixtures import recurrent_word


def test_part_testimony_symbols_the_parent_one_order_above_the_object():
    cs, interpret = _operator()
    word_cat = recurrent_word(interpret, [7], [1], form='cat')
    cat = witness_object(cs, word_cat)
    word_animal = recurrent_word(interpret, [8], [1], form='animal')
    animal = witness_object(cs, word_animal)
    from definition_fixtures import declared_parent
    parent = declared_parent(cs, cat, animal)
    assert parent != animal
    assert cs._concept_source_order(parent) == cs._concept_source_order(cat) + 1
    assert cat in cs.taxonomy_children(parent)
    assert parent in cs.taxonomy_parents(cat)
    assert parent in cs.word_concepts('animal')
    assert declared_parent(cs, cat, animal) == parent
    assert parent not in cs.definitions.word_ids
    assert word_cat not in cs.taxonomy_children(parent)


def test_definition_rows_generalize_over_several_words_and_objects():
    cs, interpret = _operator()
    first = recurrent_word(interpret, [7], [1], form='bank')
    river = witness_object(cs, first)
    second = recurrent_word(interpret, [8], [1], form='shore')
    money = witness_object(cs, second)
    interpret.define(first, money)
    interpret.define(second, river)
    assert cs.definitions.objects(first) == (river, money)
    assert cs.definitions.deref(first, selected=river) == river
    assert cs.definitions.deref(second, selected=money) == money
    with pytest.raises(ValueError, match='selection'):
        cs.definitions.deref(first)


def test_definition_binding_preserves_ambiguous_objects_until_selection():
    cs, interpret = _operator()
    word = recurrent_word(interpret, [7], [1], form='bank')
    first = witness_object(cs, word)
    second = cs.new_concept()
    force_order(cs, second, 1)
    cs._csw_concept_row(1, second)
    from definition_fixtures import agreeing_views
    agreeing_views(cs, word, second)
    assert interpret.define(word, second) is not None
    assert interpret.forward(word, selected=second) == second
    assert interpret.forward(word, selected=first) == first
    assert cs.definitions.objects(word) == (first, second)


def test_wholespace_taxonomy_payload_is_dropped_instead_of_quarantined():
    cs, _ = _operator()
    with pytest.raises(ValueError, match='version 3'):
        cs.load_vocab_extras({'version': 1, 'taxonomy': {'1': [2, 3]},
                             'taxonomy_parent': {'2': 1}, 'meta_trust': {'1': [1, 0, 0, 0]}})
    assert 'legacy_whole_structure' not in cs.vocab_extras()
    assert not hasattr(cs, '_legacy_whole_structure')




def test_closing_uses_the_ordered_object_parent_and_deduplicates_it():
    from types import SimpleNamespace
    import torch
    from ClauseRow import Clause, attach_clause_index
    from Memory import LTM0
    from Meaning import ConceptualMeaning
    cs, interpret = _operator()
    first = witness_object(cs, recurrent_word(interpret, [7], [1], form='cat'), point=torch.full((cs.nDim,), .3))
    second = cs.new_concept(order=1)
    with torch.no_grad():
        cs.similarity_codebook.W[cs._concept_row_of(second)].fill_(.7)
    interpret.define(recurrent_word(interpret, [8], [1], form='animal'), second)
    # A word with no object stands for itself.
    predicate = recurrent_word(interpret, [9], [1], form='part')
    assert interpret.forward(predicate) is None
    store = LTM0(cs.nDim, capacity=16)
    model = SimpleNamespace()
    attach_clause_index(model, store, cs)
    store._predicate_kind = lambda ref: 'part' if ref == predicate else 'operator'
    source = Clause(ConceptualMeaning(torch.ones(3, cs.nDim), torch.ones(3, dtype=torch.bool)),
                    relation='part', refs=(first, predicate, second), evidence=(1., 0.))
    row = store.write_clause(source)
    assert row == ('sym', store.parts.find(first, second))
    assert store.parts.refs[row[1]].tolist() == [first, second]
    assert first in cs.taxonomy_children(second)
    assert store.write_clause(source) == row
    assert len(store) == 0  # Relations occupy LTM1, never an LTM0 idea seat.
    assert store.parts.contains(row[1])


def test_failed_closing_does_not_leave_a_taxonomy_prefix():
    from dataclasses import replace
    from types import SimpleNamespace
    import torch
    from ClauseRow import Clause, attach_clause_index
    from Memory import LTM0
    from Meaning import ConceptualMeaning
    cs, interpret = _operator()
    left = witness_object(cs, recurrent_word(interpret, [7], [1], form='cat'), point=torch.full((cs.nDim,), .3))
    right = witness_object(cs, recurrent_word(interpret, [8], [1], form='animal'), point=torch.full((cs.nDim,), .7))
    store = LTM0(cs.nDim, capacity=1)
    attach_clause_index(SimpleNamespace(), store, cs)
    source = Clause(ConceptualMeaning(torch.ones(3, cs.nDim), torch.ones(3, dtype=torch.bool)),
                    relation='part', refs=(left, left, right))
    bad = replace(source, children=(source,), refs=(('clause', 0), left, 99999))
    alloc = _concept_alloc_of(cs)
    # A missing concept can retain its owned point under the layout. Use
    # actual relation exhaustion to test the transaction's no-prefix guard.
    alloc.next_id = store.parts.capacity
    before = alloc.next_id, dict(alloc.concepts), alloc.records(right)
    with pytest.raises(OverflowError, match='LTM1'):
        store.write_clause(bad)
    assert before == (alloc.next_id, dict(alloc.concepts), alloc.records(right))
    assert not len(store)






def test_closing_binds_subject_form_to_particular_without_widening_compose_access(monkeypatch):
    from reading_fixtures import resolve_reading_references
    f = SentenceFixture(monkeypatch)
    from chunk_fixtures import record, higher_word
    from ClauseJournal import finish_clause
    member_id = f.noun('cat', order=1)
    higher_word(f, 'cat')
    entry, _, _ = record(f, application('runs', ('lower_unary', 'cat')), leaf_orders=(0,2))
    clause = finish_clause(f.language, entry, registry=f.registry)
    written = {}
    f.store.write_clause(clause, written_rows=written)
    member = clause.children[0]
    occurrence = f.store.occurrence_of(written[id(member)])
    assert member.order == 1
    retained = f.store.raw_meaning_of(written[id(member)]).role_refs[0]
    assert retained == ('sym', member_id)
    assert f.store.order_of_row(written[id(member)]) == f.cs._concept_source_order(retained[1]) == 1
    root = written[id(clause)]
    assert f.store.meaning_of(root).role_refs[0] == occurrence
    # The identity is the occurrence. Composing the particular adds no DEF
    # or inventory object to any of the three existing lexical words.
    for word in ('cat', 'runs'):
        expected = set(f.words[word]) | ({member_id} if word == 'cat' else set())
        assert set(f.cs.word_concepts(word)) == expected
    assert f.cs.interpret.forward(f.words['cat'][0]) == f.noun('cat')


@pytest.mark.parametrize('invalid', ['width', 'capacity'])
def test_referenced_phrase_admission_is_atomic(monkeypatch, invalid):
    from ClauseRow import attach_clause_index
    from Memory import LTM0
    from Meaning import ConceptualMeaning
    f = SentenceFixture(monkeypatch)
    clause = f.clause(('part', 'cat', application('chases', 'mouse')))
    assert clause.refs[2] == ('clause', 0)
    if invalid == 'width':
        child = clause.children[0]
        child = replace(child, point=torch.zeros(f.cs.nDim + 1),
                        meaning=ConceptualMeaning.from_description(torch.zeros(f.cs.nDim + 1)))
        bad_term = replace(clause.composition.children[1], point=torch.zeros(f.cs.nDim + 1))
        clause = replace(clause, children=(child,), composition=replace(
            clause.composition, children=(clause.composition.children[0], bad_term)))
    else:
        # Both relative clauses require native Part handles; exhaust that
        # owner rather than the unrelated narrowed occurrence pool.
        f.cs._concept_allocator.next_id = f.store.parts.capacity
    alloc = _concept_alloc_of(f.cs)
    before = alloc.next_id, copy.deepcopy(alloc.concepts), copy.deepcopy(alloc.relate_idx)
    if invalid == 'width':
        # The layout's documented _fit accepts an operand width and keeps
        # exactly the store-width leading coordinates, without a new row shape.
        f.store.write_clause(clause)
        assert len(f.store) == 1 and f.store.slots.shape[1] == f.cs.nDim
        torch.testing.assert_close(f.store.slots[0], torch.zeros(f.cs.nDim), rtol=0, atol=0)
    else:
        with pytest.raises(OverflowError, match='LTM1'):
            f.store.write_clause(clause)
        assert before == (alloc.next_id, alloc.concepts, alloc.relate_idx)
        assert len(f.store) == 0


def test_selected_anaphor_form_binds_to_its_own_end_particular(monkeypatch):
    f = SentenceFixture(monkeypatch)
    prior = f.store.write_clause(f.clause('cat'))
    entry = f.program(application('rests', 'he'))
    refs = entry.concept_ids.clone()
    from Occurrence import operand_name
    refs[1] = operand_name(f.store.row_name(prior))
    values = entry.leaves.clone()
    values[1] = f.store.point_of_row(int(refs[1]))
    entry = replace(entry, reference_ids=refs, reference_orders=torch.tensor([-1, 1]),
                    reference_values=values)
    clause = finish_reading(f.language, entry, registry=f.registry)
    row = f.store.write_clause(clause)
    assert f.store.meaning_of(row).role_refs[0] == f.store.occurrence_of(prior)
    assert set(f.cs.word_concepts('he')) == set(f.words['he'])
    assert set(f.cs.word_concepts('rests')) == set(f.words['rests'])
    assert f.cs.resolve_word_concept('he', order=1) is None
    assert f.noun('he') in f.cs.word_concepts('he')
