"""Item 2.7 mechanisms; native learning is measured separately."""
import pytest
from Memory import OCCURRENCE, SYMBOL

from test_orders_learned import equality_fixture, event, equal_close
from nomination_fixtures import recurrent_word


def named_individual(cs, store, alloc, name, offset):
    word = recurrent_word(cs.interpret, [offset], [offset + 1], form=name)
    from test_reference_close import known_concept
    first = event(cs, store, offset)
    individual = known_concept(cs, store.slots[store.index_of_row(first)])
    cs.interpret.define(word, individual)
    assert individual != word and alloc.order_of(individual) == 1
    row = store.index_of_row(first)
    from ChainRead import point
    from Memory import OCCURRENCE
    cs.mtm.open(store.occurrence_of(row), kind=individual, native=individual,
                when=offset, value=point(store, (OCCURRENCE, first)))
    return individual


def symbol_equality(cs, store, left, right):
    from ClauseRow import Clause, Composition, predicate_identity
    from Meaning import ConceptualMeaning
    from ChainRead import point
    from Memory import SYMBOL
    operands = tuple(Composition(point(store, (SYMBOL, value)), reference=value,
        word_id=value, order=cs._concept_source_order(value)) for value in (left, right))
    composed = Composition(operands[0].point, operands, operation='equal', order=operands[0].order)
    return store.write_clause(Clause(ConceptualMeaning.from_description(composed.point),
        relation='equal', refs=(left, predicate_identity('equal'), right),
        composition=composed, order=composed.order), evidence=(1., 0.))


def test_repeated_equality_records_members_without_naming_a_kind():
    from Memory import SYMBOL
    cs, store, alloc = equality_fixture()
    left = named_individual(cs, store, alloc, 'alpha', 1)
    other = named_individual(cs, store, alloc, 'beta', 4)
    third = named_individual(cs, store, alloc, 'gamma', 7)
    word = recurrent_word(cs.interpret, [5], [6], form='category')
    pointer = alloc.singleton_values.data_ptr()
    symbol_equality(cs, store, left, word)
    assert alloc.order_of(word) == 0
    # One witness names no object yet: interpret reads None.
    assert cs.interpret.forward(word) is None
    symbol_equality(cs, store, other, word)
    assert not cs.definitions.objects(word)
    symbol_equality(cs, store, third, word)
    assert cs.interpret.forward(word) is None
    assert alloc.order_of(word) == 0
    for member in (left, other, third):
        assert alloc.parts.find(member, word) is not None
    assert alloc.singleton_values.data_ptr() == pointer


@pytest.mark.parametrize('member_first', (False, True))
def test_an_unbound_label_keeps_first_witnesses_of_different_orders_independent(member_first):
    cs, store, alloc = equality_fixture()
    word = recurrent_word(cs.interpret, [5], [6], form='category')
    individual = named_individual(cs, store, alloc, 'alpha', 1)
    occurrence = event(cs, store, 5)
    before = alloc.next_id - len(alloc.parts)
    calls = (lambda: symbol_equality(cs, store, individual, word),
             lambda: equal_close(cs, store, occurrence, word))
    for close in calls if member_first else reversed(calls):
        close()
    assert alloc.next_id - len(alloc.parts) == before
    assert cs.interpret.forward(word) is None and alloc.order_of(word) == 0
    assert not alloc.singleton_members
    assert alloc.parts.find(individual, word) is not None
    assert alloc.parts.find((OCCURRENCE, occurrence), (SYMBOL, word)) is not None
