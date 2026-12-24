"""Word/object binding and taxonomy belong to the native concept inventory."""
import pytest
from Spaces import PropertySpace, _concept_alloc_of
from test_word_interpretation import _operator
from nomination_fixtures import recurrent_word


def test_word_spelling_is_ordered_and_binding_is_idempotent():
    cs, interpret = _operator()
    word = recurrent_word(interpret, [10, 11, 12], [], form='abc')
    from reading_fixtures import supply_object
    obj = supply_object(cs, word)
    assert interpret.forward(word) == obj
    assert recurrent_word(interpret, [10, 11, 12], [], form='abc') == word
    assert interpret.forward(word) == obj
    assert set(cs.concept_parts(word)) == {10, 11, 12}
    assert cs.definitions.deref(word) == obj
    assert recurrent_word(interpret, [12, 11, 10], [], form='cba') != word




def test_two_words_do_not_create_a_sentence_concept():
    cs, interpret = _operator()
    first = recurrent_word(interpret, [10, 11], [], form='ab')
    second = recurrent_word(interpret, [20, 21], [], form='cd')
    objects = interpret.forward(first), interpret.forward(second)
    # No concept reads either word back: each stands for itself, and no
    # concept of the two words together is made to be their object.
    assert first != second
    assert objects == (None, None)
    assert not hasattr(cs, '_joint_concepts')
    assert not hasattr(cs, 'conceptualize_chain')
    assert not hasattr(_concept_alloc_of(cs), 'chain_idx')


def test_taxonomy_and_word_resolution_are_native_not_wholespace_forwarders(monkeypatch):
    cs, interpret = _operator()
    word = recurrent_word(interpret, [10, 11], [], form='ab')
    from reading_fixtures import supply_object
    obj = supply_object(cs, word)
    assert interpret.forward(word) == obj
    monkeypatch.setattr(cs, 'taxonomy_children', lambda *a: pytest.fail('taxonomy walk during translation'))
    assert cs.definitions.deref(word) == obj
    assert not hasattr(PropertySpace, 'taxonomy_children')
    assert not hasattr(PropertySpace, 'insert_meta')
