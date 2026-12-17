"""LTM2 has one relation, with readings supplied by native argument types."""
import torch
import pytest

from Layers import ConceptAllocator
from Memory import LTM1, SYMBOL, RELATION


def test_taxonomy_and_nested_relations_share_symbol_rows():
    alloc = ConceptAllocator()
    x, y, z = (alloc.new_concept() for _ in range(3))
    alloc.add(y, 'part', ('sym', x))
    inner = alloc.parts.find(x, y)
    assert inner in alloc.concepts
    outer = alloc.parts.add((RELATION, inner), (SYMBOL, z), truth_plus=.7, truth_minus=.2)
    assert alloc.parts.refs[outer].tolist() == [inner, z]
    assert ('sym', x) in alloc.refs(y, 'part')
    assert alloc.parts.refs[inner].tolist() == [x, y]
    assert len(alloc.parts) == 2
    before = outer
    alloc.parts.retain([inner, outer])
    assert alloc.parts.find((RELATION, inner), (SYMBOL, z)) == before
    assert set(alloc.parts.row(inner)) == set(LTM1.columns)
    assert alloc.parts.refs.shape[-1] == 2
    assert not hasattr(alloc.parts, 'rel_type')


def test_sentence_handles_include_new_relations_until_the_next_presentation():
    store = LTM1(16)
    old = store.add(2, 3)
    # The handles are a [capacity] mask of rows on the store's device (21bc807be9).
    def handles():
        return set(store._sentence_handles.nonzero().flatten().tolist())
    with store.sentence_handles():
        new = store.add(3, 4)
        with store.sentence_handles():
            assert handles() == {old, new}
            store.retain([new])
        assert old in handles()
        assert store.find(2, 3) is None
    with store.sentence_handles():
        assert handles() == {new}


def test_pair_rewitnesses_both_lanes_without_a_relation_kind():
    store = LTM1(16)
    first = store.add(2, 3, truth_plus=.7, truth_minus=.1)
    assert store.add(2, 3, truth_plus=.2, truth_minus=.8) == first
    assert len(store) == 1 and float(store.activity[first]) == pytest.approx(.6)
    torch.testing.assert_close(store.truth_plus[first], torch.tensor(.7))
    torch.testing.assert_close(store.truth_minus[first], torch.tensor(.8))
    types = {(SYMBOL, 2): {'situation'}, (SYMBOL, 3): {'situation', 'speech_individual'}}
    assert store.readings(first, types.get) == ('conditional', 'attribution')


def test_part_checkpoint_and_retention_keep_native_addresses():
    store = LTM1(16)
    a = store.add(2, 3, truth_plus=.6)
    b = store.add((RELATION, a), (SYMBOL, 4), truth_minus=.4)
    clone = LTM1(16)
    clone.load_state_dict(store.state_dict())
    import pytest
    with pytest.raises(ValueError, match='dependency'):
        clone.retain([b])
    clone.retain([a, b])
    assert clone.find((RELATION, a), (SYMBOL, 4)) == b
    assert clone.find(2, 3) == a
    torch.testing.assert_close(clone.truth_minus[b], torch.tensor(.4))


def test_definition_cannot_answer_identity_query_with_its_singleton_word():
    from part_fixtures import native_store
    from Queries import ThoughtLTMCapability
    from QueryWork import QueryWorkBudget
    store, (obj, word) = native_store(points=torch.eye(4)[:2])
    owner = store._concept_owner()
    alloc = owner._concept_allocator
    alloc.symbol_types[obj].add('object')
    alloc.symbol_types[word].add('word')
    # A native form is a singleton without being identical to its referent.
    alloc.singletons.add(word)
    edge = store.parts.add(obj, word, truth_plus=1.)
    reader = ThoughtLTMCapability(store=lambda: store, equal=lambda *_: 0., tau_id=.9)
    def query():
        return reader.relation_evidence('equal', ('sym', obj), None,
                                       max_records=16, work=QueryWorkBudget(16))
    assert query()['frames'] == (), 'a DEF edge must not answer with the name of its object'
    assert store.part_row(edge)['readings'] == ('definition',)
    # The same ordered pair with an object singleton has the equality reading.
    alloc.symbol_types[word] = {'concept', 'object'}
    assert query()['frames'][0]['occurrence'] == ('sym', edge)
