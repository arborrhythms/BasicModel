"""Read-word object certainty and expectation-selected denotations."""
import math

import pytest
import torch
from nomination_fixtures import recurrent_word

pytestmark = pytest.mark.assessment_rung(1)


def test_88_a_named_objects_radius_is_its_views_and_its_content_is_not_frozen():
    from test_trust_round1 import learned
    from definition_fixtures import agreeing_views
    from ConceptTrust import observe, positive_length
    owner, store, obj, atoms = learned(1)
    word = recurrent_word(owner.interpret, [4], [], form='wug')
    agreeing_views(owner, word)
    # Naming the object sets no radius by hand: it stays its views'.
    before = positive_length(owner, obj)
    assert owner.interpret.define(word, obj)
    assert positive_length(owner, obj) == before
    assert owner.definitions.objects(word) == (obj,)
    assert not owner.is_frozen(obj)
    observe(owner, obj, atoms[1])
    radius = positive_length(owner, obj)
    bank = owner.similarity_codebook
    state = {key: value.clone() for key, value in bank.state_dict().items()}
    bank.load_state_dict(state)
    bank.trust.refresh(obj)
    assert positive_length(owner, obj) == radius


def test_88_a_stated_definition_ties_the_two_and_moves_no_trust():
    """Stating that a word names an object makes the two read each other,
    and no row's trust moves: no trust is held between the word and the
    object, which are tied."""
    from test_trust_round1 import learned
    owner, store, obj, atoms = learned(1)
    word = recurrent_word(owner.interpret, [4], [], form='wug')
    from test_thought_model_fixture import trusted_premises
    trusted_premises(owner, ('sym', word), ('sym', obj))
    before = owner.similarity_codebook.trust.lengths.clone()
    relations = len(store.parts)
    assert owner.interpret.define(word, obj)
    assert owner.interpret.forward(word) == obj
    assert len(store.parts) == relations
    torch.testing.assert_close(owner.similarity_codebook.trust.lengths, before, rtol=0, atol=0)


def test_89_expectation_selects_among_orders_and_is_local_to_the_stream():
    from test_cs_sparse_weights import _cs
    from ConceptSpread import open_prediction
    from types import SimpleNamespace
    owner = _cs(nS=128, order=2, dim=16)
    word = recurrent_word(owner.interpret, [1], [2], form='label')
    low, high = owner.new_concept(order=0), owner.new_concept(order=1)
    for obj in (low, high):
        owner.interpret.define(word, obj)
    model = SimpleNamespace(_concept_owner=lambda: owner)
    owner._observed_knowing[0, owner._concept_row_of(low), 0] = 1.
    open_prediction(model, torch.tensor([True]))
    assert owner.interpret.denotations(word) == (low, high)
    # The higher-order object is minted over the first order by entries
    # admitted at a random size, each on a side drawn at even odds: the
    # spread reaches its for lane only where an entry is on the for side.
    # The reader chooses among the positively expected objects the highest
    # order; where only the observed low object is expected, it.
    lanes = owner._expected_knowing[0, [owner._concept_row_of(low), owner._concept_row_of(high)], 0]
    assert lanes[0] > 0
    assert owner.interpret.referent(word, batch=0) == (high if lanes[1] > 0 else low)
    # A controlled spread (the transport, apart from the structure) gives
    # the observed concept positive expectation. The reader consumes only
    # what open_prediction writes, including its order limit.
    import ConceptSpread
    def controlled(owner_, knowing, **kwargs):
        return knowing.new_zeros(knowing.shape[0], owner_.nVectors, 2).index_copy(
            1, torch.arange(knowing.shape[1]), knowing.detach())
    ConceptSpread.expected, kept = controlled, ConceptSpread.expected
    try:
        open_prediction(model, torch.tensor([True]))
    finally:
        ConceptSpread.expected = kept
    assert owner._expected_knowing[0, owner._concept_row_of(low), 0] > 0
    assert owner.interpret.referent(word, batch=0) == low
    assert owner.interpret.referent(word, batch=1) == high
    assert owner.interpret.referent(word, batch=None) == high
    assert owner.interpret.forward(word, batch=0) == low
    assert owner.interpret.forward(word, order=1, batch=0) == high


def test_88_scalar_definition_reads_one_after_the_same_six_views(named_scalar_model):
    model, objects = named_scalar_model
    owner = model._concept_owner()
    store = owner._closed_clause_store()
    for name, obj in objects.items():
        word = owner.interpret.word_for_form(name)
        from WordTies import ties
        tie = ties(owner).get(word, obj)
        assert tie.views == 6 and tie.certainty == 1.
        assert obj in owner.definitions.objects(word)


def test_88_derived_code_reads_do_not_rebuild_definition_index(named_scalar_model, monkeypatch):
    model, objects = named_scalar_model
    owner = model._concept_owner()
    bank, index, parts = owner.similarity_codebook, owner.definitions, owner._closed_clause_store().parts
    assert bank.mereology is not None and not bank.trust.tracked
    form, obj = next(iter(objects.items()))
    word = owner.interpret.word_for_form(form)
    expected = index.objects(word)
    before = {name: getattr(parts, name).clone() for name in ('truth_plus', 'truth_minus', 'activity')}
    calls, rebuild = [], index.rebuild
    def record_rebuild():
        calls.append(1)
        return rebuild()
    monkeypatch.setattr(index, 'rebuild', record_rebuild)
    for _ in range(3):
        bank.lookup_rows([owner._concept_row_of(obj)])
        assert index.objects(word) == expected
    assert calls == []
    for name, value in before.items():
        torch.testing.assert_close(getattr(parts, name), value, rtol=0, atol=0)
    # A new statement in the graph invalidates the same derived index.
    other = owner.new_concept(order=0)
    owner._csw_concept_row(0, other)
    assert owner.interpret.define(word, other)
    assert index.objects(word) == tuple(sorted((*expected, other)))
    assert calls == [1]
    bank.lookup_rows([owner._concept_row_of(obj)])
    assert calls == [1]
    assert calls == [1]


from test_item18_finish import named_scalar_model


def test_89_written_prediction_is_local_across_constructed_streams():
    from types import SimpleNamespace
    from test_priming_energy import _chain_cs
    from ConceptSpread import open_prediction
    owner, parent_row, _ = _chain_cs()
    low, high = (owner.concept_id_at_row(row) for row in (3, parent_row))
    word = recurrent_word(owner.interpret, [1], [2], form='label')
    from test_thought_model_fixture import trusted_premises
    trusted_premises(owner, ('sym', word), ('sym', low), ('sym', high))
    for obj in (low, high):
        owner.interpret.define(word, obj)
    model = SimpleNamespace(_concept_owner=lambda: owner)
    owner._observed_knowing.zero_()
    owner._observed_knowing[0, 3, 0] = 1.
    # Only stream zero presents this reading; stream one keeps its own state.
    present = torch.tensor([True, False])
    import ConceptSpread
    def controlled(owner_, knowing, **kwargs):
        return knowing.new_zeros(knowing.shape[0], owner_.nVectors, 2).index_copy(
            1, torch.arange(knowing.shape[1]), knowing.detach())
    ConceptSpread.expected, kept = controlled, ConceptSpread.expected
    try:
        open_prediction(model, present)
    finally:
        ConceptSpread.expected = kept
    assert owner._expected_knowing[0, 3, 0] > 0
    assert owner._expected_knowing[1, 3, 0] == 0
    assert owner.interpret.referent(word, batch=0) == low
    assert owner.interpret.referent(word, batch=1) == high
    from MemoryLink import Occurrence, member_order
    for stream, concept in enumerate((low, high)):
        assert member_order(owner, Occurrence((), concept=word), stream=stream) == owner._concept_source_order(concept)
