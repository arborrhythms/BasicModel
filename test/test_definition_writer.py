"""Thinking §52 item 109: only explicitly named pairs are definitions: a
word and the object stated for it read each other, and no relation row
names anything."""
from copy import deepcopy
from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

from ClauseRow import Clause, Composition
from Definitions import DefinitionIndex
from Meaning import ConceptualMeaning
from test_clause_acceptance import SentenceFixture
from nomination_fixtures import recurrent_word


def _setup(monkeypatch):
    f = SentenceFixture(monkeypatch)
    first, second = f.noun('first'), f.noun('second')
    word = recurrent_word(f.cs.interpret, [81], [], form='later')
    genuine = f.cs.new_concept()
    f.cs.add_part(genuine, 81)
    f.cs._csw_concept_row(0, genuine)
    return f, word, first, second, genuine


def _chain(f, word, original, pair):
    left = Composition(f.registry._payload(('sym', original)), reference=original)
    right = Composition(torch.eye(f.store.nDim)[3], reference=word, word_id=word)
    point = torch.maximum(left.point, right.point)
    term = Composition(point, (left, right), operation='part', formal_name='part')
    clause = Clause(ConceptualMeaning.from_description(point), point=point, composition=term)
    row = f.store.write_clause(clause, evidence=pair)
    assert row[0] == 'sym'
    return row[1]


def _view(index):
    return {word: (index.objects(word), index.description(word)) for word in tuple(index.word_ids)}


@pytest.mark.parametrize('order', tuple(permutations(('first', 'second', 'name'))))
def test_incremental_index_equals_rebuild_in_every_write_order(monkeypatch, order):
    f, word, first, second, genuine = _setup(monkeypatch)
    named = False
    for operation in order:
        if operation == 'name':
            f.cs.interpret.define(word, genuine)
            named = True
        else:
            # Reorder the same row writes, independent of whether a later
            # grammar close can now compress its already-defined operands.
            f.store.parts.add(first if operation == 'first' else second, word,
                              truth_plus=1.)
        fresh = DefinitionIndex(f.cs._concept_allocator)
        assert _view(f.cs.definitions) == _view(fresh)
        assert f.cs.definitions.objects(word) == ((genuine,) if named else ())


@pytest.mark.parametrize('pair', ((0., 0.), (0., 1.), (1., 0.)))
def test_late_descriptor_keeps_only_the_explicitly_named_object(monkeypatch, pair):
    f, word, first, _, genuine = _setup(monkeypatch)
    row = _chain(f, word, first, pair)
    saved = {name: value.clone() for name, value in f.store.parts.row(row).items()}
    assert f.cs.definitions.objects(word) == ()
    f.cs.interpret.define(word, genuine)
    assert f.cs.definitions.objects(word) == (genuine,)
    f.cs.definitions.rebuild()
    assert f.cs.definitions.objects(word) == (genuine,)
    assert f.cs.definitions.words(first) == (f.words['first'][0],)
    for name, value in saved.items():
        torch.testing.assert_close(f.store.parts.row(row)[name], value, rtol=0, atol=0)


def test_define_states_the_mutual_reading_and_writes_no_relation_row(monkeypatch):
    f, word, first, _, _ = _setup(monkeypatch)
    _chain(f, word, first, (0., 0.))
    original = f.store.parts.add
    calls = []
    def add(*args, **kwargs):
        calls.append(args[:2])
        return original(*args, **kwargs)
    monkeypatch.setattr(f.store.parts, 'add', add)
    assert f.cs.interpret.define(word, first)
    assert calls == []
    assert f.cs.definitions.objects(word) == (first,)
    store = f.cs._concept_allocator.layer(0)
    rows = f.cs._concept_row_of(word), f.cs._concept_row_of(first)
    assert rows[1] in store.mutual(rows[0]) and rows[0] in store.mutual(rows[1])


def test_a_named_pair_needs_no_authority_and_forgetting_it_unnames_it(monkeypatch):
    from definition_fixtures import forget_definition
    f, word, _, _, genuine = _setup(monkeypatch)
    assert f.cs.interpret.define(word, genuine)
    f.cs.definitions.rebuild()
    assert f.cs.definitions.objects(word) == (genuine,)
    forget_definition(f.cs, word, genuine)
    assert f.cs.definitions.objects(word) == ()
    assert f.cs.interpret.forward(word) is None


def _checkpoint_model(cs):
    from Models import BaseModel
    model = BaseModel()
    model.name = 'DefinitionWriterCheckpoint'
    model.spaces, model.conceptualSpaces, model.wholeSpace = [], [cs], None
    return model


def test_old_definition_checkpoint_raises_before_any_allocator_mutation(monkeypatch):
    f, _, _, _, _ = _setup(monkeypatch)
    model = _checkpoint_model(f.cs)
    before = model._collect_structural_extras()
    saved = deepcopy(before['conceptual_spaces'][0]['allocator'])
    assert 'named_identities' not in saved
    saved['named_identities'] = {}
    saved['placement'] = {}
    saved['word_forms'] = {}
    alloc = f.cs._concept_allocator
    placement, forms = dict(alloc.concepts), deepcopy(alloc.word_forms)
    rows = {name: value.clone() for name, value in alloc.parts.state_dict().items()}
    with pytest.raises(ValueError, match='definition rows'):
        model._restore_allocator_extras(f.cs, saved)
    assert alloc.concepts == placement and alloc.word_forms == forms
    for name, value in rows.items():
        torch.testing.assert_close(alloc.parts.state_dict()[name], value, rtol=0, atol=0)


def test_old_definition_checkpoint_raises_before_materializing_an_allocator():
    from Models import BaseModel
    calls = []
    cs = SimpleNamespace(_concept_tables=lambda: calls.append('materialized'))
    with pytest.raises(ValueError, match='definition rows'):
        BaseModel()._restore_allocator_extras(cs, {'word_descriptions': {7: {'forms': ('later',)}},
                                                   'named_identities': {7: {8}}})
    assert calls == []


def test_checkpoint_load_does_not_backfill_names_from_generic_rows(monkeypatch):
    f, word, first, _, genuine = _setup(monkeypatch)
    _chain(f, word, first, (1., 0.))
    f.cs.interpret.define(word, genuine)
    model = _checkpoint_model(f.cs)
    saved = model._collect_structural_extras()
    model._restore_structural_extras(saved)
    assert f.cs.definitions.objects(word) == (genuine,)
    assert f.cs.definitions.words(first) == (f.words['first'][0],)
    assert f.store.parts.find(first, word) is not None
