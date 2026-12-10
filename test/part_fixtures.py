"""Native concept seats and Part edges for isolated storage certificates."""
from order_fixtures import force_order
from types import SimpleNamespace

import torch

from ClauseRow import attach_clause_index
from Memory import LTM0, Ideas
from Spaces import ConceptualSpace
from test_basicmodel import _populate_test_config


def native_store(width=4, capacity=32, points=(), *, percept_width=0, order_limit=None, episodic_concepts=0):
    _populate_test_config(inputDim=width, perceptDim=width, conceptDim=width,
        symbolDim=width, wordDim=width, outputDim=width, nInput=4, nPercepts=4,
        nConcepts=512, nSymbols=512, nWords=512, nOutput=512, nWhere=0, nWhen=0)
    owner = ConceptualSpace([4, width], [512, width], [512, width], order_limit=order_limit)
    owner._model = None  # This isolated store has no attended model field.
    with torch.no_grad():
        owner.similarity_codebook.W.sigmoid_()
    store = (LTM0(width, capacity=capacity, percept_width=percept_width,
                  episodic_concepts=episodic_concepts) if percept_width
             else Ideas(width, capacity=capacity, relation_capacity=8192, address_domain='stm-v1', working=True))
    object.__setattr__(store, '_fixture_owner', owner)
    # The store's rows take the present of a model clock at zero.
    from clock_fixtures import install
    attach_clause_index(install(SimpleNamespace(), 0), store, owner)
    symbols = tuple(symbol(store, point) for point in points)
    return store, symbols


def symbol(store, point, *, types=()):
    owner = store._concept_owner()
    identity = owner.new_concept()
    force_order(owner, identity, 0)
    row = owner._csw_concept_row(0, identity)
    with torch.no_grad():
        owner.similarity_codebook.W[row].copy_(point)
    owner._concept_allocator.symbol_types[identity] = {'concept', *types}
    return identity


def part(store, left, right, *, evidence=(1., 0.), types=()):
    """Supply native arguments explicitly; their identity is never inferred."""
    a, b = (symbol(store, point, types=types) for point in (left, right))
    return store.append_relation(a, b, truth_plus=evidence[0], truth_minus=evidence[1])


def part_references(store):
    """Snapshot occupied Part arguments by stable handle, excluding new rows."""
    return {row: (store.parts.ref_kinds[row].clone(), store.parts.refs[row].clone())
            for row in store.parts.indices().tolist()}


def assert_part_references(store, before):
    for row, (kinds, references) in before.items():
        torch.testing.assert_close(store.parts.ref_kinds[row], kinds, rtol=0, atol=0)
        torch.testing.assert_close(store.parts.refs[row], references, rtol=0, atol=0)


def stored_pair(store, entry):
    """Storage/provenance assertions select the recorded pair explicitly."""
    if isinstance(entry, tuple):
        assert entry[0] == 'sym' and store.parts.contains(entry[1])
        bank, row = store.parts, entry[1]
    else:
        bank, row = store, entry
    return (tuple(map(float, bank.evidence_of(row))) if bank is store
            else (float(bank.truth_plus[row]), float(bank.truth_minus[row])))
