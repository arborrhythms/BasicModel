"""Declared, independent sensory premises for tests of the sparse reader."""
import torch


def declare_rows(owner, rows):
    """Give each requested sensory row a separate concept, without any ties."""
    basic = owner.basic_percepts
    for row in rows:
        if owner.concept_of_basic_percept(row) is not None:
            continue
        kind = ('place' if row in basic.place_rows else 'thing' if row in basic.things else 'value')
        cid = owner.new_concept(order=0)
        owner._concept_allocator.symbol_types.setdefault(cid, set()).add(kind)
        owner.bring_concept(row, owner._csw_concept_row(0, cid))


def declare_numeric(model, inputs):
    """Install the independent sensory vocabulary assumed by an inverse test."""
    owner = model._concept_owner()
    with torch.no_grad():
        model.numeric_percepts.read(inputs)
    model._flush_partspace_promotions()
    declare_rows(owner, sorted(owner.basic_percepts.promoted_rows))
    owner.admit_pending()
    owner.clear_delay()


def declare_collection(owner, word, percept, *, obj=None):
    """An explicitly stated collection for tests of its bounds and readout."""
    from PerceptCollections import collect
    from WordTies import ties
    if obj is None:
        obj = owner.new_concept(order=0)
        alloc = owner._concept_allocator
        alloc.individuals.add(obj)
        alloc.symbol_types.setdefault(obj, set()).update(('concept', 'object', 'percept_collection'))
        row = owner._csw_concept_row(0, obj)
        owner.similarity_codebook.trust.allocated[row] = False
        collect(owner, row, (percept,))
        ties(owner).origin[obj] = word
    assert owner.interpret.define(word, obj)
    return obj
