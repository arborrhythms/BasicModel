"""Derived taxonomy and direct word references over native concept records."""
import torch
from Memory import NULL_CONCEPT
from Spaces import _concept_alloc_of


def _inherit_forms(cs, source, target):
    """A grammatical association inherits forms from the definition index."""
    alloc = _concept_alloc_of(cs)
    forms = {form for form, ids in alloc.word_forms.items() if source in ids}
    index = cs._definition_index()
    if index is not None:
        words = (source,) if source in index.word_ids else index.words(source)
        for word in words:
            forms.update(index.description(word)['forms'])
    for form in forms:
        alloc.word_forms.setdefault(form, set()).add(int(target))


def _available(cs, values):
    alloc = _concept_alloc_of(cs)
    values = tuple(dict.fromkeys(map(int, values)))
    if any(cid not in alloc.concepts or cid in alloc.retired for cid in values):
        raise ValueError('taxonomy requires existing native concepts')
    return values


def unbound_label(cs, reference):
    """A lexical form with no denotation has no witnessed object order."""
    from Memory import SYMBOL
    alloc = _concept_alloc_of(cs)
    return (reference[0] == SYMBOL
            and 'word' in alloc.symbol_types.get(reference[1], ())
            and not cs.definitions.objects(reference[1]))


def taxonomy_children(cs, cid):
    alloc = _concept_alloc_of(cs)
    if cid in alloc.retired:
        return []
    return sorted({ref[1] for ref in alloc.refs(cid, 'part')
        if isinstance(ref, tuple) and ref[0] == 'sym' and ref[1] not in alloc.retired})


def taxonomy_parents(cs, cid):
    alloc = _concept_alloc_of(cs)
    return [parent for parent in alloc.concepts if cid in taxonomy_children(cs, parent)]


@torch.no_grad()
def rebuild_ltm_taxonomy(cs, store):
    """Withdraw only edges whose recorded testimony has all been forgotten.

    Native edges (including legacy edges with no provenance) are independent.
    Surviving learned coefficients are preserved, not reinitialized by replay.
    """
    # Part edges are the durable store, so forgetting a separate LTM0
    # occurrence does not erase or re-create its relation evidence.
    meaning = getattr(cs.similarity_codebook, 'mereology', None)
    if meaning is not None:
        meaning.begin_forward()
