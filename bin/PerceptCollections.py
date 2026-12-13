"""Named order-zero collections of observed basic percepts, for any modality."""
from dataclasses import replace
import torch


def definitions(owner):
    """Each collection's members, ``{row: [(percept, weight)]}``: of the
    basic percepts its row is wired to in the order-zero Sigma, those a
    collection stated (:func:`collect`), each with its signed weight; a
    percept its wiring chose as a neighbour, or one dropped, is no member."""
    alloc = owner._concept_allocator
    rows = {owner._concept_row_of(cid): cid for cid, kinds in alloc.symbol_types.items()
            if 'percept_collection' in kinds and cid not in alloc.retired}
    result = {row: [] for row in rows if row is not None}
    if not result:
        return {}
    oz = owner.__dict__.get('_modules', {}).get('order_zero')
    if oz is None or not hasattr(oz, 'stated'):
        return {}
    for row, percept, weight in owner.order_zero_reads():
        if row in result and bool((oz.stated[row] == percept).any()):
            result[row].append((percept, weight))
    return {row: edges for row, edges in result.items() if edges}


def read(owner, points):
    return {row: read_collection(owner, points, edges)
            for row, edges in definitions(owner).items()}


def read_collection(owner, points, edges):
    basic = owner.basic_percepts
    return basic.read_collection(basic.read_points(points, [p for p, _ in edges]),
                                 points.new_tensor([w for _, w in edges]))


@torch.no_grad()
def collect(owner, row, percepts):
    """Add witnessed basic percepts to one collection and refresh its bounds."""
    for percept in percepts:
        owner.add_concept_feature(row, 'bp', int(percept))
    owner.similarity_codebook.W[row].copy_(code(owner, row))


def code(owner, row):
    edges = definitions(owner)[row]
    point = owner.similarity_codebook.W.new_zeros(owner.similarity_codebook.W.shape[-1])
    bounds = owner.basic_percepts.collection_code([p for p, _ in edges])
    point[:len(bounds)] = bounds
    return point


def objects(owner, word):
    """The objects a word is tied to and not untied from: a tie whose
    certainty fell below the definition threshold no longer names it."""
    from WordTies import ties
    from ConceptTrust import definition_threshold
    alloc, held = owner._concept_allocator, ties(owner)
    least = definition_threshold()
    return tuple(cid for cid in owner.interpret.denotations(word)
                 if 'percept_collection' in alloc.symbol_types.get(cid, ()) and cid not in alloc.retired
                 and (held.get(word, cid) is None or held.certainty(word, cid) >= least))


def words(owner, cid):
    """The words that name object ``cid``: those tied to it at the
    definition threshold or above."""
    from WordTies import ties
    from ConceptTrust import definition_threshold
    return ties(owner).words_of(cid, definition_threshold())


def said_by(owner, cid, words):
    """Of the words defined to object ``cid``, the one it is said by: where
    several words are tied to a percept collection, the word of its most
    certain tie (the first tie among equals); otherwise the words as given."""
    words = tuple(words)
    if len(words) < 2 or 'percept_collection' not in owner._concept_allocator.symbol_types.get(int(cid), ()):
        return words
    from WordTies import ties
    held = ties(owner)
    tied = [word for word in held.words_of(cid) if word in words]
    return tuple(sorted(tied, key=lambda word: -held.certainty(word, cid))[:1])


def holder(owner, percepts):
    """An object that already reads every one of ``percepts`` wholly, or
    ``None``: the first by row of those that do."""
    basic, W = owner.basic_percepts, owner.similarity_codebook.W
    points = W.new_zeros(1, len(percepts), W.shape[-1])
    for i, percept in enumerate(percepts):
        points[0, i, :basic.width] = basic.code(percept)
    held = [row for row, value in sorted(read(owner, points).items())
            if bool((value[0, :, 0] >= 1.).all()) and bool((value[0, :, 1] <= 0.).all())]
    return None if not held else owner.concept_id_at_row(held[0])


@torch.no_grad()
def observe(owner, word, percept, occurrence, *, stream):
    """Retain sensory testimony. Only an existing definition can be updated."""
    from WordTies import ties as word_ties
    basic, pool = owner.basic_percepts, owner.mtm
    existing = objects(owner, word)
    if len(existing) > 1:
        raise ValueError('a word has more than one perceptual definition')
    if not existing:
        key = next((k for k, e in pool.entries.items()
                    if e.refinement.get('defining_word') == word), None)
        observed = pool.entries.get(occurrence)
        when = observed.when if observed is not None else 0
        key = pool.append_path(key, occurrence, kind='percept', when=when, where=None,
                               stream=stream, order=-1, concept=word)
        entry = pool.entries[key]
        members = entry.refinement.get('members', ())
        pool.entries[key] = replace(entry, refinement=dict(entry.refinement, defining_word=word,
            members=tuple(dict.fromkeys((*members, (occurrence, ('bp', percept)))))))
        return None
    cid, = existing
    row = owner._concept_row_of(cid)
    point = owner.similarity_codebook.W.new_zeros(owner.similarity_codebook.W.shape[-1])
    point[:basic.width] = basic.code(percept)
    agreement = float(read(owner, point[None, None])[row][0, 0, 0] >= 1.)
    ties = word_ties(owner)
    if ties.origin.get(int(cid)) == int(word):
        collect(owner, row, (percept,))
    ties.observe(word, cid, agreement)
    return cid
