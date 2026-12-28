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
def hold(model, found=None, attended=None):
    """Keep the things of this opening, of whatever modality: for each row a
    tuple of ``dict(percept, occurrence, candidate, point, where)``, a thing
    at its place. ``attended`` gives the place attention took in each row
    (:func:`attended`). With nothing given the opening holds no thing."""
    model.__dict__.pop('_opening_things', None)
    model.__dict__.pop('_opening_attended', None)
    if found:
        model._opening_things = dict(found)
    if attended:
        model._opening_attended = dict(attended)


def things(model, stream):
    """The things of ``stream``'s opening, each at its place ``where``: none
    where the row perceives no thing. Nothing above the percepts tells them
    apart by modality; they differ in where they are."""
    return getattr(model, '_opening_things', {}).get(stream, ())


def attended(model, stream):
    """The thing of ``stream``'s opening that attention took, or ``None``
    where it took none of them: a word said with several things is said
    with the one looked at, wherever it lies and whatever else is there."""
    place = getattr(model, '_opening_attended', {}).get(stream)
    return next((thing for thing in things(model, stream) if thing['where'] == place), None)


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
    row = owner.symbol_seat(cid)
    point = owner.similarity_codebook.W.new_zeros(owner.similarity_codebook.W.shape[-1])
    point[:basic.width] = basic.code(percept)
    agreement = float(read(owner, point[None, None])[row][0, 0, 0] >= 1.)
    ties = word_ties(owner)
    if ties.origin.get(int(cid)) == int(word):
        collect(owner, row, (percept,))
    ties.observe(word, cid, agreement)
    return cid


@torch.no_grad()
def responsive_symbols(owner, atoms, *, established_only=False):
    """Rank symbols by the same signed order-zero field as perception.

    A promoted receptive field competes only while live. Established
    readers take precedence over the still distributed candidate pool.
    """
    sigma = getattr(owner, 'order_zero', None)
    if not atoms or sigma is None:
        return ()
    rows = owner._order_zero_rows()
    if not rows:
        return ()
    lanes = sigma.value.new_zeros(len(atoms), 1, 1, 2)
    lanes[:, 0, 0, 0] = 1.
    seats = torch.as_tensor(rows, device=lanes.device)
    poles = owner.order_zero_field(lanes, atoms, seats)[:, 0, 0]
    strength = poles[:, 0] - poles[:, 1]
    live = getattr(sigma, 'rf_live', ())
    if len(live):
        offset = seats - sigma.rf_start
        rf = (offset >= 0) & (offset < len(live))
        strength.masked_fill_(rf & ~live[offset.clamp(0, len(live) - 1)], 0.)
    ranked = strength.argsort(descending=True, stable=True)
    accepted = seats[ranked[strength[ranked] > 0]].tolist()
    start = sigma.full_start
    fixed, candidates = [], []
    for row in accepted:
        symbol = owner.concept_id_at_row(row)
        if symbol is not None:
            pool = start <= row < start + sigma.n_candidates
            (candidates if pool else fixed).append(symbol)
    return tuple(fixed if established_only else fixed + candidates)


def testimony(owner, atom):
    entry = owner.mtm.entries.get(('bp', atom))
    return {} if entry is None else entry.refinement


def witness(owner, atom, forms):
    """Record a kept sensory presentation on its existing MTM occurrence."""
    key = ('bp', atom)
    entry = owner.mtm.entries.get(key)
    if entry is None:
        return
    data = dict(entry.refinement)
    data['presentations'] = data.get('presentations', 0) + 1
    if len(forms) == 1:
        # One isolated form and one sensory extent, witnessed together.
        # Count native bytes while the stem is still learning the unit.
        counts = dict(data.get('joint_units', ()))
        unit = tuple(forms[0])
        counts[unit] = counts.get(unit, 0) + 1
        data['joint_units'] = tuple(counts.items())
    owner.mtm.entries[key] = replace(entry, refinement=data)


def recognized(owner, atom):
    if atom is None:
        return None
    data = testimony(owner, atom)
    # An inference opening alone is no testimony.
    if not data.get('presentations'):
        return None
    entry = owner.mtm.entries[('bp', atom)]
    if entry.symbol is not None and owner.symbol_seat(entry.symbol) is not None:
        return entry.symbol
    symbols = responsive_symbols(owner, [atom])
    return symbols[0] if symbols else None


def members(owner, concept):
    """Read the native witnesses of a retained sensory interpretation."""
    return [entry.refinement['promoted_percept'] for entry in owner.mtm.entries.values()
            if entry.symbol == concept and 'promoted_percept' in entry.refinement]


@torch.no_grad()
def consolidate(owner, *, entries=None):
    """Sleep identifies mutually unique repeated sensory co-occurrences.

    Select existing responsive directions for the two fields. Only their
    reciprocal graph edges and the lexical description are published.
    """
    from collections import defaultdict
    from WordIdentity import text_of
    if getattr(owner, '_online_learning_frozen', False):
        return
    by_form = defaultdict(set)
    by_atom = {}
    for entry in (owner.mtm.entries.values() if entries is None else entries):
        pairs = entry.refinement.get('joint_units')
        if not pairs:
            continue
        atom = entry.refinement['promoted_percept']
        by_atom[atom] = dict(pairs)
        for unit, _ in pairs:
            by_form[unit].add(atom)
    if not by_atom:
        return
    basic = owner.basic_percepts
    identity = basic._identity()
    used = set(owner._word_definition_ids()) | set(owner.definitions.object_ids)
    def reader(atoms, exclude):
        return next((symbol for symbol in responsive_symbols(owner, atoms) if symbol not in exclude), None)
    for atom, pairs in by_atom.items():
        if len(pairs) != 1:
            continue
        unit, count = next(iter(pairs.items()))
        raw = bytes(unit)
        if count < 2 or len(by_form[unit]) != 1 or raw not in identity.word_rows:
            continue
        if owner.interpret.word_for_form(raw) is not None:
            continue
        parts = identity.parts(raw)
        part_rows = set(parts)
        inputs = [row for row in range(len(basic.index))
                  if row not in basic.place_rows and basic.occurrences[row][0]
                  and part_rows.issuperset(basic.occurrences[row][0])]
        obj = reader([atom], used)
        word = reader(inputs, used | {obj})
        if obj is None or word is None:
            continue
        description = dict(forms=(text_of(raw),), parts=(parts,), wholes=(),
                           identity_key=identity.definition_key(raw))
        if owner.interpret.define(word, obj, description=description):
            used.update((word, obj))
            owner.mtm.promote(('bp', atom), obj)
