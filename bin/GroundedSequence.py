"""Retain observed cross-modal transitions for ordinary sequence replay."""

import torch


def units(model, stream):
    """The stem's attended lexical units. Never tokenize a raw sentence."""
    field = model.perceptualSpace._forward_input or {}
    surface = field.get('sentence_bytes')
    spans = getattr(model, '_attention_spans', None)
    if surface is None or spans is None:
        return ()
    mask = model._attention_forms[3][stream]
    delimiters = field.get('unit_delimiters')
    if delimiters is not None:
        mask = mask & ~delimiters[stream]
    data = bytes(surface[stream].tolist())
    return tuple(data[a:b] for a, b in spans[stream][mask].tolist() if b > a)


def _handle(unit):
    # The case-independent sensory sequence, including every unit byte.
    return ('unit', tuple(unit.lower()))


@torch.no_grad()
def attend(model):
    """A simultaneous opening supplies a native token and a handle.

    Only the first lexical unit introduces a handle. Subsequent units
    can refer to held handles without rebinding them. A repeated handle
    with a distinct object raises through MTM's ordinary chain rule.
    """
    present = getattr(model, '_opening_things', None)
    if not present:
        return
    from PerceptCollections import attended, recognized
    owner = model._concept_owner()
    links = owner.bind_links
    for stream in present:
        # The handle is said with the thing attention took, among however
        # many: several equal things are none of them by the saying alone.
        reading = attended(model, stream)
        forms = units(model, stream)
        if reading is None or not forms or stream >= links.batch_size:
            continue
        atom = reading['percept']
        obj = recognized(owner, atom)
        if obj is None:
            continue
        # A multi-unit opening can introduce a handle only if another
        # unit independently names the perceived object. An alternatives
        # question must never create the link that would answer it.
        if len(forms) > 1 and not any(
                obj in owner.definitions.objects(word) for unit in forms[1:]
                if (word := owner.interpret.word_for_form(unit)) is not None):
            continue
        row = owner.symbol_seat(obj)
        links.bind_perception(stream, ('bp', atom), _handle(forms[0]),
                              features=reading['point'], concept_row=row, tick=int(model.present()))


def binding(model, stream):
    """Resolve a handle to the symbol bound to the current perception."""
    from PerceptCollections import things
    tokens = {('bp', thing['percept']) for thing in things(model, stream)}
    if not tokens:
        return None, None
    owner = model._concept_owner()
    links = owner.bind_links
    for unit in units(model, stream):
        for member in links.handle_distribution(stream, _handle(unit))['members']:
            # Any thing of the opening, wherever it is, answers its handle.
            if member['token'] not in tokens:
                continue
            seat = int(links.chain_bind_seat[stream, member['chain']])
            if seat >= 0 and links.sigma_active[stream, seat] and links.link_valid[stream, seat, 0]:
                row = int(links.sigma_concept_row[stream, seat, 0])
                return unit, owner.concept_id_at_row(row)
    return None, None


def recognized_object(owner, atom):
    """The object an intensity's native row is recognized as, or ``None``:
    its witnessed symbol, an established reader of it, or the concept it
    was brought to."""
    if atom is None or atom < 0:
        return None
    from PerceptCollections import recognized, responsive_symbols, testimony
    # Its own concept, the one it was brought to, before any other reader.
    if atom in owner._concept_allocator.brought:
        return owner.concept_id_at_row(owner._concept_allocator.brought[atom])
    entry = getattr(owner.mtm, 'entries', {}).get(('bp', atom))
    if (entry is not None and entry.symbol is not None and testimony(owner, atom).get('presentations')
            and owner.symbol_seat(entry.symbol) is not None):
        return entry.symbol
    # An established reader that holds this intensity among its own
    # percepts. A lesser intensity is a part of a greater (rule 55), so a
    # greater one's reader answers to it too and is not its object.
    for symbol in responsive_symbols(owner, [atom], established_only=True):
        seat = owner.symbol_seat(symbol)
        if seat is not None and atom in owner.concept_percepts(seat):
            return symbol
    # A reader still among the candidates stands only for what was witnessed.
    return recognized(owner, atom)


def observed_objects(model):
    """Each row's recognized objects, every one of its image's: a tuple of
    ``(object, where, when)`` for each row, the object's concept (``None``
    where its intensity is not yet recognized), the address of its place
    and the moment of the opening. A scene of several actors gives them all."""
    scenes = getattr(getattr(model, 'inputSpace', None), '_scenes', None)
    if scenes is None:
        return ()
    from PerceptCollections import things
    owner = model._concept_owner()
    when = int(model.present())
    return tuple(tuple((recognized_object(owner, reading['percept']), reading['where'], when)
                       for reading in things(model, stream)) for stream in range(len(scenes)))


def observed(model):
    """Recognize the admitted word or the attended object of each isolated
    opening. A row's cue is the thing attention took among its image's
    (``PerceptCollections.attended``); they are all given by
    :func:`observed_objects`."""
    if not getattr(getattr(model, 'inputSpace', None), 'scene_shape', None):
        return ()
    owner = model._concept_owner()
    staged = getattr(model, '_attention_forms', None)
    concepts = getattr(model, '_attention_word_concepts', None)
    if staged is None or concepts is None:
        return ()
    active = staged[3]
    scenes = model.inputSpace._scenes
    from PerceptCollections import attended
    result = []
    for stream, (seats, mask) in enumerate(zip(concepts.tolist(), active.tolist(), strict=True)):
        words = [cid for cid, live in zip(seats, mask, strict=True) if live]
        scene = None if scenes is None else scenes[stream]
        cue = None
        thing = attended(model, stream)
        if scene is not None and thing is not None:
            # The object looked at, wherever in the box it lies.
            cue = recognized_object(owner, thing['percept'])
        elif len(words) == 1 and words[0] >= 0 and not scene:
            cue = words[0]
        elif len(words) == 1 and not scene and owner.definitions.word_ids:
            forms = units(model, stream)
            if len(forms) == 1:
                cue = owner.interpret.word_for_form(forms[0])
        result.append(cue)
    return tuple(result)


@torch.no_grad()
def keep(model, *, training):
    """Keep successive observations without turning transitions into definitions."""
    # What is recognized is recognized by what was witnessed before this
    # opening: its own presentation is kept after its cue is read.
    cues = observed(model)
    if training and getattr(model, '_opening_things', None):
        from PerceptCollections import attended, witness
        owner = model._concept_owner()
        if not getattr(owner, '_online_learning_frozen', False):
            for stream in model._opening_things:
                item = attended(model, stream)
                if item is not None and ('bp', item['percept']) in owner.mtm.entries:
                    witness(owner, item['percept'], units(model, stream))
    if not cues:
        return
    owner, store = model._concept_owner(), model.symbolSpace.ltm_store
    if store is None or getattr(owner, '_online_learning_frozen', False):
        return
    last = store.__dict__.setdefault('_percept_openings', {})
    # Keep isolated openings pending until an observation of the other modality.
    # Two ordinary words in sequence belong to the usual sentence learner.
    words = owner._word_definition_ids()
    for key in tuple(last):
        if key >= len(cues):
            del last[key]
    scenes = model.inputSpace._scenes
    active = model._attention_forms[3].any(1).tolist()
    for stream, cue in enumerate(cues):
        name = None
        scene = None if scenes is None else scenes[stream]
        if scene and not active[stream]:
            name = keep_scene(model, store, stream, cue)
        if not training:
            continue
        previous = last.pop(stream, None)
        if cue is None:
            continue
        row = owner._concept_row_of(cue)
        if row is None:
            continue
        point = owner.similarity_codebook.lookup_rows([row], stream=stream)[0].detach()
        last[stream] = (cue, point, name)
        if previous is None or (cue in words) == (previous[0] in words):
            continue
        prior, prior_point, prior_name = previous
        if owner.symbol_seat(prior) is None:
            continue
        if prior_name is not None and store.index_of_row(prior_name) is None:
            continue
        required = int(prior_name is None) + int(name is None)
        if len(store) + required > store.capacity or len(store.parts) >= store.parts.capacity:
            continue
        if prior_name is None:
            prior_name = record(store, prior_point, prior)
        current = record(store, point, cue) if name is None else name
        store.parts.add_transition(prior_name, current)
        last[stream] = (cue, point, current)


def keep_scene(model, store, stream, cue):
    """Remember the selected STM idea, irrespective of the number of pixels."""
    reading = getattr(model, '_last_understanding', None)
    if reading is None or not reading.sentence_records or len(store) == store.capacity:
        return None
    scene = reading.sentence_records[0].scene_idea
    if scene is None or not scene[stream].any():
        return None
    if model.idea_transitions and len(store.parts) >= store.parts.capacity:
        return None
    before = store.row_names[:len(store)].clone() if model.idea_transitions else None
    point = store._fit(scene[stream])
    name = record(store, point, cue)
    if before is not None:
        store.keep_transitions(stream, before)
    return name


def record(store, point, cue):
    # The witnessed extension remains available to sequence replay even if
    # ordinary activity consolidation later replaces the M0's referent.
    entry = None
    if cue is not None and store.episodic_capacity:
        ids = torch.full_like(store.episodic_concepts[0], -1)
        values = torch.zeros_like(store.episodic_values[0])
        ids[0], values[0] = cue, 1.
        entry = ids, values
    reference = None if cue is None else ('sym', cue)
    owner = store.owner()
    idea_order = 0 if cue is None or owner is None else owner._concept_source_order(cue)
    row = store.append_idea(point, trust=1., referent=reference, entry=entry, order=idea_order)
    return store.row_name(row)


def answer(model, cue, like, stream):
    """Resolve an isolated naming cue through the stored reciprocal columns."""
    if cue is None:
        return None
    owner = model._concept_owner()
    if cue in owner._word_definition_ids():
        obj = owner.interpret.referent(cue, batch=stream)
    else:
        _, obj = binding(model, stream)
        if obj is None and owner.word_concept_of_object(cue) is not None:
            obj = cue
    if obj is None:
        return None
    from Meaning import ConceptualMeaning
    row = owner._concept_row_of(obj)
    if row is None:
        return None
    point = owner.similarity_codebook.lookup_rows([row], stream=stream)[0].to(like)
    width = like.shape[-1]
    point = torch.nn.functional.pad(point[:width], (0, max(0, width - len(point))))
    return ConceptualMeaning.from_description(point, role_refs=(('sym', obj), None, None))


@torch.no_grad()
def consolidate_naming(model, *, cues=None):
    """At supervised close, consolidate repeated reciprocal sensory practice.

    Only known, isolated cues participate. Require the same unique partner
    in both directions across retained episodes. A single sighting, a
    competing name, or a pre-existing definition blocks publication.
    Never consult the answer's content or invent a new word or object.
    """
    from collections import Counter, defaultdict
    from Memory import SYMBOL
    owner = model._concept_owner()
    store = model.symbolSpace.ltm_store
    if store is None or getattr(owner, '_online_learning_frozen', False):
        return
    cues = set(observed(model) if cues is None else cues) - {None}
    if not cues:
        return
    words = owner._word_definition_ids()
    if not words:
        return
    alloc = owner._concept_allocator
    objects = {owner.concept_id_at_row(row) for atom, row in alloc.brought.items()
              if owner.basic_percepts.is_value(atom)}
    from PerceptCollections import recognized
    for entry in getattr(getattr(owner, 'mtm', None), 'entries', {}).values():
        atom = entry.refinement.get('promoted_percept')
        if atom is not None and entry.refinement.get('presentations'):
            objects.add(recognized(owner, atom))
    objects.discard(None)
    if not objects:
        return

    def identity(name):
        row = store.index_of_row(name)
        if row is None:
            return None
        tag, value = store.referent[row].tolist()
        if tag == SYMBOL:
            return value
        if store.episodic_capacity:
            return int(store.episodic_concepts[row, 0])
        return None

    edges = store.parts.reference_pairs(sorted(store.parts.transition_rows()))
    partners = defaultdict(set)
    counts = Counter()
    for left, right in edges.values():
        a, b = identity(left[1]), identity(right[1])
        if (a in words and b in objects) or (b in words and a in objects):
            counts[a, b] += 1
            partners[a].add(b)
            partners[b].add(a)
    for cue in sorted(cues):
        if len(partners[cue]) != 1:
            continue
        other, = partners[cue]
        if len(partners[other]) != 1 or min(counts[cue, other], counts[other, cue]) < 2:
            continue
        word, obj = (cue, other) if cue in words else (other, cue)
        if not owner.definitions.objects(word) and not owner.definitions.words(obj):
            owner.interpret.define(word, obj)
