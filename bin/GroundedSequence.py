"""Retain observed cross-modal transitions for ordinary sequence replay."""

import torch


def teach_definitions(model, pairs):
    """Declare the lexical and sensory premises of explicit naming lessons.

    Only training presentations supply the witnesses. Sleep reads their
    reciprocal transitions and publishes unambiguous definitions.
    """
    if getattr(model, '_open_sentence_slot', None) is not None:
        raise RuntimeError('definitions require a closed sentence')
    from Corpus import admit_training_forms
    from ScalarPercepts import declare
    from Sleep import sleep
    owner, store = model._concept_owner(), model.symbolSpace.ltm_store
    if store is None or getattr(owner, '_online_learning_frozen', False):
        raise RuntimeError('naming lessons require a writable memory')
    words = {}
    with torch.no_grad():
        for raw, parts in admit_training_forms(model, [word for word, _ in pairs]):
            words[raw] = owner.interpret.declare_word(
                parts, model.wholeSpace.property_rows_for_bytes(raw), form=raw)
        for text, value in pairs:
            word = words[text.encode()]
            obj = declare(owner, value)
            left, right = (record(store, owner.similarity_codebook.lookup_rows([owner.symbol_seat(c)])[0], c)
                           for c in (word, obj))
            store.parts.add_transition(left, right)
            store.parts.add_transition(right, left)
        owner.admit_pending()
    sleep(model, naming_cues=tuple(words.values()))


def observed(model):
    """Recognize a single admitted word, scalar or pixel in each isolated opening."""
    if not getattr(getattr(model, 'inputSpace', None), 'scene_shape', None):
        return ()
    owner = model._concept_owner()
    staged = getattr(model, '_attention_forms', None)
    concepts = getattr(model, '_attention_word_concepts', None)
    if staged is None or concepts is None:
        return ()
    active = staged[3]
    scenes = model.inputSpace._scenes
    pixels = getattr(model.inputSpace, '_scene_value_reading', None)
    result = []
    scalars = model.inputSpace._scalar_values
    raw_sentences = getattr(model.inputSpace, '_last_sentences', None)
    for stream, (seats, mask) in enumerate(zip(concepts.tolist(), active.tolist(), strict=True)):
        words = [cid for cid, live in zip(seats, mask, strict=True) if live]
        scene = None if scenes is None else scenes[stream]
        cue = None
        if scalars is not None and scalars[stream] is not None:
            from ScalarPercepts import observed_atom
            atom = observed_atom(model, stream)
            row = owner._concept_allocator.brought.get(atom)
            raw = '' if raw_sentences is None or stream >= len(raw_sentences) else str(raw_sentences[stream])
            non_punct = [tok.strip('.,?!;:').lower() for tok in raw.split() if tok.strip('.,?!;:')]
            from AssessmentStages import INDEXICALS, indexicals_in
            only_indexicals = bool(non_punct) and all(tok in INDEXICALS for tok in non_punct)
            indexical_question = '?' in raw and bool(indexicals_in(raw))
            result.append(owner.concept_id_at_row(row) if (not words or only_indexicals or indexical_question) and row is not None else None)
            continue
        if len(words) == 1 and words[0] >= 0 and not scene:
            cue = words[0]
        elif not words and scene and len(scene) == 1:
            atom = int(pixels[0][stream, 0]) if pixels is not None else -1
            row = owner._concept_allocator.brought.get(atom)
            if row is not None:
                cue = owner.concept_id_at_row(row)
        result.append(cue)
    return tuple(result)


@torch.no_grad()
def keep(model, *, training):
    """Keep successive observations without turning transitions into definitions."""
    cues = observed(model)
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
        if scene and len(scene) == 1 and not active[stream]:
            name = keep_pixel(model, store, stream, cue)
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
        if owner._concept_row_of(prior) is None:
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


def keep_pixel(model, store, stream, cue):
    """Keep a located pixel as an idea, including before it has a concept."""
    reading = getattr(model.inputSpace, '_scene_value_reading', None)
    if reading is None or len(store) == store.capacity:
        return None
    percepts, addresses = reading
    atom = int(percepts[stream, 0])
    if atom < 0 or (model.idea_transitions and len(store.parts) >= store.parts.capacity):
        return None
    before = store.row_names[:len(store)].clone() if model.idea_transitions else None
    basic = model._concept_owner().basic_percepts
    point = store._fit(basic.code(atom)).clone()
    if store.when_start is not None:
        from architecture import WHERE_WIRES
        where = model.where_registry.band(addresses[stream, 0])
        point[store.when_start - WHERE_WIRES:store.when_start] = where.to(point)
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


def bind_indexicals(model):
    """Bind perceived intensity objects to indexicals in the graph's temporary nodes."""
    scalars = getattr(getattr(model, 'inputSpace', None), '_scalar_values', None)
    raw_sentences = getattr(getattr(model, 'inputSpace', None), '_last_sentences', None)
    if scalars is None or raw_sentences is None:
        return
    owner = model._concept_owner()
    from AssessmentStages import indexicals_in
    from ScalarPercepts import observed_atom
    links = getattr(owner, 'bind_links', None)
    bindings = owner.__dict__.setdefault('_indexical_bindings', {})
    objects = owner.__dict__.setdefault('_indexical_objects', {})
    slots_map = owner.__dict__.setdefault('_discourse_indexical_slots', {})
    for stream, scalar in enumerate(scalars):
        if scalar is None or stream >= len(raw_sentences):
            continue
        raw = str(raw_sentences[stream])
        if '?' in raw:
            continue
        found = indexicals_in(raw)
        if not found:
            continue
        atom = observed_atom(model, stream)
        row = None if atom is None else owner._concept_allocator.brought.get(atom)
        if row is None:
            continue
        obj = owner.concept_id_at_row(row)
        if obj is None:
            continue
        stream_bindings = bindings.setdefault(stream, {})
        stream_objects = objects.setdefault(stream, {})
        stream_slots = slots_map.setdefault(stream, {})
        for idx_word in found:
            stream_bindings[idx_word] = obj
            stream_objects[obj] = idx_word
            if links is not None and stream < links.batch_size:
                slot = stream_slots.get(idx_word, -1)
                if slot < 0:
                    slot = links._reserve_slot(stream)
                    if slot >= 0:
                        links._clear_slot(stream, slot)
                        links.sigma_active[stream, slot] = True
                        links.sigma_kind[stream, slot] = links.KIND_BIND
                        stream_slots[idx_word] = slot
                if slot >= 0:
                    word_cid = owner.interpret.word_for_form(idx_word)
                    word_row = None if word_cid is None else owner.symbol_row_and_order(word_cid)[0]
                    rows_to_bind = [int(row)] + ([int(word_row)] if word_row is not None else [])
                    for pos, c_row in enumerate(rows_to_bind[:links.max_members]):
                        links.sigma_concept_row[stream, slot, pos] = c_row
                        links.sigma_weight[stream, slot, pos] = 1.0
                        links.link_valid[stream, slot, pos] = True


def release_indexicals(model, *, keep_discourse=False, streams=None):
    """Release discourse-local indexical bindings at close or document reset."""
    owner = model._concept_owner() if hasattr(model, '_concept_owner') else None
    if owner is None:
        return
    links = getattr(owner, 'bind_links', None)
    slots_map = owner.__dict__.get('_discourse_indexical_slots') if keep_discourse else owner.__dict__.pop('_discourse_indexical_slots', None)
    if links is not None and slots_map:
        for stream, word_slots in list(slots_map.items()):
            if streams is not None and stream not in streams:
                continue
            if stream < links.batch_size:
                for slot in word_slots.values():
                    if 0 <= slot < links.bind_slots:
                        links._clear_slot(stream, slot)
            if keep_discourse:
                word_slots.clear()
    if keep_discourse:
        return
    if streams is None:
        owner.__dict__.pop('_indexical_bindings', None)
        owner.__dict__.pop('_indexical_objects', None)
    else:
        for key in ('_indexical_bindings', '_indexical_objects'):
            mapping = owner.__dict__.get(key)
            if mapping:
                for stream in streams:
                    mapping.pop(stream, None)


def indexical_form(model, obj, stream):
    """Return the discourse-bound indexical form for ``obj`` on ``stream``, if any."""
    owner = model._concept_owner() if hasattr(model, '_concept_owner') else None
    if owner is None:
        return None
    return owner.__dict__.get('_indexical_objects', {}).get(stream, {}).get(obj)


def answer(model, cue, like, stream):
    """Resolve an isolated naming cue through the stored reciprocal columns."""
    if cue is None:
        return None
    owner = model._concept_owner()
    if cue in owner._word_definition_ids():
        obj = owner.interpret.referent(cue, batch=stream)
        if obj is None:
            form = owner.interpret.lexical_form(cue)
            if form is not None:
                obj = owner.__dict__.get('_indexical_bindings', {}).get(stream, {}).get(form.lower())
    else:
        if owner.word_concept_of_object(cue) is not None or indexical_form(model, cue, stream) is not None:
            obj = cue
        else:
            obj = None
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
    from ScalarPercepts import place_row
    place = place_row(owner)
    objects = {owner.concept_id_at_row(row) for atom, row in alloc.brought.items()
              if owner.basic_percepts.is_value(atom) or atom == place}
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
