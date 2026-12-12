"""Consolidate reciprocal transitions between independently observed names and objects."""
from collections import Counter

import torch


def observed(model):
    """Recognize a single admitted word or pixel in each isolated opening."""
    if not getattr(getattr(model, 'inputSpace', None), 'scene_shape', None):
        return ()
    owner = model._concept_owner()
    if not getattr(owner, '_promotion_enabled', False):
        return ()
    staged = getattr(model, '_attention_forms', None)
    concepts = getattr(model, '_attention_word_concepts', None)
    if staged is None or concepts is None:
        return ()
    active = staged[3]
    scenes = model.inputSpace._scenes
    pixels = getattr(model.inputSpace, '_scene_value_reading', None)
    result = []
    for stream, (seats, mask) in enumerate(zip(concepts.tolist(), active.tolist(), strict=True)):
        words = [cid for cid, live in zip(seats, mask, strict=True) if live]
        scene = None if scenes is None else scenes[stream]
        cue = None
        scalars = model.inputSpace._scalar_values
        if scalars is not None and scalars[stream] is not None:
            result.append(None)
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


def consolidate(owner, store, first, second):
    """Repeated directed episodes must predict the same partner both ways."""
    words = owner._word_definition_ids()
    if first == second or (first in words) == (second in words):
        return
    word, obj = (first, second) if first in words else (second, first)
    if obj in owner.definitions.objects(word):
        return
    counts = {word: Counter(), obj: Counter()}
    if store.episodic_capacity:
        # An atomic retained extension stays identifiable after promotion.
        ids = store.episodic_concepts[:len(store)]
        values = store.episodic_values[:len(store)]
        atomic = (ids[:, 0] >= 0) & (values[:, 0] > 0) & (ids[:, 1:] < 0).all(1)
        identities = dict(enumerate(torch.where(atomic, ids[:, 0], -1).tolist()))
        identities = {index: cid for index, cid in identities.items() if cid >= 0}
    else:
        identities = {i: ref[1] for i in range(len(store))
                      if (ref := store.referent_of(i)) is not None and ref[0] == 'sym'}
    for left, right in store.parts.reference_pairs(sorted(store.parts.transition_rows())).values():
        a, b = store.index_of_row(left[1]), store.index_of_row(right[1])
        if a is None or b is None:
            continue
        source, target = identities.get(a), identities.get(b)
        if source in counts and target is not None and (source in words) != (target in words):
            counts[source][target] += 1
    threshold = max(2, owner.concept_mint_count)
    for source, target in ((word, obj), (obj, word)):
        support = counts[source][target]
        if support < threshold or support <= sum(counts[source].values()) - support:
            return
    owner.interpret.define(word, obj)


@torch.no_grad()
def keep(model, *, training):
    """Retain isolated pixel episodes and learn cross-modal links on accepted training batches."""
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
        consolidate(owner, store, prior, cue)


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


def motor_partners(owner, device):
    """Native percepts linked by a unique learned word–intensity association."""
    basic = owner.basic_percepts
    if not basic._value_count_host():
        return None
    objects = owner.definitions.object_ids
    if not objects:
        return None
    linked = {}
    for percept, row in owner._concept_allocator.brought.items():
        cid = owner.concept_id_at_row(row)
        if cid not in objects or not basic.is_value(percept):
            continue
        words = owner.definitions.words(cid)
        if len(words) != 1 or tuple(owner.definitions.objects(words[0])) != (cid,):
            continue
        word = basic.words.get(words[0])
        if word is not None:
            linked[word] = percept
            linked[percept] = word
    if not linked:
        return None
    partners = torch.full((len(basic.index) + 1,), -1, device=device, dtype=torch.long)
    partners[list(linked)] = partners.new_tensor(list(linked.values()))
    return partners


def answer(model, cue, like, stream):
    """Resolve an isolated naming cue through the stored reciprocal columns."""
    if cue is None:
        return None
    owner = model._concept_owner()
    if cue in owner._word_definition_ids():
        obj = owner.interpret.referent(cue, batch=stream)
    else:
        obj = cue if owner.word_concept_of_object(cue) is not None else None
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
