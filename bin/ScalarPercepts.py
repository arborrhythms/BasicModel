"""A continuous native modality beside text, sharing basic percept collections."""
from dataclasses import replace
import torch
from NumericPercepts import feeling, number
from Understanding import ConceptualField


def _felt(owner, value):
    point = owner.similarity_codebook.W
    dtype = torch.float32 if point.device.type == 'mps' else torch.float64
    return feeling(torch.tensor(float(value), device=point.device, dtype=dtype))


def code(owner, value):
    """A value's code (rule 55): in the parts half the bins of the felt
    value at or below it, in the wholes half its level's group. Zero, felt
    as nothing, has no code."""
    basic = owner.basic_percepts
    point = owner.similarity_codebook.W.new_zeros(owner.similarity_codebook.W.shape[-1])
    felt = _felt(owner, value)
    if float(felt) > 0:
        point[:basic.identity_width] = basic.value_code(felt, basic.identity_width)
        point[basic.identity_width:basic.width] = basic.value_whole(felt)
    return point


def bare(owner, points):
    """Points that are a value's code and nothing else."""
    basic = owner.basic_percepts
    registry = getattr(owner, 'where_registry', None)
    if registry is None or 'scalar' not in registry.slices:
        # No scalar place: no point is a value's code.
        return torch.zeros(points.shape[:-1], dtype=torch.bool, device=points.device)
    return (basic.bin_of(points[..., :basic.width]) >= 0) & ~points[..., basic.width:].ne(0).any(-1)


def place_row(owner, *, admit=False):
    """The scalar address survives even when there is no positive what."""
    registry = getattr(owner, 'where_registry', None)
    ranges = None if registry is None else getattr(registry, '_ranges', registry.slices)
    if registry is None or 'scalar' not in ranges:
        return None
    from Places import definition_keys, admit as reserve
    # The grid is fixed for the registry's lifetime. Cache its host key,
    # never the row, since publication and checkpoint load change the index.
    key = getattr(registry, '_scalar_place_key', None)
    if key is None or admit:
        if key is None and not admit and torch.compiler.is_compiling():
            return None
        where = registry.band(torch.tensor(ranges['scalar'][0], device=registry.grid.device)).to(owner.similarity_codebook.W)
        if key is None:
            key, = definition_keys(where[None], (1 - where)[None], None)
            if not torch.compiler.is_compiling():
                registry._scalar_place_key = key
        if admit:
            return reserve(owner, where, 1 - where, key=key)
    return owner.basic_percepts.index.get(key)


def motor_levels(owner, atoms):
    """Decode the native scalar chart. Image levels already use linear intensity."""
    basic = owner.basic_percepts
    place = place_row(owner)
    native = [r for r in atoms if r != place]
    values = basic.felt(native)
    image = set(basic.level_seats.tolist())
    linear = values.new_tensor([basic.occurrences[r][0][0] in image for r in native], dtype=torch.bool)
    decoded = torch.where(linear, values, number(values.masked_fill(linear, 0.)).to(values))
    if place not in atoms:
        return decoded
    at = atoms.index(place)
    return torch.cat((decoded[:at], decoded.new_zeros(1), decoded[at:]))


def observed_atom(model, stream):
    """Return a native address only for an observed scalar."""
    entry = getattr(model, '_scalar_present', {}).get(stream)
    if entry is not None:
        return entry['percept']
    return getattr(model, '_scalar_empty', {}).get(stream)


def perceive(owner, value):
    felt = _felt(owner, value)
    if not float(felt) > 0:
        return None
    # Expose the native sensory row without declaring a concept.
    return owner.basic_percepts.observe(owner.basic_percepts.perceive_value(felt.to(owner.basic_percepts.value_codes)))


def declare(owner, value):
    """Seat an explicitly taught scalar once, reusing the native address."""
    atom = place_row(owner, admit=True) if value == 0 else perceive(owner, value)
    if atom is None:
        raise ValueError('unavailable scalar address')
    row = owner.concept_of_basic_percept(atom)
    obj = None if row is None else owner.concept_id_at_row(row)
    if obj is None:
        obj = owner.new_concept(order=0)
        owner._concept_allocator.symbol_types.setdefault(obj, set()).add('value' if value else 'place')
        owner.bring_concept(atom, owner._csw_concept_row(0, obj))
    return obj


def concepts(owner):
    from PerceptCollections import definitions
    return {row: edges for row, edges in definitions(owner).items()
            if all(owner.basic_percepts.is_value(percept) for percept, _ in edges)}


def observe(owner, word, value, occurrence, *, stream):
    from PerceptCollections import observe as collect
    percept = perceive(owner, value)
    return None if percept is None else collect(owner, int(word), percept, occurrence, stream=stream)


def commit(model, sid, active):
    """The kept close supplies paired word/percept observations to one writer."""
    present = getattr(model, '_scalar_present', {})
    if not present or sid != 0 or not model.training:
        return
    from PerceptCollections import observe as collect
    owner = model._concept_owner()
    for batch, reading in present.items():
        if not bool(active[batch]):
            continue
        # Record a paired observation once per form.
        for form in dict.fromkeys(model._attention_forms[0][batch]):
            word = owner.interpret.word_for_form(form)
            if word is not None and form:
                args = (word, reading['percept'], reading['occurrence'])
                if getattr(getattr(owner, 'order_zero', None), 'reading', False):
                    # Updating an existing collection must wait for backward.
                    owner.__dict__.setdefault('_pending_scalar_views', []).append((*args, batch))
                else:
                    collect(owner, *args, stream=batch)


def reading(owner, points):
    """One scalar-place reading: each percept collection read at the points
    by its boundaries, the reader that ``FieldProjection.wholes`` uses
    (``PerceptCollections.read``)."""
    from PerceptCollections import read
    B, E = points.shape[:2]
    collections = read(owner, points)
    rows = sorted(collections)
    ids = torch.tensor([owner.concept_id_at_row(row) for row in rows], device=points.device, dtype=torch.long)
    evidence = (torch.stack([collections[row] for row in rows]) if rows
                else points.new_zeros(0, B, E, 2))
    where = owner.where_registry.intervals('scalar', torch.zeros(B, E, device=points.device, dtype=torch.long))
    return ConceptualField(ids, evidence, where, torch.zeros_like(where), None)


def holds(evidence):
    """A collection holds a value where it reads it for more than against:
    the boundary is 0 or 1 (rule 55), so no threshold is needed."""
    return evidence[..., 0] > evidence[..., 1]


def reconstruct(owner, *, word=None, value=None):
    from PerceptCollections import objects, definitions
    if value is None:
        collections = concepts(owner)
        known = tuple(cid for cid in objects(owner, word) if owner._concept_row_of(cid) in collections)
        if len(known) != 1:
            return None
        # The way back: a collection's number is its lower bound, the least
        # of its members' values, read from the table of values.
        members = [percept for percept, _ in definitions(owner)[owner._concept_row_of(known[0])]]
        return float(number(owner.basic_percepts.felt(members).amin()))
    if value <= 0:
        return ()
    field = reading(owner, code(owner, value)[None, None])
    collections = concepts(owner)
    return tuple(form for cid, evidence in zip(field.concept_ids.tolist(), field.evidence[:, 0, 0])
                 if owner._concept_row_of(cid) in collections and bool(holds(evidence.detach()))
                 for form in named_forms(owner, cid))


def named_forms(owner, cid):
    """The forms of the words that name a collection: those tied to it at
    the definition threshold or above (:func:`PerceptCollections.words`)."""
    from PerceptCollections import words
    return tuple(form for word in words(owner, cid)
                 if (form := owner.interpret.lexical_form(word)) is not None)


def _scalar_readings(owner, field, batch):
    """The readings of ``field`` at the scalar place."""
    start, end = owner.where_registry.slices['scalar']
    where = field.where[batch]
    return (where[..., 0] >= start) & (where[..., 1] <= end) & (where[..., 1] > where[..., 0])


def decode(owner, field, percepts=()):
    collections = concepts(owner)
    result = []
    for batch in range(field.evidence.shape[1]):
        ids = field.concept_ids if field.concept_ids.ndim == 1 else field.concept_ids[:, batch]
        lanes = field.evidence[:, batch].detach()
        scalar = _scalar_readings(owner, field, batch).to(lanes.device)
        held = (holds(lanes) & scalar).any(-1)
        objects = [cid for cid, value in zip(ids.tolist(), held)
                   if owner._concept_row_of(cid) in collections and bool(value)]
        words = tuple(form for cid in objects for form in named_forms(owner, cid))
        percept = percepts[batch] if batch < len(percepts) else None
        if percept is not None:
            value = float(number(owner.basic_percepts.felt([percept])[0]))
        else:
            named = [owner.interpret.reverse(cid) for cid in objects]
            if not named:
                named = [cid for cid, value in zip(ids.tolist(), lanes[..., 0].amax(-1)) if float(value) > 0
                         and cid in owner.definitions.word_ids]
            candidates = [value for word in named if (value := reconstruct(owner, word=word)) is not None]
            value = candidates[0] if len(set(candidates)) == 1 else None
        result.append(dict(number=value, words=words))
    return tuple(result)


def join(model, sid, field):
    model.__dict__.pop('_scalar_present', None)
    model.__dict__.pop('_scalar_empty', None)
    values = getattr(model.inputSpace, '_scalar_values', None)
    if values is None or sid != 0 or all(value is None for value in values):
        return field
    owner = model._concept_owner()
    B = field.evidence.shape[1]
    points = owner.similarity_codebook.W.new_zeros(B, 1, owner.similarity_codebook.W.shape[-1])
    pool = owner.mtm
    from Occurrence import opening_interval, sentence_tick
    tick = sentence_tick(model, sid)
    interval = opening_interval(owner, field.when)
    present = None
    for batch, value in enumerate(values):
        percept = None if value is None else perceive(owner, value)
        if percept is None:
            continue
        point = code(owner, value)
        reference = ('bp', percept)
        key = pool.open(reference, kind=None, when=tick, value=point, pending=False)
        entry = pool.entries[key]
        pool._release_id(entry)
        pool.entries[key] = replace(entry, transient=None, refinement=dict(entry.refinement,
            members=((reference, reference),), promoted_percept=percept))
        pool.record_link(key, reference, batch, kind='percept', order=-1)
        if present is None:
            present = model._scalar_present = {}
        present[batch] = dict(candidate=key, occurrence=reference, percept=percept, point=point)
        points[batch, 0] = point
    # Zero has no what (rule 55), but like every observed intensity
    # it has a where. Absence of input has neither. Register the same
    # native place for every scalar independently of its value.
    from Places import admit
    start, _ = owner.where_registry.slices['scalar']
    where = owner.where_registry.band(torch.tensor(start, device=owner.where_registry.grid.device)).to(points)
    place = admit(owner, where, 1 - where)
    rows = sorted({item['percept'] for item in (present or {}).values()})
    if place is not None:
        rows.append(place)
        model._scalar_empty = {i: place for i, v in enumerate(values) if v == 0}
    lanes = points.new_zeros(len(rows), B, 1, 2)
    index = {row: i for i, row in enumerate(rows)}
    for batch, item in (present or {}).items():
        lanes[index[item['percept']], batch, 0, 0] = 1.
    if place is not None:
        lanes[-1, :, 0, 0] = lanes.new_tensor([value is not None for value in values])
    if rows and owner.percept_delay:
        owner.delayed_percepts(lanes, rows, present_only=True)
    # Read the scalar with the same Sigma and the same inventory as text.
    from SentenceField import inventory
    scalar = reading(owner, points)
    caps = owner._field_caps()
    # A declared collection can be present only in the scalar modality.
    # Merge those identities into the packed order-zero block before
    # applying the shared Sigma. Preserve all higher-order addresses.
    ids, text = field.concept_ids, field.evidence
    if len(scalar.concept_ids):
        zero = ids[:caps[0]]
        extra = scalar.concept_ids[~torch.isin(scalar.concept_ids, zero)]
        if len(extra):
            if ids.ndim == 2:
                extra = extra[:, None].expand(-1, B)
            ids = torch.cat((zero, extra, ids[caps[0]:]))
            text = torch.cat((text[:caps[0]], text.new_zeros(len(extra), *text.shape[1:]), text[caps[0]:]))
            caps = (caps[0] + len(extra), *caps[1:])
    addresses = inventory(owner, replace(field, concept_ids=ids))
    if addresses.ndim == 1:
        addresses = addresses[:, None].expand(-1, B)
    native = owner.order_zero_field(lanes, rows, addresses)
    for i, cid in enumerate(scalar.concept_ids):
        native = torch.where((ids.reshape(len(ids), -1) == cid)[..., None, None],
                             scalar.evidence[i:i+1], native)
    E = field.evidence.shape[2]
    scales = None
    reading_page = getattr(owner, '_percept_field', None)
    if getattr(owner, 'normalize_concepts', False):
        from SigmaPiOperator import restore_concepts
        if getattr(reading_page, 'concept_gains', ()):
            # Recompose from unnormalized text rather than taking a second
            # softmax of the previously normalized order-zero readings.
            text = torch.cat((restore_concepts(text[:caps[0]], reading_page.concept_gains[0]),
                              text[caps[0]:]))
            scales = []
    evidence = torch.cat((text, native.to(text)), 2)
    width = owner.basic_percepts.width
    live = torch.tensor([value is not None for value in values], device=interval.device)
    scalar_when = torch.where(live[:, None, None], interval, -1)
    left = field.what if field.what is not None else points.new_zeros(B, E, width)
    what = torch.cat((left, points[..., :width].to(left)), 1)
    wires = None if field.wires is None else torch.cat(
        (field.wires, where.to(field.wires).expand(B, 1, -1) * (scalar_when[..., :1] >= 0)), 1)
    joined = ConceptualField(ids, evidence,
        torch.cat((field.where, scalar.where), 1),
        torch.cat((field.when, scalar_when), 1), None, wires=wires, what=what)
    updated, _, _ = owner._compose_at_rows(evidence[:caps[0]], caps, addresses, packed=True,
                                          reading=joined, previous=evidence.new_zeros(owner.nVectors, B, 2),
                                          scales=scales)
    if reading_page is not None:
        updates = {}
        if rows and reading_page.values.shape[2] == E:
            old_keys = reading_page.keys
            old_vals = reading_page.values
            key_pos = {key: i for i, key in enumerate(old_keys)}
            padded_vals = torch.nn.functional.pad(old_vals, (0, 0, 0, 1))
            new_rows = []
            for r in rows:
                pos = key_pos.get(('bp', int(r)))
                if pos is not None:
                    padded_vals[pos, :, -1] = lanes[index[r], :, 0].to(padded_vals)
                else:
                    new_rows.append(int(r))
            if new_rows:
                extra_vals = padded_vals.new_zeros(len(new_rows), B, E + 1, 2)
                for i, r in enumerate(new_rows):
                    extra_vals[i, :, -1] = lanes[index[r], :, 0].to(extra_vals)
                updates['values'] = torch.cat((padded_vals, extra_vals), dim=0)
                updates['keys'] = old_keys + tuple(('bp', r) for r in new_rows)
                if reading_page.row_tensor is not None:
                    extra_ids = torch.tensor(new_rows, device=reading_page.row_tensor.device,
                                             dtype=reading_page.row_tensor.dtype)
                    updates['row_tensor'] = torch.cat((reading_page.row_tensor, extra_ids), dim=0)
                if reading_page.events is not None:
                    extra_events = reading_page.events.new_zeros(
                        len(new_rows), *reading_page.events.shape[1:])
                    updates['events'] = torch.cat((reading_page.events, extra_events), dim=0)
                if reading_page.codes is not None:
                    extra_codes = reading_page.codes.new_zeros(
                        len(new_rows), *reading_page.codes.shape[1:])
                    updates['codes'] = torch.cat((reading_page.codes, extra_codes), dim=0)
            else:
                updates['values'] = padded_vals
            if reading_page.where is not None:
                updates['where'] = torch.cat((reading_page.where, scalar.where.to(reading_page.where)), dim=1)
            if reading_page.when is not None:
                updates['when'] = torch.cat((reading_page.when, scalar_when.to(reading_page.when)), dim=1)
        if scales:
            updates['concept_gains'] = tuple(scales)
            updates['order_zero_read'] = (evidence[:caps[0]], addresses[:caps[0]])
        if updates:
            object.__setattr__(owner, '_percept_field', replace(reading_page, **updates))
    return replace(joined, evidence=updated, what=None)
