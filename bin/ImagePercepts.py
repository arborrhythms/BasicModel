"""An image of intensities read with its sentence.

At a sentence's opening a row that carries an image (``InputSpace._scenes``)
adds its occurrences directly to the sentence's percept bank before the bank
is held by ``perceptualSpace``: each pixel an occurrence of the basic percept
of intensity whose region holds it, at its place of the box ``scene``, and
each multi-pixel thing beside it. Its values are perceived and its places met,
as the numeric stem does. The image's rows, read by the Pi over values
(:meth:`BasicPercepts.BasicPercepts.read_values`), and the sentence's, read by
the first Pi over forms (:meth:`BasicPercepts.BasicPercepts.read_bank`), stand
in one table of lanes from that unified bank, the image's readings after the
sentence's: a row of one reads nothing at a reading of the other. The table
goes to the one Not and the Sigma of order zero in one call
(``cs_read_bank``).

The image's readings are the places its pixels hold, each a place of the box,
the bracket over the box, and each thing's, the box of adjacent atoms within
the aperture, of a run of touching places that are not background. A row with
no image has none: its columns are empty brackets. An empty image has the
bracket alone.

At the opening's reconstruction the image is put back from the field alone
(:func:`put_back`) and charged against what was felt (:func:`charge`).
"""
from dataclasses import replace

import torch
from torch.nn import functional as F


def imaged(model, sid):
    """Whether this opening reads an image: the first sentence of a batch
    in which some row carries one."""
    scenes = model.inputSpace._scenes
    return int(sid) == 0 and scenes is not None and any(scene is not None for scene in scenes)


def perceive(model, bank, values):
    """Read values, places and adjacent shapes into the native sensory bank."""
    from Places import meet, register_percepts
    owner = model._concept_owner()
    basic = owner.basic_percepts
    observed = bank.token >= 0
    percepts = basic.perceive_intensities(values, observed)
    model.inputSpace._scene_value_reading = (percepts, bank.where[:, :percepts.shape[1], 0])
    # Admission can turn an unknown intensity into a particular percept.
    what = basic.intensity_what(values) * observed[..., None]
    bank = replace(bank, table=torch.cat((what, bank.table[..., basic.width:]), -1))
    register_percepts(basic, percepts)
    meet(owner, bank)
    bank, things = basic.with_things(bank, percepts)
    register_percepts(basic, things)
    # Each row's pixels that are parts of a thing of several places.
    model.inputSpace._scene_thing_members = tuple(
        frozenset(member for _, parts in stream for _, member in parts)
        for stream in (bank.things or ((),) * len(percepts)))
    return bank


def image_rows(model):
    """The promoted rows of the image's space: the values' rows, the
    things' rows, the rows of the places of the box, and the conjunctions
    over them alone."""
    owner = model._concept_owner()
    basic = owner.basic_percepts
    registry = model.where_registry
    lo, hi = registry.slices['scene']
    promoted = sorted(basic.sensory_rows())
    places = [row for row in promoted if row in basic.place_rows]
    inside = set()
    if places:
        cones = torch.stack([basic.place_rows[row][0] for row in places])
        at = registry.decode(cones.to(registry.grid))
        inside = {row for row, address in zip(places, at.tolist()) if lo <= address < hi}
    own = {row for row in promoted if basic.is_value(row) or row in basic.things or row in inside}
    own |= {row for row in promoted if row in basic.conjunctions
            and all(member in own for member in basic.conjunctions[row])}
    return [row for row in promoted if row in own]


def attach(model, sid, bank):
    """Attach a batch's scene image occurrences directly onto ``bank``.

    Returns ``bank`` unchanged when no row carries an image at this opening.
    Otherwise perceives pixel intensities, meets scene places, perceives
    things, registers their native rows, and returns a single unified
    :class:`BasicPercepts.PerceptBank` holding text and image occurrences
    together so ``perceptualSpace`` and ``cs_read_bank`` own one bank.
    """
    if not imaged(model, sid):
        return bank
    owner = model._concept_owner()
    registry = model.where_registry
    basic = owner.basic_percepts
    lo, hi = registry.slices['scene']
    origin = registry.boxes['scene'][0]
    scenes = model.inputSpace._scenes
    device = owner.similarity_codebook.W.device
    B, A = len(scenes), max(1, max(len(scene) for scene in scenes if scene is not None))
    values = torch.zeros(B, A, device=device, dtype=basic.value_codes.dtype)
    addresses = torch.full((B, A), lo, device=device, dtype=torch.long)
    ends = addresses.clone()
    for b, scene in enumerate(scenes):
        if not scene:
            continue
        at = registry.address(torch.tensor([[o + p for o, p in zip(origin, (x, y, z))]
                                            for x, y, z, _ in scene], device=device))
        order = at.argsort()
        n = len(scene)
        addresses[b, :n] = at[order]
        ends[b, :n] = at[order] + 1
        values[b, :n] = torch.tensor([value for *_, value in scene], device=device,
                                     dtype=values.dtype)[order]
    places = torch.stack((addresses, ends), -1)
    from Occurrence import opening_interval
    image = basic.value_bank(values, places, registry=registry, when_encoding=model.when_encoding,
                             interval=opening_interval(owner, bank.when), observed=ends > addresses)
    has = torch.tensor([scene is not None for scene in scenes], device=device)
    bracket = torch.where(has[:, None], torch.tensor([lo, hi], device=device), lo)
    where = torch.cat((image.where[:, :-1], bracket[:, None]), 1)
    # Widen the spatial bracket only. Empty images have a location but
    # no pixel occurrence to contribute a temporal factor.
    image = replace(image, where=where)
    # The image is perceived before the unified bank is read: each new row
    # is written before the reading that holds it.
    image = perceive(model, image, values)
    img_rows = tuple(image_rows(model))
    O_text = bank.token.shape[1]
    K_text = bank.where.shape[1]
    R_text = len(bank.rows)
    all_rows = tuple(bank.rows) + tuple(r for r in img_rows if r not in bank.rows)
    codes = basic.bank_codes(all_rows).to(bank.table.device)
    img_token = torch.where(image.token >= 0, image.token + K_text, -1).to(bank.token)
    # The joint reading (Alec, 2026-12-27): a row that is said words and
    # shown a scene at one opening has, after its words' readings and its
    # image's, one reading of both together, over the bracket from its
    # words to its scene at that same moment. A row with only one of the
    # two has none there: an empty interval at no moment.
    said = bank.where[:, :K_text]
    spoken = said[..., 1] > said[..., 0]
    shown = (ends > addresses).any(1).to(spoken.device)
    both = spoken.any(1) & shown
    # The words' first address; a row or a bank with no words has none, and
    # its joint reading is empty at zero.
    first = (torch.where(spoken, said[..., 0], said[..., 0].amax()).amin(1) if K_text
             else said.new_zeros(said.shape[0]))
    first = torch.where(spoken.any(1), first, torch.zeros_like(first))
    joint_where = torch.stack((first, torch.where(both, torch.as_tensor(hi, device=first.device), first)), -1)
    joint_when = (torch.where(both[:, None], bank.when[:, 0], -1) if K_text
                  else bank.when.new_full((said.shape[0], 2), -1))
    when_band = (None if bank.when_band is None else
                 torch.cat((bank.when_band, image.when_band.to(bank.when_band),
                            (bank.when_band[:, :1] if K_text else image.when_band[:, :1].to(bank.when_band))
                            * both[:, None, None].to(bank.when_band)), 1))
    values_all = torch.cat((image.values.new_zeros(bank.token.shape[0], O_text), image.values), 1)
    things_all = (
        None if image.things is None else tuple(
            tuple((o + O_text, tuple((off, p + O_text) for off, p in members))
                  for o, members in stream)
            for stream in image.things
        )
    )
    combined = replace(
        bank,
        rows=all_rows,
        codes=codes,
        span=torch.cat((bank.span, image.span.to(bank.span)), 1),
        token=torch.cat((bank.token, img_token), 1),
        time=torch.cat((bank.time, image.time.to(bank.time)), 1),
        table=torch.cat((bank.table, image.table.to(bank.table)), 1),
        activity=torch.cat((bank.activity, image.activity.to(bank.activity)), 1),
        where=torch.cat((bank.where, image.where.to(bank.where), joint_where[:, None].to(bank.where)), 1),
        when=torch.cat((bank.when, image.when.to(bank.when), joint_when[:, None].to(bank.when)), 1),
        when_band=when_band,
        things=things_all,
        values=values_all,
        image_rows=img_rows,
        image_offset=(O_text, K_text, R_text),
    )
    if bank.part_support is not None:
        support = torch.nn.functional.pad(bank.part_support,
            (0, image.token.shape[1], 0, 0, 0, len(all_rows) - R_text), value=True)
        object.__setattr__(combined, 'part_support', support)
    return combined


def _identified_pixels(model, field, place, levels):
    """Match an admitted intensity's forward code at the requested pixel.

    The transpose gives graded support for possibly overlapping percepts.
    An intensity is a codebook value: its magnitude is independent of the
    strength of its recognition. Compare hypotheses through the same pixel
    and order-zero readers used for the current observation.
    """
    from ConceptSpread import prepare_prime
    from SentenceField import inventory, primed
    owner = model._concept_owner()
    basic = owner.basic_percepts
    columns = place.any(0).nonzero().flatten()
    pattern = field.evidence
    result = pattern.new_zeros(place.shape)
    identified = torch.zeros_like(place)
    if not columns.numel() or not levels.numel():
        return result, identified
    seats = inventory(owner, field)
    if seats.ndim == 1:
        seats = seats[:, None].expand(-1, place.shape[0])
    n0 = owner.order_zero.nOutput
    inventory_rows = seats
    valid = (seats >= 0) & (seats < n0)
    seats = seats.clamp(0, n0 - 1)
    target = pattern.index_select(2, columns)
    where = field.where.index_select(1, columns)
    when = field.when.index_select(1, columns)
    B, E = where.shape[:2]
    shape = (B * E, 1)
    addresses = where.reshape(*shape, 2)
    # Other streams can have padding or a different modality at this column.
    addresses = torch.where(place.index_select(1, columns).reshape(*shape, 1), addresses, 0)
    rows = image_rows(model)
    codes = basic.bank_codes(rows)
    best = target.new_full((B, E), torch.inf)
    reference = torch.zeros_like(target)
    recognized_level = target.new_zeros(B, E)
    unique = torch.zeros_like(best, dtype=torch.bool)
    previous = target.new_zeros(owner.nVectors, B, 2) if owner.percept_delay else None
    projection = prepare_prime(owner, target.device) if field.primed is not None else None
    for level in levels.unique():
        with torch.no_grad():
            bank = basic.value_bank(level.expand(shape), addresses, registry=model.where_registry,
                                    when_encoding=model.when_encoding,
                                    interval=when.reshape(*shape, 2),
                                    observed=torch.ones(shape, device=place.device, dtype=torch.bool))
            bank = replace(bank, rows=tuple(rows), codes=codes)
            values = basic.read_values(bank)[:, :, 0].reshape(len(rows), B, E, 2)
            # The opening's own read: its divider included, and no step back.
            expected = owner._read_percept_lanes(values, rows, seats, publish=False, keep=False, present_only=True)
            expected = expected * valid[..., None, None]
            if projection is not None:
                caps = owner._field_caps()
                if sum(caps) == expected.shape[0]:
                    expected, _, _ = owner._compose_at_rows(expected[:caps[0]], caps, inventory_rows, packed=True, previous=previous)
                hypothesis = replace(field, evidence=expected, where=where, when=when, primed=None)
                expected = primed(owner, hypothesis, prepared_prime=projection).evidence
            distance = ((expected - target.detach()).square() * valid[..., None, None]).sum((0, 3))
            closer = distance < best
            unique = closer | (unique & (distance > best))
            reference = torch.where(closer[None, ..., None], expected, reference)
            recognized_level = torch.where(closer, level, recognized_level)
            best = torch.minimum(best, distance)
    # Emit the discrete centroid. Use the projection along its forward code
    # as the straight-through gradient for the reconstruction loss.
    energy = reference.square().sum((0, 3))
    residual = ((target - reference) * reference).sum((0, 3))
    # The centroid already bounds the emitted value. Saturating the
    # surrogate at unit support cuts off the gradient of an exact match.
    amplitude = 1. + residual / torch.where(energy > 0, energy, 1.)
    live = place.index_select(1, columns) & (energy > 0) & (amplitude > 0)
    graded = recognized_level * amplitude
    result[:, columns] = recognized_level + (graded - graded.detach())
    identified[:, columns] = live & unique & target.ne(0).any((0, 3))
    return result, identified


def _given_back(model, field):
    """Recover pixel and thing intensities from the field, with their place masks.

    Identify discrete pixel codes against the order-zero field. Ambiguous
    readings retain graded transpose support. A reading containing only a
    thing's concepts supplies the parts at that thing's learned extent.
    """
    from Layers import clamp_activation
    from Salience import reverse
    from SentenceField import seated_concepts

    owner = model._concept_owner()
    basic = owner.basic_percepts
    lo, hi = model.where_registry.slices['scene']
    where = field.where
    B, E = where.shape[:2]
    place = (where[..., 0] >= lo) & (where[..., 1] <= hi) & (where[..., 1] - where[..., 0] == 1)
    found = field.evidence
    rows = [row for row in range(len(basic.index)) if basic.occurrences[row] is not None and basic.is_value(row)]
    # A newly observed shape has no inverse of its own until seated.
    # Including it here lets the query paint itself over a learned shape.
    things = [t for t in basic.things if owner.concept_of_basic_percept(t) is not None]
    concepts = seated_concepts(owner, field)
    degree = clamp_activation(reverse(owner, concepts, rows + things, charted=True, present_only=True), 0., 1.)
    # A reading with no concept evidence gives back no percept.
    degree = degree * found.ne(0).any(dim=(0, 3))
    if things:
        # A thing concept also responds weakly at isolated pixel readings.
        # Its learned parts can be placed only at a matching whole extent
        # (thing_back checks this). They do not identify individual pixels.
        origins = [owner.concept_of_basic_percept(t) for t in things]
        own = {r for r in origins if r is not None
               and all(p in basic.things for p in owner.concept_percepts(r))}
        if own:
            active = concepts.ne(0).any(-1)
            count = active.sum(0)
            composite = (count > 0) & (active[sorted(own)].sum(0) == count)
            place = place & ~composite
            presence = torch.stack([(concepts[r, ..., 0] > concepts[r, ..., 1]) if r in own
                                    else torch.zeros_like(composite) for r in origins]).to(degree)
            groups = torch.where(composite, presence, degree[len(rows):])
            degree = torch.cat((degree[:len(rows)], groups))
    value = basic.felt(rows).to(found) if rows else found.new_zeros(0)
    candidates = degree[:len(rows)] * value[:, None, None]
    back = torch.cat((found.new_zeros(1, B, E), candidates)).amax(0) * place
    decoded, recognized = _identified_pixels(model, field, place, value)
    back = torch.where(recognized, decoded, back)
    index = (where[..., 0] - lo).clamp(0, hi - lo - 1)
    spread = F.one_hot(index, hi - lo).to(back) * place[..., None].to(back)            # [B, E, P]
    pixels = (back[..., None] * spread).amax(1)
    read = (degree[:len(rows)].detach() > 0).any(0)
    by_pixels = ((read | recognized)[..., None] & spread.bool()).any(1)
    if not things:
        return pixels, by_pixels, torch.zeros_like(pixels), torch.zeros_like(by_pixels)
    thing, given = basic.thing_back(things, degree[len(rows):], where, model.where_registry, lo, hi)
    return pixels, by_pixels, thing.to(pixels), given


def put_back(model, field):
    """The image put back from the field alone, ``[B, places of the box]``:
    at each place, what the pixels' rows or the things' rows give back
    there (:func:`_given_back`). Overlapping estimates pass through the
    normalized transpose. Their disagreement is charged (:func:`charge`)."""
    pixels, by_pixels, thing, by_things = _given_back(model, field)
    return model._concept_owner().basic_percepts.reconstruct_place(pixels, by_pixels, thing, by_things)


def given(model, field):
    """The image given out, by row: the intensities over the box ``[places
    of the box]`` put back from ``field`` alone (:func:`put_back`), or
    ``None`` for a row with no reading in the box, which had no image."""
    lo, hi = model.where_registry.slices['scene']
    where = field.where
    has = ((where[..., 0] >= lo) & (where[..., 1] <= hi) & (where[..., 1] > where[..., 0])).any(-1)
    back = put_back(model, field).detach()
    return tuple(image if bool(held) else None for image, held in zip(back, has.tolist()))


def relations(bank):
    """The relations of place among the things of an image's bank: each
    thing of several places (:meth:`BasicPercepts.BasicPercepts.with_things`)
    and each pixel, a thing of one place. For every ordered pair of two
    things and each axis of the box: whether the first lies wholly before the
    second on that axis, its greatest coordinate there less than the other's
    least; and whether they touch by a side across that axis, a place of
    each one apart on that axis and at one on the others, with no place in
    common. Each on two lanes, for and against.

    Returns each thing's occurrence ``[B, T]`` (``-1`` where none), and the
    lanes ``[B, T, T, 2, axes, 2]``: the first thing, the second, the
    relation (before, touching), the axis in the box's order, for and
    against; nothing where either is none or the two are one."""
    registry = bank.registry
    B = bank.token.shape[0]
    device = bank.span.device
    lo, hi = registry.slices['scene']
    real = ((bank.span[..., 1] > bank.span[..., 0])
            & (bank.span[..., 0] >= lo) & (bank.span[..., 1] <= hi))
    found = []
    for b in range(B):
        composite = dict(bank.things[b]) if bank.things else {}
        pixels = [o for o in real[b].nonzero().flatten().tolist() if o not in composite]
        at = dict(zip(pixels, registry.place(bank.span[b, pixels, 0].cpu()).tolist())) if pixels else {}
        found.append([(o, [at[o]]) for o in pixels]
                     + [(o, [at[p] for _, p in members]) for o, members in composite.items()])
    T = max(map(len, found), default=0)
    D = len(registry.axes)
    occurrence = torch.full((B, T), -1, dtype=torch.long, device=device)
    lanes = torch.zeros(B, T, T, 2, D, 2, device=device)
    for b, things in enumerate(found):
        if not things:
            continue
        n = len(things)
        occurrence[b, :n] = torch.tensor([o for o, _ in things], device=device)
        places = sorted({tuple(p) for _, held in things for p in held})
        index = {p: i for i, p in enumerate(places)}
        P = torch.tensor(places, device=device)                                       # [N, D]
        holds = torch.zeros(n, len(places), device=device)                            # [n, N]
        pairs = [(t, index[tuple(p)]) for t, (_, held) in enumerate(things) for p in held]
        holds[tuple(torch.tensor(i, device=device) for i in zip(*pairs))] = 1
        big = torch.iinfo(torch.long).max
        low = torch.where(holds.bool()[..., None], P[None], big).amin(1)              # [n, D]
        high = torch.where(holds.bool()[..., None], P[None], -big).amax(1)
        before = high[:, None] < low[None]                                            # [n, n, D]
        apart = (P[:, None] - P[None]).abs()                                          # [N, N, D]
        one = torch.eye(D, dtype=torch.bool, device=device)
        side = ((apart[:, :, None] == one.long()).all(-1)).float()                    # [N, N, D]
        touching = torch.einsum('tn,nmd,um->tud', holds, side, holds) > 0
        shared = (holds @ holds.T) > 0
        touching = touching & ~shared[..., None]
        relation = torch.stack((before, touching), 2).float()                         # [n, n, 2, D]
        pair = ~torch.eye(n, dtype=torch.bool, device=device)
        lanes[b, :n, :n] = torch.stack((relation, 1 - relation), -1) * pair[..., None, None, None]
    return occurrence, lanes


def felt(model, device, dtype):
    """Each row's image over the box, ``[B, places of the box]``: a pixel's
    value at its place, nothing where none is; and whether the row has an
    image ``[B]``."""
    registry = model.where_registry
    lo, hi = registry.slices['scene']
    origin = registry.boxes['scene'][0]
    scenes = model.inputSpace._scenes
    image = torch.zeros(len(scenes), hi - lo, device=device, dtype=dtype)
    for b, scene in enumerate(scenes):
        for x, y, z, value in scene or ():
            address = int(registry.address(torch.tensor([o + p for o, p in zip(origin, (x, y, z))])))
            image[b, address - lo] = value
    return image, torch.tensor([scene is not None for scene in scenes], device=device)


def charge(model, errors, sid, field, active):
    """The image's term of the opening's errors, ``reconstruction_order_zero.image``:
    the squared difference place by place over the box between what is put
    back and what was felt, against what was felt (``Error.squared``),
    weighted as the sentence's reconstruction is. Where a thing's and a
    pixel's concepts both give a place back and differ, the difference is
    charged too, ``reconstruction_order_zero.things``, against what the
    pixels give back. A row with no image is charged nothing for one.
    ``None`` where this opening reads no image."""
    if not imaged(model, sid):
        return None
    pixels, by_pixels, thing, by_things = _given_back(model, field)
    both = by_pixels & by_things
    back = model._concept_owner().basic_percepts.reconstruct_place(pixels, by_pixels, thing, by_things)
    image, has = felt(model, back.device, back.dtype)
    mask = active.to(has.device) & has
    errors.squared('reconstruction_order_zero.image', back, image, mask=mask,
                   weight=model.loss.reconstruction_scale, category='reconstruction')
    if bool(both.any()):
        errors.squared('reconstruction_order_zero.things', thing * both, pixels * both, mask=mask,
                       weight=model.loss.reconstruction_scale, category='reconstruction')
    return back


def scene_idea(model, tree, field):
    """The STM witness for episodic memory, after the motor has finished.

    Passive observations can end without an enqueue. In that case encode
    the open field's peak through the same STM deposit as an attended leaf.
    This close cannot generate an action or make another lexical arrival.
    """
    from GraphPump import deposit
    from Memory import ParseFrontier as C
    from SentenceField import inventory
    at = C.at(tree)
    if field.where.size(1):
        owner = model._concept_owner()
        lo, hi = model.where_registry.slices['scene']
        start, stop = field.where.unbind(-1)
        valid = (start >= lo) & (start < hi) & (stop > start)
        peak = owner.strongest_concept(field.evidence, inventory(owner, field),
                                       field.concept_ids, valid, owner.nVectors)
        stream = torch.arange(len(at), device=at.device)
        position = peak.place.clamp_min(0)
        point = owner.similarity_codebook.lookup_rows(peak.row.clamp_min(0), streams=True)
        where = field.wires[stream, position]
        tree, _ = deposit(tree, peak, at < 0, point, where,
                          torch.zeros_like(tree[C.WHEN][:, 0]), model.symbolSpace.ltm_store.when_start,
                          None, None, None)
        at = C.at(tree)
    value = C.gather(tree[C.BUFFER], at.clamp_min(0))
    return torch.where((at >= 0)[:, None], value, 0.)
# -- The objects of an image, and their names -----------------------------------
#
# One intensity modality (Alec, 2026-12-27): a value beside the words is a
# scene of one pixel (``InputSpace.scalar_pixel``), read as every pixel is.
# An image's objects are its pixels that touch no other (a thing of one
# place); a thing of several places is the mereological whole of its pixels
# (``BasicPercepts.with_things``). What a word names by being said with an
# object is kept here for any image; nothing of it is a second reader.

def level(value):
    """A value as the intensity it is read at: itself, from 0 to 1. A number
    above 1 is no intensity (``InputSpace.scalar_pixel``): its caller charts
    it first (``NumericPercepts.feeling``)."""
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError(f'an intensity is from 0 to 1, not {value!r}: '
                         'chart a number with NumericPercepts.feeling before it is perceived')
    return value


def code(owner, value):
    """A value's code (rule 55): in the parts half the bins at or below the
    level it falls to, in the wholes half its level's group."""
    basic = owner.basic_percepts
    point = owner.similarity_codebook.W.new_zeros(owner.similarity_codebook.W.shape[-1])
    felt = basic.levels[basic.fall(torch.tensor(level(value)))]
    point[:basic.identity_width] = basic.value_code(felt, basic.identity_width)
    point[basic.identity_width:basic.width] = basic.value_whole(felt)
    return point


def bare(owner, points):
    """Points that are a value's code and nothing else."""
    basic = owner.basic_percepts
    return (basic.bin_of(points[..., :basic.width]) >= 0) & ~points[..., basic.width:].ne(0).any(-1)


def perceive_level(owner, value):
    """The basic percept of intensity ``value`` falls to, exposed as a
    native sensory row without declaring a concept."""
    basic = owner.basic_percepts
    felt = torch.tensor(level(value), device=basic.levels.device, dtype=basic.levels.dtype)
    return basic.observe(basic.perceive_intensity(felt))


def concepts(owner):
    from PerceptCollections import definitions
    return {row: edges for row, edges in definitions(owner).items()
            if all(owner.basic_percepts.is_value(percept) for percept, _ in edges)}


def observe(owner, word, value, occurrence, *, stream):
    from PerceptCollections import observe as collect
    return collect(owner, int(word), perceive_level(owner, value), occurrence, stream=stream)


def look(model, tree, field):
    """Mark the thing attention took in each row of this opening
    (``PerceptCollections.attended``). It is the thing whose place the newest
    chunk of STM holds, the leaf the walk deposited; where STM holds none of
    them (a row of words keeps its scene in the field), it is the thing the
    open field reads most strongly, if one is: equal things are none of them
    by the saying alone."""
    found = getattr(model, '_opening_things', None)
    if not found or not field.where.size(1):
        return
    from architecture import WHERE_WIRES
    from Memory import ParseFrontier as C
    at = C.at(tree)
    held = C.gather(tree[C.WHERE], at.clamp_min(0))[..., :WHERE_WIRES]
    wires = None if field.wires is None else field.wires[..., :WHERE_WIRES]
    start, stop = field.where.unbind(-1)
    score = field.evidence.detach().clamp_min(0).sum(-1).amax(0)
    taken = {}
    for stream, group in found.items():
        columns = {}
        for column in ((stop[stream] - start[stream]) == 1).nonzero().flatten().tolist():
            columns.setdefault(int(start[stream, column]), column)
        places = [thing['where'] for thing in group if thing['where'] in columns]
        if not places:
            continue
        if wires is not None and int(at[stream]) >= 0:
            kept = [place for place in places
                    if bool((wires[stream, columns[place]] == held[stream].to(wires)).all())]
            if len(kept) == 1:
                taken[stream] = kept[0]
                continue
        strength = [float(score[stream, columns[place]]) for place in places]
        best = max(strength)
        if strength.count(best) == 1:
            taken[stream] = places[strength.index(best)]
    if taken:
        model._opening_attended = taken


def present(model, sid):
    """Keep this opening's objects: each pixel that touches no other, with
    its native row, its place and its occurrence in the pool of the moment.
    A scene of one dark pixel has that pixel for its object; elsewhere the
    dark is background and no thing."""
    from PerceptCollections import hold
    hold(model)
    if not imaged(model, sid):
        return
    seen = getattr(model.inputSpace, '_scene_value_reading', None)
    if seen is None:
        return
    percepts, addresses = seen
    scenes = model.inputSpace._scenes
    owner = model._concept_owner()
    basic, pool = owner.basic_percepts, owner.mtm
    from dataclasses import replace as changed
    from Occurrence import sentence_tick
    tick = sentence_tick(model, sid)
    members = getattr(model.inputSpace, '_scene_thing_members', ()) or ()
    width = owner.similarity_codebook.W.shape[-1]
    found = {}
    for stream, scene in enumerate(scenes):
        if not scene:
            continue
        rows = percepts[stream].tolist()
        places = addresses[stream].tolist()
        held = members[stream] if stream < len(members) else ()
        values = basic.felt([row for row in rows if row >= 0])
        dark = dict(zip([row for row in rows if row >= 0], (values <= 0).tolist()))
        readings = []
        for column, row in enumerate(rows):
            if row < 0 or column in held or (dark[row] and len(scene) > 1):
                continue
            reference = ('bp', row)
            point = owner.similarity_codebook.W.new_zeros(width)
            point[:basic.width] = basic.code(row).to(point)
            key = pool.open(reference, kind=None, when=tick, value=point, pending=False)
            entry = pool.entries[key]
            pool._release_id(entry)
            pool.entries[key] = changed(entry, transient=None, refinement=dict(entry.refinement,
                members=((reference, reference),), promoted_percept=row))
            pool.record_link(key, reference, stream, kind='percept', order=-1)
            readings.append(dict(candidate=key, occurrence=reference, percept=row, point=point,
                                 where=places[column]))
        if readings:
            found[stream] = tuple(readings)
    hold(model, found)


def commit(model, sid, active):
    """The kept close supplies paired word/percept observations to one
    writer: each word said with the thing attention took in its row
    (``PerceptCollections.attended``), among however many."""
    present = getattr(model, '_opening_things', {})
    if not present or sid != 0 or not model.training:
        return
    from PerceptCollections import attended, observe as collect
    owner = model._concept_owner()
    for batch in present:
        reading = attended(model, batch)
        if reading is None or not bool(active[batch]):
            continue
        from GroundedSequence import units
        for form in dict.fromkeys(units(model, batch)):
            word = owner.interpret.word_for_form(form)
            if word is not None and form:
                args = (word, reading['percept'], reading['occurrence'])
                if getattr(getattr(owner, 'order_zero', None), 'reading', False):
                    # Updating an existing collection must wait for backward.
                    owner.__dict__.setdefault('_pending_intensity_views', []).append((*args, batch))
                else:
                    collect(owner, *args, stream=batch)


def read_collections(model, sid, bank, a0):
    """The order-zero read with each named collection of intensities read at
    each pixel by its boundaries (rule 55; ``PerceptCollections.read``): a
    collection holds the levels from its least member to its greatest, and
    holds them at every place of the box alike, so an object named at one
    place is the same object at another and beside others. ``a0`` is the
    read of ``bank`` ``[S, B, readings, 2]`` before it is composed; a row
    with no image, and a model with no such collection, has it unchanged."""
    offset = getattr(bank, 'image_offset', None)
    seen = getattr(model.inputSpace, '_scene_value_reading', None)
    if offset is None or seen is None or not imaged(model, sid):
        return a0
    from PerceptCollections import read
    owner = model._concept_owner()
    basic = owner.basic_percepts
    named = concepts(owner)
    if not named:
        return a0
    percepts = seen[0]
    B, A = percepts.shape
    O_text, K_text, _ = offset
    live = (percepts >= 0).to(a0.device)
    points = a0.new_zeros(B, A, owner.similarity_codebook.W.shape[-1])
    what = basic.intensity_what(bank.values[:, O_text:O_text + A]) * live[..., None].to(bank.values.device)
    points[..., :basic.width] = what.to(points)
    inventory = owner._field_inventory_rows(a0.device)[:len(a0)]
    if inventory.ndim == 1:
        inventory = inventory[:, None].expand(-1, B)
    window = a0[:, :, K_text:K_text + A]
    for row, lanes in read(owner, points).items():
        if row in named:
            at = (inventory == row)[:, :, None] & live[None]
            window = torch.where(at[..., None], lanes[None].to(window), window)
    return torch.cat((a0[:, :, :K_text], window, a0[:, :, K_text + A:]), 2)


def reading(owner, points):
    """One reading at the scene's first place: each percept collection read
    at the points by its boundaries, the reader that
    ``FieldProjection.wholes`` uses (``PerceptCollections.read``)."""
    from PerceptCollections import read
    from Understanding import ConceptualField
    B, E = points.shape[:2]
    collections = read(owner, points)
    rows = sorted(collections)
    ids = torch.tensor([owner.concept_id_at_row(row) for row in rows], device=points.device, dtype=torch.long)
    evidence = (torch.stack([collections[row] for row in rows]) if rows
                else points.new_zeros(0, B, E, 2))
    where = owner.where_registry.intervals('scene', torch.zeros(B, E, device=points.device, dtype=torch.long))
    return ConceptualField(ids, evidence, where, torch.zeros_like(where), None)


def holds(evidence):
    """A collection holds a value where it reads it for more than against:
    the boundary is 0 or 1 (rule 55), so no threshold is needed."""
    return evidence[..., 0] > evidence[..., 1]


def reconstruct(owner, *, word=None, value=None):
    """The way back between a word and an intensity: a word's, the least of
    its collection's members' levels; an intensity's, the forms of the words
    that name a collection holding it."""
    from PerceptCollections import objects as named, definitions
    if value is None:
        collections = concepts(owner)
        known = tuple(cid for cid in named(owner, word) if owner.symbol_seat(cid) in collections)
        if len(known) != 1:
            return None
        members = [percept for percept, _ in definitions(owner)[owner.symbol_seat(known[0])]]
        return float(owner.basic_percepts.felt(members).amin())
    field = reading(owner, code(owner, value)[None, None])
    collections = concepts(owner)
    return tuple(form for cid, evidence in zip(field.concept_ids.tolist(), field.evidence[:, 0, 0])
                 if owner.symbol_seat(cid) in collections and bool(holds(evidence.detach()))
                 for form in named_forms(owner, cid))


def named_forms(owner, cid):
    """The forms of the words that name a collection: those tied to it at
    the definition threshold or above (:func:`PerceptCollections.words`)."""
    from PerceptCollections import words
    return tuple(form for word in words(owner, cid)
                 if (form := owner.interpret.lexical_form(word)) is not None)


def decode(owner, field, percepts=()):
    """Each row's intensity and the words that name it, from the readings
    of ``field`` in the scene's box."""
    collections = concepts(owner)
    lo, hi = owner.where_registry.slices['scene']
    result = []
    for batch in range(field.evidence.shape[1]):
        ids = field.concept_ids if field.concept_ids.ndim == 1 else field.concept_ids[:, batch]
        lanes = field.evidence[:, batch].detach()
        where = field.where[batch]
        inside = ((where[..., 0] >= lo) & (where[..., 1] <= hi) & (where[..., 1] > where[..., 0])).to(lanes.device)
        held = (holds(lanes) & inside).any(-1)
        # A concept read on more than one row of the field is found once.
        found = list(dict.fromkeys(cid for cid, value in zip(ids.tolist(), held)
                                   if owner.symbol_seat(cid) in collections and bool(value)))
        words = tuple(form for cid in found for form in named_forms(owner, cid))
        # The row's things, at whatever places: their one level, if one.
        levels = set(owner.basic_percepts.felt(list(percepts[batch])).tolist()) if (
            batch < len(percepts) and percepts[batch]) else ()
        if len(levels) == 1:
            value = float(next(iter(levels)))
        else:
            named = [owner.interpret.reverse(cid) for cid in found]
            if not named:
                named = [cid for cid, value in zip(ids.tolist(), lanes[..., 0].amax(-1)) if float(value) > 0
                         and cid in owner.definitions.word_ids]
            candidates = [value for word in named if (value := reconstruct(owner, word=word)) is not None]
            value = candidates[0] if len(set(candidates)) == 1 else None
        result.append(dict(number=value, words=words))
    return tuple(result)


def readings(model, width):
    """How many readings the opening's leaves can be addressed by: the
    words', and after them the scene's, by one index. The image is read
    when the sentence opens, after its walk is laid out, so this is the
    most its readings can be: each pixel, each thing (a run of more than
    one pixel, so no more of them than pixels), the image's bracket and
    the joint reading."""
    scenes = getattr(model.inputSpace, '_scenes', None) or ()
    pixels = max((len(scene) for scene in scenes if scene is not None), default=0)
    return width + 2 * max(1, pixels) + 2


def leaves(model, concept_rows, concept_ids, ideas, presences, width):
    """What the close holds of the leaves that are a scene's places, in the
    tables its words' leaves are held in (each ``[B, readings, ...]``, the
    words' first ``width``): at a thing's reading, the object that already
    holds its percept (``PerceptCollections.holder``) as its concept, where
    there is one, the thing's point as its idea, and its presence. Nothing
    here is a word; a thing no object holds has no concept, as a form no
    one has named has none."""
    from PerceptCollections import holder, things
    owner = model._concept_owner()
    bank = model.perceptualSpace.sentence_bank(0) or model.perceptualSpace.sentence_bank()
    if bank is None or bank.image_offset is None:
        return concept_rows, concept_ids, ideas, presences
    concept_rows, concept_ids, ideas, presences = (
        concept_rows.clone(), concept_ids.clone(), ideas.clone(), presences.clone())
    for stream in range(concept_ids.size(0)):
        found = {thing['where']: thing for thing in things(model, stream)}
        if not found:
            continue
        starts = bank.where[stream, width:concept_ids.size(1), 0].tolist()
        ends = bank.where[stream, width:concept_ids.size(1), 1].tolist()
        for reading, (lo, hi) in enumerate(zip(starts, ends), width):
            thing = found.get(lo) if hi == lo + 1 else None
            if thing is None:
                continue
            identity = holder(owner, (thing['percept'],))
            if identity is not None:
                concept_ids[stream, reading] = identity
                row = owner._concept_allocator.layer(0).concept_rows(
                    torch.as_tensor([identity], device=concept_rows.device))
                concept_rows[stream, reading] = row[0]
            size = min(ideas.size(-1), thing['point'].numel())
            ideas[stream, reading, :size] = thing['point'][:size].to(ideas)
            presences[stream, reading] = 1
    return concept_rows, concept_ids, ideas, presences


class ImagePlan:
    """Immutable Pi factors for repeated looks at the same multimodal opening.

    Locations, value comparisons and the shifts of each thing are independent
    of attention. Only state, activity and the resulting maxima change per tick.
    """
    def __init__(self, basic, bank, rows, occurrences):
        from BasicPercepts import attended, held_at, reading_scope
        from Salience import rows_read

        text, image, positions = basic.image_banks(bank, None)
        ot, kt, rt = bank.image_offset
        device = bank.table.device
        at = bank.row_ids.new_tensor([positions[r] for r in image.rows])
        # Image rows can already be among the text rows. As in read_bank,
        # their image reading supersedes their text reading.
        keep = torch.ones(len(bank.rows), device=device, dtype=torch.bool).index_fill(0, at, False)
        look = attended(text)
        if rt:
            part, whole = held_at(text, look.table, occurrences=look.index)
            part = part * keep[:rt, None, None] * look.filled[None]
            location = basic.place_factor(look.table, text.rows)
        else:
            # A purely visual opening has no form rows to compare.
            part = whole = location = bank.table.new_zeros(0, *text.token.shape)
        self.part = F.pad(part, (0, occurrences - ot, 0, 0, 0, rows - rt))

        def combine(words, pixels):
            left = F.pad(words, (0, 0, 0, 0, 0, rows - rt))
            right = pixels.new_zeros(rows, *pixels.shape[1:]).index_copy(0, at, pixels)
            return F.pad(torch.cat((left, right), 2), (0, occurrences - bank.token.size(1)))

        self.content = combine(part * whole, basic.value_events(image, unit=True)[..., 0])
        self.location = combine(location, basic.parthood(image))
        self.state = basic._state_entries(bank.row_ids, bank.table)
        self.state = F.pad(self.state, (0, 0, 0, 0, 0, rows - len(bank.rows)))
        self.valid = torch.arange(rows, device=device) < len(bank.rows)
        self.salience = F.pad(rows_read(basic, bank),
                              (0, occurrences - bank.token.size(1), 0, 0, 0, rows - len(bank.rows)))
        self.codes = F.pad(basic._content_codes(bank), (0, 0, 0, rows - len(bank.rows)))
        # Build the reading/occurrence incidence table once. A thing owns
        # its own reading. The image bracket also holds the pixels.
        scope = torch.zeros(len(bank.token), bank.where.size(1)-1, occurrences,
                            device=device, dtype=torch.bool)
        scope[:, :kt, :ot] = reading_scope(text, kt) & look.filled[:, None]
        tokens = torch.arange(image.where.size(1), device=device)
        holds, multiple = basic.image_scope(image)
        scope[:, kt:, ot:bank.token.size(1)] = (
            (image.token[:, None] == tokens[None, :, None]) | (holds & multiple[None, :, None]))
        self.text_occurrence = torch.arange(occurrences, device=device) < ot
        self.scope = scope
        self.tokens = torch.cat((look.token, bank.token[:, ot:]), 1)
        self.tokens = F.pad(self.tokens, (0, occurrences - bank.token.size(1)), value=-1)
        self.wide = None
        if basic.part_sigma:
            wide = (image.where[..., 1] - image.where[..., 0]) > basic.span()
            value = torch.zeros(rows, dtype=torch.bool, device=device)
            value[at] = value.new_tensor([basic.is_value(r) for r in image.rows])
            self.wide = value[:, None, None] & F.pad(wide, (kt, 0))[None]

    def read(self, bank, activity):
        from BasicPercepts import field_factor, state_of, has_state, scoped_max
        from PerceptField import PerceptField
        factor = self.location
        if has_state(bank.table, bank.width):
            factor = factor * field_factor(state_of(bank.table, bank.width), self.state)
        at = factor * (bank.activity if activity is None else activity)[None]
        def lanes(x):
            return torch.stack((x, torch.zeros_like(x)), -1)
        events = lanes(self.content * at)
        scope = self.scope
        if activity is None:
            # Without an aperture the text reader pools by token alone.
            tokens = torch.arange(bank.image_offset[1], device=bank.token.device)
            scope = torch.cat((self.tokens[:, None] == tokens[None, :, None],
                               scope[:, bank.image_offset[1]:]), 1)
        values = scoped_max(events, scope)
        if self.wide is not None:
            values = values.masked_fill(self.wide[..., None], 0.)
        k = bank.image_offset[1]
        both = bank.when[:, -1, 1] > bank.when[:, -1, 0]
        joint = values.amax(2, keepdim=True) * both[None, :, None, None]
        boundaries = torch.stack((scoped_max(lanes(self.part * at), scope[:, :k]), values[:, :, :k]))
        index = torch.arange(bank.token.size(1), device=bank.token.device)
        text = self.text_occurrence
        return PerceptField(bank.row_keys, torch.cat((values, joint), 2), events, bank.span,
            bank.where, bank.when, when_band=bank.when_band,
            boundaries=F.pad(boundaries, (0, 0, 0, bank.where.size(1)-k)),
            reading=self.tokens, index=torch.where(text | (self.tokens >= 0), index, -1),
            narrowed=activity is not None, row_tensor=bank.row_ids, codes=self.codes)


def prepare_scan(basic, bank):
    """Bucket occurrences and rows without adding a reading or a live address."""
    from BasicPercepts import has_state
    if (basic.full or basic.conjunctions or basic.state_entries is None
            or has_state(bank.table, bank.width) or not bank.image_rows):
        return bank
    n, count = len(bank.rows), bank.token.size(1)
    # Delayed image readings can cross 128 rows on the second traversal
    # of a small rehearsal. Reserve one layout for both traversals.
    rows = min(basic.capacity, 1 << (max(n, 256, 8 * len(bank.token)) - 1).bit_length())
    occurrences = 1 << (max(count, 16) - 1).bit_length()
    # Use distinct, unallocated physical columns for the zero inputs.
    # Never alias a real row (including one held only in the delay).
    if basic.capacity - len(basic.index) < rows - n:
        return bank
    plan = ImagePlan(basic, bank, rows, occurrences)
    extra = occurrences - count
    empty = tuple(range(basic.capacity - (rows-n), basic.capacity))
    return replace(bank, rows=bank.rows + empty, codes=F.pad(bank.codes, (0, 0, 0, rows-n)),
                   span=F.pad(bank.span, (0, 0, 0, extra)), table=F.pad(bank.table, (0, 0, 0, extra)),
                   activity=F.pad(bank.activity, (0, extra)), token=F.pad(bank.token, (0, extra), value=-1),
                   time=F.pad(bank.time, (0, extra)), values=F.pad(bank.values, (0, extra)), image_plan=plan)
