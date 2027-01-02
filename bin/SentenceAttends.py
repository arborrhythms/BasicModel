"""Focused Attention over the sentence bank.

With singlePump, ordinary network activation lights sensory rows. The
current ascent supplies both Attention and a direct STM enqueue. The
following request schedule remains available for older models.

A look (§21, rules 34, 37, 39, 79 and 80): the request is ``look``'s read
of the conceptual field (:mod:`LookNetwork`), over concepts; an occurrence's
activity is its salience, the request carried down by the model's way back
(:func:`Salience.reverse`), multiplied by its own activity. Reading the bank with that activity gives
the returned field, and the rows of the first Pi it lit most are what the
look leaves in the loop's buffer (:func:`returned`), which ``enqueue`` puts in
STM with the look's word. The request assigns selection
probabilities to the eligible words, and a retained word is lowered in
the bank's own activity over its extent.
"""
import contextlib
import os
from typing import NamedTuple
from collections.abc import Sequence
from Memory import ParseFrontier, STMAttendHistory
from SensoryField import Surface
from ValueOps import cover_loss, remember_clause

# Places in the loop's clause records (``rem_carry``): the count, the nine
# fields of each clause's tree (``REM_TREE``), then which records hold a
# clause, the round of each, the loss after each, and the cover.
REM_TREE = ('nodes', 'children', 'operator', 'rows', 'rule', 'refs', 'identity', 'heads',
            'truth', 'where', 'when', 'held', 'root')
REM_VALID, REM_ROUND, REM_LOSS = range(1 + len(REM_TREE), 4 + len(REM_TREE))


def open_cues(language):
    """What :meth:`ParseFrontier.closed` needs to see an application that still
    waits for its operand: the grammar's optional ``pending`` concept."""
    speech = getattr(language, 'parts_of_speech', None)
    symbols = getattr(speech, '_operation_symbols', None)
    if symbols is None or not symbols.numel():
        return {}
    return {name: symbols[speech.operations.index(name)]
            for name in ('pending', 'modifier') if name in speech.operations}


def admissible_clause(clause, ends):
    """A pump response at a different order cannot name a typed result.

    Check the durable tree contract while the operator can still fail.
    Unseated composite nodes have a structural type. Leaves need seats.
    """
    from OrderContract import derive
    seats, orders = clause['rows'], clause['orders']
    rank = (seats[..., None] >= ends[:, None]).sum(-1)
    seated = (seats >= 0) & (rank == orders)
    left, right = clause['children'].unbind(-1)
    def operand(at):
        return torch.where(at >= 0, orders.gather(1, at.clamp_min(0)), -1)
    derived = derive(clause['rule'], operand(left), operand(right), ends.size(1))
    composite = ((orders >= 0) & (orders == derived) & ((seats < 0) | seated)
                 & (clause['operator'] >= 0))
    leaf = seated & (clause['operator'] < 0) & (clause['rule'] < 0)
    valid = torch.where(left >= 0, composite, leaf)
    return (~clause['held'] | valid).all(1)


def staged_clauses(record):
    """The clauses a record holds, for each row a list in the order they
    were remembered: each a mapping of the fields of its tree
    (``REM_TREE``). Read by the named places of the record, whose later
    entries (the rounds, the losses, the cover, the charge) are not clauses."""
    tree, valid = record[1:REM_VALID], record[REM_VALID]
    if len(tree) != len(REM_TREE) or valid.dtype != torch.bool:
        raise ValueError('a clause record holds nine tree fields and then its validity')
    return [[{name: value[b, k] for name, value in zip(REM_TREE, tree)}
             for k in range(valid.shape[1]) if bool(valid[b, k])]
            for b in range(valid.shape[0])]
import torch
from util import witness_dtype
import DebugTrace
import GraphPump
from HostReads import free
from RoundTensors import choose_each
from torch.nn import functional as F

from BasicPercepts import WHERE_WIRES, attended_capacity, reading_scope
from LookNetwork import at_rows, spread_once
from ConceptSpread import prepare_ladders, through_ladders


def _readback_scores_bank(flat_values, codes, *, meaning_start=None):
    """Batched scale-free readback scores ``[N, L]`` matching :func:`SentenceUnderstanding.readback_scores`."""
    if meaning_start is not None:
        return F.cosine_similarity(
            flat_values[:, None, :meaning_start],
            codes[None, :, :meaning_start].to(flat_values),
            dim=-1,
        ).abs()
    codes_f = codes.to(flat_values)
    square = codes_f.square().sum(-1)
    nonzero = square > 0
    denom = torch.where(nonzero, square, torch.ones_like(square))
    activation = (flat_values[:, None] * codes_f[None]).sum(-1) / denom[None]
    cosine = F.cosine_similarity(flat_values[:, None], codes_f[None], dim=-1)
    return torch.where(nonzero[None], activation * cosine, 0.)


def _buffer_concepts(owner, buffer, rows, current, *, include_delay):
    """Read the held basic percepts through Sigma without publishing another look."""
    live = len(owner.basic_percepts.index)
    cap = min(owner.order_zero.nInput, getattr(owner.basic_percepts, 'capacity', owner.order_zero.nInput))
    count = min(cap, 1 << (max(live, 256) - 1).bit_length()) if live else 0
    ids = torch.where(buffer.percepts >= 0, buffer.percepts, count)
    present = current.new_zeros(len(ids), count + 1).scatter_reduce(
        1, ids.long(), buffer.activity.to(current), 'amax')[:, :count].T
    lanes = torch.stack((present, torch.zeros_like(present)), -1).unsqueeze(2)
    inputs = torch.arange(count, device=rows.device)
    basic_rows = rows[:owner.order_zero.nOutput]
    if include_delay:
        return owner._read_percept_lanes(lanes, inputs, basic_rows, publish=False, keep=False)
    return owner.order_zero_field(lanes, inputs, basic_rows)


def intuit_sensory(owner, buffer, current=None):
    """Run order-0 Basic Level cognition over ``buffer`` and return the most salient concept."""
    dev = buffer.percepts.device
    if current is None:
        cb = getattr(owner, 'similarity_codebook', None)
        ref_dtype = cb.W.dtype if cb is not None and getattr(cb, 'W', None) is not None else torch.float32
        current = torch.zeros(buffer.percepts.shape[0], 1, device=dev, dtype=ref_dtype)
    rows = torch.arange(int(owner.nVectors), device=dev, dtype=torch.long)
    zero_field = _buffer_concepts(owner, buffer, rows, current, include_delay=False)
    salience = zero_field[:, :, 0, 0].clamp_min(0).T
    if salience.shape[1] == 0:
        B = int(buffer.percepts.shape[0])
        none_row = torch.full((B,), -1, dtype=torch.long, device=dev)
        zero_act = torch.zeros(B, dtype=current.dtype, device=dev)
        zero_val = torch.zeros(B, int(getattr(owner, 'concept_dim', 0) or 0), dtype=current.dtype, device=dev)
        return dict(row=none_row, activation=zero_act, value=zero_val, valid=torch.zeros(B, dtype=torch.bool, device=dev),
                    field=zero_field)
    best_act, best_idx = salience.max(dim=-1)
    valid = best_act > 0
    best_row = torch.where(valid, best_idx, -1)
    cb = getattr(owner, 'similarity_codebook', None)
    if cb is not None and getattr(cb, 'W', None) is not None and int(cb.W.shape[0]) > 0:
        safe_row = best_row.clamp(0, int(cb.W.shape[0]) - 1)
        vec = cb.lookup_rows(safe_row, streams=True).to(device=dev, dtype=current.dtype)
        vec = torch.where(valid[:, None], vec, 0.0)
    else:
        vec = torch.zeros(salience.shape[0], 0, dtype=current.dtype, device=dev)
    return dict(row=best_row, activation=best_act, value=vec, valid=valid, field=zero_field)


def read_look(owner, activity, bank, fixation=None, previous=None, field_caps=None, *, opening=False, row_filter=None,
              proprio=None, expectation=None, beta=None, attachment=None):
    """Read the percepts and concepts of this fixation at its own inventory seats."""
    from Understanding import ConceptualField
    percepts = owner.basic_percepts.read_bank(bank, activity, fixation=fixation)
    reading = percepts
    if expectation is not None:
        from GraphPump import gate
        reading = gate(percepts, expectation, beta)
    knowing, binding, zero, acts, selected = owner.bound_content(
        reading, previous, field_caps, opening=opening, row_filter=row_filter, proprio=proprio,
        attachment=attachment)
    names = binding[2]
    wires = owner._reading_wires(bank, fixation)
    field = ConceptualField.from_composition(names, knowing, percepts.where, percepts.when, wires)
    return field, percepts, binding, zero, acts, selected


def perceive(model, activity, bank, *, fixation=None):
    """Publish a look's read. The basic percept delay advances at the opening."""
    owner = model._concept_owner()
    owner._open_read()
    return publish_look(owner, read_look(owner, activity, bank, fixation))


def publish_look(owner, reading):
    field, percepts, binding, zero, acts, selected = reading
    owner._publish_binding(binding)
    owner._publish_levels(acts, selected)
    owner._cs_last_a0 = owner._cs_order0_raw = zero
    owner._percept_field = percepts
    owner._cs_field_where, owner._cs_field_when = field.where, field.when
    owner._cs_field_wires = field.wires
    return field


def attended_activity(share, own):
    """Weight occurrence intensity without clipping louder inputs to a tie."""
    return share * own


def lit_rows(perception):
    """Each row's value under a look's map, ``[R, B]``: the greatest over
    the occurrences of what the row reads there, for (``part * whole *
    at``, ``at`` carrying the occurrence's share)."""
    return perception.events[..., 0].amax(2) if perception.events.shape[2] else (
        perception.events.new_zeros(perception.events.shape[:2]))


def _attended_state(sal_map, activity):
    """Weighted ``(sought, avoided)`` ``.state`` ``[B, 2]`` from an occurrence salience map."""
    return _lit_state(getattr(sal_map, 'state', None), activity)


def _zero_tree(value, mask):
    # Keep the lane mask out of a recursive closure. Its reference cycle
    # otherwise makes temporary masks survive as arbitrary FX output ports.
    if torch.is_tensor(value):
        lane = mask.reshape(len(mask), *([1] * (value.ndim - 1)))
        return torch.where(lane, value.new_zeros(()), value)
    if isinstance(value, tuple):
        return tuple(_zero_tree(item, mask) for item in value)
    return value


def _lit_state(occ_state, activity):
    """The ``.state`` ``[B, 2]`` of the occurrences' ``[B, occurrences, 2]``, weighted by their activity."""
    if occ_state is None or not activity.shape[1]:
        return activity.new_zeros((len(activity), 2))
    w = activity.clamp_min(0.).to(occ_state)
    total = w.sum(-1, keepdim=True)
    avg = (occ_state * w.unsqueeze(-1)).sum(1) / total.clamp_min(1e-6)
    return torch.where(total > 0, avg, 0.).clamp(0., 1.)


def mapped_look(model, bank, request, own, field=None, *, lit=None, opening=False, previous=None,
                field_caps=None, return_state=False, proprio=None, intension=None, return_band=False, projected=None, observed=None):
    """One look over ``bank`` with the occurrences' own activity ``own``
    ``[B, occurrences]`` at the current field ``field`` ``[V, B, readings,
    2]``: the returned field, the look's activity over the occurrences, and
    each row's value under its map (:func:`lit_rows`). Attention lights the
    percepts and the bank is read once under what it lit; the concept
    evidence is the result of that reading. A ``request`` ``[V, B, 2]`` is
    carried down by the ways back over every occurrence
    (:func:`Salience.salience`, rule 79), and an occurrence's activity is
    its salience times its own activity. ``lit`` gives what attention
    lit directly, the activity ``[B, occurrences]`` and ``.state`` ``[B,
    occurrences, 2]`` of :meth:`CognitiveState.lit_percepts`, with no
    request: nothing is masked (``CognitiveState.everything`` is the open
    look). ``opening``: the sentence's first read. The final result holds
    the reading at its inventory rows."""
    from Salience import salience
    owner = model._concept_owner()
    basic = getattr(owner, 'basic_percepts', None) if owner is not None else None
    open_state = bool(getattr(owner, 'open_state_attention', False)) if owner is not None else False
    if lit is not None:
        activity, state = lit
        if observed is not None:
            return observed[0], activity, lit_rows(observed[1]), observed
        if (open_state and basic is not None and getattr(basic, 'state_entries', None) is not None
                and getattr(bank, 'table', None) is not None and bank.table.shape[1] > 0):
            from BasicPercepts import stamp_bank_state
            bank = stamp_bank_state(bank, state, basic=basic)
        reading = read_look(owner, activity, bank, opening=opening, field_caps=field_caps)
        if return_state:
            attended = _lit_state(state, activity) if open_state else own.new_zeros((len(own), 2))
            return reading[0], activity, lit_rows(reading[1]), reading, attended
        return reading[0], activity, lit_rows(reading[1]), reading
    sal = salience(owner, bank, request, field=field, previous=previous,
                   intension=intension, activity=own, modality=True, projected=None if projected is None else projected[:2],
                   codes=projected[7] if projected is not None and len(projected) > 7 else None)
    activity = own
    if (basic is not None and getattr(basic, 'state_entries', None) is not None
            and getattr(sal, 'state', None) is not None and getattr(bank, 'table', None) is not None):
        from BasicPercepts import stamp_bank_state
        bank = stamp_bank_state(bank, sal.state, basic=basic, for_read=True)
    if projected is not None:
        from GraphPump import Ascent
        reading = model.forward(Ascent(owner, bank, activity, previous, field_caps, proprio,
                                       sal.row_lanes, model.expectation_beta,
                                       None if getattr(model, 'parallel_wff', False) else projected[2:4] or None,
                                       prediction=projected[1] if (getattr(model, 'two_way_pump', False)
                                                                  and getattr(model, 'world_model_inversion', True)) else None,
                                       motor=projected[6] if len(projected) > 6 else None,
                                       location=sal.where_when, region=projected[4] if len(projected) > 4 else None,
                                       sensed=projected[5] if len(projected) > 5 else None,
                                       pending_basic=projected[8] if len(projected) > 8 else None))
    else:
        reading = read_look(owner, activity, bank, previous=previous, field_caps=field_caps,
                            proprio=proprio, expectation=sal.row_lanes, beta=model.expectation_beta)
    if return_state and return_band:
        stamp = (sal.state, sal.row_lanes)
        return reading[0], activity, lit_rows(reading[1]), reading, stamp, sal.where_when
    if return_state:
        return reading[0], activity, lit_rows(reading[1]), reading, _attended_state(sal, activity)
    if return_band:
        return reading[0], activity, lit_rows(reading[1]), reading, sal.where_when
    return reading[0], activity, lit_rows(reading[1]), reading


def look(model, bank, request, own, field=None):
    """Publish a look as the current conceptual field."""
    owner = model._concept_owner()
    owner._open_read()
    concepts, activity, lit, reading = mapped_look(model, bank, request, own, field)
    publish_look(owner, reading)
    return concepts, activity, lit


def extent_of(bank, activity, readings):
    """The readings a look holds, ``[B, readings]``: those with an
    occurrence active in it."""
    lit = activity > 0
    return (reading_scope(bank, readings) & lit[:, None]).any(-1)


def word_activity(field, concepts, known, extent, own, bank, general=False, eligible=None):
    """Each word's activity in a look's returned set, ``[B, W]``: a word
    with a word concept, that concept's value at its reading (for less
    against), where the look holds the reading. A word with no word concept
    has no concept to return it; it is read whole, at its events' own
    activity in the bank, where the look returned no word still to be read
    (``eligible`` ``[B, W]``; every word where not given): a word already
    read does not keep the rest from being read. ``-inf`` where a word was
    not found."""
    B, W = concepts.shape
    ids = field.concept_ids
    ids = ids[:, None].expand(-1, B) if ids.ndim == 1 else ids
    evidence = field.evidence[:, :, :W]                                   # [S, B, W, 2]
    value = (evidence[..., 0] - evidence[..., 1])                         # [S, B, W]
    match = (ids[:, :, None] == concepts[None]) & (concepts[None] >= 0)    # [S, B, W]
    has_match = match.any(0)
    concept = torch.where(match, value.to(torch.float32), 0.).amax(0) if value.shape[0] else own.new_zeros((B, W), dtype=torch.float32)
    presence = torch.where(reading_scope(bank, W), own[:, None], 0.).amax(-1) if own.shape[-1] else own.new_zeros((B, W))
    width = min(W, extent.shape[1])
    inside = F.pad(extent[:, :width], (0, W - width))
    word = torch.where(known & inside & has_match & (concept > 0), concept, -torch.inf)
    # If unsupervised updates drove every known word's concept evidence down to
    # zero while it still lies inside the look's extent with perceptual presence,
    # fall back to perceptual presence so look() does not spin out the budget.
    fallback = torch.where(known & inside & has_match & (presence > 0) & (concept >= 0),
                           presence.to(torch.float32), -torch.inf)
    word = torch.where(torch.isfinite(word).any(-1, keepdim=True), word, fallback)
    unknown = torch.where(~known & (presence > 0), presence.to(torch.float32), -torch.inf)
    if general:
        # A spatial request scores each observed occurrence separately.
        # A different word with positive support must not hide a percept
        # whose concept is silent at this location. Unobserved places and
        # negative evidence are still excluded.
        located = torch.where(torch.isfinite(word), word, fallback)
        return torch.where(known, located, unknown)
    returned = torch.isfinite(word) if eligible is None else torch.isfinite(word) & eligible
    return torch.where(returned.any(-1, keepdim=True), word, unknown)


def document_reset(flags, next_index, advanced):
    previous = (next_index - 1).clamp_min(0)
    return advanced & flags[torch.arange(len(previous), device=flags.device), previous]


def reset_document_links(pool, hard):
    # Keep reservation and receipt rows for commit. Retire prior documents
    # from the attention tail and from the set of eligible identity hubs.
    tail = torch.where(hard[:, None, None], 0., pool[0])
    if len(pool) == 5:
        return (tail, *pool[1:])
    return (tail, *pool[1:5], pool[5] & ~hard[:, None], *pool[6:])


def pump_symbols(rows, evidence, active, current):
    from LookNetwork import row_evidence
    # A pump only adds evidence. The field fades at its delay copy
    # (``GraphPump.descend``) and is cleared by ``nothing`` and ``everything``.
    fresh = row_evidence(rows, evidence, current.size(1), len(active))
    return torch.where(active[:, None, None], torch.maximum(fresh, current), current)


def pump_lanes(present, closed, streams):
    """A terminal or drained lane cannot supply another observation."""
    active = present & ~closed
    return active if streams is None else active & ~streams[2]


def round_masks(present, closed, within_budget, words_left, tree, unit, concept_ready,
                reserved, painted, capacity):
    """Per-lane permission to push, use a root, or emit a stroke."""
    open_rows = present & ~closed & within_budget
    empty = torch.zeros_like(open_rows)
    room = ParseFrontier.room(tree) if tree is not None else torch.ones_like(open_rows)
    evict = tree[ParseFrontier.DEPTH] > 0 if tree is not None else empty
    pending = unit >= 0 if concept_ready is None else empty
    ready = pending if concept_ready is None else concept_ready
    if reserved is not None:
        ready = ready | reserved
    push = open_rows & ready & (room | evict)
    rooted = open_rows & (ParseFrontier.root(tree) >= 0) if tree is not None else empty
    motor = open_rows & (painted < capacity) if painted is not None else open_rows
    return open_rows, open_rows & words_left, room, pending, push, rooted, motor


def narrow(model, bank, request, own, concepts, known, eligible, field=None, previous=None, field_caps=None,
           return_state=False, proprio=None, intension=None, projected=None):
    """Read the requested field at the current field ``field`` and score the
    still eligible occurrences on it; with them, the look's activity over
    the occurrences and each row's value under its map."""
    pump = projected is not None
    rows = len(request) if pump else model.inputSpace.look_network.rows
    has_tail = len(request) > rows
    options = {} if previous is None else dict(previous=previous)
    if projected is not None:
        options['projected'] = projected
    if field_caps is not None:
        options['field_caps'] = field_caps
    if proprio is not None:
        options['proprio'] = proprio
    if intension is not None:
        options['intension'] = intension
    if return_state:
        options['return_state'] = True
        field, activity, lit, reading, look_state, sal_band = mapped_look(
            model, bank, request[:rows], own, field, return_band=True, **options)
    else:
        field, activity, lit, reading, sal_band = mapped_look(
            model, bank, request[:rows], own, field, return_band=True, **options)
        look_state = None
    direction = (request[rows:, :, 0].T if has_tail
                 else (sal_band[..., 0] - sal_band[..., 1] if (intension is not None and sal_band is not None) else None))
    general = has_tail or direction is not None
    width = concepts.shape[1]
    held = extent_of(bank, activity, width if pump else field.evidence.shape[2])
    extent = held[:, :width] & eligible.any(-1, keepdim=True)
    if pump:
        # The pump selects a concept from this field, retaining its
        # original location through the sensory address map.
        result = field, extent, own.new_zeros(eligible.shape), activity, lit, reading[1], reading[2][1], look_state
        return (*result, reading[6]) if len(reading) > 6 and reading[6] else result
    evidence = word_activity(field, concepts, known, extent, own, bank, general, eligible)
    if general:
        from LookNetwork import spatial_match
        prior = spatial_match(bank, direction, readings=field.evidence.shape[2], activity=own)
        evidence = evidence + prior[:, :width]
    scores = evidence.masked_fill(~eligible, -torch.inf)
    if general:
        valid_sup = torch.cat((scores.isfinite(), held[:, width:]), 1)
        located = prior.masked_fill(~valid_sup, -torch.inf)
        best = torch.where(valid_sup.any(1, keepdim=True), located.amax(1, keepdim=True), 0.)
        strength = (located - best).exp()
        field = field.scaled_at_locations(strength)
        observed = reading[1]
        if observed.events.shape[2]:
            locations = spatial_match(bank, direction, activity=own)
            if observed.index is not None:
                locations = locations.gather(1, observed.index.clamp_min(0))
            valid = observed.spans[..., 1] > observed.spans[..., 0]
            locations = locations.masked_fill(~valid, -torch.inf)
            best = torch.where(valid.any(-1, keepdim=True), locations.amax(-1, keepdim=True), 0.)
            gain = (locations - best).exp()
            lit = (observed.events[..., 0] * gain[None]).amax(2)
    from dataclasses import replace as _dc_replace
    percept_out = reading[1]
    if torch.compiler.is_compiling() or percept_out.values.requires_grad or percept_out.events.requires_grad:
        percept_out = _dc_replace(
            percept_out,
            values=percept_out.values.detach(),
            events=percept_out.events.detach(),
            boundaries=None if percept_out.boundaries is None else percept_out.boundaries.detach(),
        )
    if return_state:
        return field, extent, scores, activity, lit, percept_out, reading[2][1], look_state
    return field, extent, scores, activity, lit, percept_out, reading[2][1]


def lower(own, bank, index, rows):
    """The done mark: a word pushed is lowered in the bank's own
    activity over its extent (the occurrences of its reading)."""
    if own is None:
        return None
    gone = (bank.token == index[:, None]) & rows[:, None] & (index[:, None] >= 0)
    return torch.where(gone, 0., own)


def open_look(model, sid):
    """Render the ordinary pump prediction at the sentence readings."""
    from SentenceField import reconstruction
    return reconstruction(model, model._sentence_open_fields[int(sid)])


def request_occurrences(model, bank, request, own, eligible, field=None, *, intension=None):
    """The neural request's scores at every observed occurrence of the
    sentence, its map made at the current field ``field`` ``[V, B, readings,
    2]`` as a look's is."""
    from LookNetwork import spatial_match
    from Salience import salience
    rows = model.inputSpace.look_network.rows
    sal = salience(model._concept_owner(), bank, request[:rows], field=field, intension=intension, activity=own)
    share = sal.events
    activity = attended_activity(share, own)
    score = activity
    responsive = score > 0
    if request.shape[0] > rows:
        prior = spatial_match(bank, request[rows:, :, 0].T)
        responsive = responsive | (prior > 0)
        score = score + prior
    elif intension is not None and sal.where_when is not None:
        prior = spatial_match(bank, sal.where_when[..., 0] - sal.where_when[..., 1], activity=own)
        responsive = responsive | (prior > 0)
        score = score + prior
    live = eligible & (own > 0)
    # A first encounter can have no learned response anywhere. The observed
    # percepts still provide the same sensory fallback as an unnamed whole.
    found = live & responsive
    score = torch.where(found.any(-1, keepdim=True), score.masked_fill(~found, -torch.inf), own)
    return score.masked_fill(~live, -torch.inf), activity


def word_request(model, concepts, index):
    """The request for each stream's word ``index`` ``[B]`` by its word
    concept, for one: a reading supplied as a sequence of requests. A word
    with no word concept has no concept to ask for: its request is empty,
    the look returns no known word, and the word is read whole at its own
    activity (:func:`word_activity`)."""
    owner = model._concept_owner()
    V = int(owner.nVectors)
    request = owner.similarity_codebook.W.new_zeros(V, len(index), 2)
    if not V or not concepts.shape[1]:
        return request
    source = index.clamp_min(0)[:, None]
    staged = getattr(getattr(model, 'perceptualSpace', None), '_forward_input', None) or {}
    seats = staged.get('pool_concept_rows')
    words = concepts.gather(1, source).flatten()
    if seats is None:
        rows = owner._concept_allocator.layer(0).concept_rows(torch.where(index >= 0, words, -1))
    else:
        rows = torch.where((index >= 0) & (words >= 0), seats.gather(1, source).flatten(), -1)
    stream = torch.arange(len(index), device=request.device)
    request[rows.clamp_min(0), stream, 0] = (rows >= 0).to(request)
    return request


def _advance_where(active, held, advanced):
    """Every tensor of ``advanced`` where ``active`` holds, else ``held``'s."""
    from torch.utils._pytree import tree_flatten, tree_unflatten
    old, spec = tree_flatten(held)
    new = tree_flatten(advanced)[0]
    at = [i for i, value in enumerate(old) if torch.is_tensor(value)]
    for i, value in zip(at, choose_each(active, [new[i] for i in at], [old[i] for i in at]), strict=True):
        old[i] = value
    return tree_unflatten(old, spec)


class LookFields(Sequence):
    """Read a particular field from a completed or active path's STM tensors."""
    def __init__(self, opening, history, count, where, when, wires, surface=None):
        self.opening, self.columns, self.count = opening, history.observations, count
        self.where, self.when, self.wires = where, when, wires
        self.surface = surface

    def mapped(self, change):
        """These fields with ``change`` applied to each tensor holder: how
        the sentence boundary takes the graph from what a path's looks keep
        (:func:`SentenceBoundary.detached`)."""
        other = object.__new__(LookFields)
        other.opening, other.columns, other.count = change(self.opening), change(self.columns), self.count
        other.where, other.when, other.wires = change(self.where), change(self.when), change(self.wires)
        other.surface = change(self.surface)
        return other

    def __len__(self):
        return 1 + self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if index == 0:
            return self.opening
        from Understanding import ConceptualField
        turn, columns = index - 1, self.columns
        ids, evidence = columns['ids'][turn], columns['evidence'][turn]
        if not torch.compiler.is_compiling():
            host_meta = self.__dict__.get('_host_meta')
            if host_meta is None:
                host_meta = torch.stack((
                    columns['seats'].long(),
                    columns['shared'].long(),
                ), -1).tolist()
                self._host_meta = host_meta
            seats, is_shared = host_meta[turn]
            ids, evidence = ids[:seats], evidence[:seats]
            if is_shared:
                ids = ids[:, 0]
        field = ConceptualField(ids, evidence, self.where, self.when, None, self.wires)
        surprise = columns.get('surprise')
        return dict(field=field, extent=columns['extent'][turn], active=columns['active'][turn],
                    surprise=None if surprise is None else surprise[turn])


def _pool_tail_of(pool_carry):
    return pool_carry[0] if isinstance(pool_carry, tuple) else pool_carry


class LookInputs(NamedTuple):
    """What a path carries to its next round: the :class:`CognitiveState`
    (the symbols, the trace, the observed fields, and each occurrence's own
    activity and what the last look lit of it), the place of the look in
    hand, the observations and the look history. The state is the one
    holder of the activations: ``own``, ``current``, ``memory``,
    ``observed`` and ``previous`` are read from it."""
    state: object
    where: torch.Tensor
    observations: torch.Tensor | None
    history: STMAttendHistory
    has_own: bool = False
    opening_before: torch.Tensor | None = None

    @classmethod
    def of(cls, own, memory, observed, current, where, observations, previous, history,
           *, opened=None, opening_before=None):
        """The inputs from their parts: the occurrences' own activity
        ``own`` ``[B, O]`` (``None`` on a path with no bank), the trace
        ``memory``, the ``observed`` and ``previous`` fields and the
        ``current`` one, each ``[B, V, 2]``."""
        from Attention import Attention
        state = Attention.state(symbols=current, primed=memory, observed=observed, previous=previous,
                               opened=current if opened is None else opened)
        return cls(state if own is None else state.with_percepts(own),
                   where, observations, history, own is not None,
                   previous if opening_before is None else opening_before)

    @property
    def own(self):
        return self.state.percept_own if (self.has_own or self.state.percept_slots) else None

    @property
    def current(self):
        return self.state.base(self.state.symbols)

    @property
    def memory(self):
        return self.state.base(self.state.primed)

    @property
    def observed(self):
        return self.state.base(self.state.observed)

    @property
    def previous(self):
        return self.state.base(self.state.previous)

    def with_own(self, own):
        return self if own is None else self._replace(state=self.state.with_own(own))

    def cognitive_state(self, opened=None, *, tail_seats=None, bind_slots=0):
        """The :class:`CognitiveState` of this round: the carried state,
        with ``opened`` as its opening where one is given and the binding
        seats ``tail_seats`` put after the base rows where there are any."""
        state = self.state if opened is None else self.state.with_opened(opened)
        if tail_seats is not None and int(bind_slots) > 0:
            state = state.with_bind_seats(tail_seats)
        return state

    def with_cognitive(self, cog):
        """The inputs carrying ``cog``, less its binding seats and its
        proprioceptive record."""
        return self._replace(state=cog.stored())

    def next_round(self):
        """Freeze cognition including the opening, retaining this round's receipts."""
        return self._replace(
            state=self.state.detached(),
            opening_before=None if self.opening_before is None else self.opening_before.detach(),
        )

    def stands(self, before, rows):
        """A row that made no look at this round (``rows`` false) reads at
        its next look what its last look left: its field, its trace, its
        percepts and its place stand as in ``before``."""
        def kept(old, new):
            if not (torch.is_tensor(old) and torch.is_tensor(new) and old.shape == new.shape):
                return new
            return torch.where(rows.reshape(-1, *([1] * (new.ndim - 1))), new, old)
        state = self.state._replace(**{name: kept(getattr(before.state, name), getattr(self.state, name))
                                       for name in ('symbols', 'primed', 'observed', 'previous', 'opened')})
        return self._replace(state=state, where=kept(before.where, self.where),
                             opening_before=kept(before.opening_before, self.opening_before))


def repeated_existence(actions, previous):
    """Compare consecutive reads of the same signed, addressed operand.

    Only immediate repeats qualify. An intervening operation may have changed
    the tree, its bindings, or the accessible occurrence window.
    """
    def repeats(action):
        if action is not None and action.semantic_id == 'exist':
            value = action.request
            if (value.role_refs == previous.role_refs and value.polarity == previous.polarity
                    and value.scope == previous.scope and not value.constituents
                    and not previous.constituents):
                return (value.role_mask == previous.role_mask).all() & (value.roles == previous.roles).all()
        return previous.role_mask.new_zeros(())
    return torch.stack([repeats(action) for action in actions])[None]


def choose_nodes(chooser, stm, state, requests, rows, stops, children, legal, remaining,
                 repeats=None, cutoff_only=False):
    """Score a rectangular proposal table using the compose chooser.

    Children [B, candidates, arity] are resident STM slots, with -1 for
    omitted operands. An exhausted or entirely masked lane selects no node.
    The executor owns the work debit, including the cost of a lookup.
    """
    from Memory import ParseFrontier
    resident = stm[ParseFrontier.READ] if isinstance(stm, (list, tuple)) else stm
    valid = (children >= 0) & (children < resident.shape[1])
    slots = children.clamp(0, resident.shape[1] - 1).flatten(1)
    held = resident.gather(1, slots).reshape_as(children)
    available = ((valid & held.bool()) | children.eq(-1)).all(-1)
    mask = legal & available & remaining.gt(0)[:, None]
    # A field with unresolved operands can settle an unchangeable read,
    # but cannot voluntarily stop while another operation could advance it.
    scoreable = mask & ~stops[None] if cutoff_only else mask
    logits = chooser.thought_menu(state, requests, rows, stops, scoreable)
    chosen, probability, live = chooser.select_logits(logits, structural=None)
    if repeats is not None:
        # Test the actual winner. Removing every repeated candidate before
        # the choice could send the field into an unrelated side effect.
        finish = mask & stops[None]
        settle = live & repeats.gather(1, chosen.clamp_min(0)[:, None])[:, 0] & finish.any(1)
        chosen = torch.where(settle, finish.long().argmax(1), chosen)
        probability = torch.where(settle[:, None], finish.to(probability), probability)
    return torch.where(live, chosen, -1), probability, live


def choose_resident(chooser, reads, stamps, state, proposals, rows, stops,
                    columns, enabled, remaining, at, whens, occupied, offered=None, repeats=None, cutoff_only=False):
    """Focused selection over [stream, operation, role] operand addresses.

    A repeated stamp is ambiguous even if the two seats have the same
    value. Only genuinely omitted operands bypass residency checks.
    """
    runs = enabled.index_select(0, columns.clamp_min(0))
    legal = stops | ((columns >= 0) & runs)
    # Resolve all referenced roles against the same incoming STM snapshot.
    # Avoid allocating a node cross product for unnamed operands.
    width = occupied.shape[1] * occupied.shape[2]
    children = rows.new_full((len(reads), width + 1), -1)
    if at.shape[1]:
        matches = (whens[:, :, None] == stamps[:, None]).all(-1) & (reads[:, None] > 0)
        seats = torch.where(matches.sum(-1) == 1, matches.long().argmax(-1), -2)
        # Padding belongs to the discarded column. All valid roles have
        # exactly one position in the flattened request table.
        children.scatter_(1, torch.where(at >= 0, at, width), seats)
    children = children[:, :width].reshape_as(occupied)
    valid = (children.eq(-1) | occupied).all(-1)
    if offered is not None:
        valid = valid & offered
    return choose_nodes(chooser, reads, state, proposals, rows, stops, children,
                        valid & legal[None], remaining, repeats, cutoff_only)


def choose_thought(chooser, stm, row, active, actions, tree, remaining, previous=None, cutoff_only=False):
    """Translate explicit grammatical requests into the resident-node menu.

    A chunk reference names an exact .when, not just a matching payload.
    Only an omitted operand gets -1. A missing or stale child is illegal.
    """
    from Memory import ParseFrontier
    requests = tuple(None if a is None else a.request for a in actions)
    operators = tuple(None if a is None else a.semantic_id for a in actions)
    state, proposals, rows, stops, columns = chooser.thought_inputs(
        active, requests, operators=operators, tree=tree)
    offered = None
    if any(a is not None and a.enabled is not None for a in actions):
        yes = stops.new_ones(())
        offered = torch.stack([yes if a is None or a.enabled is None else a.enabled
                               for a in actions])[None]
    language = getattr(chooser, '_rule_owner', None)
    if language is None:
        enabled = stops.new_ones(1)
        columns = torch.zeros_like(columns)
    else:
        enabled = language.rule_available.to(state.device)
    if stm is None:
        # Direct grammar inspection can have no constructed tree.
        legal = stops | ((columns >= 0) & enabled.index_select(0, columns.clamp_min(0)))
        logits = chooser.thought_menu(state, proposals, rows, stops,
                                      legal[None] if offered is None else legal[None] & offered)
        return chooser.select_logits(logits, structural=None)
    reads = stm[ParseFrontier.READ][row:row+1]
    stamps = stm[ParseFrontier.WHEN][row:row+1]
    addressed = [(i * 3 + j, *ref[1]) for i, request in enumerate(requests) if request is not None
                 for j, ref in enumerate(request.role_refs)
                 if ref is not None and ref[0] == 'chunk']
    at = rows.new_tensor([[item[0] for item in addressed]])
    whens = stamps.new_tensor([item[1:] for item in addressed]).reshape(1, len(addressed), stamps.size(-1))
    occupied = torch.stack([(request if request is not None else active).role_mask for request in requests])[None]
    repeats = None if previous is None else repeated_existence(actions, previous)
    return choose_resident(chooser, reads, stamps, state, proposals, rows, stops, columns,
                           enabled, rows.new_tensor([remaining]), at, whens, occupied, offered, repeats, cutoff_only)

class LoopOperators(NamedTuple):
    """A path's compose loop as its cost reads it (:meth:`Attends.operators`)."""
    rounds: torch.Tensor
    dones: torch.Tensor
    first_done: torch.Tensor
    failed: torch.Tensor | None = None
    # The row's one output as its cost reads its length
    # (``SentencePath.answer_length``): ``(length [B], capacity)``, the columns
    # it is read from (:meth:`Attends.output_readings`) of every column it can
    # be painted in. ``None`` where the looks kept no STM.
    answer: tuple | None = None




class AttendBuffer(NamedTuple):
    """What a row's last look left, carried in the loop's state and replaced
    by its next look. Motor state travels across looks independently. A look writes
    nothing to STM; ``enqueue`` puts the buffer's unit on the tree with its
    percepts."""
    # The unit the look took and no push has placed, ``[B]`` (``-1`` none: no
    # look yet, a look that found none, a unit pushed). A delimiter is a
    # unit as a word is.
    unit: torch.Tensor
    # The rows of the first Pi the look returned and their activity, ``[B, A]``.
    percepts: torch.Tensor
    activity: torch.Tensor
    # The fragment the look read with its unit (:func:`FragmentRead.take`,
    # with ``index``), where one runs.
    fragment: dict | None
    # The motor canvas holds whole points, pressure, locations and a cursor.
    painted: tuple | None = None
    # The ``(sought, avoided)`` ``.state`` stamped at the last ``look()``
    # look, ``[B, 2]``, or ``None``. Zero at open attention.
    state: torch.Tensor | None = None
    surface: Surface | None = None

    def blink(self, lanes):
        """Clear sensory history only. The pending word and canvas survive."""
        return self if self.surface is None else self._replace(surface=self.surface.blink(lanes))


class Attends:
    """One path's looks and grammar decisions; words arrive on demand."""

    def __init__(self, model, walk, sid, present, *, forget=None):
        self.model, self.walk, self.sid, self.present = model, walk, sid, present
        self.surface = None
        # One choice of the compose loop at each round (look or done),
        # and one decision at each look taken.
        self._opening = None
        self._field_count = self._decision_count = 0
        self._compose_rounds, self._look_inputs, self._round_count, self._failed_ops = None, None, 0, None
        self.look_credit = None
        self.open_forecast = None
        self.open_look = None
        # This path's kept field (the unit delay): look zero, and at the
        # last look what was one step back, observed and primed.
        self.opening_primed = self.opening_before = None
        self.supplied = getattr(model, '_attention_supplied_reading', None)
        # What the looks read and carry between steps (see begin).
        self._walk_state = None
        # The path's STM as it stands (run's ``stack``); ``forget(rows)``,
        # which at the opening clears the percepts the last sentence's
        # pushes kept there (:meth:`Memory.ParseFrontier.forget_percepts`); what
        # STM holds of the units pushed as the rounds end, and the field at
        # done made from it (field_at_done).
        self.compose_state = None
        self.completed_sentences = None
        self._packed_temporal = None
        self._ucs_frames = None
        self._world_delay = None
        self._stream_active_hist = None
        self._stream_seg_hist = None
        self._forget = forget
        self._stack = self._held = self._painted = self.done_field = None
        self._hop_safe = True

    @property
    def fields(self):
        """Report the opening and views of the narrowed looks held in this path's STM."""
        if self._opening is None:
            return ()
        if not self._field_count and self.surface is None:
            return (self._opening,)
        s = self._walk_state
        return LookFields(self._opening, self._look_inputs.history, self._field_count,
                          s.bank.where, s.bank.when, s.found_where, self.surface)

    @property
    def decisions(self):
        if not self._decision_count:
            return ()
        history = self._look_inputs.history
        actions = history.occurrences.actions
        s = self._walk_state
        return tuple(history.decision(t, actions[:, t], s.found_where, s.found_code)
                     for t in range(self._decision_count))

    def decision_column(self, name):
        """One column of the rounds' record per stream and turn."""
        if not self._decision_count:
            return None
        return self._look_inputs.history.decisions[name][:self._decision_count].transpose(0, 1)

    def source_orders(self):
        """Original word positions in the order each row pushed them."""
        if not self._decision_count:
            return tuple([] for _ in range(len(self.present)))
        arrivals = torch.where(self.decision_column('pushed'), self.decision_column('word'), -1)
        return tuple([word for word in row if word >= 0] for row in arrivals.tolist())

    def reading(self):
        reading = self.walk.reading()
        if self._decision_count:
            # There is no separate sampled look in a pump. Publish actual
            # enqueues for the lesson assessor, with no extra policy credit.
            actions = torch.where(self.decision_column('pushed'), self.decision_column('word'), -1)
            actions = F.pad(actions, (0, reading.actions.size(1) - actions.size(1)), value=-1)
            reading = reading._replace(actions=actions)
        return reading

    def _supplied_order(self, state):
        """Resolve the lesson against this sentence once at its opening."""
        if self.supplied is None:
            return None
        # A reading names the words; one that names the delimiters too
        # (``names_delimiters``) is given every unit's extent.
        words = (state.spans if getattr(self.supplied, 'names_delimiters', False)
                 else torch.where(state.delimiters[..., None], 0, state.spans))
        order = self.supplied.positions(self.model._attention_forms[0], words)
        width = state.accepted.shape[1]
        return state.spans.new_tensor([row + [-1] * (width - len(row)) for row in order])

    def _supplied(self, state):
        """First unread word of each stream's supplied sequence, or -1."""
        order, accepted = self._walk_state.supplied_order, state.accepted
        if order.shape[1] == 0:
            return order.new_full((len(order),), -1)
        unread = (order >= 0) & ~accepted.gather(1, order.clamp_min(0))
        first = unread.long().argmax(1, keepdim=True)
        return torch.where(unread.any(1), order.gather(1, first)[:, 0], -1)

    @staticmethod
    def _look_and_spread_core(model, owner, bank, state, where,
                              look_field, inventory_rows, extent, words, rows, index, found,
                              request, own, memory, stream, word_slots, primed=None, kind=None,
                              spread_graph=None):
        word = index.clamp_min(0)
        unknown = found & ~state.known.gather(1, word[:, None])[:, 0]
        unit = found & (~unknown | torch.isfinite(words.gather(1, word[:, None])[:, 0]))
        state.descended = state.descended | ((word_slots == word[:, None]) & unknown[:, None])
        fragment = None
        if kind is not None:
            from FragmentRead import take
            fragment = take(model, state, bank, extent, index, unit, kind)
            if fragment is not None:
                fragment = dict(fragment, index=torch.where(fragment['taking'], index, -1))
        V = int(owner.nVectors)
        observed = at_rows(inventory_rows, look_field, V, len(rows), index)
        if primed is None:
            spreaded = (spread_once(owner, observed) if spread_graph is None
                        else spread_once(owner, observed, spread_graph))
            memory = torch.where(rows[:, None, None], spreaded, memory)
        else:
            kept, trace = primed
            trace = Attends._trace(model, owner, observed, trace, rows, request,
                                 previous=kept.transpose(0, 1), graph=spread_graph)
            primed = (torch.where(rows[:, None, None], observed, kept), trace)
            memory = trace
        return unit, own, memory, primed, fragment

    def _look_and_spread(self, model, owner, bank, state, where,
                         look_field, inventory_rows, extent, words, rows, index, found,
                         request,
                         own, memory, stream, word_slots, turn, primed=None, kind=None):
        """What a look leaves: whether the word it found is a unit a
        ``enqueue`` can place (``[B]``),
        and what the next request reads of this look: with no unit delay,
        ``memory``, the field at the reading taken spread once; with it,
        ``primed``, the path's kept field ``(observed, trace)``: the field
        observed at the reading taken (the delay) and what the look's cycle
        leaves, masked on the way down by what ``request`` asked
        (:func:`LookNetwork.prime`); ``memory`` is the trace. Where the
        round took a fragment, ``kind`` ``[B]`` (``-1`` where none), the
        words the look returned are read as one node
        (:func:`FragmentRead.take`), placed by the ``enqueue`` of its unit."""
        return Attends._look_and_spread_core(
            model, owner, bank, state, where,
            look_field, inventory_rows, extent, words, rows, index, found,
            request, own, memory, stream, word_slots, primed=primed, kind=kind)

    def run(self, stack=None):
        """The path's looks. The grammar is the packed one of
        ``compose_state``, for every model: its arrival deposits a word, its
        round applies a rule the loop took. ``stack()``
        is this path's STM as it stands, which each round's choice and each
        look's request read: at the first round as the sentence begins,
        after it as the last arrival or rule left it. :meth:`begin`, then
        the rounds of one loop (:meth:`_run_compose_loop`, a native while
        loop, until ``done`` is taken in every row or the budget is spent),
        then :meth:`end`. Its trace has room for the walk's work budget and
        its closing choice."""
        model = self.model
        self._stack = stack
        stm = model.conceptualSpace.stm.proprioception
        previous = stm.look_history
        try:
            self.begin(stack)
            if self._walk_state is not None:
                owner = self._walk_state.owner
                if not torch.compiler.is_compiling():
                    owner._mark_owner_sparse_dynamic(self.present.device)
                # Decide whether an immutable opening bank is needed while
                # staging the brick, before entering the read-only scan.
                opening = stack() if stack is not None else None
                self._has_opening = opening is not None and (
                    torch.compiler.is_compiling() or bool(ParseFrontier.held(opening).any()))
                self._run_compose_loop()
            reading = self.end()
            if DebugTrace.on():
                DebugTrace.write('reading', actions=getattr(reading, 'actions', None),
                                 accepted=getattr(reading, 'accepted', None), looks=getattr(reading, 'looks', None),
                                 descended=getattr(reading, 'descended', None))
            return reading
        finally:
            stm.look_history = previous
            self.compose_state = None
        self.completed_sentences = None
        self._stream_active_hist = None
        self._stream_seg_hist = None

    def release_training_path(self):
        """Discard the opening and closures over the grammar after backward.

        Evaluation keeps the stack reader for inspection of the final tree.
        """
        self.open_look = None
        self._stack = self._forget = self._rules_open = None
        if self.look_credit is not None:
            self.look_credit.terms.clear()

    @staticmethod
    def _should_record_look_requests(model):
        explicit = getattr(model, '_record_look_requests', None)
        if explicit is not None:
            return bool(explicit)
        return not (model.training and getattr(model, '_sentence_training', False))

    def _record_look_requests(self):
        return Attends._should_record_look_requests(self.model)

    def _reserve_look_history(self, inputs):
        """Size the turn columns of the push record: whether each row pushed and the unit it pushed."""
        walk = self.walk
        budget = walk.history.actions.shape[1]
        batch = walk.known.shape[0]
        return inputs.history._replace(observations={}, decisions={
            'pushed': self.present.new_zeros(budget, batch),
            'word': walk.spans.new_full((budget, batch), -1)})

    def sensory_readout(self):
        """Current path's source records, surprise and filtered experience."""
        return None if self.surface is None else self.surface.field.read(
            self.model.sensory_permeability, beta=self.model.expectation_beta)

    def _open_buffer(self):
        """The buffer as the open look leaves it: its percepts, and no unit."""
        s, walk = self._walk_state, self.walk
        percepts, kept = self.open_look[:2]
        none = torch.full_like(self.present, -1, dtype=torch.long)
        fragment = None
        if s.fragments:
            from FragmentRead import take
            # A fragment of no words, for the buffer's layout.
            fragment = take(self.model, walk, s.bank, torch.zeros_like(walk.known), none,
                            torch.zeros_like(self.present), none)
            if fragment is not None:
                fragment = dict(fragment, index=none)
        return AttendBuffer(none, percepts, kept, fragment, None,
                            kept.new_zeros((len(self.present), 2)), self.surface)

    def _enqueue(self, state, inputs, buffer, pushing, grammar, arrive, reservation=None):
        """``enqueue``: in the rows ``pushing`` the unit the buffer holds is
        put on the tree as a leaf (the grammar's arrival), with the percepts
        its look returned in the leaf's chunk; the unit is marked read and
        lowered in the bank, and the buffer holds it no more. A fragment
        read with it is its node, the other words of its run read with it.
        Returns the reading's ``own``, the buffer, the grammar's state, the
        arrival's receipt, the rows that pushed, the unit each pushed and
        the fragment columns of the round's record."""
        s = self._walk_state
        unit, percepts, activity, fragment = buffer[:4]
        pushing = pushing & (unit >= 0)
        word = torch.where(pushing, unit, -1)
        # The arrival reads the word as read: its value is the reading's.
        stm0, lang0, feedback0 = grammar[2]
        if stm0 is not None:
            need_evict = pushing & ~ParseFrontier.room(stm0) & (stm0[ParseFrontier.DEPTH] > 0)
            victim = ParseFrontier.root(stm0)
            ev_slots = torch.arange(stm0[ParseFrontier.ROWS].shape[1], device=victim.device)[None]
            stm0 = ParseFrontier.clear(stm0, (need_evict & (victim >= 0))[:, None] & (ev_slots == victim[:, None]))
            grammar = (*grammar[:2], (stm0, lang0, feedback0), *grammar[3:])
        state.record(word.clamp_min(0), pushing)
        o0_width = int(s.owner._order_caps()[0]) or int(inputs.current.shape[1])
        o0_field = inputs.current[:, :o0_width, :]
        mag = o0_field.abs().sum(-1)
        best_act, best_row = mag.max(-1)
        best_idea = None
        if s.codebook_w is not None:
            w0 = s.codebook_w[:o0_width]
            for_act = o0_field[..., 0]
            for_mass = for_act.sum(-1, keepdim=True)
            total_mass = mag.sum(-1, keepdim=True)
            weights = torch.where(
                for_mass > 0,
                for_act / for_mass.clamp_min(1e-6),
                mag / total_mass.clamp_min(1e-6),
            )
            best_idea = weights.to(w0) @ w0
        # Passed, not held on the path: a compiled loop admits no side effect.
        advanced, receipt = arrive(word, pushing, state, fragment, (best_row, best_act, best_idea), *grammar)
        active = pushing.any()
        grammar = _advance_where(active, grammar, advanced)
        stm, lang, feedback = grammar[2]
        slot = self._held_slot(stm, pushing, word)
        if stm is not None and stm[ParseFrontier.PERCEPTS].size(-1):
            stm, _ = ParseFrontier.hold(stm, percepts, activity, pushing, slot)
        if buffer.state is not None and stm is not None:
            stm = ParseFrontier.set_attention(stm, slot, buffer.state, pushing)
        grammar = (*grammar[:2], (stm, lang, feedback), *grammar[3:])
        if reservation is None:
            reservation = self._release_unit(state, inputs, buffer, pushing, word)
        own, buffer, record = reservation
        return own, buffer, grammar, receipt, pushing, word, record

    def _release_unit(self, state, inputs, buffer, pushing, word):
        """Reserve the unit and any fragment companions before a simultaneous refill."""
        s = self._walk_state
        unit, fragment = buffer.unit, buffer.fragment
        own = lower(inputs.own, s.bank, word, pushing)
        record = {}
        if fragment is not None:
            taking = pushing & fragment['taking'] & (fragment['index'] == word)
            # The other words of the run are read with the word pushed.
            others = fragment['run'] & taking[:, None] & (s.word_slots != word[:, None])
            state.accepted = state.accepted | others
            state.values = torch.where(others[..., None], state.keys, state.values)
            W = state.known.shape[1]
            token = s.bank.token
            gone = F.pad(others, (0, 1)).gather(1, torch.where((token >= 0) & (token < W), token, W))
            own = torch.where(gone, 0., own)
            record = dict(fragment_kind=torch.where(taking, fragment['kind'], -1),
                          fragment=fragment['run'] & taking[:, None])
            fragment = dict(fragment, taking=fragment['taking'] & ~pushing,
                            index=torch.where(pushing, -1, fragment['index']))
        elif s.fragments:
            record = dict(fragment_kind=torch.full_like(word, -1), fragment=torch.zeros_like(state.known))
        buffer = buffer._replace(unit=torch.where(pushing, -1, unit), fragment=fragment)
        return own, buffer, record

    def _articulation(self, inputs, cur_live):
        from CognitiveState import CognitiveState
        s = self._walk_state
        articulation = None if isinstance(inputs, CognitiveState) else getattr(self, 'articulation', None)
        if articulation is not None:
            # An admitted word can be selected only once read into STM.
            # The visual cue already occupies its native sensory row.
            decisions = inputs.history.decisions
            taken = decisions['pushed'][..., None] & (decisions['word'][..., None] == s.word_slots)
            taken_words = taken.any(0)
            if cur_live is not None:
                taken_words = taken_words & cur_live
            articulation = articulation.with_reading(taken_words)
        return articulation

    def _way_back(self, readings):
        """What an entry holds, taken down to the basic percepts: the rows
        of every basic percept and the presence the model's way back gives
        each from each column of ``readings``, ``[R, B, C]``. Each column is
        read up to its concepts as a look's field is (:func:`slot_readings`)
        and those concepts go down :func:`Salience.reverse`."""
        from Salience import imagine, visualize
        from SentenceField import inventory
        owner = self._walk_state.owner
        percepts, activity, where = readings
        B, C, _ = percepts.shape
        field = slot_readings(self.model, percepts, activity, where, retained=True)
        seats = inventory(owner, field)
        evidence = field.evidence[:, :B].clamp(0., 1.)                                    # [S, B, C, 2]
        S, V = evidence.shape[0], int(owner.nVectors)
        seats = seats[:, None].expand(S, B) if seats.ndim == 1 else seats[:, :B]
        index = torch.where(seats >= 0, seats, V)[:, :, None, None].expand_as(evidence)
        concepts = evidence.new_zeros(V + 1, B, C, 2).scatter_reduce(0, index, evidence, 'amax')[:V]
        rows = range(len(owner.basic_percepts.index))
        # A retained entry is a complete observation. It has no column
        # from whichever live sentence happens to be on the unit delay.
        down, = imagine(owner, (concepts,), present_only=(True,))
        # The retained addresses define the domain of this conditional
        # inverse. A free candidate outside an entry is not one of its
        # operands. Recover all strengths from the concept field.
        decoded = visualize(owner, down, rows, present_only=True, signed=True)
        support = torch.zeros(len(rows) + 1, B, C, dtype=torch.bool, device=decoded.device)
        ids = percepts.permute(2, 0, 1)
        support.scatter_(0, torch.where(ids >= 0, ids, len(rows)), True)
        return rows, decoded.clamp(0., 1.).masked_fill(~support[:-1], 0.)

    def _visualize_entry(self, readings):
        """Visualize an STM entry: the top-down half of cognition. What the entry
        holds (:meth:`Memory.ParseFrontier.act`) goes down the model's way back
        (:meth:`_way_back`) and lights the attended buffer, the sensory
        field a look fills."""
        rows, values = self._way_back(readings)
        return strongest(rows, values.amax(-1))

    def _field_step(self, name, selected, stm, inputs, buffer, *, descended=None, frontier=None):
        """One selected projection on the physical concept seats, shared by subsequent rounds."""
        if name == 'blink':
            return inputs, buffer.blink(selected)
        import IntensionProcess
        from Salience import past, rows_asked, rows_asked_lanes
        owner = self._walk_state.owner
        current = inputs.current
        field = current.transpose(0, 1).unsqueeze(2)
        rows = torch.arange(field.shape[0], device=field.device)
        quantize = bool(getattr(self._walk_state, 'quantize_unidentified', True))
        if name == 'apply':
            presented = IntensionProcess.present_stm_root(owner, stm, current, quantize_unidentified=quantize, frontier=frontier)
            field = IntensionProcess.apply(owner, field, presented, combine='add')
        elif name == 'extend':
            field = IntensionProcess.extend(owner, field, stm=stm, quantize_unidentified=quantize)
        elif name == 'intend':
            field = IntensionProcess.intend(owner, field)
        elif name in ('intersection', 'union'):
            if inputs.state.trace_bank is not None:
                field = inputs.state.base(inputs.state.extension_at()).transpose(0, 1).unsqueeze(2)
                rhs = inputs.state.base(inputs.state.extension_at(1)).transpose(0, 1).unsqueeze(2)
            else:
                rhs = (inputs.previous.transpose(0, 1).unsqueeze(2).to(field)
                       if inputs.previous is not None else torch.zeros_like(field))
            field = (
                IntensionProcess.graph_intersection(field, rhs)
                if name == 'intersection' else IntensionProcess.graph_union(field, rhs)
            )
        elif name == 'nothing':
            field = torch.zeros_like(field)
        elif name == 'everything':
            field = torch.stack((torch.ones_like(field[..., 0]), torch.zeros_like(field[..., 1])), dim=-1)
        elif name in ('noun', 'verb'):
            # Isolate the one strongest active concept of the kind: a noun
            # reads one time, a verb two. Every other seat goes dark.
            cached = getattr(self, '_noun_concept_mask' if name == 'noun' else '_verb_concept_mask', None)
            eligible = (cached if cached is not None else
                        (owner.is_noun_concept_mask() if name == 'noun' else owner.is_verb_concept_mask()))
            kind = eligible.to(field.device)[:field.shape[0], None, None]
            strength = torch.where(kind, field[..., 0], torch.full_like(field[..., 0], -1.))
            best = strength.argmax(0, keepdim=True)
            keep = kind & (rows[:, None, None] == best) & (field[..., 0] > 0)
            field = torch.where(keep[..., None], field, torch.zeros_like(field))
        elif name == 'parts' and descended is not None:
            field = descended
        elif name == 'imagine':
            # The general top-down operation: the active concepts fall through
            # every order, and what they light fills the sensory buffer.
            field = (descended if descended is not None else
                     IntensionProcess.process(owner, field, include_wholes=False, include_parts=True))
            if buffer is not None:
                percepts = range(len(owner.basic_percepts.index))
                # Imagination paints expected absence across negative weights.
                # Only a bottom-up look uses the independent presence gates.
                values = rows_asked_lanes(owner.order_zero, percepts, field, charted=True,
                                          known=past(owner, field[..., 0]), gate=False)
                if buffer.surface is not None:
                    # An image can be inspected but never replaces the word,
                    # its concept at arrival, or the evidence used by memory.
                    image = buffer.surface.imagine(values.squeeze(2).detach(), selected)
                    return inputs, buffer._replace(surface=image)
                lit, strength = strongest(percepts, values.squeeze(2))
                buffer = buffer._replace(unit=torch.where(selected, -1, buffer.unit),
                    percepts=torch.where(selected[:, None], lit.to(buffer.percepts), buffer.percepts),
                    activity=torch.where(selected[:, None], strength.to(buffer.activity), buffer.activity))
        elif name == 'conceptualize':
            zero = _buffer_concepts(owner, buffer, rows, current, include_delay=True)
            width = zero.shape[0]
            field = torch.cat((zero, torch.zeros_like(field[width:])))
        elif name == 'visualize':
            if descended is not None:
                field = descended
            percepts = range(len(owner.basic_percepts.index))
            values = rows_asked_lanes(owner.order_zero, percepts, field, charted=True, known=past(owner, field[..., 0]))
            lit, strength = strongest(percepts, values.squeeze(2))
            viz_fn = getattr(self, '_visualize_entry', None)
            if descended is None and stm is not None and callable(viz_fn):
                readings = ParseFrontier.act(stm, selected)
                root_lit, root_str = viz_fn(readings)
                use_root = (ParseFrontier.root(stm) >= 0) & (readings[0] >= 0).any((-1, -2))
                lit = torch.where(use_root[:, None], root_lit.to(lit), lit)
                strength = torch.where(use_root[:, None], root_str.to(strength), strength)
            return inputs, buffer._replace(unit=torch.where(selected, -1, buffer.unit),
                percepts=torch.where(selected[:, None], lit.to(buffer.percepts), buffer.percepts),
                activity=torch.where(selected[:, None], strength.to(buffer.activity), buffer.activity))
        else:
            if name == 'cognize':
                if inputs.previous is not None:
                    has_prev = inputs.previous.abs().amax((-2, -1), keepdim=True) > 0
                    previous = torch.where(has_prev, inputs.previous, current).transpose(0, 1)
                else:
                    previous = current.transpose(0, 1)
            else:
                previous = None
            if name == 'cognize' and buffer is not None:
                # Principal pass-through symbols share their concept row addresses.
                # Keep their entering values for temporal edges throughout this pump.
                sensory = _buffer_concepts(owner, buffer, rows, current, include_delay=False)
                width = sensory.shape[0]
                field = torch.cat((torch.maximum(field[:width], sensory), field[width:]))
            field = IntensionProcess.process(
                owner, field, previous=previous,
                include_wholes=(name in ('wholes', 'cognize')),
                include_parts=(name in ('parts', 'cognize')),
            )
        result = field.squeeze(2).transpose(0, 1)
        next_symbols = torch.where(selected[:, None, None], result.to(current), current)
        return inputs.with_cognitive(inputs.cognitive_state().with_symbols(next_symbols)), buffer

    def _reset_lane_grammar(self, grammar, mask):
        """Branchlessly reset per-lane STM, grammar carries, and latches on ``mask``."""
        from Memory import ShortTermMemory
        B = len(mask)

        sub, sym, path, latches, percept, field_state, symbol_state = grammar
        stm, lang, feedback = path
        if stm is not None:
            if getattr(self.model, 'parallel_wff', False):
                import WffRound
                stm, percept = WffRound.reset(stm, percept, mask)
            else:
                kernels = getattr(self.model, '_compiled_sentence_regions', None) or {}
                if 'reset_stm' in kernels and not torch.compiler.is_compiling():
                    for slot in (ParseFrontier.PERCEPTS, ParseFrontier.PERCEPT_ACTIVITY):
                        torch._dynamo.maybe_mark_dynamic(stm[slot], 2)
                stm = kernels.get('reset_stm', ParseFrontier.soft_reset_rows)(stm, mask)
        if lang is not None and len(lang) >= 31:
            wholes = ShortTermMemory.functional_wholes_reset(lang[7], mask)
            unary_history = torch.where(mask[:, None], -1, lang[22])
            occupation_words = torch.where(mask[:, None, None], 0., lang[24])
            id_cursor = torch.where(mask, 0, lang[30])
            lang = (
                *lang[:7], wholes, *lang[8:22],
                unary_history, lang[23], occupation_words, *lang[25:30],
                id_cursor,
            )
        feedback = _zero_tree(feedback, mask)
        latches = _zero_tree(latches, mask)
        if isinstance(field_state, tuple) and len(field_state) == 3:
            f_cols, f_win, f_parts = field_state
            if torch.is_tensor(f_win):
                f_win = torch.where(mask.reshape(B, *([1] * (f_win.ndim - 1))), 0., f_win)
            f_parts = _zero_tree(f_parts, mask)
            field_state = (f_cols, f_win, f_parts)
        symbol_state = _zero_tree(symbol_state, mask)
        return (sub, sym, (stm, lang, feedback), latches, percept, field_state, symbol_state)

    @staticmethod
    def _reset_lane_buffer(buffer, mask):
        """Branchlessly clear pending buffer, painted motor canvas, and fragment on ``mask``."""
        B = len(mask)
        unit = torch.where(mask, -1, buffer.unit)
        percepts = torch.where(mask[:, None], -1, buffer.percepts)
        activity = torch.where(mask[:, None], 0., buffer.activity)
        fragment = buffer.fragment
        if fragment is not None:
            next_frag = {}
            for name, value in fragment.items():
                if not torch.is_tensor(value):
                    next_frag[name] = value
                    continue
                lane = mask.reshape(B, *([1] * (value.ndim - 1)))
                fill = -1 if value.dtype in (torch.int8, torch.int16, torch.int32, torch.int64) else 0
                next_frag[name] = torch.where(lane, value.new_full((), fill), value)
            fragment = next_frag
        painted = buffer.painted
        if painted is not None:
            points, act, where, count = painted
            def _mask_for(t, fill):
                lane = mask.reshape(B, *([1] * (t.ndim - 1)))
                return torch.where(lane, t.new_full((), fill), t)
            painted = (
                _mask_for(points, 0.),
                _mask_for(act, 0.),
                where,
                _mask_for(count, 0),
            )
        state = buffer.state
        if state is not None:
            state = torch.where(mask[:, None], 0., state)
        return AttendBuffer(unit, percepts, activity, fragment, painted, state, buffer.surface).blink(mask)

    @staticmethod
    def _reset_lane_inputs(inputs, mask, next_own, hard=None):
        """Branchlessly reset per-lane cognitive activations and refresh percept ``own``."""
        B = len(mask)
        st = inputs.state
        # Resetting the write count invalidates every old slot without copying either bank.
        updates = {}
        for name in ('symbols', 'primed', 'observed', 'previous', 'cursor', 'pending_basic'):
            val = getattr(st, name)
            if torch.is_tensor(val):
                reset = hard if name == 'primed' and hard is not None else mask
                lane = reset.reshape(B, *([1] * (val.ndim - 1)))
                updates[name] = torch.where(lane, val.new_zeros(()), val)
        st = st._replace(**updates)
        if st.percept_slots > 0 and next_own is not None:
            merged_own = torch.where(mask[:, None], next_own.to(st.percept_own), st.percept_own)
            st = st.with_own(merged_own)
            span = st.percept_range
            open_lit = st.opened[:, span]
            st = st._lit(torch.where(mask[:, None, None], open_lit, st.symbols[:, span]))
        where = inputs.where
        if torch.is_tensor(where):
            lane = mask.reshape(B, *([1] * (where.ndim - 1)))
            where = torch.where(lane, where.new_zeros(()), where)
        opening_before = inputs.opening_before
        if torch.is_tensor(opening_before):
            lane = mask.reshape(B, *([1] * (opening_before.ndim - 1)))
            opening_before = torch.where(lane, opening_before.new_zeros(()), opening_before)
        return inputs._replace(state=st, where=where, opening_before=opening_before)

    def _run_compose_loop(self):
        """Carry the reading, narrowed fields, the look's buffer, the grammar stack and arrival history through done."""
        from contextlib import nullcontext
        from Memory import LongTermMemory
        ltm = getattr(getattr(self.model, 'symbolSpace', None), 'ltm_store', None)
        ctx = ltm.read_only_sentence() if isinstance(ltm, LongTermMemory) else nullcontext()
        with ctx:
            return self._run_compose_loop_body()

    def _run_compose_loop_body(self):
        """Inner compose loop executed with LTM held read-only during the sentence."""
        # The loop body closes over these on every path. A traced loop reads
        # each cell, including those only a stream or local costs use.
        from StreamBrick import stream_active_live, stream_active_own, sentence_limits, step_stream_state
        transition = immediate = inverse_flags = None
        from Attention import SentenceReading
        from Models import _carries_with_grad
        from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten
        s, walk = self._walk_state, self.walk
        open_state, arrive, close_state, record, take_round, closing_cap, self._rules_open = self.compose_state
        budget = walk.history.actions.shape[1]
        self._placement = None
        session = getattr(self.model, '_inverse_session', None)
        if (getattr(self.model, 'activation_placement', False) and self.model._sentence_training
                and session is not None and session.active and session.only is None
                and not getattr(s.owner, '_online_learning_frozen', False)):
            from ConceptPlacement import PumpPlacement
            if session.placement is None:
                session.placement = PumpPlacement(s.owner, len(self.present), budget)
            else:
                session.placement.begin_page(len(self.present), budget)
            self._placement = session.placement
        capturing = torch.compiler.is_compiling()
        programs = getattr(s, "stream_plan", None) is not None and bool(getattr(self.model, 'rounds_per_commit', 0))
        fixed_schedule = (programs or capturing or not free(self.present)
                          or getattr(self.model, '_fixed_round_schedule', False))
        control = self.model.attention.control
        enabled_tree = control.enabled_tree_operators()
        # The immutable bank is shared. Each lane owns its own working set
        # and votes until the cache commits the brick.
        geometry = getattr(s.owner.similarity_codebook, 'mereology', None)
        s.native_roles = geometry is not None and geometry.meaning_pairs > 0
        s.recall_bank = memory = None
        ledger = getattr(self.model, 'valuation', None)
        automatic = ledger is not None and ledger.storage == 'automatic' and 'recall' in enabled_tree
        s.automatic_recall = automatic
        cache = s.owner.mtm.idea_cache
        collecting = cache is not None and cache.open and cache.requests is not None and 'recall' in enabled_tree
        if 'recall' in enabled_tree or (getattr(control, 'soft_open_alpha', 0.0) > 0.0 and self.model.training):
            from MemoryCache import stage_recall
            ltm = self.model.ltm
            held_names, s.recall_bank, memory = stage_recall(
                ltm, self.model.symbolSpace.ltm_store, s.owner, s.codebook_w, len(self.present))
            resident = memory[1][0]
            s.ltm_has_entries = True if automatic or collecting else s.recall_bank[-1].any()
            s.mtm_has_entries = resident.any()
            recall_trace = self.model.symbolSpace.ltm_store.episodic_ucs[:resident.size(0), 2].detach().clone()
            memory = (*memory, torch.zeros_like(memory[1]))
        if collecting:
            from MemoryCache import submit
            memory = (*memory, *cache.requests)
        valences = getattr(self.model, '_turn_valence', None)
        if valences is not None:
            valences = valences.to(self.present.device)
        # ``syntacticOrder``: the most closing rounds a row takes (0: the
        # budget alone bounds them).
        self._closing_cap = int(closing_cap)
        grammar, report = open_state()
        inputs = self._look_inputs
        inputs = inputs._replace(history=self._reserve_look_history(inputs))
        net = s.attention_network
        heads = getattr(net.downward, 'heads', 1)
        dim = net.encoding.concept_dim
        compact = getattr(self.model, 'compact_stm', False)
        control_mode = getattr(self.model, 'stm_control', 'natural')
        inputs = inputs._replace(state=inputs.state.temporal(dim, heads, compact=compact,
                                 prior=ledger.forest if compact else None))
        if compact:
            from CompactSTM import LATTICE, basic_basis
            s.basic_ops = (enabled_tree | getattr(control, 'perceptual_rules', frozenset())).intersection(LATTICE)
            if s.basic_ops:
                s.basic_basis = basic_basis(s.owner, s.bank)
                pending = inputs.current.new_zeros(len(self.present), s.basic_basis.size(1)+1, dtype=torch.float32)
                inputs = inputs._replace(state=inputs.state._replace(pending_basic=pending))
        # Where a rule the round takes stands in each row: at the word that
        # last arrived (none yet, -1), or with no word left at the close,
        # of whose rounds the row has taken ``closed``. The round's own
        # number is the column the rule is written at.
        count = torch.zeros_like(self.present, dtype=torch.long)
        slots = (count - 1, count, count)
        buffer = self._open_buffer()
        B_init = len(self.present)
        from FrontierValues import FrontierValues, with_tree
        opening_tree = tree = grammar[2][0]
        frontier = FrontierValues(self.model, tree, has_opening=self._has_opening) if fixed_schedule and tree is not None else None
        if tree is not None or s.has_act:
            from MotorCortex import open_canvas
            if tree is not None:
                width = s.bank.response_width or max(1, len(s.bank.rows))
                tree = ParseFrontier.response_layout(tree, width)
                grammar = (*grammar[:2], (tree, *grammar[2][1:]), *grammar[3:])
            # No node has painted yet. Avoid gathering the entire tree to
            # manufacture a blank canvas, especially when its width differs.
            columns = (min(tree[ParseFrontier.BUFFER].size(1), ParseFrontier.nodes(ParseFrontier.entries(tree)))
                       if tree is not None else max(8, s.W))
            like = tree[ParseFrontier.BUFFER] if tree is not None else inputs.current
            spatial = bool(self.model.inputSpace.scene_shape or self.model.answers_intensity)
            buffer = buffer._replace(painted=open_canvas(
                B_init, columns, s.motor_network.query_width, like, self.model.where_registry, intensity=spatial))
        motor_read = motor_geometry = None
        if s.has_act and buffer.painted is not None:
            from MotorCortex import receptors, receivers
            points, power, stamps, cursor = buffer.painted
            motor_read = receptors(s.owner, stamps[0], s.motor_native, self.model.where_registry,
                                   intensity=spatial)
            s.receivers = receivers(s.owner, s.motor_basis, native=s.motor_native)
            forms = s.receivers[0]
            text_cols = self.model.where_registry.motor_text_count(stamps.size(1), intensity=spatial)
            s.motor_slot_spatial = torch.arange(stamps.size(1), device=stamps.device) >= text_cols
            heads = getattr(s.attention_network, 'downward', None)
            if getattr(heads, 'exploring', False):
                from MotorCortex import exploration_bank
                targets = exploration_bank(s.owner, s.exploration_vocabulary, stamps[0], text_cols)
                heads.stage_exploration(targets, s.owner.basic_percepts.capacity + stamps.size(1))
            motor_geometry = (forms, forms.float().square().sum(-1, keepdim=True), motor_read)
            # Power and its memoized Pi seat share the existing canvas port.
            buffer = buffer._replace(painted=(points, F.pad(power.float(), (0, 1)), stamps, cursor))
        from Salience import event_codes
        s.event_codes = event_codes(s.owner, s.receivers[1] if motor_read is not None else None)
        bind_links = getattr(s.owner, 'bind_links', None)
        resolver = getattr(getattr(s.owner, 'components', None), 'reference_close', None)
        bind_scorer = getattr(resolver, 'bind_target', None)
        stm0 = grammar[2][0]
        if bind_links is not None and s.bind_slots > 0:
            d_pool = (int(stm0[ParseFrontier.BUFFER].shape[-1])
                      if stm0 is not None else int(getattr(s.owner, 'concept_dim', bind_links.width)))
            pool_carry = bind_links.initial_loop_carry(
                B_init, width=d_pool, device=inputs.current.device, dtype=inputs.current.dtype
            )
            if bind_scorer is not None:
                from IdentityCredit import open_links
                pool_carry = open_links(pool_carry, bind_links, s.owner.mtm.superposition)
                # Only the source and address travel with a reserved MTM slot.
                # The value and order are already in bind_links.
                tree, lang, feedback = grammar[2]
                from ChunkJournal import open_bindings
                sources = open_bindings(pool_carry[4])
                lang = (*lang[:20], sources, *lang[21:])
                grammar = (*grammar[:2], (tree, lang, feedback), *grammar[3:])
        else:
            pool_carry = None
        s.quantize_unidentified = (pool_carry is None)
        if s.has_remember and grammar[2][0] is not None:
            stm0 = grammar[2][0]
            d_stm = int(stm0[ParseFrontier.BUFFER].shape[-1])
            # The sentence's clause records: a count, then for each
            # remember a copy of the tree at the root (the fields
            # ``ParseFrontier.clause`` gives, each ``[B, K, N, ...]``), the
            # root's slot and whether the record is in use, and last the
            # row's cover of the open field. Only a successful remember
            # advances the per-stream count, initialized on every sentence.
            rem_cap = self.model.memories_per_sentence * (1 if s.stream_plan is None else s.stream_plan.max_packed)
            dev0 = inputs.current.device
            open0 = s.held[:, :int(s.owner.nVectors), :]
            def _record(field, fill=0):
                like = stm0[field]
                return torch.full((B_init, rem_cap, *like.shape[1:]), fill, dtype=like.dtype, device=like.device)
            witness_width = getattr(getattr(s.attention_network, 'critic', None), 'inputs', 0)
            if frontier is None:
                record_values = _record(ParseFrontier.BUFFER)
            else:
                shape = (B_init, rem_cap, frontier.count, 2)
                record_values = (stm0[ParseFrontier.ROWS].new_zeros(shape),
                                 stm0[ParseFrontier.INTENSION].new_zeros(shape),
                                 stm0[ParseFrontier.BUFFER].new_zeros(B_init, rem_cap, frontier.width))
            rem_carry = (
                torch.zeros((B_init,), dtype=torch.long, device=dev0),
                record_values, _record(ParseFrontier.CHILDREN, -1),
                _record(ParseFrontier.OPERATOR, -1), _record(ParseFrontier.ROWS, -1),
                _record(ParseFrontier.RULE, -1), _record(ParseFrontier.REFS),
                _record(ParseFrontier.IDENTITY, -1), _record(ParseFrontier.HEADS),
                _record(ParseFrontier.TRUTH), _record(ParseFrontier.WHERE), _record(ParseFrontier.WHEN),
                torch.zeros((B_init, rem_cap, stm0[ParseFrontier.ROWS].shape[1]), dtype=torch.bool, device=dev0),
                torch.full((B_init, rem_cap), -1, dtype=torch.long, device=dev0),
                torch.zeros((B_init, rem_cap), dtype=torch.bool, device=dev0),
                # The round each clause was remembered at, and the loss
                # of the cover after it: column 0 holds ``ℓ_0`` and
                # column ``k`` holds ``ℓ_k``, for credit by clause pairs.
                torch.full((B_init, rem_cap), -1, dtype=torch.long, device=dev0),
                torch.cat((cover_loss(torch.zeros_like(open0), open0)[:, None].detach(),
                           open0.new_zeros((B_init, rem_cap))), 1),
                open0.new_zeros((B_init, rem_cap, 3)),  # episode UCS, separate from tree evidence
                open0.new_zeros((B_init, rem_cap, witness_width), dtype=witness_dtype()),
                torch.zeros_like(open0),
                torch.zeros((B_init,), dtype=torch.long, device=dev0),  # per-sentence writes
            )
        else:
            rem_carry = None
        stream_plan = getattr(s, 'stream_plan', None)
        # A stream alone uses these; the traced body reads their cells without one.
        limits = window = lanes = current_live = None
        if stream_plan is not None:
            limits = sentence_limits(stream_plan, self.model.attention_budget)
            window = getattr(s, 'stream_window', None)
            lanes = torch.arange(len(self.present), device=self.present.device)

            def current_live(index):
                if window is not None and window.live is not None:
                    return window.live[lanes, index]
                return stream_active_live(s.full_live, s.word_slots, stream_plan, index)

        if programs:
            import ContinuousBrick
            regions = getattr(self.model, '_compiled_sentence_regions', {})
            stream_carry, empty_pump = regions.get('pump_start', ContinuousBrick.start)(
                self.present, stream_plan.count, budget, inputs.current, len(s.bank.row_ids), WHERE_WIRES + 2)
        elif stream_plan is not None:
            dev_s = self.present.device
            init_sent_idx = torch.zeros((B_init,), dtype=torch.long, device=dev_s)
            init_completed = torch.zeros((B_init,), dtype=torch.long, device=dev_s)
            init_stopped = ~self.present
            init_stopping = torch.zeros((), dtype=torch.bool, device=dev_s)
            lane_active_hist = torch.zeros((budget + 1, B_init), dtype=torch.bool, device=dev_s)
            lane_seg_hist = torch.zeros((budget + 1, B_init), dtype=torch.long, device=dev_s)
            init_sent_rounds = torch.zeros((B_init,), dtype=torch.long, device=dev_s)
            lane_active_hist[0] = self.present
            stream_carry = (init_sent_idx, init_completed, init_stopped, init_stopping,
                            lane_active_hist, lane_seg_hist, init_sent_rounds)
            init_cur_live = current_live(init_sent_idx)
        else:
            stream_carry = None
            init_cur_live = None
        world_attention = (getattr(self.model, 'two_way_pump', False) and
                           getattr(self.model, 'world_model_inversion', True))
        parallel = getattr(self.model, 'parallel_wff', False)
        from IntensionProjection import Inventory, Query, Examination
        projecting = getattr(self.model.attention.control, 'project_enabled', False)
        WffRound = WffCompiler = None
        if parallel or projecting:
            import WffRound, WffCompiler
        if parallel:
            grammar = WffRound.start(grammar)
            s.wff_basis = WffCompiler.projection_basis(
                self.model, inputs.current, s.codebook_w, grammar[2][0][ParseFrontier.BUFFER].size(-1))
        if programs:
            expected, focus, feedback, node, seed, region, sensed = empty_pump
            opening = GraphPump.Pump(expected, focus, feedback, node=node, seed=seed, region=region,
                                     sensed=sensed)
        else:
            opening = GraphPump.opening(self.model, s, inputs, init_cur_live)
        located = GraphPump.locate(self)
        if parallel or projecting:
            segments = stream_plan.max_packed if stream_plan is not None else 1
            compilation = WffCompiler.start(grammar[2][0], segments,
                                            pool_carry if bind_scorer is not None else None,
                                            pin_tree=getattr(self.model, '_assess_wff_tree', None) is not None)
            if projecting:
                inventory = Inventory.open(s.owner, inputs.current, s.codebook_w, grammar[2][0][ParseFrontier.BLOCK_ENDS])
                compilation = compilation._replace(query=Query.empty(inputs.current),
                    examination=Examination.open(inputs.current, opening.expected) if 'imagine' in enabled_tree else None)
            opening = opening._replace(compilation=compilation)
        if stream_carry is not None and buffer.painted is not None and s.has_act:
            opening = opening._replace(completed=GraphPump.blank_segments(buffer.painted, stream_plan.max_packed))
        if world_attention:
            width = (len(s.attention_network.encoding._geometry.rows)
                     if s.attention_network.downward is not None else 0)
            opening = opening._replace(request=inputs.current.new_zeros((B_init, width, 2)))
        rounds = (self._compose_rounds, opening)
        viterbi_enabled = bool(getattr(s.attention_network, 'viterbi_credit', False))
        critic = getattr(s.attention_network, 'sigma_pi_critic', False)
        viterbi_carry = (
            (inputs.current.new_zeros((budget + 1, B_init)),
             inputs.current.new_zeros((budget + 1, B_init)))
            if viterbi_enabled and not critic else None
        )
        # Online credit is taught round by round, so it needs the learner: a
        # model read in training mode with no session open (a probe, a speed
        # measurement) is read without it.
        local_costs = critic and self.model.training and session is not None
        if local_costs and getattr(getattr(self.model, '_inverse_session', None), 'only', None) is not None:
            # The lesson supplies a direct response label, no policy credit.
            local_costs = False
            viterbi_carry = None
        self._local_decisions = None
        if local_costs:
            from Language import round_cost
            from ViterbiCredit import OnlineCredit
            immediate = round_cost()
            segments = stream_plan.max_packed if stream_plan is not None else 1
            # Only the compact selected-edge chain needs a horizon.
            cap = max(1, self.model.attention_budget) + 1
            net = s.attention_network
            viterbi_carry = OnlineCredit.empty(inputs.current, B_init * segments,
                                              net.critic.inputs, net.width if net.downward is not None else 0,
                                              critic=net.critic, batch=B_init)
            if getattr(net, 'cortex', None) is not None and s.has_act:
                from SparseGraph import K
                n = net.width + net.cortex.read.rf_indices.numel() + 2 * K + 1
                viterbi_carry = viterbi_carry._replace(
                    motor_sum=inputs.current.new_zeros(B_init * segments, n, dtype=torch.float32))
            delegated = (getattr(net, 'cortex', None) is None and s.has_act) or rem_carry is not None
            if delegated:
                blank = inputs.current.new_full((B_init * segments, 2, 2), -1, dtype=torch.float32)
                viterbi_carry = viterbi_carry._replace(pending=viterbi_carry.pending._replace(options=blank))
            session.begin_online(net, B_init * segments)
            if parallel:
                viterbi_carry = viterbi_carry.parallel(ParseFrontier.entries(grammar[2][0]))
            if getattr(self.model, 'inverse_chain_weight', 0.):
                from ViterbiCredit import ClosedChain
                # Ordered exactly like the reducer columns. Missing rules
                # (including blink and decay) use the terminal sentinel.
                language = self.model.attention.control
                layers = (*language._tree_layer(2).ops, *language._tree_layer(1).unary_ops)
                ops = [getattr(layer, "gl", layer) for layer in layers]
                reversible = [getattr(op, "invertible", False) and not getattr(op, "lossy", False)
                              for op in ops]
                # The grammar's sum is an arithmetic mean, distinct
                # from the scalar plus and minus operators.
                modes = [{"plus": 2, "minus": 3}.get(getattr(op, "rule_name", None),
                         int(getattr(op, "polarity_effect", None) == "invert")) for op in ops]
                inverse_flags = torch.tensor([reversible + [False], modes + [0]],
                                             dtype=torch.long, device=inputs.current.device)
                chain = ClosedChain.empty(inputs.current, cap, B_init * segments,
                                          inputs.current.size(1), grammar[2][0][ParseFrontier.ROWS].size(1))
                viterbi_carry = viterbi_carry._replace(chain=chain)
        nap = None
        if (self.model.napping and self.model.training and self.model._sentence_training
                and session is not None and session.active
                and not getattr(s.owner, '_online_learning_frozen', False)):
            from Sleep import WithinBrickNap
            self.model._last_nap_receipt = inputs.current.new_zeros(B_init, 2)
            nap = WithinBrickNap(s.owner, session, self.model._last_nap_receipt)
            nap_trust = getattr(self.model, '_brick_nap_trust', None)
            if nap_trust is None:
                nap_trust = inputs.current.new_full((B_init, 1), s.owner._incoming_trust_multiplier())
        receipts = tree_map(lambda t: t.new_zeros((budget, *t.shape)), report)
        if frontier is not None:
            grammar = with_tree(grammar, frontier.compact(grammar[2][0]))
        archive = None
        keep_sentence = automatic and not compact and getattr(self.model, 'dual_clock', False)
        if automatic:
            from Valuation import open_bank, exchange, advance_bank
            working = self.model.symbolSpace.ltm_store
            resident_limit = max(1, len(working._occupied_names()[3]))
            archive = open_bank(ledger.bank, inputs.state.points_at()[:, 0],
                                min(self.model.ltm.capacity, max(1, self.model.attention_budget)),
                                inputs.current if keep_sentence else None)
        tracing = ledger is not None and ledger.enabled and bool(ledger.inputs)
        valued = tracing and ledger.active and local_costs
        if valued and parallel:
            raise ValueError("parallel WFF attribution is unsupported in valuation experiments")
        audit = None
        if tracing:
            audit = (inputs.current.new_zeros(budget, B_init, 22, dtype=torch.float32),
                     inputs.current.new_zeros(budget, B_init, net.critic.inputs,
                                              dtype=torch.float32) if local_costs else None)
        initial = (rounds, inputs, (walk.accepted, walk.descended, walk.values), grammar, receipts,
                   None if s.forecasts is None else inputs.memory.new_zeros(
                       len(self.present), len(s.forecasts.inventory_rows()), 2),
                   slots, buffer, pool_carry, rem_carry, memory, archive, audit, viterbi_carry, stream_carry)

        if fixed_schedule:
            # Some configurations have optional columns or fixed layout integers. Only
            # tensors travel across the higher-order operator boundary.
            leaves, spec = tree_flatten(initial)
            slots = tuple(i for i, v in enumerate(leaves) if torch.is_tensor(v))
            def unpack(tensors):
                columns = list(leaves)
                for i, value in zip(slots, tensors):
                    columns[i] = value
                return tree_unflatten(columns, spec)

            def pack(state):
                values = spec.flatten_up_to(state)
                # Only the higher-order loop requires disjoint storage.
                if not capturing:
                    return tuple(values[i] for i in slots)
                return tuple(values[i].clone(memory_format=torch.contiguous_format) for i in slots)

            def _pending_mask(unpacked):
                return pump_lanes(self.present, unpacked[0][0].closed, unpacked[-1])

            def condition(*tensors):
                return _pending_mask(unpack(tensors)).any()

            sample_ops = ()
            if not capturing and (programs or parallel or getattr(self.model, 'dynamic_batch_rounds', 0)):
                store = s.owner._concept_allocator.layer(0)
                sample_ops = tuple(layer._graph_matrix.op for layer in
                                   (s.owner.order_zero, *store.orders, *store.field_pi)
                                   if hasattr(layer, '_graph_matrix') and layer._graph_matrix.op.samples is not None)

            def body(*tensors, write_if=None, pending=None, first=None, step=None):
                if step is None:
                    step = unpack(tensors)
                if sample_ops:
                    live_tick = _pending_mask(step).any() if pending is None else pending
                    for op in sample_ops:
                        op.sample_live = live_tick
                # Only the sensory ascent owns an observation. Auxiliary
                # reads (e.g. held percepts and motor calibration) use the
                # same weights, but must not teach a second encounter.
                observations = []
                try:
                    return pack(_body_step(step, write_if=write_if, first=first,
                                           observation=(sample_ops, observations)))
                finally:
                    for op, samples in observations:
                        op.samples = samples

        def _write_receipt(turn, column, value):
            # Under autocast an arrival may hand a half-width value to a
            # full-width column; widening it loses nothing.
            if value.is_floating_point() and column.is_floating_point() and value.dtype != column.dtype:
                value = value.to(column.dtype)
            if (not fixed_schedule and not column.requires_grad and not value.requires_grad
                    and column.dtype == value.dtype):
                return column.index_copy_(0, turn, value[None])
            return column.index_copy(0, turn, value[None])

        def rollover(rounds, inputs, grammar, slots, buffer, stream_carry):
            next_cur_live = None
            if stream_carry is not None:
                sent_idx, completed, lane_stopped, brick_stopping, lane_active_hist, lane_seg_hist, sent_rounds = stream_carry
                active_lane = self.present & ~lane_stopped & ~rounds.closed
                next_sent_rounds = sent_rounds + active_lane.long()
                sent_limit = limits[lanes, sent_idx]
                if stream_plan.refill_until:
                    brick_stopping = brick_stopping | (rounds.turn >= stream_plan.refill_until)
                (sent_idx, completed, lane_stopped, brick_stopping, can_advance, next_closed) = step_stream_state(
                    self.present, rounds.closed, stream_plan, sent_idx, completed, lane_stopped, brick_stopping,
                    sent_rounds=next_sent_rounds, sent_limit=sent_limit, turn=rounds.turn)
                next_sent_rounds = torch.where(can_advance, next_sent_rounds.new_zeros(()), next_sent_rounds)
                rounds = rounds._replace(closed=next_closed)
                next_cur_live = current_live(sent_idx)
                if fixed_schedule or bool(can_advance.any()):
                    next_cur_own = (torch.where(window.occupied[lanes, sent_idx], s.base_own, 0.)
                                    if window is not None and window.occupied is not None else
                                    stream_active_own(s.base_own, s.occ_word_scope, next_cur_live))
                    grammar = self._reset_lane_grammar(grammar, can_advance)
                    slots = (
                        torch.where(can_advance, -1, slots[0]),
                        torch.where(can_advance, 0, slots[1]),
                        slots[2],
                    )
                    buffer = self._reset_lane_buffer(buffer, can_advance)
                    hard = None
                    if stream_plan.document_end is not None:
                        hard = document_reset(stream_plan.document_end, sent_idx, can_advance)
                    inputs = self._reset_lane_inputs(inputs, can_advance, next_cur_own, hard)
                    rounds = rounds._replace(seats=torch.where(can_advance[:, None], 0., rounds.seats))
                next_turn = rounds.turn.reshape(1).clamp(0, lane_active_hist.size(0) - 1)
                next_active_row = (self.present & ~lane_stopped)[None]
                next_seg_row = sent_idx[None]
                if not fixed_schedule:
                    lane_active_hist = lane_active_hist.index_copy_(0, next_turn, next_active_row)
                    lane_seg_hist = lane_seg_hist.index_copy_(0, next_turn, next_seg_row)
                else:
                    lane_active_hist = lane_active_hist.index_copy(0, next_turn, next_active_row)
                    lane_seg_hist = lane_seg_hist.index_copy(0, next_turn, next_seg_row)
                stream_carry = (sent_idx, completed, lane_stopped, brick_stopping,
                                lane_active_hist, lane_seg_hist, next_sent_rounds)
            return rounds, inputs, grammar, slots, buffer, stream_carry, next_cur_live

        cortex = getattr(s.attention_network, 'cortex', None)
        routes = cortex.prepare_routes() if cortex is not None and cortex.incremental else None

        def _body_step(loop_state, *, write_if=None, has_stroke=True, first=None, observation=None):
            scheduled, inputs, reading, grammar, receipts, previous_prediction, slots, buffer, pool_carry, rem_carry, memory, archive, audit, viterbi_carry, stream_carry = loop_state
            cur_live = (
                current_live(stream_carry[0])
                if stream_carry is not None else s.live
            )
            if self._packed_temporal is not None:
                self.articulation = self._packed_temporal.at(stream_carry[0])
            state = object.__new__(SentenceReading)
            state.__dict__.update(walk.__dict__)
            state.accepted, state.descended, state.values = reading
            state.history = inputs.history.occurrences
            state.taken = state.history.turn
            incoming, carry = scheduled
            active = pump_lanes(self.present, incoming.closed, stream_carry)
            # Recall depends only on the incoming pair and residency. Leave
            # ascent, grammar and policy independent in the compiled graph.
            from Proprioception import ucs, ucs_seats, with_ucs
            from ViterbiCredit import intrinsic_cost
            from EpisodicMemory import experience, recall_cost
            bodily = torch.zeros_like(active, dtype=torch.float32)
            if valences is not None:
                bodily = (valences[:, 0] if stream_carry is None else
                          valences.gather(1, stream_carry[0][:, None]).squeeze(1))
                bodily = torch.where(active, bodily, 0.)
            poles = ucs(bodily)
            recalled_cost = torch.zeros_like(bodily)
            remembered = reason = source_event = evicted = recalled_cost
            if s.recall_bank is not None:
                candidate, recall_row = inputs.state.prepare_recall(s.recall_bank, memory[:2], with_row=True)
            if incoming.seats is not None and (valences is not None or s.recall_bank is not None):
                felt = torch.maximum(poles, incoming.seats[:, ucs_seats()])
                incoming = incoming._replace(seats=with_ucs(incoming.seats, felt))
            if programs:
                # A fresh lane performs exactly the same ascent, choice,
                # descent and credit write as every other lane this tick.
                opened = (active & (stream_carry[-1] == 0))[None, :, None]
                expected, focus = GraphPump.opening_signals(self.model, s, inputs, cur_live)
                if s.bank.image_plan is not None:
                    expected = expected * s.bank.image_plan.valid[:, None, None]
                carry = carry._replace(expected=torch.where(opened, expected, carry.expected),
                                       focus=torch.where(opened, focus, carry.focus))
                if world_attention:
                    carry = carry._replace(request=torch.where(opened.transpose(0, 1), 0., carry.request))
            import GraphTree
            place = torch.where(active & (carry.node >= 0), slots[0], -1)
            if s.bank.native_width is not None:
                # Attach the response where its operand was acquired.
                match = (s.bank.span == inputs.where[:, None]).all(-1)
                match = match & (s.bank.token == place[:, None]) & (place >= 0)[:, None]
                place = torch.where(match.any(1), match.long().argmax(1), -1)
            # Keep the pump-local sensory cache separate from the delayed
            # external columns. Inversion must use exactly the same evidence.
            sensed = carry.sensed
            if self._world_delay is not None:
                sensed = self._world_delay.at(None if stream_carry is None else stream_carry[0])
            inputs, ascent = self._pump_up(state, incoming, inputs, carry._replace(sensed=sensed), grammar[2][0], cur_live,
                None if stream_carry is None else stream_carry[0], active,
                (carry.seed, place), motor=None if motor_read is None else
                (buffer.painted, motor_read))
            ac = mtm_tree = summit_inputs = None
            if cortex is not None and (cortex.incremental or cortex.mtm_tree):
                summit_inputs = self.model.attention.examine(self, inputs, carry)
                cognitive = summit_inputs.cognitive_state(
                    tail_seats=_pool_tail_of(pool_carry), bind_slots=s.bind_slots)
                if cortex.mtm_tree:
                    mtm_tree = self.model.mtm.superposition.attach(cognitive)
                    if mtm_tree is not None and carry.compilation is not None:
                        page = carry.compilation.examination
                        if page is not None:
                            mtm_tree = mtm_tree.waking(page.image.simulated)
                ac = self.model.attention.ascend(self, cognitive, tree=mtm_tree, routes=routes)
            if observation is not None:
                banks, observations = observation
                for op in banks:
                    observations.append((op, op.samples))
                    op.samples = None
            if not parallel:
                if s.bank.indexed is not None:
                    from SensoryCortex import local_position
                    place = local_position(ascent[5], place)
                grammar = GraphTree.finish(self.model, grammar, carry.node, place, ascent, carry.seed)
            summit_grammar = grammar
            if frontier is not None and projecting:
                summit_grammar = with_tree(grammar, frontier.dense(grammar[2][0]))
            eligible, peak, snapshot_tree, step, leaf, scheduled = self.model.Summit(
                self, ascent, state, incoming, inputs, slots, summit_grammar, buffer, carry,
                parallel, stream_carry, arrive, active, cur_live, pool_carry, rem_carry, ac, summit_inputs)
            rounds, left, kind, rows, rule, pushing, tree, step_failed, reverse, encoded, acting_now = scheduled[:11]
            errors = None
            relief = torch.zeros_like(bodily)
            if cortex is not None:
                obs = ascent[5].values.detach().amax(2)
                live_err = active & (step > 0)
                errors = torch.cat((
                    GraphPump.discrepancies(obs, carry.expected, self.model.expectation_beta, live_err),
                    GraphPump.truth_discrepancies(obs, carry.expected, live_err),
                ), -1)
                if incoming.seats is not None and incoming.seats.size(1) >= 260:
                    change = errors - incoming.seats[:, -4:]
                    relief = torch.where(active & (step > 1), intrinsic_cost(
                        0., change[:, 3], -change[:, 2], alpha_e=.1, alpha_l=.1), 0.)
            turn = state.taken.reshape(1)
            if local_costs:
                q, legal, chosen, features = scheduled[11][:4]
                episode = stream_carry[0] if stream_carry is not None else chosen.new_zeros(len(chosen))
                # Sample the current field now. Price the action only once
                # the graph has checked its scope, type and available seats.
                mental = observed_cost = None
                if world_attention and s.attention_network.downward is not None:
                    geo = s.attention_network.encoding._geometry
                    observed = geo.take(inputs.current.transpose(0, 1)).transpose(0, 1)
                    observed_cost = carry.mental_error(observed, geo.live)
                    mental = immediate * observed_cost
                cursor = stream_carry[-1] if stream_carry is not None else turn
                settled_look = None if valued else viterbi_carry.bootstrap(session, s.attention_network, cursor, episode,
                                                        active, q, legal, observed=observed_cost)
                if settled_look is not None:
                    # The prior look owns this residual. The next operator
                    # does not pay for the same observation a second time.
                    mental = mental.masked_fill(settled_look, 0.)
                remember_option = None
            elif viterbi_carry is not None:
                v_values, v_costs = viterbi_carry
                if rounds.value is not None:
                    v_values = _write_receipt(turn, v_values, rounds.value)
                viterbi_carry = (v_values, v_costs)
            # All reads use the incoming encoding and STM. Motor commits
            # only its canvas. Reserve the departing words before replacing
            # the percept latch, including any fragment companions.
            previous_stm = grammar[2][0]
            committed_inputs, committed_buffer = inputs, buffer
            active_trees = None if fixed_schedule else set(tree.tolist())
            issuing = active & ~rounds.closed
            writing = active if cortex is not None else issuing
            selected = scheduled[-4] if cortex is not None else None
            motor_intent = GraphPump.motor_intent(self, committed_inputs, snapshot_tree, buffer,
                encoded, acting_now, cur_live, writing, selected=selected, frontier=frontier)
            # The push and rule masks select the writes on each stream.
            pushed = {}
            column = (rounds.turn - 1).expand_as(rule)
            if parallel:
                edits = scheduled[12]
                swap = state.chooser._pair_rewrite_rules[rule.clamp_min(0)]
                rule, pushing, refused = WffRound.reserve(previous_stm, rule, pushing, swap)
                step_failed = step_failed + refused.long()
                if state.chooser.r_apply:
                    grammar = WffRound.wrap(self.model, grammar, edits)
                grammar, inputs, node, seed, missed = GraphTree.attach(
                    self.model, state.chooser, rule, column, grammar, inputs, frontier)
                pushing = pushing & ~ParseFrontier.held(grammar[2][0]).all(-1) & (missed == 0)
                grammar = WffRound.spill(grammar, pushing)
            # Choose the delay before advancing the paired histories.
            cognition = committed_inputs.state
            tau = torch.zeros_like(tree)
            refreshing = torch.zeros_like(active)
            if 'activate' in enabled_tree:
                tau, available = cognition.nearest(leaf.codes, decay=control_mode != 'no-decay',
                                                   blocked=control_mode == 'no-stm')
                if control.composition_enabled and previous_stm is not None:
                    from GraphPump import linked_operands
                    links = linked_operands(cognition, previous_stm)[1]
                    next_slot = torch.where(links[:, 0] >= 0, links[:, 0], links[:, 1])
                    tau = torch.where(next_slot >= 0, next_slot, tau)
                    available = available | (next_slot >= 0)
                if compact and control_mode == 'no-stm':
                    available = torch.zeros_like(available)
                refreshing = active & available & (tree == self.model.attention.control.TREE_OPERATORS.index('activate'))
                pushing = pushing & ~refreshing
            grammar, pushing = GraphPump.enqueue(self, leaf, peak, pushing, grammar, arrive[1])
            word = torch.where(pushing, peak.place, -1)
            if peak.occurrence is None:
                from Proprioception import where_after
                state.record(word.clamp_min(0), pushing)
                inputs = inputs.with_own(lower(inputs.own, s.bank, word, pushing))
                inputs = inputs._replace(where=where_after(s.bank.where, word, inputs.where))
            else:
                from BasicPercepts import consume
                occurrence = peak.occurrence
                if s.bank.indexed is not None:
                    from SensoryCortex import source_position
                    occurrence = source_position(ascent[5], occurrence)
                own, covered = consume(s.bank, inputs.own, occurrence, pushing)
                state.record(word.clamp_min(0), covered)
                inputs = inputs.with_own(own)._replace(
                    where=torch.where(pushing[:, None], peak.span, inputs.where))
            if buffer.surface is not None:
                observed = ascent[5].values.detach()
                if peak.occurrence is not None:
                    # The optional sensory archive alone is indexed by page.
                    from BasicPercepts import scoped_max
                    scope = reading_scope(s.bank, eligible.size(1))
                    if s.bank.indexed is not None:
                        address = ascent[5].index
                        scope = scope.gather(2, address.clamp_min(0)[:, None].expand(-1, scope.size(1), -1))
                        scope = scope & (address >= 0)[:, None]
                    observed = scoped_max(observed, scope)
                surface = buffer.surface.observe(s.bank.row_ids, observed,
                                                 eligible, word, expected=carry.expected.detach())
                buffer = buffer._replace(surface=surface)
            closing = (rule >= 0) & ~(cur_live & ~state.accepted).any(-1)
            if not parallel:
                if bind_scorer is not None and pool_carry is not None and state.chooser.r_reduce:
                    from ChunkJournal import bind_available
                    selected = ((rule >= 0) & (rule < state.chooser.r_reduce)
                                & state.chooser._bind_rules[rule.clamp(0, state.chooser.r_reduce-1)].bool())
                    refused = selected & ~bind_available(grammar[2][0], grammar[2][1][20], pool_carry[4])
                    rule = rule.masked_fill(refused, -1)
                    step_failed = step_failed + refused.long()
                lesson = GraphTree.observe(self.model, state.chooser, rule, column, grammar,
                                           rounds_left=state.limit - column, closing=closing)
                grammar, inputs, node, seed, missed = GraphTree.attach(
                    self.model, state.chooser, rule, column, grammar, inputs, frontier)
                GraphTree.observed(self.model, state.chooser, rule, lesson, missed)
            if not parallel and bind_scorer is not None and pool_carry is not None and state.chooser.r_reduce:
                from IdentityCredit import bind_round
                if not torch.compiler.is_compiling():
                    bind_round = getattr(self.model, '_compiled_sentence_regions', {}).get('bind_round', bind_round)
                at = node.clamp_min(0)
                tree_state = grammar[2][0]
                child = ParseFrontier.gather(tree_state[ParseFrontier.CHILDREN], at)[:, 0].clamp_min(0)
                def operand(index):
                    return ParseFrontier.gather(tree_state[index], child)
                binding = ((node >= 0) & (rule >= 0) & (rule < state.chooser.r_reduce)
                           & state.chooser._bind_rules[rule.clamp(0, state.chooser.r_reduce-1)].bool())
                order = ParseFrontier.gather(ParseFrontier.orders(tree_state), child)
                from ChunkJournal import bind_source
                identity = ParseFrontier.gather(tree_state[ParseFrontier.IDENTITY], at)
                reserved = pool_carry[4]
                content = operand(ParseFrontier.BUFFER) if frontier is None else frontier.read(tree_state, child)[0]
                pool_carry = bind_round(pool_carry, bind_scorer, binding & (identity > 0), content,
                                        operand(ParseFrontier.WHERE), operand(ParseFrontier.TRUTH), order,
                                        superposition=s.owner.mtm.superposition,
                                        episode=None if stream_carry is None else stream_carry[0])
                published = binding & (pool_carry[4] & ~reserved).any(1)
                missed = missed + (binding & ~published).long()
                _, lang, feedback = grammar[2]
                sources = bind_source(lang[20], pool_carry[4] & ~reserved, column, identity,
                                      operand(ParseFrontier.SCOPE))
                lang = (*lang[:20], sources, *lang[21:])
                grammar = (*grammar[:2], (tree_state, lang, feedback), *grammar[3:])
            history = inputs.history
            # Keep the common history clock. No occurrence action
            # was sampled and there is no look policy to credit.
            occurrences = history.occurrences._replace(turn=rounds.turn)
            decisions = history.decisions
            push_record = dict(pushed, pushed=pushing, word=word)
            written = STMAttendHistory._write(
                decisions, push_record, turn, state.history.actions.shape[1],
                in_place=not fixed_schedule)
            decisions = {**decisions, **written}
            inputs = inputs._replace(history=history._replace(occurrences=occurrences, decisions=decisions))
            state.history = occurrences
            state.taken = state.taken + 1
            prediction = previous_prediction
            # A word that arrived is the row's current word.
            word_at, closed, failed_ops = slots
            failures = step_failed.long() + missed
            word_at = torch.where(pushing, word, word_at)
            names = self.model.attention.control.TREE_OPERATORS
            stm, lang, feedback = grammar[2]
            order_cost = None
            if local_costs and not parallel and control.composition_enabled and control.order_pressure:
                from LocalLearning import order_charge
                # A permutation moves an existing idea without building one.
                swaps = state.chooser._menu_swaps
                priced = node.masked_fill(swaps[rule.clamp_min(0)], -1)
                order_cost = order_charge(stm, priced, control.order_pressure)
            if stm is not None:
                rooted = ParseFrontier.root(stm) >= 0
                need_apply = 'apply' in enabled_tree and (
                    active_trees is None or names.index('apply') in active_trees)
                leaving = rooted & (tree == names.index('apply')) if need_apply else None
                for name in self.model.attention.control.FIELD_OPERATORS:
                    if name not in enabled_tree:
                        continue
                    op_idx = names.index(name)
                    if active_trees is not None and op_idx not in active_trees:
                        continue
                    selected = tree == op_idx
                    if compact and name in ('intersection', 'union'):
                        # Deferred to the basic-level descent, never operate on symbolic rows.
                        continue
                    if name in ('wholes', 'parts', 'extend', 'intend', 'visualize', 'imagine'):
                        continue
                    if name == 'cognize':
                        continue
                    operand, changed = self._field_step(name, selected, previous_stm,
                                                        committed_inputs, committed_buffer, frontier=frontier)
                    merged = torch.where(selected[:, None, None], operand.current, inputs.current)
                    inputs = inputs.with_cognitive(inputs.cognitive_state().with_symbols(merged))
                    if name == 'blink':
                        buffer = buffer.blink(selected)
                if need_apply:
                    # Applying syntax may bind a discourse identity. Activation
                    # never allocates a binding or changes the parse frontier.
                    root_slot = ParseFrontier.root(stm).clamp_min(0)
                    root_row = ParseFrontier.parse_read(stm[ParseFrontier.ROWS], root_slot)
                    known = (root_row >= 0) & (root_row < inputs.current.size(1))
                    if isinstance(pool_carry, tuple):
                        from TemporaryPools import BindSymbolLinks
                        novel = leaving & ~known
                        refused = novel & pool_carry[4].all(-1)
                        leaving = leaving & ~refused
                        failures = failures + refused.long()
                        value, order = cognition.unpack_point(cognition.points_at()[:, 0])
                        truth = ParseFrontier.parse_read(stm[ParseFrontier.TRUTH], root_slot)
                        allocated = BindSymbolLinks.allocate_in_carry(
                            pool_carry[:5], novel, intension=value, order=order.long(), evidence=truth)
                        pool_carry = (*allocated, *pool_carry[5:])
                    stm = ParseFrontier.dequeue(stm, leaving)
                recalled = torch.zeros_like(active)
                retrieved = cognition.points_at()[:, 0]
                if s.recall_bank is not None:
                    reading_ltm = (tree == names.index('recall')) & active
                    if compact and control_mode == 'no-recall':
                        reading_ltm = torch.zeros_like(active)
                    retrieved, recalled, residency = cognition.commit_recall(candidate, reading_ltm)
                    recalled_cost, spent = recall_cost(recall_trace, recall_row, recalled, memory[2])
                    memory = (*residency, spent, *memory[3:])
                    if not automatic:
                        failures = failures + (reading_ltm & ~recalled).long()
                if automatic:
                    from SensoryField import surprise_remember_gate
                    surprise = surprise_remember_gate(ascent[5].values.detach().amax(2),
                                                      carry.expected, 0., active & (step > 0))
                    root = ParseFrontier.at(stm)
                    admissible = ParseFrontier.closed(stm, root=root, **open_cues(control))
                    if getattr(control, '_typed_orders', False):
                        admissible = admissible & admissible_clause(ParseFrontier.clause(stm, root=root),
                                                            stm[ParseFrontier.BLOCK_ENDS])
                    # The automatic event archive stores the live cue, never
                    # a retrieved row. A shared MTM hit takes precedence.
                    archive, event, hit, remembered, reason, source_event, evicted = exchange(
                        archive, cognition.points_at()[:, 0], bodily, reading_ltm & ~recalled, surprise,
                        cognition.storable(s.native_roles), (root < 0) | admissible, resident_limit)
                    retrieved = torch.where(recalled[:, None], retrieved, event)
                    remembered = torch.where(recalled, -recalled_cost, remembered)
                    recalled = recalled | hit
                    failures = failures + (reading_ltm & ~recalled).long()
                if collecting:
                    cue, _ = inputs.state.unpack_point(inputs.state.points_at()[:, 0])
                    memory = (*memory[:-3], *submit(memory[-3:], cue, reading_ltm))
                surprise_threshold = float(getattr(self.model, 'surprise_remember_threshold', 1.0))
                need_remember = (rem_carry is not None and (
                    ('store' in enabled_tree and (active_trees is None or names.index('store') in active_trees))
                    or surprise_threshold < 1.0
                ))
                if need_remember:
                    rem_count, *rem_tree, rem_held, rem_root, rem_valid, rem_round, rem_loss, rem_ucs, rem_birth, rem_cover, rem_sent_count = rem_carry
                    # With syntax, store requires a closed, unwritten root.
                    # Without syntax, a focused observation is already atomic.
                    rem_cap = rem_valid.shape[1]
                    chose_by_chooser = ((tree == names.index('store'))
                                        if 'store' in names else torch.zeros_like(active))
                    if surprise_threshold < 1.0:
                        from SensoryField import surprise_remember_gate
                        forced_remember = surprise_remember_gate(
                            ascent[5].values.detach().amax(2), carry.expected,
                            surprise_threshold, active & (step > 0),
                        )
                    else:
                        forced_remember = torch.zeros_like(active)
                    store_at = ParseFrontier.at(stm)
                    atomic = store_at < 0
                    remembering = (active & (chose_by_chooser | forced_remember)
                                   & cognition.storable(s.native_roles)
                                   & (atomic | (ParseFrontier.closed(stm, root=store_at, **open_cues(control))
                                                & ~ParseFrontier.remembered(stm, root=store_at)))
                                   & (rem_count < rem_cap)
                                   & (rem_sent_count < self.model.memories_per_sentence))
                    clause = ParseFrontier.clause(stm, root=store_at)
                    if getattr(self.model.attention.control, '_typed_orders', False):
                        remembering &= atomic | admissible_clause(clause, stm[ParseFrontier.BLOCK_ENDS])
                    # With no syntax, the focused point itself is a one-node
                    # episode. Leave all structural operands empty.
                    clause['root'] = store_at.clamp_min(0)
                    clause['held'] = clause['held'] | (atomic[:, None] &
                        (torch.arange(clause['held'].size(1), device=active.device) == 0))
                    remember_failed = chose_by_chooser & ~remembering
                    root_vec, _ = cognition.unpack_point(cognition.points_at()[:, 0])
                    if frontier is None:
                        clause['nodes'] = ParseFrontier.write(clause['nodes'], clause['root'].clamp_min(0),
                                                          root_vec.to(clause['nodes']), remembering)
                    joined = remember_clause(
                        rem_cover, root_vec, s.held[:, :int(s.owner.nVectors), :],
                        symbol_decoder=s.codebook_w, gate=remembering,
                    )
                    rem_cover = joined['cover']
                    slot_mask = remembering[:, None] & (
                        torch.arange(rem_cap, device=remembering.device)[None] == rem_count[:, None]
                    )
                    def _keep(old, new):
                        mask = slot_mask.reshape(*slot_mask.shape, *([1] * (old.ndim - 2)))
                        return torch.where(mask, new[:, None].to(old.dtype), old)
                    if frontier is None:
                        nodes = _keep(rem_tree[0], clause['nodes'])
                    else:
                        refs, gains, roots = rem_tree[0]
                        nodes = (_keep(refs, clause['nodes']), _keep(gains, stm[ParseFrontier.INTENSION]),
                                 _keep(roots, root_vec))
                    rem_tree = [nodes] + [_keep(old, clause[name]) for old, name in zip(
                        rem_tree[1:], REM_TREE[1:-2])]
                    rem_held = _keep(rem_held, clause['held'])
                    rem_root = _keep(rem_root, clause['root'])
                    rem_ucs = _keep(rem_ucs, experience(poles, relief))
                    rem_valid = rem_valid | slot_mask
                    # ``rounds`` stands after this round's choice.
                    rem_round = torch.where(slot_mask, (rounds.turn - 1).reshape(-1)[:1], rem_round)
                    after = F.pad(slot_mask, (1, 0))
                    if local_costs:
                        prior_loss = rem_loss.gather(1, rem_count[:, None].clamp_max(rem_cap)).squeeze(1)
                        remember_option = (torch.where(remembering, chosen, -1),
                                           joined['loss'].detach() - prior_loss)
                    rem_loss = torch.where(after, joined['loss'].detach()[:, None].to(rem_loss), rem_loss)
                    if local_costs and critic:
                        rem_birth = _keep(rem_birth, scheduled[11][3].detach())
                    rem_count = rem_count + remembering.long()
                    rem_sent_count = rem_sent_count + remembering.long()
                    # STM keeps the clause: only the root's flag is set,
                    # so later clauses of the WFF can share its parts.
                    stm = ParseFrontier.mark_remembered(stm, remembering & ~atomic, root=store_at.clamp_min(0))
                    if parallel:
                        from OrderContract import rule_id
                        prev_root = rem_root.gather(1, (rem_count - 1).clamp_min(0)[:, None])[:, 0]
                        conjoin_gate = remembering & (rem_count >= 1)
                        conj_op = getattr(getattr(s.owner, 'operations', None), 'concept', lambda _n: -1)('conjunction')
                        stm, joined_root = ParseFrontier.conjoin(
                            stm, conjoin_gate, prev_root, clause['root'],
                            op_concept=conj_op, rule=rule_id('conjunction'), order=1)
                        rem_root = torch.where(slot_mask & conjoin_gate[:, None], joined_root[:, None], rem_root)
                    rem_carry = (rem_count, *rem_tree, rem_held, rem_root, rem_valid, rem_round, rem_loss, rem_ucs, rem_birth, rem_cover, rem_sent_count)
                    failures = failures + remember_failed.long()
                grammar = (*grammar[:2], (stm, lang, feedback), *grammar[3:])
            failed_ops = failed_ops + failures
            slots = (word_at, closed + closing.long(), failed_ops)
            command = GraphPump.Descent(self, inputs, committed_inputs, previous_stm, buffer,
                                        issuing, tree, enabled_tree, ascent[5], held=ascent[8] if len(ascent) > 8 else (),
                                        sensed=sensed, located=first, motor=motor_intent)
            if parallel:
                swapped = (rule >= 0) & state.chooser._pair_rewrite_rules[rule.clamp_min(0)]
                grammar = WffRound.refresh(grammar)
                generation = carry.compilation.cache.generation
                syntax = WffRound.snapshot(grammar[2][0] if frontier is None else frontier.dense(grammar[2][0]), ParseFrontier.scope(grammar[2][0]), generation,
                                           s.owner.interpret.mandatory, open_cues(self.model.attention.control))
                # Turnover also closes an exhausted lane, even when
                # its final legal edit wasn't a separate done command.
                terminal = rounds.closed
                if stream_carry is not None:
                    limit = limits[lanes, stream_carry[0]]
                    terminal = terminal | (stream_carry[-1] + 1 >= limit)
                accounted = ~(cur_live & ~state.accepted).any(-1)
                request = WffCompiler.Request(syntax, WffCompiler.Address(edits.understand, generation),
                                              active & terminal & accounted,
                                              torch.where(swapped, node, -1))
                command, effects = GraphPump.apply(command, request, carry.compilation,
                    pool_carry if bind_scorer is not None else None, bind_scorer, write_if=write_if)
                if effects.pool is not None:
                    pool_carry = effects.pool
            if getattr(s.attention_network, 'downward', None) is not None:
                net = s.attention_network
                # The receiving graph projects the chosen points once. The
                # same request also drives the next world-attention delay.
                projection = scheduled[-1]
                if compact and net.cortex is not None:
                    projection = net.downward.project_heads(*scheduled[-4], self._downward_basis)
                command = GraphPump.highlight(command, projection,
                                              net.encoding._geometry, issuing, mtm_tree=mtm_tree,
                                              heads=scheduled[-2] if net.cortex is not None else None)
            compiled = effects.state if parallel else None
            if projecting:
                import IntensionProjection
                edited = grammar[2][0] if frontier is None else frontier.dense(grammar[2][0])
                if not parallel:
                    composer = getattr(getattr(self.model, 'shared_encoding', None), 'wff_composer', None)
                    compiled = WffCompiler.serial(summit_grammar[2][0], edited, carry.compilation,
                                                  node, s.codebook_w, composer)
                view = WffCompiler.view(edited, compiled.cache)
                addressed = torch.where(effects.publish, ParseFrontier.at(view), edits.understand) if parallel else node
                query = IntensionProjection.request(inventory, view, addressed, carry.compilation.query,
                    tree == names.index('extend'), tree == names.index('imagine'))
                command = command._replace(query=query, active=command.active | query.second)
            if stm is not None:
                options = {} if frontier is None else dict(frontier=frontier)
                if keep_sentence or (compact and automatic):
                    options['completed_sentence'] = (recalled & (source_event > 0) & (source_event == archive[4]),
                                                     archive[5] if keep_sentence else None)
                command = GraphPump.concentrate(command, cognition, stm, node, pushing, leaf,
                                                refreshing, tau, recalled, retrieved, active, **options)
            if compact and s.basic_ops:
                from CompactSTM import LATTICE, descend_pair
                from OrderContract import rule_id
                op = torch.zeros_like(tree)
                children = None
                if stm is not None:
                    applied = ParseFrontier.gather(stm[ParseFrontier.RULE], node.clamp_min(0))
                    children = ParseFrontier.gather(stm[ParseFrontier.CHILDREN], node.clamp_min(0))
                    children = torch.where((node >= 0)[:, None], children, -1)
                for i, name in enumerate(LATTICE, 1):
                    if name in s.basic_ops:
                        if name in names:
                            chosen_set = tree == names.index(name)
                        elif stm is not None:
                            chosen_set = (node >= 0) & (applied == rule_id(name))
                        else:
                            continue
                        op = torch.where(chosen_set & active, i, op)
                command = command._replace(operands=descend_pair(self, cognition, op, children))
            result = self.model.reverse(command, field=None)
            inputs, buffer, expected, focus, latch = result[:5]
            buffer, motor_feedback, motor_trace = GraphPump.act(
                self, buffer, encoded, result[5] if motor_intent is not None else None, motor_geometry)
            if local_costs and viterbi_carry.motor_sum is not None:
                # Keep the pre-feedback graph witness for sentence-close
                # credit, including attempts which produced no motor stroke.
                from SparseGraph import K
                source = scheduled[-3]
                k = min(K, source.size(1))
                _, seats = source.abs().topk(k, 1)
                evidence = torch.cat((cortex.read.gather(source).flatten(1),
                                      seats.float(), source.gather(1, seats)), 1)
                viterbi_carry = viterbi_carry.accumulate_motor(episode, encoded, evidence, writing)
            if local_costs:
                # External UCS is an event, not a wage for prolonging the turn.
                affect = torch.where(step == 0, OnlineCredit.bodily_cost(poles), 0.) + .9 * recalled_cost + relief
                cost = affect + immediate + failures.float() * self.model.attention.control.illegal_operator_cost
                if order_cost is not None:
                    cost = cost + order_cost
                if mental is not None:
                    cost = cost + mental
                options = None
                if delegated:
                    missing = torch.full_like(chosen, -1)
                    memory_cost = ((remember_option[0], remember_option[1] + affect)
                                   if remember_option is not None else (missing, cost))
                    motor = (missing, cost)
                    if motor_trace is not None and viterbi_carry.motor_sum is None:
                        motor = (torch.where(motor_feedback[:, -1] > 0, scheduled[11][4], -1), motor_trace)
                    options = torch.stack((torch.stack(memory_cost, 1), torch.stack(motor, 1)), 1)
                if valued:
                    cost, options = torch.zeros_like(cost), None
                if not parallel:
                    viterbi_carry = viterbi_carry.record(cursor, features, chosen, cost, episode,
                                                        active & legal.any(1), scheduled[11][4],
                                                        receipt=scheduled[11][5], options=options)
            if parallel:
                if local_costs and critic:
                    viterbi_carry = WffRound.credit(self.model.attention.control, state.chooser,
                        viterbi_carry, cursor, features, chosen, cost, episode, active,
                        scheduled[11][4], immediate, pushing, edits, grammar, node, rule, write_if=write_if,
                        receipt=scheduled[11][5], options=options)
            if projecting:
                following, result = IntensionProjection.answer(
                    inventory, query, focus.transpose(0, 1), IntensionProjection.upper_profile(s.owner, query))
                if compiled.examination is not None:
                    image = compiled.examination.record(inventory, view, query,
                        tree == names.index('imagine'), result, expected)
                    compiled = compiled._replace(examination=image)
                compiled = compiled._replace(query=following)
                published = torch.where(query.projected[:, None, None], query.source, result)
                simulated = query.projected & (tree == names.index('imagine'))
                expected = torch.where(simulated[None, :, None], carry.expected, expected)
                focus = torch.where(simulated[None, :, None], carry.focus, focus)
                if latch is not None:
                    latch = torch.where(simulated[:, None, None], 0., latch)
                visible = (query.projected & ~simulated) | query.second
                current = torch.where(visible[:, None, None], published.to(inputs.current), inputs.current)
                inputs = inputs.with_cognitive(inputs.cognitive_state().with_symbols(current))
            if not self.model.training and len(scheduled) > 11 and scheduled[11] is not None and 'visualize' in enabled_tree:
                # Explicit replay inspects the committed entry with its
                # original sensory support, including out-of-window rows.
                inspect = (scheduled[11] >= 0) & (tree == names.index('visualize'))
                if free(inspect) and inspect.any():
                    ids, powers = self._visualize_entry(ParseFrontier.act(previous_stm, inspect))
                    ids, powers = select_readings(inspect, (ids, powers),
                                                  (buffer.percepts, buffer.activity))
                    buffer = buffer._replace(percepts=ids, activity=powers)
            region = torch.zeros_like(carry.region)
            if previous_stm is not None and ('visualize' in enabled_tree or 'imagine' in enabled_tree):
                root = ParseFrontier.root(previous_stm)
                intent = (tree == names.index('visualize')) | (tree == names.index('imagine'))
                span = ParseFrontier.gather(previous_stm[ParseFrontier.REGION], root.clamp_min(0))
                region = torch.where((intent & (root >= 0))[:, None], span, region)
            outgoing = GraphPump.Pump(expected, focus, motor_feedback, node=node, seed=seed.detach(), region=region,
                                     compilation=compiled,
                                     sensed=torch.where(active[None, :, None],
                                                        ascent[5].values.detach().amax(2).to(carry.sensed),
                                                        carry.sensed))
            if world_attention:
                request = carry.request
                if s.attention_network.downward is not None:
                    focus_request = projection.detach()
                    if focus_request.ndim == 4:
                        focus_request = focus_request.amax(1)
                    request = torch.where(issuing[:, None, None], focus_request, 0.)
                outgoing = outgoing._replace(request=request)
            # The chooser, look and act have consumed this round's live
            # encoding. Keep the objective/history and brush-stroke graphs,
            # but do not chain a new round through the entire concept bank.
            inputs = inputs.next_round()
            rounds = rounds._replace(seats=rounds.seats.detach())
            if viterbi_enabled:
                from ViterbiCredit import detach_carry
                rounds = rounds._replace(value=None)
                grammar = detach_carry(grammar)
                pool_carry = detach_carry(pool_carry)
                buffer = buffer._replace(
                    percepts=detach_carry(buffer.percepts),
                    activity=detach_carry(buffer.activity),
                    fragment=detach_carry(buffer.fragment),
                    state=detach_carry(buffer.state),
                    surface=detach_carry(buffer.surface),
                )
            if local_costs and critic and viterbi_carry.chain is not None:
                chain = viterbi_carry.chain.observe(
                    cursor, episode, active, rounds.closed, committed_inputs.current, grammar[2][0],
                    torch.where(inverse_flags[0, rule].bool(), node, -1), inverse_flags[1, rule])
                viterbi_carry = viterbi_carry._replace(chain=chain)
            canvas = buffer.painted
            closing_field = inputs.current if keep_sentence else None
            if tracing:
                point = inputs.state.points_at()[:, 0, :-1].detach().float()
                completed_by_action = rounds.closed
                key = point.abs().argmax(1)
                if canvas is not None:
                    key = key + point.size(1)*canvas[-1]
            nap_tree = grammar[2][0] if nap is not None else None
            rounds, inputs, grammar, slots, buffer, stream_carry, next_live = rollover(
                rounds, inputs, grammar, slots, buffer, stream_carry)
            if tracing or automatic or compact:
                segment = loop_state[-1][0] if stream_carry is not None else torch.zeros_like(tree)
                finish = (stream_carry[1] > loop_state[-1][1] if stream_carry is not None else
                          rounds.closed | (turn + 1 >= budget))
                if compact or automatic:
                    hard = None
                    if stream_carry is not None and stream_plan.document_end is not None:
                        hard = document_reset(stream_plan.document_end, stream_carry[0],
                                              stream_carry[0] != segment)
                    if compact:
                        forest = inputs.state.forest.finish(finish & active, hard)
                        inputs = inputs._replace(state=inputs.state._replace(forest=forest))
                    if automatic:
                        archive = advance_bank(archive, finish, hard, closing_field, active=active)
            if tracing:
                empty = torch.zeros_like(bodily)
                if not automatic and s.recall_bank is not None and stm is not None:
                    source_event = torch.where(recalled, recall_row + 1, -reading_ltm.long())
                if not automatic and stm is not None and need_remember:
                    reason = torch.where(remembering, torch.where(chose_by_chooser, 2, 3),
                                         -(chose_by_chooser | forced_remember).long())
                taken = torch.where(legal.any(1), chosen, -1) if local_costs else tree
                values = (active, segment, key, taken, finish, tree, pushing,
                          bodily, recalled_cost, relief, failures, empty + immediate if local_costs else empty,
                          order_cost if local_costs and order_cost is not None else empty,
                          mental if local_costs and mental is not None else empty, reason, source_event,
                          evicted, finish & ~completed_by_action, canvas[-1] if canvas is not None else empty,
                          stm[ParseFrontier.DEPTH] if stm is not None else empty,
                          cost if local_costs else empty, remembered)
                audit = (_write_receipt(turn, audit[0], torch.stack([v.float() for v in values], 1)),
                         _write_receipt(turn, audit[1], features.detach()) if local_costs else None)
            if nap is not None:
                if stream_carry is not None:
                    finished_nap = stream_carry[1] > loop_state[-1][1]
                    trust_nap = nap_trust.gather(1, loop_state[-1][0][:, None].clamp_max(nap_trust.size(1)-1))[:, 0]
                else:
                    finished_nap = active & rounds.closed
                    trust_nap = nap_trust[:, 0]
                nap.close(nap_tree, finished_nap, trust_nap, frontier)
            if stream_carry is not None:
                reset = stream_carry[0] != loop_state[-1][0]
                if rem_carry is not None:
                    rem_carry = (*rem_carry[:-1], torch.where(reset, 0, rem_carry[-1]))
                if stream_plan.document_end is not None and pool_carry is not None:
                    hard = document_reset(stream_plan.document_end, stream_carry[0], reset)
                    pool_carry = reset_document_links(pool_carry, hard)
                if carry.completed is not None:
                    finished = stream_carry[1] > loop_state[-1][1]
                    completed = GraphPump.seal(carry.completed, canvas, loop_state[-1][0], finished)
                    outgoing = outgoing._replace(completed=completed)
                outgoing = outgoing.reset(reset, None if programs else GraphPump.opening(self.model, s, inputs, next_live))
            pending = None
            if getattr(s.attention_network, 'cortex', None) is not None:
                # Graph intake has no buffered word. Report the unclaimed
                # peak through Order 0, never across an episode boundary.
                pending = active & (peak.row >= 0) & ~pushing
                if stream_carry is not None:
                    pending = pending & ~reset
            rounds = GraphPump.register(self, rounds, state, inputs, buffer, outgoing, active,
                              cur_live if next_live is None else next_live,
                              None if stream_carry is None else stream_carry[-1],
                              idea=command.idea, latch=latch, pending=pending, errors=errors)
            if rounds.seats is not None and (s.recall_bank is not None or automatic):
                recalled_poles = ucs(remembered if automatic else -recalled_cost)
                if stream_carry is not None:
                    recalled_poles = torch.where(reset[:, None], 0., recalled_poles)
                rounds = rounds._replace(seats=with_ucs(rounds.seats, recalled_poles))
            scheduled = (rounds, outgoing)
            return (scheduled, inputs, (state.accepted, state.descended, state.values), grammar, receipts,
                    prediction, slots, buffer, pool_carry, rem_carry, memory, archive, audit, viterbi_carry, stream_carry)

        if fixed_schedule:
            result = _carries_with_grad(pack(initial)) if capturing else pack(initial)
            page = getattr(self.model.environment.packet, 'mlx_scan', None) if not capturing else None
            # The ring owns turnover and drain. Only one engine repeats the tick.
            def advance(carry, first=None):
                step = unpack(carry)
                active = _pending_mask(step).any()
                return choose_each(active, body(step=step, pending=active, first=first), carry)

            if programs and page is None:
                import ContinuousBrick
                result = ContinuousBrick.run(advance, advance(result, located), budget - 1)
            elif page is not None and budget > 1:
                # First contact reserves local destinations and lazy table reads.
                from SigmaPiOperator import counted_scan
                result = advance(result, located)
                bucket = s.bank.image_plan is not None
                if bucket:
                    from ContinuousBrick import resize_history
                    result = pack(resize_history(unpack(result), 1 << (max(16, budget) - 1).bit_length()))
                result = counted_scan(page, sample_ops, advance, result,
                                      budget - 1, self.model._inverse_session, shared_tick=True,
                                      standalone=page is not getattr(
                                          self.model.environment.packet, "mlx_page", None))
                if bucket:
                    result = pack(resize_history(unpack(result), budget))
            elif capturing and getattr(self, '_hop_safe', True):
                result = torch.while_loop(condition, body, result)
            else:
                # The static fallback also serves eager accelerators. Hold
                # all carries still after the last row finishes.
                # A non-blocking Metal event lets the GPU start on earlier
                # rounds while the host encodes the remaining commands.
                # Never query or wait on it, or emit it into exported graphs.
                interval = 0
                if (not capturing and self.present.device.type == 'mps'
                        and self.model.no_backprop):
                    interval = int(os.getenv('BASICMODEL_MPS_SUBMIT_EVERY', '0'))
                for tick in range(budget):
                    if interval > 0 and (tick + 1) % interval == 0:
                        torch.mps.event.Event().record()
                    active = condition(*result)
                    private = parallel and not capturing and page is None and self.model.no_backprop
                    stepped = body(*result, write_if=active if private else None, pending=active,
                                   first=located if tick == 0 else None)
                    result = choose_each(active, stepped, result)
                    del stepped
            for op in sample_ops:
                op.sample_live = None
            loop_out = unpack(result)
        else:
            loop_out = initial
            # CPU eager has Python operators with different domains and
            # side effects. Schedule only nonempty CPU work queues. Do
            # not compact device tensors or specialize captured graphs.
            for tick in range(budget):
                scheduled, _, reading, *_ = loop_out
                if not (self.present & ~scheduled[0].closed).any():
                    break
                loop_out = _body_step(loop_out, has_stroke=s.has_act, first=located if tick == 0 else None)
        scheduled, self._look_inputs, reading, grammar, receipts, prediction, final_slots, buffer, final_pool_carry, final_rem_carry, final_memory, archive, audit, final_viterbi_carry, final_stream_carry = loop_out
        if automatic:
            ledger.bank = tuple(t.detach() for t in archive)
        if compact:
            ledger.forest = self._look_inputs.state.forest.detached()
            ledger.forest.check()
        if tracing:
            ledger.consume(audit, local_costs, control.TREE_OPERATORS,
                           net.critic.names if local_costs else ())
        if frontier is not None:
            grammar = with_tree(grammar, frontier.dense(grammar[2][0]))
            # A discarded brick still owes clause credit, but neither
            # commit path publishes its trees. Keep their provenance compact.
            if final_rem_carry is not None and not getattr(self.model, '_drop_brick_ltm', False):
                final_rem_carry = frontier.records(final_rem_carry, REM_TREE)
        if collecting:
            cache.requests = final_memory[-3:]
        if s.recall_bank is not None:
            from MemoryCache import settle_recall
            settle_recall(ltm, cache, held_names, resident, final_memory[:2], spent=final_memory[2])
        # Each pump took one tick of the clock.
        self.model.set_present(self.model.when_time + scheduled[0].turn.to(self.model.when_time), host=False)
        if local_costs:
            self._local_decisions = final_viterbi_carry
            final_viterbi_carry = None
        if final_viterbi_carry is not None:
            final_v_values, final_v_costs = final_viterbi_carry
            if scheduled[0].value is not None:
                last_turn = (scheduled[0].turn - 1).clamp(0, budget).reshape(1)
                final_v_values = _write_receipt(last_turn, final_v_values, scheduled[0].value)
            self._viterbi_values = final_v_values
            self._viterbi_step_costs = final_v_costs
        else:
            self._viterbi_values = None
            self._viterbi_step_costs = None
        if final_stream_carry is not None:
            _, final_completed, stopped, _, final_active_hist, final_seg_hist, *_ = final_stream_carry
            self.completed_sentences = final_completed.detach()
            if self._ucs_frames is not None and session is not None:
                session.packed_ucs = (*self._ucs_frames, self.completed_sentences)
            if self._packed_temporal is not None:
                self.articulation = self._packed_temporal.at((final_completed - 1).clamp_min(0))
            self._stream_active_hist = final_active_hist
            self._stream_seg_hist = final_seg_hist
            if not torch.compiler.is_compiling():
                from BreakPacket import current
                from functools import partial
                packet = current()
                if packet is None:
                    self.model._last_stream_completed = self.completed_sentences.tolist()
                else:
                    publish = partial(setattr, self.model, '_last_stream_completed')
                    packed = getattr(self.model, '_packed_replay', None)
                    report = getattr(self.model, '_report_stream_rounds', False)
                    if programs:
                        cutoff = stream_plan.refill_until
                        if stream_plan.latest_start is not None:
                            # Prove each deferred successor really was too
                            # late for its own cap, independently per lane.
                            at = final_completed.clamp_max(stream_plan.max_packed - 1)
                            cutoff = 1 + stream_plan.latest_start.gather(1, at[:, None]).flatten()
                        used = packed.end(stopped, final_completed, final_active_hist, final_seg_hist,
                                          cutoff, packet, publish, kernel=regions.get("pump_end"))
                    else:
                        packet.require(stopped, 'single pump exhausted its schedule before all lanes drained')
                        if report:
                            used = final_active_hist[:-1].sum(0)
                        if packed is None:
                            packet.report_counts(self.completed_sentences, publish)
                        else:
                            packed.propose(self.completed_sentences, packet, publish)
                    if report:
                        packet.report_counts(used, partial(setattr, self.model, '_last_stream_rounds'))
        else:
            self.completed_sentences = None
            self._stream_active_hist = None
            self._stream_seg_hist = None
        # The row is charged the loss of its whole WFF once: ``ℓ_K``, and
        # ``ℓ_0`` (the cover is zero) where nothing was remembered.
        self._remember_records = (None if final_rem_carry is None else (
            *final_rem_carry[:-4], (final_rem_carry[-3], final_rem_carry[-4]),
            final_rem_carry[-2], cover_loss(final_rem_carry[-2], s.held[:, :int(s.owner.nVectors), :])))
        self._final_pool_tail = _pool_tail_of(final_pool_carry)
        if not torch.compiler.is_compiling() and isinstance(final_pool_carry, tuple):
            mtm_bl = getattr(s.owner, 'bind_links', None)
            if mtm_bl is not None:
                if bind_scorer is None:
                    mtm_bl.sync_from_carry(final_pool_carry)
                else:
                    from LocalLearning import local
                    from IdentityCredit import publish_links
                    publish_links(mtm_bl, final_pool_carry, bind_scorer,
                                  None if bind_scorer is resolver else local(resolver))
        self._compose_rounds = scheduled[0]
        self._failed_ops = final_slots[2]
        archive = scheduled[1].completed
        canvas = archive if archive is not None else buffer.painted
        if motor_read is not None:
            from MotorCortex import visible
            canvas = visible(canvas)
            if self.model.training:
                from Places import observe_motor
                columns = canvas[1].size(-2)
                observe_motor(s.owner.basic_percepts, motor_read[-columns:, 0].long(), canvas[1])
        self._painted = GraphPump.collect(canvas) if archive is not None else canvas
        capture = getattr(self.model, '_pump_capture', None)
        if capture is not None:
            capture.strokes = self._painted
        self.surface = buffer.surface
        self._motor_output = self.model.attention.control.motor_output_enabled()
        walk.accepted, walk.descended, walk.values = reading
        walk.history = self._look_inputs.history.occurrences
        # A captured forward exports fixed-width columns. The activity flags
        # distinguish the executed turns; the recurrence itself stops at done.
        capturing = torch.compiler.is_compiling()
        pushed_all = self._look_inputs.history.decisions['pushed']
        if capturing or not free(pushed_all):
            walk.taken = budget
            self._round_count = budget + 1
            self._decision_count = self._field_count = walk.taken
            if not walk.taken:
                return
        else:
            walk.taken = int(walk.history.turn)
            self._round_count = walk.taken + 1
            self._decision_count = self._field_count = walk.taken
            if not walk.taken:
                return
        # The rounds have ended: the tree is computed (``interpret``, left
        # uncompiled in the loop, and each node over it).
        stm, lang, feedback = grammar[2]
        executor = getattr(self.model, 'root_executor', None)
        if stm is not None and executor is not None and not parallel:
            selected = (ParseFrontier.vine(stm) >= 0) & self.present[:, None]
            reply = executor(self._look_inputs.state, stm, selected=selected,
                ticks=self.model.root_ticks, concurrent=self.model.concurrent_roots)
            self._look_inputs = self._look_inputs.with_cognitive(reply.field)
            grammar = (*grammar[:2], (reply.tree, lang, feedback), *grammar[3:])
        if parallel:
            from Meaning import require_sentence_tensor
            require_sentence_tensor(~scheduled[1].compilation.packet_overflow, 'WFF joint binding exceeds wffAssignments',
                                    OverflowError, streams=True)
            self.wff = scheduled[1].compilation
            grammar = WffRound.finish(grammar)
        if opening_tree is not None:
            final_tree = ParseFrontier.restore_responses(opening_tree, grammar[2][0], self.present)
            grammar = (*grammar[:2], (final_tree, *grammar[2][1:]), *grammar[3:])
        self._placement = None
        if bind_scorer is not None and final_pool_carry is not None:
            tree, lang, feedback = grammar[2]
            lang = (*lang[:19], final_pool_carry[1], lang[20], final_pool_carry[2], *lang[22:])
            grammar = (*grammar[:2], (tree, lang, feedback), *grammar[3:])
        close_state(grammar)
        self._field_count = 0

    def _unread_text(self, action):
        """At the start of each round, has any live text reached STM yet?

        The final done has no decision row. Use the recorded receipt, not
        the action requested or the final accepted mask of the sentence.
        """
        live = getattr(getattr(self, '_walk_state', None), 'live', None)
        if live is None:
            return torch.zeros_like(action, dtype=torch.bool)
        text = live.any(-1, keepdim=True)
        pushed = self.decision_column('pushed')
        if pushed is None:
            return text.expand_as(action)
        prior = F.pad(pushed.long().cumsum(1), (1, 0))
        missing = action.shape[1] - prior.shape[1]
        if missing > 0:
            prior = torch.cat((prior, prior[:, -1:].expand(-1, missing)), 1)
        prior = prior[:, :action.shape[1]]
        segments = getattr(self, '_stream_seg_hist', None)
        if segments is not None and getattr(getattr(self, '_compose_rounds', None), 'stages', None) is not None:
            ids = segments[:action.shape[1]].T
            changed = F.pad(ids[:, 1:] != ids[:, :-1], (1, 0))
            prior = prior - torch.where(changed, prior, 0).cummax(1).values
        return text & (prior == 0)

    def silent_emission_loss(self):
        """Credit a first attempt on non-silent supervised answers.

        Blind text responses teach direct enqueue in singlePump. A push or a
        wordless cue allows emission credit. If a stroke failed to improve on
        silence, spread that credit among the other legal options instead.
        No target or correction enters inference.
        """
        if not self._motor_output or not self._round_count or self._painted is None:
            return None
        from Proprioception import operator_slots
        first_tree, _ = operator_slots(self.model, self.walk.chooser)
        act = first_tree + self.model.attention.control.TREE_OPERATORS.index('act')
        stages = self._compose_rounds.stages
        action = self.round_column('action')
        done = action.eq(1)
        live = done.long().cumsum(1) == done.long()
        painted = (stages.actions[:self._round_count, :, 2].eq(act)
                   & ~stages.failed[:self._round_count, :, 2]).transpose(0, 1)
        before = painted.long().cumsum(1) - painted.long()
        answers = [self.model.inputSpace.data.what(q) for q in self.model._sentence_answer_questions]
        values = [a.what if a.available else None for a in answers]
        non_silent = action.new_tensor(
            [v is not None and not (isinstance(v, str) and not v) for v in values], dtype=torch.bool)
        unseen = Attends._unread_text(self, action)
        painted_ready = painted & ~unseen
        before_ready = painted_ready.long().cumsum(1) - painted_ready.long()
        first_stroke = torch.where(unseen, before == 0, before_ready == 0)
        push_column = getattr(self.walk.chooser, '_push_menu_column', None)
        can_push = push_column is not None and push_column.numel() > 0
        push = getattr(self.walk.chooser, '_push_index', None)
        if push is None:
            push = (first_tree - 1) if can_push else 0
        heads = stages.logits[:self._round_count].transpose(0, 1)
        from SentenceCredit import reading_pressure
        pressure = reading_pressure(heads, unseen, None, live & (non_silent & self.present)[:, None],
                                    push, act)
        logits = heads[..., 2, :]
        eligible = live & logits[..., act].isfinite() & action.ge(0)
        eligible = eligible & (non_silent & self.present)[:, None] & first_stroke & ~unseen
        # NaN-safe log_softmax over finite legal actions only.
        legal = torch.isfinite(logits)
        has_legal = legal.any(-1, keepdim=True)
        max_l = torch.where(has_legal, logits.masked_fill(~legal, -1e30).amax(-1, keepdim=True), 0.)
        shifted = torch.where(legal, logits - max_l, 0.)
        log_z = torch.where(legal, shifted.exp(), 0.).sum(-1, keepdim=True).clamp_min(1e-30).log()
        logp_target = shifted[..., act] - log_z[..., 0]
        # A sampled stroke no better than silence supplies no positive
        # evidence for repeating that action.
        charge = getattr(self, '_answer_charge', None)
        if charge is not None:
            missed = painted.any(1) & (charge.detach() >= self.model.attention.control.not_trying_cost)
            eligible = eligible & ~missed[:, None]
        loss = -torch.where(eligible, logp_target, 0.).sum(1) / eligible.sum(1).clamp_min(1)
        return loss + pressure

    @torch.no_grad()
    def _answer_returns(self, construction, charge):
        """Compare the final answer to the untouched canvas.

        Use the same decoder and the same relative answer error. Only
        grading runs here, after the answer has been rendered: the error
        of all the strokes together, against the canvas before any of
        them. Once the last stroke is painted its eventual error no longer
        rewards later actions for earlier strokes.
        """
        from Output import single_output, with_field
        from Understanding import MotorCortex
        scale = self.model.attention.control.not_trying_cost
        field = getattr(construction, 'answer_field', None)
        delta = torch.zeros_like(self.round_column('action'), dtype=torch.float32)
        if not isinstance(field, MotorCortex):
            return delta
        from Proprioception import operator_slots
        first_tree, _ = operator_slots(self.model, self.walk.chooser)
        act = first_tree + self.model.attention.control.TREE_OPERATORS.index('act')
        action = self.round_column('action')
        failed = self.round_column('failed')
        stages = getattr(getattr(self, '_compose_rounds', None), 'stages', None)
        done = action.eq(1)
        first_done = done & (done.long().cumsum(1) == 1) & ~failed
        if stages is not None:
            painted = (stages.actions[:self._round_count, :, 2].eq(act)
                       & ~stages.failed[:self._round_count, :, 2]).transpose(0, 1)
        else:
            painted = action.eq(act) & ~failed
        before = painted.long().cumsum(1) - painted.long()
        total = self._painted[3][:, None]
        # Use the actual unpainted charge as the first baseline too.
        # In particular a noisy untouched canvas costs more than a
        # rendered silence. A unit baseline would punish every operator
        # on an untouched path for that same noise.
        questions = self.model._sentence_answer_questions
        answers = [self.model.inputSpace.data.what(q) for q in questions]
        values = [a.what if a.available else None for a in answers]
        available = charge.new_tensor([v is not None for v in values], dtype=torch.bool)
        spells = construction.byte_amounts is not None and any(isinstance(v, str) for v in values)
        slots = torch.arange(field.motor_activity.shape[-1], device=charge.device)
        # Illegal no-ops pay their round cost. They cannot earn the
        # improvement from later operators that actually ran.
        if stages is None:
            sampled = (self.round_column('proposal') > 0) & ~failed
        else:
            sampled = ((stages.proposal[:self._round_count, :, 2] > 0)
                       & ~stages.failed[:self._round_count, :, 2]).transpose(0, 1)
        # Until a push publishes the reading, a stroke can replace
        # untouched noise without using a single input word.
        unobserved = Attends._unread_text(self, action)
        # The answer is one thing, said by all the sentence's strokes
        # together, and its error is found once, at the sentence's end
        # (Alec, 2026-12-22). Every round up to the last stroke answers for
        # that one error, against the canvas no stroke had touched: no
        # stroke is graded apart from the rest.
        used = (before < total) & available[:, None] & sampled
        if bool(used.any()):
            prefix = field.scaled_at_locations((slots < 0)[None])
            # Numeric scoring reads the attached field directly.
            rendered = single_output(self.model, construction.derivation, prefix) if spells else construction
            error = self.model._output_target_cost(with_field(self.model, rendered, prefix), values)
            base = (scale * error)[:, None]
            if spells:
                base = torch.where(painted & ~unobserved, base, base.clamp_max(float(scale)))
                used = used & ~(painted & unobserved)
            delta = torch.where(used, charge.float()[:, None] - base, delta)
        if stages is not None:
            motor_logits = stages.logits[:self._round_count, :, 2].transpose(0, 1)
            motor_actions = stages.actions[:self._round_count, :, 2].transpose(0, 1)
            motor_eligible = motor_logits.isfinite().sum(-1) > 1
            live_r = action.ge(0) & (done.long().cumsum(1) == done.long())
            voluntary_done = first_done & motor_eligible
            last_eligible = (motor_eligible & live_r) & (
                (motor_eligible & live_r).long().flip(1).cumsum(1).flip(1) == 1)
            idle_col = motor_logits.shape[-1] - 1
            silent_idle = (~unobserved) & motor_eligible & live_r & motor_actions.eq(idle_col)
            silent_done = ((total == 0)
                           & (voluntary_done | silent_idle | (~voluntary_done.any(1, keepdim=True) & last_eligible))
                           & available[:, None] & sampled)
        else:
            silent_done = (total == 0) & first_done & available[:, None] & sampled
        delta = torch.where(silent_done, charge.float()[:, None], delta)
        return delta

    def clause_credit(self, round_cost, *, normalize_answer=False):
        """Credit by the sentence remembered. A row remembers one sentence,
        and the rounds that led to it are compared with the empty WFF:

            ``ΔC = (ℓ_1 − ℓ_0) + round_cost × the rounds up to the remember``

        A row that remembered nothing has no such pair: its rounds are given
        its loss ``ℓ_0`` less the mean loss of the rows of the batch, with
        the cost of its rounds, so that an early ``done`` is not without a
        gradient (Alec, 2026-12-11).

        Returns the difference ``[B, R]`` and the rounds it applies to
        ``[B, R]``: those where more than one operator could be taken, up to
        the row's ``remember``, or all of them where it remembered nothing.
        A supplied motor answer also credits executed decisions leading
        to that output, including decisions after a remember. Error is
        measured against the already painted prefix, independent of the
        sampled action even for a single stream. With ``normalize_answer``,
        answer units are restored on ``delta`` alone without shrinking
        ``round_cost`` or ``illegal_operator_cost``.
        A menu without remember still pays for its rounds. With no answer
        either, compare the cost to the other active streams."""
        answer_construction = self.__dict__.get('_answer_construction')
        credit = (self._clause_returns(round_cost, normalize_answer=True) if normalize_answer
                  else self._clause_returns(round_cost))
        stages = getattr(getattr(self, '_compose_rounds', None), 'stages', None)
        if getattr(self, '_viterbi_values', None) is not None and credit is not None:
            from ViterbiCredit import bellman_trace_backup
            difference, eligible = credit
            action = self.round_column('action')
            done = action.eq(1)
            seg_hist = getattr(self, '_stream_seg_hist', None)
            if getattr(self, '_stream_active_hist', None) is not None:
                taken = self.present[:, None] & action.ge(0) & self._stream_active_hist[:self._round_count].transpose(0, 1)
                seg_id = seg_hist[:self._round_count].transpose(0, 1)
                n_seg = self._walk_state.stream_plan.starts.shape[1]
            else:
                taken = self.present[:, None] & action.ge(0) & (done.long().cumsum(1) == done.long())
                seg_id = None
                n_seg = 1
            step_cost = self._viterbi_step_costs[:self._round_count].transpose(0, 1) + float(round_cost)
            learned_legality = getattr(self.model.attention.control, 'learned_legality', False)
            if learned_legality and stages is None:
                failed = self.round_column('failed') & (self.round_column('proposal') > 0)
                step_cost = step_cost + failed.to(step_cost) * self.model.attention.control.illegal_operator_cost
            values = self._viterbi_values[:self._round_count].transpose(0, 1)
            # ``credit[0]`` holds the terminal outcome difference (if any) without re-counting linear step costs.
            records = getattr(self, '_remember_records', None)
            answer = getattr(self, '_answer_charge', None) if self._motor_output else None
            ans_delta = None
            if answer is not None:
                ans_delta = self._answer_returns(answer_construction, answer.detach())
                if normalize_answer:
                    ans_delta = ans_delta * (2.0 / float(self.model.attention.control.not_trying_cost))
            if records is not None:
                valid, loss, charge = records[REM_VALID][:, 0], records[REM_LOSS], records[-1]
                remembered = loss[:, 1] - loss[:, 0]
                term = torch.where(valid, remembered, 0.)
            else:
                term = step_cost.new_zeros((len(self.present),))
            advantages, _, critic_loss = bellman_trace_backup(
                step_cost, term, taken, values=values, td_lambda=1.0, segment_ids=seg_id, num_segments=n_seg)
            advantages = self._soft_open_scale(action, advantages)
            self._viterbi_critic_loss = critic_loss
            if stages is not None:
                motor_adv = (advantages if ans_delta is None
                             else advantages + torch.where(taken, ans_delta.to(advantages), 0.0))
                delta = torch.stack((advantages, advantages, motor_adv), -1)
                if learned_legality:
                    failures = stages.failed[:self._round_count].transpose(0, 1)
                    delta = torch.where(failures, delta + self.model.attention.control.illegal_operator_cost, delta)
                mask = eligible[..., None] & (stages.logits[:self._round_count].transpose(0, 1).isfinite().sum(-1) > 1)
                return delta.flatten(1), mask.flatten(1)
            if ans_delta is not None:
                advantages = advantages + torch.where(taken, ans_delta.to(advantages), 0.0)
            return advantages, eligible
        self._viterbi_critic_loss = None
        if stages is not None and credit is not None:
            difference, eligible = credit
            difference = self._soft_open_scale(self.round_column('action'), difference)
            answer = getattr(self, '_stage_answer', None)
            if answer is None:
                answer = torch.zeros_like(difference)
            concept = difference - answer
            cost = float(round_cost) * (self._stage_remaining - 1).clamp_min(0)
            delta = torch.stack((concept, concept, answer + cost), -1)
            failures = stages.failed[:self._round_count].transpose(0, 1)
            penalty = self.model.attention.control.illegal_operator_cost
            delta = torch.where(failures, cost[..., None] + penalty, delta)
            mask = eligible[..., None] & (stages.logits[:self._round_count].transpose(0, 1).isfinite().sum(-1) > 1)
            return delta.flatten(1), mask.flatten(1)
        if credit is None or not getattr(self.model.attention.control, 'learned_legality', False):
            return credit
        # SentencePath charges the integer failure count. Route each charge
        # to its own sampled decision, including failed no-ops. Supplied
        # choices have no policy gradient.
        difference, eligible = credit
        difference = self._soft_open_scale(self.round_column('action'), difference)
        failed = self.round_column('failed') & (self.round_column('proposal') > 0)
        return difference + failed.to(difference) * self.model.attention.control.illegal_operator_cost, eligible

    def _soft_open_scale(self, action, values):
        """Scale negative cost-advantages (rewards) for staged operators by ``soft_open_alpha``."""
        control = getattr(getattr(self.model, 'attention', None), 'control', None)
        alpha = float(getattr(control, 'soft_open_alpha', 0.0))
        if not (0.0 < alpha < 1.0):
            return values
        from Proprioception import operator_slots
        first_tree, _ = operator_slots(self.model, self.walk.chooser)
        runs = control.tree_runs().to(action.device)
        n_tree = runs.shape[0]
        if n_tree == 0:
            return values
        tree_idx = action - first_tree
        is_staged = (tree_idx >= 0) & (tree_idx < n_tree) & ~runs[tree_idx.clamp(0, n_tree - 1)]
        return torch.where(is_staged & (values < 0), values * alpha, values)

    def _clause_returns(self, round_cost, *, normalize_answer=False):
        construction = self.__dict__.pop('_answer_construction', None)
        records = getattr(self, '_remember_records', None)
        if self._compose_rounds is None or not self._round_count:
            return None
        answer = getattr(self, '_answer_charge', None) if self._motor_output else None
        action = self.round_column('action')
        # A closed row emits forced done padding until its peers finish.
        # Count its first done once, independent of the longest stream.
        done = action.eq(1)
        if getattr(self, '_stream_active_hist', None) is not None:
            from StreamBrick import segment_remaining
            taken = self.present[:, None] & action.ge(0) & self._stream_active_hist[:self._round_count].transpose(0, 1)
            seg_id = self._stream_seg_hist[:self._round_count].transpose(0, 1)
            remaining = segment_remaining(taken, seg_id, self._walk_state.stream_plan.starts.shape[1])
        else:
            taken = self.present[:, None] & action.ge(0) & (done.long().cumsum(1) == done.long())
            remaining = taken.long().flip(1).cumsum(1).flip(1)
        eligible = taken & self.round_column('eligible')
        if getattr(self._compose_rounds, 'stages', None) is not None:
            self._stage_remaining = remaining
            self._stage_answer = None
        if records is None and answer is None:
            if not round_cost:
                return None
            # Each choice can change only the rounds still to come.
            # Exclude its own stream from the baseline so the baseline
            # cannot depend on the action drawn. A lone row uses zero.
            peers = (taken.sum(0) - taken.long()).clamp_min(1)
            baseline = (remaining.sum(0) - remaining) / peers
            return float(round_cost) * (remaining - baseline), eligible
        if answer is not None:
            delta = self._answer_returns(construction, answer.detach())
            if normalize_answer:
                delta = delta * (2.0 / float(self.model.attention.control.not_trying_cost))
            if getattr(self._compose_rounds, 'stages', None) is not None:
                self._stage_answer = delta
            if records is None:
                return delta + float(round_cost) * remaining, eligible
        valid, at, loss, charge = records[REM_VALID][:, 0], records[REM_ROUND][:, 0], records[REM_LOSS], records[-1]
        turn = torch.arange(self._round_count, device=at.device)[None]                   # [1, R]
        remembered = (loss[:, 1] - loss[:, 0]) + float(round_cost) * (at + 1).to(loss)
        # A missing write incurs only ordinary round costs.
        empty = float(round_cost) * taken.sum(-1).to(loss)
        difference = torch.where(valid, remembered, empty)[:, None].expand(-1, self._round_count)
        inside = torch.where(valid[:, None], taken & (turn <= at[:, None]), taken)
        if answer is not None:
            return torch.where(inside, difference.detach(), 0.) + delta, eligible
        return difference.detach(), inside & eligible

    def round_column(self, name):
        """The chosen rounds as [stream, round, ...], in the layout used for credit."""
        return getattr(self._compose_rounds.history, name)[:self._round_count].transpose(0, 1)

    @property
    def rounds(self):
        """The recorded operators in path order, including the closing choice."""
        return tuple(self._compose_rounds.history.choice(i) for i in range(self._round_count))

    def operators(self):
        """What the cost of the path reads of its compose loop
        (``SentencePath.operator_count``, ``SentencePath.not_trying``): the
        rounds each row took before its ``done`` ``[B]``, whatever each took
        (a look, one that found nothing among them, a ``enqueue``, or a rule, one that
        applied nothing among them: a chooser that can take an operator
        that fails must see its charge; Alec, 2026-12-05);
        the ``done`` that ended each row ``[B]``, one in every row of the
        sentence, chosen or forced at its last action (a row that pays for
        ``done`` only where it chose it would find it cheaper not to; Alec,
        2026-12-04); the probability the first round that offered a choice
        put on ``done`` ``[B]`` (the round a whole rises in offers only idle
        and is no operator the row took; 1faa01bbf2), with
        its gradient on the compose chooser's scores; zero where ``done``
        was not chosen against another operator there; and the length of
        the row's one output: the readings ``act`` painted, of all the
        columns it can paint. A row that never acted has a length of zero,
        whatever its tree holds. None where the loop took no round."""
        if self._compose_rounds is None:
            return None
        history = self._compose_rounds.history
        rising = (history.action == history.logits.size(-1)) & ~history.eligible
        rounds = ((history.action >= 0) & (history.action != 1) & ~rising).sum(0)
        opened = (~rising).long().argmax(0)[None]
        dones = (self.completed_sentences.clamp_min(0) if self.completed_sentences is not None
                 else ((history.action == 1).any(0) & self.present).long())
        stages = getattr(self._compose_rounds, 'stages', None)
        logits = history.logits if stages is None else stages.logits[:, :, 2]
        first = logits.gather(0, opened[..., None].expand(-1, -1, logits.size(-1)))[0].softmax(-1)[:, 1]
        eligible = history.eligible.gather(0, opened)[0]
        answer = (None if self._painted is None else
                  (self._painted[3], int(self._painted[0].shape[1])))
        return LoopOperators(rounds, dones, torch.where(eligible, first, 0.),
                             failed=getattr(self, '_failed_ops', None), answer=answer)

    def begin(self, stack=None):
        """Open the path's looks: the opening's wide look, its forecasts and
        growth, and the state each look reads and carries to the next, kept
        at ``self._walk_state`` (None where the sentence has no bank, and
        there is nothing to look at)."""
        model, state = self.model, self.walk
        self._walk_state = None
        self.surface = None
        self._compose_rounds, self._look_inputs, self._round_count, self._failed_ops = None, None, 0, None
        self.completed_sentences = None
        self._stream_active_hist = None
        self._stream_seg_hist = None
        owner = model._concept_owner()
        opened = model._sentence_open_fields[self.sid]
        bank = model.perceptualSpace.set_sentence_bank(model.perceptualSpace.sentence_bank(self.sid))
        concepts = model._attention_word_concepts[:, :state.known.shape[1]]
        if bank is not None and bank.image_offset is not None:
            # The same reading index names a pixel, thing or word. Do not
            # offer the image-wide bracket as another observed object.
            start = bank.image_offset[1]
            extra = bank.where.size(1) - state.known.size(1)
            counts = torch.zeros_like(bank.where[..., 0], dtype=torch.int32)
            counts.scatter_add_(1, bank.token.clamp_min(0), (bank.token >= 0).int())
            valid = counts > 0
            valid[:, :start] = False
            state.spans = torch.where(valid[..., None], bank.where, F.pad(state.spans, (0, 0, 0, extra)))
            state.keys = F.pad(state.keys, (0, 0, 0, extra))
            state.values = F.pad(state.values, (0, 0, 0, extra))
            state.native_poles = F.pad(state.native_poles, (0, 0, 0, extra))
            for name in ('known', 'delimiters', 'accepted', 'descended'):
                setattr(state, name, F.pad(getattr(state, name), (0, extra)))
            concepts = F.pad(concepts, (0, bank.where.size(1)-concepts.size(1)), value=-1)
        B, W = state.known.shape
        live = (state.spans[..., 1] > state.spans[..., 0]) & self.present[:, None]
        from LookForecast import LookForecast
        # The forecasts start at this sentence's wide-open observation.
        if opened is not None:
            self.open_forecast = LookForecast(owner, opened, state.spans)
        forecasts = self.open_forecast
        if (bank is not None
                and bank.values is None and bank.image_offset is None):
            owner.basic_percepts.prepare_locations(bank)
            bank = owner.basic_percepts.sensory_cache(bank)
        own = bank.activity.clone() if bank is not None else None
        clock = model.conceptualSpace.stm.model_state
        observation = model.conceptualSpace.stm.proprioception
        observation.begin_looks(self.present, state.history, like=clock.when_code)
        clock.look_costs = None
        clock.opening_concept_cost = (
            forecasts.opening_omission_cost(live) if (model.training and forecasts is not None) else None)
        field, rows = opened, self.present
        extent = live
        surprise = forecasts.latest if forecasts is not None else None
        self.opening_growth = None
        self._opening = dict(field=field, extent=extent, active=rows, surprise=surprise)
        self._field_count = self._decision_count = 0
        if bank is None:
            return
        from LookNetwork import prepare_place_axes
        if not torch.compiler.is_compiling():
            from ConceptGeometry import prepare_geometry
            prepare_geometry(model, owner)
        net = getattr(getattr(model, 'attention', None), 'network', None)
        if getattr(net, 'downward', None) is not None:
            self._downward_basis = net._directions(state.keys)
        prepare_place_axes(bank)
        from Attention import ComposeRounds
        # A round of the one loop chooses among look, done, each fragment,
        # where the loop applies them the compose rules, push, and the
        # tree's operators.
        from Proprioception import operator_slots
        first_tree, operators = operator_slots(model, state.chooser)
        self._blink_column = (first_tree + model.attention.control.TREE_OPERATORS.index('blink')
                              if getattr(model, 'sensory_field_enabled', False) else None)
        self._compose_rounds = ComposeRounds.empty(
            state.keys, state.history.actions.shape[1], operators,
            pipeline=(getattr(getattr(getattr(model, 'attention', None), 'network', None), 'idle_head', None) is not None
                      or getattr(getattr(getattr(model, 'attention', None), 'network', None), 'sigma_pi_critic', False)))
        if getattr(net, 'cortex', None) is not None:
            self._compose_rounds = self._compose_rounds._replace(
                seats=F.pad(self._compose_rounds.seats, (0, 4)))
        # A record that nothing reads (§19.125): each reading's .where
        # wires and code on the .what columns, at its bracket in the bank.
        from Places import readings
        found_where, _, found_code = readings(bank)
        self.observed_readings = found_where.detach(), found_code.detach()
        found_where, found_code = self.observed_readings
        V = int(owner.nVectors)
        compiling = torch.compiler.is_compiling()
        regions = None if compiling else getattr(model, '_compiled_sentence_regions', None)
        compiled_narrow = regions and getattr(model, '_compiled_narrow', True)
        lang = getattr(getattr(model, 'attention', None), 'control', None)
        has_field_ops = True if compiling else (
            lang is not None and hasattr(lang, 'enabled_tree_operators')
            and any(name in lang.FIELD_OPERATORS for name in lang.enabled_tree_operators())
        )
        has_remember = (
            lang is not None and hasattr(lang, 'enabled_tree_operators')
            and 'store' in lang.enabled_tree_operators()
        )
        enabled_ops = () if lang is None or not hasattr(lang, 'enabled_tree_operators') else lang.enabled_tree_operators()
        self._noun_concept_mask = (
            owner.is_noun_concept_mask().detach().to(device=own.device)
            if not compiling and 'noun' in enabled_ops else None
        )
        self._verb_concept_mask = (
            owner.is_verb_concept_mask().detach().to(device=own.device)
            if not compiling and 'verb' in enabled_ops else None
        )
        has_act = (
            lang is not None and (
                getattr(lang, 'motor_output_enabled', lambda: False)()
                or (hasattr(lang, 'enabled_tree_operators') and 'act' in lang.enabled_tree_operators())
            )
        )
        from SentenceField import inventory
        def located(field, index=None):
            return at_rows(inventory(owner, field), field, V, B, index, detach=not (has_field_ops or has_act))
        held = located(opened) if opened is not None else own.new_zeros((B, V, 2))
        ladders = prepare_ladders(owner, held)
        held = through_ladders(held, ladders)
        memory = torch.zeros_like(held)
        primed = self._opening_primed(model, owner, B, held) if owner.percept_delay else None
        if primed is not None:
            # The opening is look zero: the first look reads its trace.
            memory = primed[1]
        self.look_credit = None
        reg = getattr(bank, 'registry', None)
        ranges = getattr(reg, '_ranges', None)
        if reg is not None and ranges is not None and 'motor' in ranges:
            t0, t1 = ranges['motor']
            motor_text_grid = reg.band(torch.arange(t0, t1, device=reg.grid.device)).detach().to(device=own.device)
        else:
            motor_text_grid = None
        cb = getattr(owner, 'similarity_codebook', None)
        codebook_w = (cb.W[:int(owner.nVectors)].detach()
                      if cb is not None and getattr(cb, 'W', None) is not None else None)
        # Later lookup_rows calls can republish derived rows before the
        # motor pullback. A detached view still shares the version counter.
        # Staged readers also need a stable enqueue/remember decoder in
        # inference, and a captured loop refuses two inputs of one storage.
        # Take one snapshot at the opening, never per stage.
        if codebook_w is not None:
            codebook_w = codebook_w.clone()
        mtm_store = getattr(owner, 'mtm', None)
        bind_links = getattr(owner, 'bind_links', None) or getattr(mtm_store, 'bind_links', None)
        bind_slots = int(bind_links.bind_slots) if bind_links is not None else 0
        from types import SimpleNamespace
        # A supplied word sequence is exhausted when its last word is
        # accepted. Otherwise replay=-1 would sample an extra delimiter.
        if self.supplied is not None and not getattr(self.supplied, 'names_delimiters', False):
            live = live & ~state.delimiters
        from Articulation import opening
        self.articulation = (opening(model, concepts, live) if has_act and getattr(model, "answers_text", False)
                             and model.outputSpace.motor_network is not None else None)
        if self.articulation is not None:
            self.articulation = self.articulation._replace(regions=state.spans)
        word_slots = torch.arange(W, device=own.device)[None]
        self._packed_temporal = None
        self._ucs_frames = None
        self._world_delay = None
        raw_stream_plan = getattr(model, '_active_stream_plan', None)
        if (has_act and model.answers_text
                and model.outputSpace.motor_network is not None and raw_stream_plan is None
                and bank.image_offset is None):
            from Articulation import temporal
            self.articulation = temporal(model, live, self.articulation)
        if raw_stream_plan is not None:
            from StreamBrick import (
                stream_active_live, stream_active_own, build_stream_window,
                slice_stream_bank, _scatter_dim, unpad_conceptual_field, unpad_percept_field,
            )
            stream_plan = raw_stream_plan.to(own.device)
            occ_word_scope = reading_scope(bank, W)
            init_sent = torch.zeros(B, dtype=torch.long, device=own.device)
            init_live = stream_active_live(live, word_slots, stream_plan, init_sent)
            cur_own = stream_active_own(own, occ_word_scope, init_live)
            stream_window = build_stream_window(bank, live, occ_word_scope, stream_plan)
            if (has_act and model.answers_text and owner.percept_delay
                    and model.inputSpace.data.has_supervised_outputs and bank.image_offset is None):
                from Articulation import packed_temporal
                self._packed_temporal = packed_temporal(model, bank, live, own,
                    occ_word_scope, stream_plan, self.articulation)
                if self._packed_temporal is not None:
                    self.articulation = self._packed_temporal.at(init_sent)
            if ((getattr(model, 'dual_clock', False) or
                 (model._sentence_training and getattr(model, '_turn_valence', None) is not None
                  and owner.proprioceptive_rows)) and owner.percept_delay
                    and owner._percept_delay_previous is not None):
                if self._packed_temporal is not None:
                    self._ucs_frames = self._packed_temporal.frames, self._packed_temporal.priors
                else:
                    from Articulation import packed_percepts
                    _, frames, priors = packed_percepts(owner, bank, live, own, occ_word_scope, stream_plan)
                    self._ucs_frames = frames, priors
        else:
            stream_plan = None
            occ_word_scope = None
            cur_own = own
            stream_window = None
        if getattr(model, 'dual_clock', False):
            from Articulation import WorldDelay
            if not owner.percept_delay or owner._percept_delay_previous is None:
                raise ValueError('dualClock requires perceptDelay')
            prior = (self._ucs_frames[1] if self._ucs_frames is not None else
                     owner._percept_delay_previous.transpose(0, 1)[:, None])
            self._world_delay = WorldDelay.freeze(prior)
        self._walk_state = SimpleNamespace(
            owner=owner, bank=bank, concepts=concepts, W=W, live=live, supplied_order=self._supplied_order(state),
            full_live=live if stream_plan is not None else None,
            base_own=own if stream_plan is not None else None,
            stream_plan=stream_plan,
            occ_word_scope=occ_word_scope,
            stream_window=stream_window,
            forecasts=None, observation=observation,
            found_where=found_where, found_code=found_code,
            read=None,
            attention_network=getattr(getattr(model, 'attention', None), 'network', None),
            motor_network=model.outputSpace.motor_network,
            motor_text_grid=motor_text_grid,
            held=held, ladders=ladders,
            has_remember=has_remember,
            has_act=has_act,
            codebook_w=codebook_w,
            bind_slots=bind_slots,
            stream=torch.arange(B, device=own.device),
            word_slots=word_slots,
            compiling=compiling, regions=regions, has_field_ops=has_field_ops,
            narrow_fn=regions['narrow'] if compiled_narrow else narrow,
            look_fn=regions.get('look_and_spread') if regions else None,
            fragments=False)
        # Look zero is the open look: ``everything()`` on the percepts, and
        # the concepts its reading returns (:meth:`_seen`). It takes no
        # unit and no request, consults no chooser and takes no round; what
        # it returned is the loop's first buffer.
        from CognitiveState import CognitiveState
        # Opening and later fixations use the same inventory. A stream
        # window changes occurrences, never the reachable definitions.
        self._native_field_caps = (
            owner._bucketed_look_field_caps(bank.rows)
            if compiled_narrow
            else owner._look_field_caps(bank.rows))
        reuse_open = (opened is not None
                      and getattr(owner, '_percept_field', None) is not None)
        if reuse_open:
            # FamiliarTier has already ascended and published these rows.
            # Only the first active segment can contribute to the receipt.
            looked = cur_own
            raw = owner._percept_field
            if stream_window is not None:
                raw = owner.basic_percepts.read_bank(bank, cur_own)
            binding = owner._field_caps(), owner._cs_field_rows, owner._cs_field_concept_ids
            open_reading = (opened, raw, binding, owner._cs_last_a0,
                            owner._cs_level_act_tensor, owner._cs_level_rows)
            wide = CognitiveState.from_open(held).with_percepts(cur_own).everything()
            _, looked, lit, open_reading = mapped_look(
                model, bank, None, cur_own, lit=wide.lit_percepts(), opening=True, observed=open_reading)
        elif stream_window is not None:
            win_bank0, win_own0, w_idx0, w_valid0, o_idx0, o_valid0 = slice_stream_bank(
                stream_window, bank, init_sent, cur_own)
            wide = CognitiveState.from_open(held).with_percepts(win_own0).everything()
            _, win_looked, lit, win_open = mapped_look(
                model, win_bank0, None, win_own0, lit=wide.lit_percepts(), opening=True, field_caps=self._native_field_caps)
            looked = _scatter_dim(win_looked, o_idx0, o_valid0, stream_window.O_full, dim=1, fill_value=0.)
            open_reading = (
                unpad_conceptual_field(win_open[0], bank, owner, w_idx0, w_valid0, stream_window.W_full),
                unpad_percept_field(win_open[1], bank, w_idx0, w_valid0, o_idx0, o_valid0,
                                    stream_window.W_full, stream_window.O_full),
                win_open[2],
                _scatter_dim(win_open[3], w_idx0, w_valid0, stream_window.W_full, dim=2, fill_value=0.),
                win_open[4],
                win_open[5],
            )
        else:
            wide = CognitiveState.from_open(held).with_percepts(cur_own).everything()
            _, looked, lit, open_reading = mapped_look(model, bank, None, cur_own, lit=wide.lit_percepts(), opening=True, field_caps=self._native_field_caps)
        if not reuse_open:
            owner._open_read()
            publish_look(owner, open_reading)
        percepts, kept, where = self._seen(bank, lit, looked, bank.span.new_full((len(bank.span), 2), -1))
        self.open_look = (percepts, kept, where, open_reading)
        if getattr(model, 'sensory_field_enabled', False):
            surface = Surface.open(bank.where, bank.when, model.occurrence_capacity,
                                   owner.basic_percepts.capacity)
            examined = extent_of(bank, looked, bank.where.shape[1]) & self.present[:, None]
            self.surface = surface.observe(bank.row_ids, open_reading[1].values.detach(),
                                           examined, torch.full_like(self.present, -1, dtype=torch.long))
        points = None
        if self.articulation is not None or has_act:
            from MotorCortex import vocabulary
            points = vocabulary(owner, own)
        if self.articulation is not None:
            from Articulation import Temporal
            response = getattr(model.outputSpace.motor_network, 'response', None)
            self.articulation = (self.articulation.bind(points, response)
                                 if isinstance(self.articulation, Temporal) else self.articulation.bind(points))
            if self._packed_temporal is not None:
                self._packed_temporal = self._packed_temporal.bind(points, response)
        if has_act:
            from Salience import basis
            s = self._walk_state
            native = {}
            s.motor_basis, norms, orders = basis(owner, codebook_w, points, native_rows=native)
            s.motor_chart = torch.stack((norms, orders.to(norms)), 1)
            s.motor_native = native
            heads = getattr(s.attention_network, 'downward', None)
            if getattr(heads, 'exploring', False):
                s.exploration_vocabulary = points
        if (bank.image_offset is not None and stream_plan is not None and stream_window is None
                and not torch.is_grad_enabled() and model.no_backprop
                and getattr(model.environment.packet, 'mlx_scan', None) is not None):
            from ImagePercepts import prepare_scan
            prepared = prepare_scan(owner.basic_percepts, bank)
            if prepared is not bank:
                extra = prepared.token.size(1) - bank.token.size(1)
                cur_own = F.pad(cur_own, (0, extra))
                self._walk_state.base_own = prepared.activity
                self._walk_state.occ_word_scope = F.pad(occ_word_scope, (0, extra))
                self._walk_state.bank = prepared
        opened_contrast = primed[0] if primed is not None else held
        self._look_inputs = LookInputs.of(cur_own, memory, None if primed is None else primed[0], held, where,
                                          None if forecasts is None else forecasts.observations, self.opening_before,
                                          observation.look_history, opened=opened_contrast)
        # The open look's percepts stand lit until the first look.
        self._look_inputs = self._look_inputs._replace(state=self._look_inputs.state.everything())
        init_tail = (bind_links.tail_activations(B, device=own.device, dtype=own.dtype)
                     if bind_links is not None and bind_slots > 0 else None)
        observation.set_cognitive_state(self._look_inputs.cognitive_state(
            opened_contrast, tail_seats=init_tail,
            bind_slots=(bind_slots if init_tail is not None else 0),
        ))
        # The percepts the last sentence's pushes kept in STM go: they are
        # of another bank.
        if self._forget is not None:
            self._forget(self.present)
        if bank.cortex is not None:
            from SensoryCortex import index_input
            compact = index_input(bank, model.sensory_cortex)
            if compact.indexed is not None:
                self._walk_state.bank = compact
                model.perceptualSpace.set_sentence_bank(compact, sid=self.sid)

    def _step_round(self, state, rounds, inputs, held_stack, scheduled, pushed, *, attended=None,
                    encoded=None, in_place=False, cur_live=None, focus=None, projected=None, sent_idx=None):
        turn = inputs.history.occurrences.turn
        rounds, inputs, result = self._read_round(
            state, rounds, inputs, held_stack, scheduled, pushed, attended=attended,
            encoded=encoded, cur_live=cur_live, focus=focus, projected=projected, sent_idx=sent_idx)
        entry, choice, costs, *arrival = result
        history = inputs.history.record(turn, state.history.actions.shape[1], entry['field'],
            entry['extent'], entry['active'], entry['surprise'], choice, costs,
            measurements=entry.get('measurements'), in_place=in_place)
        result = (choice, *arrival, entry['prediction'])
        if 'sensory' in entry:
            result += (entry['sensory'],)
        return rounds, inputs._replace(history=history), result

    def _rule_columns(self, chooser):
        """How many compose rules a round of this path's loop chooses among:
        every one the language space holds."""
        language = getattr(getattr(self.model, 'attention', None), 'control', None)
        if getattr(language, '_compose_binary_availability', None) is None:
            return 0
        return int(chooser.r_reduce + chooser.r_apply)

    def _offered_rules(self, language, held_stack, words_left, open_rows, slots, grammar, rounds_turn, limit):
        """The compose rules offered to each row at a round, ``[B, C]`` bool,
        the binary rules and then the unary ones, and where ``done`` can be
        taken beside them, ``[B]`` bool. The rules: those on the row's menu
        (:meth:`OperatorControl.needs`: the flag up, the need met by the row's
        tree) that the grammar could take at the row's next slot
        (``compose_state``'s last entry, ``packed_legal``: the compose
        choice's own reading of the tree, its references and its cases),
        where the row is open. While a word is left a rule stands at the
        word that last arrived, so a row no word has reached is offered
        none; with no word left it is the closing's, of which
        ``syntacticOrder`` (where set) caps the count. Of the
        grammar's state the unary rule that made the end of the vine is
        read: its inverse is not offered next. ``done``: with no word left,
        where the grammar's closing round could stop."""
        import UnaryHistory
        word_at, closed, *_ = slots
        free = torch.where(words_left, word_at >= 0,
                           closed < self._closing_cap if self._closing_cap > 0 else torch.ones_like(words_left))
        rows = open_rows & free
        # The history moves with the vine's entries, the newest first.
        previous = UnaryHistory.last(grammar[2][1][22][:, 0])
        needs = language.needs(held_stack, words_left.long(), previous_unary=previous)
        bin_av = language._compose_binary_availability
        un_av = language._compose_unary_availability
        if torch.compiler.is_compiling():
            columns = torch.cat((bin_av, un_av)).to(needs.device)
        else:
            col_key = (
                id(bin_av), getattr(bin_av, '_version', None),
                id(un_av), getattr(un_av, '_version', None),
                needs.device,
            )
            cached = language.__dict__.get('_compose_avail_dev_cache')
            if cached is not None and cached[0] == col_key:
                columns = cached[3]
            else:
                columns = torch.cat((bin_av, un_av)).to(needs.device)
                language.__dict__['_compose_avail_dev_cache'] = (col_key, bin_av, un_av, columns)
        column = rounds_turn.expand(len(rows))
        with torch.no_grad():
            could = self._rules_open(rows, ~words_left, word_at, column, (limit - column).expand(len(rows)), *grammar)
        rules = needs.index_select(-1, columns) & could[:, :-1] & rows[:, None]
        return rules, could[:, -1] & ~words_left

    def _static_rule_availability(self, language, device):
        bin_av = language._compose_binary_availability
        un_av = language._compose_unary_availability
        avail = language.rule_available
        if torch.compiler.is_compiling():
            columns = torch.cat((bin_av, un_av)).to(device)
            return avail.to(device).index_select(0, columns)
        key = (
            id(bin_av), getattr(bin_av, '_version', None),
            id(un_av), getattr(un_av, '_version', None),
            id(avail), getattr(avail, '_version', None),
            device,
        )
        cached = language.__dict__.get('_compose_static_rules_cache')
        if cached is not None and cached[0] == key:
            return cached[4]
        columns = torch.cat((bin_av, un_av)).to(device)
        static_rules = avail.to(device).index_select(0, columns)
        language.__dict__['_compose_static_rules_cache'] = (key, bin_av, un_av, avail, static_rules)
        return static_rules

    def _round_view(self, state, rounds, inputs, held_stack, buffer, pool_carry, words_left, direct=False):
        s, chooser = self._walk_state, state.chooser
        pool_tail = _pool_tail_of(pool_carry)
        if direct or held_stack is None:
            cog = inputs.cognitive_state(tail_seats=pool_tail, bind_slots=s.bind_slots)
        else:
            cog, bank = inputs.state.with_tree(held_stack, pool_tail)
            # The grammar reader and cognitive seats share this same bank.
            held_stack = bank.graph
        record = None
        if getattr(chooser, 'use_proprioception', False):
            # Proprioception's record of the last round, as this round finds
            # it: rows of the field Attention reads, with the place of the
            # last stroke.
            from Proprioception import seated
            # register() has already written the last accepted motor
            # junctions. A quiet pump leaves no stale stroke to replay.
            record = rounds.seats
            if getattr(s.attention_network, 'cortex', None) is None:
                cog = cog.with_proprioception(seated(record))
            if not torch.compiler.is_compiling():
                self.proprioception = record
        return (cog if direct else cog.for_attention()), held_stack, record

    def _choose_round(self, state, rounds, inputs, held_stack, slots, grammar, buffer,
                      pool_carry=None, rem_carry=None, cur_live=None, reserved=None, committed=None,
                      concept_ready=None, leaf=None, intake_ready=None, ac=None):
        """One round's choice: a look, ``done``, one of the compose rules
        offered at ``slots`` (each row's current word and closing rounds
        taken, carried by :meth:`_run_compose_loop`), or ``enqueue`` where the
        row's buffer holds a unit, ``pending`` ``[B]`` (``-1`` none), and
        the tree has room for its leaf."""
        s = self._walk_state
        live = s.live if cur_live is None else cur_live
        words_left = (live & ~state.accepted).any(-1)
        chooser = state.chooser
        language = getattr(getattr(self.model, 'attention', None), 'control', None)
        learned = bool(getattr(language, 'learned_legality', False))
        regions = None if torch.compiler.is_compiling() else getattr(s, 'regions', None)
        masks = (regions or {}).get('round_masks', round_masks)
        open_rows, left, has_room, pending_unit, push_open, rooted, has_motor_room = masks(
            self.present, rounds.closed, state.limit > rounds.turn, words_left,
            held_stack, buffer.unit, concept_ready, None if reserved is None else reserved.sensory,
            None if buffer.painted is None else buffer.painted[3],
            0 if buffer.painted is None else buffer.painted[0].shape[1])
        tree_open = None
        if held_stack is not None and language is not None and chooser._tree_menu_columns.numel():
            runs = language.tree_runs()
            store_at = ParseFrontier.at(held_stack)
            store_open = torch.zeros_like(rooted)
            if rem_carry is not None:
                focused = inputs.state.storable(s.native_roles)
                atomic = (store_at < 0) & focused
                under = (ParseFrontier.gather(held_stack[ParseFrontier.REACH], store_at.clamp_min(0))
                         if len(held_stack) > ParseFrontier.REACH else None)
                closed = ParseFrontier.closed(held_stack, root=store_at, under=under, **open_cues(language))
                written = ParseFrontier.remembered(held_stack, root=store_at)
                store_open = ((atomic | (rooted & focused & closed & ~written))
                              & (rem_carry[0] < rem_carry[REM_VALID].shape[1])
                              & (rem_carry[-1] < self.model.memories_per_sentence))
            ready = dict(
                activate=inputs.state.has_focus() if inputs.state.temporal_enabled else rooted,
                recall=(inputs.state.unpack_point(inputs.state.points_at()[:, 0])[0].ne(0).any(1) if inputs.state.temporal_enabled else rooted)
                       & getattr(s, 'ltm_has_entries', False),
                remember=torch.zeros_like(rooted),
                forget=torch.zeros_like(rooted),
                apply=rooted,
                act=has_motor_room,
                conceptualize=(buffer.percepts >= 0).any(-1),
                store=store_open,
            )
            if (rem_carry is not None and getattr(language, '_typed_orders', False)
                    and not getattr(language, 'learned_legality', False)):
                # A menu that masks offers only what the operator accepts: a
                # refusal leaves it as it was. Learned legality leaves every
                # operator open and charges the refusal.
                ready['store'] = ready['store'] & (atomic | admissible_clause(
                    ParseFrontier.clause(held_stack, root=store_at), held_stack[ParseFrontier.BLOCK_ENDS]))
            tree_open = torch.stack([ready.get(name, open_rows) for name in language.TREE_OPERATORS], -1)
            disabled = torch.tensor(
                [name in getattr(language, 'DISABLED_TREE_OPERATORS', ()) for name in language.TREE_OPERATORS],
                dtype=torch.bool, device=rooted.device)
            if getattr(language, 'soft_open_alpha', 0.0) > 0.0 and self.model.training:
                tree_open = tree_open & open_rows[:, None] & ~disabled[None]
            else:
                tree_open = tree_open & open_rows[:, None] & runs.to(rooted.device)[None] & ~disabled[None]
        reverse_open = None
        rules = done_open = rule_exec = None
        if learned or concept_ready is not None:
            depth = None if held_stack is None else held_stack[ParseFrontier.DEPTH]
            if self._rule_columns(chooser):
                rules = self._static_rule_availability(language, left.device)[None].expand(len(open_rows), -1)
                done_open = ~words_left
                if depth is not None:
                    word_at, closed, *_ = slots
                    free = torch.where(
                        words_left, word_at >= 0,
                        closed < self._closing_cap if self._closing_cap > 0 else torch.ones_like(words_left))
                    needs_pair = chooser._needs_pair
                    executable = torch.where(needs_pair[None], (depth >= 2)[:, None], (depth >= 1)[:, None])
                    swaps = chooser._menu_swaps
                    executable = torch.where(swaps[None], ParseFrontier.binary_roots(held_stack).any(-1)[:, None], executable)
                    if (pool_carry is not None and len(pool_carry) == 13 and chooser.r_reduce
                            and not getattr(self.model, 'parallel_wff', False)):
                        from ChunkJournal import bind_available
                        available = bind_available(held_stack, grammar[2][1][20], pool_carry[4])
                        bind_mask = chooser._menu_binds
                        rules = rules & (~bind_mask[None] | available[:, None])
                    rule_exec = free[:, None] & executable
                    if not learned:
                        rules = rules & rule_exec
                        # The mandatory interpreter already supplied these
                        # leaf operations. GraphTree.attach rejects repeats.
                        if getattr(s.owner.interpret, "mandatory", True):
                            unary = language.clause_scope.unary_interpret
                            allowed = F.pad(unary == 0, (chooser.r_reduce, 0), value=True)
                            rules = rules & allowed[None]
        elif self._rule_columns(chooser):
            rules, done_open = self._offered_rules(language, held_stack, words_left, open_rows, slots, grammar,
                                                   rounds.turn, state.limit)
        critic = getattr(s.attention_network, 'sigma_pi_critic', False)
        highlight = ()
        summit = getattr(s.attention_network, 'cortex', None) if concept_ready is not None else None
        cognitive, held_stack, record = self._round_view(
            state, rounds, inputs, held_stack, buffer, pool_carry, words_left, direct=leaf is not None)
        if concept_ready is not None:
            encoded, prepared, highlight, hidden = self.model.attention.read(
                self, cognitive, held_stack, leaf, inputs, open_rows, critic, ac, seats=rounds.seats)
            net = s.attention_network
            if summit is not None:
                if net.critic.forest and held_stack is not None and done_open is not None:
                    done_open = done_open & (held_stack[ParseFrontier.DEPTH] <= 1)
                if inputs.state.forest is not None:
                    attention = prepared
                    source, heads, orders = highlight
                    selected = (heads, orders)
                    highlight = (source, net.downward.encode(heads, orders), None)
                else:
                    attention = net.decide(encoded, None, None, *prepared)
            elif critic:
                from Proprioception import control_phase
                # The pump acquires a concept directly. The legacy unit
                # buffer stays empty even while there is a pending peak.
                phase = control_phase(live, state.accepted, words_left, concept_ready, buffer.painted)
                if s.attention_network.critic.forest and held_stack is not None:
                    # A silent reader has no canvas. Distinguish the empty,
                    # single-root and reducible phases before choosing.
                    depth = held_stack[ParseFrontier.DEPTH]
                    phase = torch.stack((depth > 0, concept_ready, depth >= 2), -1)
                    if done_open is not None:
                        done_open = done_open & (depth <= 1)
                attention = s.attention_network.decide(encoded, None, phase, *prepared)
            else:
                attention = s.attention_network.decide(encoded, None, *prepared)
        elif committed is None:
            attention = s.attention_network(cognitive)
        else:
            attention = committed[0]._replace(encoded=s.attention_network.encoding(cognitive))
        encoded = attention.encoded
        if record is not None and summit is None:
            from Proprioception import seated
            rounds = rounds._replace(seats=seated(record)[..., 0].to(rounds.seats))
        scores = attention.scores
        if not critic and s.has_act and chooser._push_menu_column.numel():
            available = buffer.unit >= 0 if concept_ready is None else concept_ready
            scores = s.attention_network.pending_scores(scores, chooser._push_menu_column, available)
            if buffer.painted is not None:
                unseen = words_left & ~(live & state.accepted).any(-1)
                scores = s.attention_network.progress_scores(
                    scores, unseen & (buffer.unit < 0), ~unseen & (buffer.unit < 0), buffer.painted[3] > 0)
        if summit is None and self.articulation is not None and buffer.painted is not None:
            from Articulation import Temporal
            from MotorCortex import visible
            canvas = visible(buffer.painted)
            if isinstance(self.articulation, Temporal):
                scores = self.articulation.menu(
                    chooser, scores, canvas, left, pending_unit,
                    pushes=inputs.history.decisions['pushed'].long().sum(0), available=concept_ready,
                    tree=held_stack, independent=getattr(self.model, 'parallel_wff', False))
            else:
                scores = self.articulation.menu(chooser, scores, canvas, left, pending_unit)
        options = {}
        if rounds.stages is not None:
            idle = attention.idle
            if not critic and s.has_act and chooser._push_menu_column.numel() and buffer.painted is not None:
                unseen = words_left & ~(live & state.accepted).any(-1)
                pending_buf = buffer.unit >= 0
                painted = buffer.painted[3] > 0
                idle = s.attention_network.progress_idle_scores(
                    idle, scores.shape[1],
                    unseen & ~pending_buf & ~painted,
                    unseen & pending_buf & ~painted,
                    ~unseen & ~painted,
                    painted)
            act_idx = language.TREE_OPERATORS.index('act') if 'act' in language.TREE_OPERATORS else -1
            options['pipeline'] = (idle, act_idx, critic)
            if critic and s.attention_network.critic.forest:
                options['balance_intake'] = True
            if getattr(self.model, 'parallel_wff', False):
                # A structurally open root can still take unary
                # edits. Do not offer done before it is publishable.
                import WffRound
                ready_close = WffRound.snapshot(
                    held_stack, ParseFrontier.scope(held_stack), rounds.turn,
                    s.owner.interpret.mandatory, open_cues(language)).well_formed
                options['pipeline'] += (True, ready_close)
                push_open = push_open & words_left
                availability = rules
                rules = rules & rule_exec & (torch.arange(rules.size(1), device=rules.device) < chooser.r_reduce)
                if language._typed_orders:
                    from OrderContract import menu
                    slots_at = ParseFrontier.stack_indices(held_stack)[:, :2].flip(1).clamp_min(0)
                    orders, categories = ParseFrontier.types(held_stack)
                    allowed, _ = menu(language._binary_contracts, language._unary_contracts,
                        orders.gather(1, slots_at), categories.gather(1, slots_at),
                        held_stack[ParseFrontier.BLOCK_ENDS])
                    rules = torch.cat((rules[:, :chooser.r_reduce] & allowed[:, 0],
                                       rules[:, chooser.r_reduce:]), -1)
                # Legacy apply must never discard unfinished operands.
                tree_open = tree_open.clone()
                tree_open[:, language.TREE_OPERATORS.index('apply')] = False
                learned = False
        if summit is not None:
            # Preserve stable menu addresses for replay. The grammar cannot
            # request either sensory intake or motor pressure.
            # Select from the very same emitted points used for perception.
            if inputs.state.forest is None:
                points = highlight[-2].view(len(hidden), net.downward.heads, -1)
                idea, level = inputs.state.unpack_point(points)
                selected = (idea * 2. - 1., level * max(1, net.downward.orders - 1))
            drive = selected[0].abs().amax((1, 2)) * has_motor_room * s.has_act
            if len(options['pipeline']) == 3:
                options['pipeline'] += (False, None)
            options['pipeline'] += (drive,)
        if intake_ready is not None:
            # A new sentence has supplied parts only. Allow a whole one
            # ascent to form, including on a lane-local rollover.
            options['intake_ready'] = intake_ready | ~words_left
            push_open = push_open & intake_ready
        rounds = rounds.choose(
            chooser, scores, left, rules=rules,
            done_open=done_open, open_rows=open_rows, push_open=push_open, tree_open=tree_open,
            reverse_open=reverse_open, learned_legality=learned, rule_exec=rule_exec, **options)
        rounds, operator, rows, rule, push, tree = rounds
        if not critic and getattr(s.attention_network, 'viterbi_credit', False) and attention.value is not None:
            rounds = rounds._replace(value=attention.value)
        if summit is not None:
            encoded = hidden
        scheduled = (rounds, left, operator['fragment'], rows, rule, push, tree,
                operator.get('penalties', operator['failed']), operator['reverse'], encoded, operator.get('acting'))
        if concept_ready is not None:
            extra = ()
            if getattr(self.model, 'parallel_wff', False):
                import WffRound
                extra = (WffRound.plan(self.model, chooser, held_stack, grammar[2][1], scores,
                                       idle, push, rule, availability, open_rows & ~rounds.closed),)
            if summit is not None:
                extra += (selected,)
            extra += highlight
            if critic and self.model.training:
                # Read the actual masked draw, including the idle action. Map
                # compact executable columns back to the permanent menu rows.
                stages = operator['stages']
                logits = stages.logits[:, 1]
                columns = torch.cat((chooser._look_menu_columns,
                    chooser._rule_menu_columns if rules is not None else chooser._rule_menu_columns[:0],
                    chooser._push_menu_column,
                    chooser._tree_menu_columns if tree_open is not None else chooser._tree_menu_columns[:0],
                    chooser._reverse_menu_columns if reverse_open is not None else chooser._reverse_menu_columns[:0],
                    scores.new_full((1,), scores.size(1), dtype=torch.long)))
                chosen = columns[stages.actions[:, 1]]
                features, costs, *receipt = attention.value
                legal = torch.zeros_like(costs, dtype=torch.bool).scatter(
                    1, columns.expand_as(logits), torch.isfinite(logits))
                stroke = (torch.full_like(chosen, -1) if summit is not None else
                          torch.where(operator['stroke'], columns[stages.actions[:, 2]], -1))
                return (*scheduled, (costs, legal, chosen, features, stroke, receipt), *extra)
            return (*scheduled, operator.get('replay'), *extra)
        focus = (inputs.current.new_ones(s.read.rows, len(rows), 2)
                 if committed is None else committed[1])
        return (*scheduled, focus)

    @staticmethod
    def _checkpointed_narrow(narrow_field, model, bank, request, own, concepts, known, unread, current,
                             *, field_caps, previous=None, proprio=None, intension=None, projected=None,
                             window=None):
        """Run narrow_field under activation checkpointing to bound per-round tape memory."""
        from torch.utils.checkpoint import checkpoint as _torch_checkpoint
        from Understanding import ConceptualField as _ConceptualField
        cf_names = _ConceptualField.__dataclass_fields__
        has_prev = previous is not None
        has_prop = proprio is not None
        has_int = intension is not None
        meta = {}

        def _run(*args):
            req, own_arg, cur, conc, kn, unr = args[:6]
            idx = 6
            prev = args[idx] if has_prev else None
            if has_prev:
                idx += 1
            prop = args[idx] if has_prop else None
            if has_prop:
                idx += 1
            inten = args[idx] if has_int else None
            page = bank
            if window is not None:
                from StreamBrick import slice_stream_bank
                page, own_arg, *_ = slice_stream_bank(*window, own_arg)
            lf, ex, wd, lk, lt, perc, inv, lst = narrow_field(
                model, page, req, own_arg, conc, kn, unr, cur,
                field_caps=field_caps, return_state=True, projected=projected,
                **({} if prev is None else dict(previous=prev)),
                **({} if prop is None else dict(proprio=prop)),
                **({} if inten is None else dict(intension=inten)))
            present = tuple(name for name in cf_names if getattr(lf, name) is not None)
            if meta is not None:
                meta['cf_present'] = present
                meta['perceived'] = perc
                meta['inventory_rows'] = inv
                meta['has_look_state'] = lst is not None
            tensors = [getattr(lf, name) for name in present]
            tensors.extend((ex, wd, lk, lt))
            if lst is not None:
                tensors.append(lst)
            return tuple(tensors)

        ckpt_args = [request, own, current, concepts, known, unread]
        if has_prev:
            ckpt_args.append(previous)
        if has_prop:
            ckpt_args.append(proprio)
        if has_int:
            ckpt_args.append(intension)
        from HostReads import checkpoint_context
        flat = _torch_checkpoint(_run, *ckpt_args, use_reentrant=False,
                                 preserve_rng_state=False, context_fn=checkpoint_context)
        present = meta['cf_present']
        n_cf = len(present)
        look_field = object.__new__(_ConceptualField)
        for name in cf_names:
            object.__setattr__(look_field, name, None)
        for name, val in zip(present, flat[:n_cf], strict=True):
            object.__setattr__(look_field, name, val)
        extent, words, looked, lit = flat[n_cf:n_cf + 4]
        look_state = flat[n_cf + 4] if meta['has_look_state'] else None
        perceived, inventory = meta['perceived'], meta['inventory_rows']
        # ``_run`` holds ``meta`` through the checkpoint frame, and the frame is
        # held by the saved-tensor hooks of the graph ``perceived`` carries: a
        # cycle through C++ that gc cannot break. Empty it so the sentence's
        # graph goes when the sentence does.
        meta.clear()
        return look_field, extent, words, looked, lit, perceived, inventory, look_state

    def _ascend(self, state, request, own, concepts, unread, current, previous,
                own_rows, intension, projected, sent_idx, focus):
        s, model = self._walk_state, self.model
        owner, bank = s.owner, s.bank
        regions = None if s.compiling else s.regions
        stream_win = getattr(s, 'stream_window', None)
        indexed = bank.indexed is not None and projected is not None
        use_window = indexed or (stream_win is not None and sent_idx is not None)
        use_ckpt = (
            os.environ.get('BASICMODEL_CHECKPOINT_NARROW', '1') != '0'
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not getattr(self, '_capturing_compose', False)
        )
        window = None
        if use_window:
            from StreamBrick import slice_stream_bank, unpad_stream_narrow
            if indexed:
                direction = None
                capacity = stream_win.O_win if stream_win is not None else bank.token.size(1)
                if capacity > bank.indexed.capacity:
                    from Salience import event_band_asked
                    direction = event_band_asked(owner, projected[1], codes=projected[7] if len(projected) > 7 else None)
                bank_arg, own_arg, w_idx, w_valid, o_idx, o_valid = slice_stream_bank(
                    stream_win, bank, sent_idx, own, expected=projected[0], location=direction,
                    attachment=projected[3] if len(projected) > 3 else None)
            elif use_ckpt and not regions:
                # Hold the shared bank and this turn's addresses. A captured
                # copy of every gathered table would live until backward.
                window = stream_win, bank, sent_idx
                bank_arg, own_arg = bank, own
                lane = torch.arange(len(sent_idx), device=sent_idx.device)
                at = sent_idx.clamp(0, stream_win.word_idx.size(1)-1)
                w_idx, w_valid, o_idx, o_valid = (t[lane, at] for t in stream_win[:4])
            else:
                bank_arg, own_arg, w_idx, w_valid, o_idx, o_valid = slice_stream_bank(
                    stream_win, bank, sent_idx, own)
            concepts_arg = concepts.gather(1, w_idx).masked_fill(~w_valid, -1)
            known_arg = state.known.gather(1, w_idx) & w_valid
            unread_arg = unread.gather(1, w_idx) & w_valid
            if projected is not None and len(projected) > 2:
                idx, valid = (o_idx, o_valid) if bank.native_width is not None else (w_idx, w_valid)
                match = (idx == projected[3][:, None]) & valid
                projected = (*projected[:3], torch.where(match.any(1), match.long().argmax(1), -1), *projected[4:])
        else:
            bank_arg, own_arg, concepts_arg, known_arg, unread_arg = (
                bank, own, concepts, state.known, unread)
        if regions:
            owner._mark_bank_dynamic(bank_arg)
            # The prior reverse has the same inventory axis as bank.codes.
            # Leaving it static specializes the product to the first brick.
            if projected is not None and projected[0].size(0) >= 2:
                torch._dynamo.maybe_mark_dynamic(projected[0], 0)
                if len(projected) > 5 and torch.is_tensor(projected[5]):
                    torch._dynamo.maybe_mark_dynamic(projected[5], 0)
                # The packed state also holds the variable-length occurrence
                # mask. Isolate the fixed delay view from its changing stride.
                if previous is not None and getattr(model, "no_backprop", False):
                    previous = previous.contiguous()
            for _t in (own_arg, concepts_arg, known_arg, unread_arg):
                if torch.is_tensor(_t) and _t.ndim >= 2 and _t.shape[1] >= 2:
                    torch._dynamo.maybe_mark_dynamic(_t, 1)
        narrow_field = s.narrow_fn
        held = ()
        if use_ckpt:
            look_field, extent, words, looked, lit, perceived, inventory_rows, look_state = (
                self._checkpointed_narrow(
                    narrow_field, model, bank_arg, request, own_arg, concepts_arg, known_arg, unread_arg, current,
                    field_caps=self._native_field_caps, previous=previous,
                    proprio=own_rows, intension=intension, projected=projected, window=window))
        else:
            result = narrow_field(
                model, bank_arg, request, own_arg, concepts_arg, known_arg, unread_arg, current,
                field_caps=self._native_field_caps, return_state=True, projected=projected,
                **({} if previous is None else dict(previous=previous)),
                **({} if own_rows is None else dict(proprio=own_rows)),
                **({} if intension is None else dict(intension=intension)))
            look_field, extent, words, looked, lit, perceived, inventory_rows, look_state = result[:8]
            if len(result) > 8:
                held = result[8]
        if indexed:
            # Retain local concept and percept tensors through descent. Only
            # the two-lane cognitive record needs source-wide addressing.
            from dataclasses import replace
            from StreamBrick import _scatter_dim
            perceived = replace(perceived, index=o_idx.masked_fill(~o_valid, -1),
                                reading=bank_arg.source_token.masked_fill(~o_valid, -1),
                                selected_table=bank_arg.table)
            looked = _scatter_dim(looked, o_idx, o_valid, own.size(1), dim=1)
        elif use_window:
            look_field, extent, words, looked, perceived, look_state = unpad_stream_narrow(
                stream_win, bank, owner, w_idx, w_valid, o_idx, o_valid,
                look_field, extent, words, looked, perceived, look_state, focus)
        if not perceived.keys and getattr(bank, 'row_keys', ()):
            from dataclasses import replace as _dc_replace
            perceived = _dc_replace(perceived, keys=bank.row_keys)
        result = look_field, extent, words, looked, lit, perceived, inventory_rows, look_state
        return (*result, held) if held else result

    def _pump_up(self, state, rounds, inputs, carry, tree, live, sent_idx, active, attachment=(), motor=None):
        """Sensory and proprioceptive ascent precedes the current decision."""
        s = self._walk_state
        seats = rounds.seats if getattr(state.chooser, 'use_proprioception', False) else None
        if seats is not None and s.attention_network.cortex is not None:
            from Proprioception import SEATS, summit_record
            seats = summit_record(seats[:, :SEATS], inputs.state.points_at(), seats[:, SEATS:])
        # The shared descent supplies the next encounter.
        modality = carry.focus.detach()
        # With local predictor boundaries and Viterbi, the focused ascent
        # supplies observations. The choices and the STM carry detach them
        # below. Keep the opening, motor, critic and matched inverse updates
        # live, but do not checkpoint a second copy of cognition per tick.
        session = getattr(self.model, '_inverse_session', None)
        local = (s.attention_network.viterbi_credit and s.attention_network.use_sigma_pi
                 and session is not None and session.cut_upstream)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not local):
            from Articulation import Temporal
            own = inputs.own
            if isinstance(self.articulation, Temporal) and s.bank.native_width is not None:
                import GraphPump
                if self.supplied is None:
                    own = self.articulation.illuminate(s.bank.span, own, GraphPump.last_place(tree))
                else:
                    # Summit selects only the requested word. The temporal
                    # aperture must not hide it behind an unsupplied space.
                    target = self._supplied(state)
                    own = torch.where(s.bank.token == target[:, None], own, 0.)
            ascent = self._ascend(state, modality, own, s.concepts,
                                  live & ~state.accepted & active[:, None],
                                  inputs.current.transpose(0, 1).unsqueeze(2),
                                  None if inputs.observed is None else inputs.observed.transpose(0, 1),
                                  seats, None, (carry.expected.detach(), modality, *attachment, carry.region,
                                                carry.sensed, motor, s.event_codes, inputs.state.pending_basic),
                                  sent_idx, modality)
        evidence = ascent[0].evidence[:, :len(active)]
        if s.attention_network.viterbi_credit:
            evidence = evidence.detach()
        kernel = (s.regions or {}).get('pump_symbols', pump_symbols) if not s.compiling else pump_symbols
        current = inputs.current
        if kernel is not pump_symbols:
            current = current.contiguous()
            if evidence.size(2) > 1:
                torch._dynamo.maybe_mark_dynamic(evidence, 2)
        symbols = kernel(ascent[6], evidence, active, current)
        if getattr(self, '_placement', None) is not None:
            self._placement.observe(symbols, active)
        cog = inputs.state.with_symbols(symbols)
        if ascent[7] is not None:
            stamps = ascent[7][0]
            if s.bank.indexed is not None:
                from StreamBrick import _scatter_dim
                address = ascent[5].index
                stamps = _scatter_dim(stamps, address, address >= 0, inputs.own.size(1), dim=1)
            cog = cog.light(ascent[3], stamps)
        return inputs._replace(state=cog), ascent

    def _read_round(self, state, rounds, inputs, held_stack, scheduled, pushed, *, attended=None,
                    encoded=None, cur_live=None, focus=None, projected=None, sent_idx=None):
        """The look of one round of the loop, for the rows ``scheduled``
        names (``left``, the fragment ``kind``, ``rows``): the round's choice
        is the loop's own (:meth:`_choose_round`). ``look``'s own network
        forms the request from the round's shared ``encoded``
        (:class:`LookNetwork.Encoded`), for the rows that make a look and
        for no other. ``pushed`` is what
        the round's ``enqueue`` wrote of the round's record
        (:meth:`_enqueue`)."""
        s = self._walk_state
        model = self.model
        owner, bank, concepts, W = s.owner, s.bank, s.concepts, s.W
        live = s.live if cur_live is None else cur_live
        forecasts, observation, read, held = s.forecasts, s.observation, s.read, s.held
        stream, word_slots = s.stream, s.word_slots
        regions = None if s.compiling else s.regions
        own, memory, observed, current = inputs.own, inputs.memory, inputs.observed, inputs.current
        if regions:
            # Base fields are views into [B, V + occurrences, 2]. Passing
            # that row stride to Dynamo specializes the look on the last
            # sentence's occurrence count, even at identical base shapes.
            memory = memory.contiguous()
            current = current.contiguous()
            if observed is not None:
                observed = observed.contiguous()
        where, observations, history = inputs.where, inputs.observations, inputs.history
        primed = None if observed is None else (observed, memory)
        turn = state.taken
        left, kind, rows = scheduled
        if regions:
            from ConceptSpread import definition_depth
            _store = owner._concept_allocator.layer(0)
            _V = int(owner.nVectors)
            _store.spread_indices(_V, own.device)
            definition_depth(_store, _V, _store.inventory_indices(_V, own.device))
            owner._oz_keyed_rows(own.device)
            owner._mark_owner_sparse_dynamic(own.device)
            if torch.is_tensor(own) and own.ndim >= 2 and own.shape[1] >= 2:
                torch._dynamo.maybe_mark_dynamic(own, 1)
        target = None
        intension = None
        if self.supplied is not None:
            target = self._supplied(state)
            request = word_request(model, concepts, target)
        elif focus is not None:
            request = focus
        else:
            request, intension = read.look_intension(encoded, rows)
        # The forecast is made by the same map as the look, at the same field.
        current = current.transpose(0, 1)[:, :, None]
        previous = None if observed is None else observed.transpose(0, 1)
        # Proprioception's rows as they stand when the look runs: the last
        # round's record, and what Attention wrote this round.
        own_rows = rounds.seats if getattr(state.chooser, 'use_proprioception', False) else None
        if regions and own_rows is not None:
            own_rows = own_rows.contiguous()
        # Inactive lanes have no fixation window to grade; keep accelerator and captured paths free of scalar polls.
        idle = free(rows) and not rows.any()
        viterbi_local = bool(getattr(s.attention_network, 'viterbi_credit', False))
        anticipated = (None if self.look_credit is None or idle else
                       self.look_credit.forecast(request, current, previous, attended=attended,
                                                 activity=own, intension=intension, projected=projected,
                                                 local_credit=viterbi_local))
        unread = live & ~state.accepted & rows[:, None]
        ascent = self._ascend(state, request, own, concepts, unread, current, previous,
                              own_rows, intension, projected, sent_idx, focus)
        look_field, extent, words, looked, lit, perceived, inventory_rows, look_state = ascent
        prediction = surprise = costs = None
        measurements = {}
        if forecasts is not None:
            prediction = forecasts.forecast(extent, rows, observations=observations)
            if model.training:
                measurements = {name: own.new_zeros(()) for name in ('concepts', 'symbols', 'percepts')}
                costs = forecasts.stage_costs(look_field, perceived, extent, rows,
                                              observations=observations, stages=measurements)
            surprise, _, observations = forecasts.after_look(
                look_field, inventory_rows, extent, prediction, rows, observations,
                _core_fn=regions.get('look_forecast_observe') if regions else None)
        # MTM reads only kind rows. These are views of this look's
        # forecast.
        kind_forecast = None if prediction is None else (
            forecasts.higher_rows, prediction[:, forecasts.order_zero_width:, 0])
        if model.training and model._sentence_training and kind_forecast is not None:
            measurements['kind_forecast'] = kind_forecast[1]
        entry = dict(field=look_field, extent=extent, active=rows, surprise=surprise, prediction=prediction, measurements=measurements)
        if focus is not None:
            stamps, expected_rows = look_state
        if self.surface is not None:
            # The word menu can be narrower than a multimodal bank.
            examined = extent_of(bank, looked, perceived.values.shape[2])
            entry['sensory'] = (perceived.values.detach(), examined & rows[:, None])
            if focus is not None:
                entry['sensory'] += (expected_rows.detach(),)
        # A supplied reading takes its own occurrence.
        replay = None if target is None else torch.where(target >= 0, target, -1)
        from Attention import occurrence_probabilities, select_occurrence
        if target is not None:
            # The unit a supplied reading names is read whole at its own
            # activity where it has no word concept, whatever known word the
            # look returned beside it (:func:`word_activity` reads such a
            # unit only where the look returned no word).
            width = words.shape[1]
            presence = torch.where(reading_scope(bank, width), own[:, None], 0.).amax(-1) if own.shape[-1] else own.new_zeros((len(rows), width))
            named = (word_slots[:, :width] == target[:, None]) & unread & ~state.known
            words = torch.where(named & ~torch.isfinite(words) & (presence > 0), presence.to(words), words)
        probabilities = occurrence_probabilities(words)
        index = select_occurrence(probabilities, sample=model.training, replay=replay)
        others = (probabilities.detach().gt(0).sum(-1) - 1).clamp_min(0)
        probability = (probabilities.gather(1, index.clamp_min(0)[:, None])[:, 0]
                       if probabilities.shape[1] else probabilities.new_zeros(len(rows)))
        index = torch.where(rows, index, -1)
        if focus is not None:
            from dataclasses import replace
            from SensoryField import encounter
            # Sensor and forecasts retain their raw evidence. Gather E at
            # physical seats once before both the live and delayed reads.
            positions = inventory_rows if inventory_rows.ndim > 1 else inventory_rows[:, None]
            batch_at = torch.arange(len(rows), device=index.device)
            valid = (positions >= 0) & (positions < focus.size(0))
            expected = focus[positions.clamp(0, focus.size(0)-1), batch_at]
            expected = torch.where(valid[..., None], expected, 0.)
            reached = encounter(look_field.evidence, expected[:, :, None], model.expectation_beta)
            look_field = replace(look_field, evidence=reached.experience)
            scope = reading_scope(bank, perceived.values.shape[2])
            selected = scope[batch_at, index.clamp_min(0)]
            look_state = F.pad(torch.where(selected[..., None], stamps, 0.), (0, 0, 1, 0)).amax(1)
        # Score and forecast the whole look, then carry the chosen reading
        # into cognition. Pooling over readings here makes the same strongest
        # word drive successive strokes, even when the selected place changes.
        next_field = at_rows(inventory_rows, look_field, int(owner.nVectors), len(rows), index,
                             detach=not (s.has_field_ops or s.has_act))
        next_field = through_ladders(next_field, s.ladders)
        if perceived.values.shape[2]:
            batch = torch.arange(len(rows), device=index.device)
            present = perceived.values[:, batch, index.clamp_min(0), 0] > 0
            lit = torch.where(present | (index < 0)[None], lit, 0.)
        percepts, kept, where = self._seen(bank, lit, looked, where, rows)
        from Proprioception import where_after
        where = where_after(bank.where, index, where)
        alternatives = (others > 0) & rows & (index >= 0) & (self.supplied is None)
        occurrences = history.occurrences.append(index, alternatives, probability)
        history = history._replace(occurrences=occurrences)
        inputs = inputs._replace(history=history)
        state.history = occurrences
        state.taken = state.taken + 1
        found = index >= 0
        if idle and self.look_credit is not None and bank.surface_width and self.look_credit.observed.shape[-1]:
            # The fixed walk carries the same history schema on every tick.
            measurements.update(error=own.new_zeros(rows.shape), mass=own.new_zeros(rows.shape),
                                scored=torch.zeros_like(rows))
        if intension is not None and getattr(model, 'no_backprop', False):
            from LocalLearning import local, fixation_target
            session = local(read)
            if session is not None:
                codes, _ = read._codebook_weights_and_inv_norm(intension.device, intension.dtype)
                width = min(len(codes), next_field.size(1))
                evidence = next_field[:, :width].float()
                desired = torch.einsum('bnl,nd->bdl', evidence, codes[:width].float())
                desired /= evidence.sum(1, keepdim=True).clamp_min(1.e-6)
                fixation_target(read, encoded, torch.where((found & rows)[:, None, None],
                                desired, intension), session.expectation)
        if anticipated is not None:
            term = self.look_credit.measure(
                anticipated, torch.where(found[:, None], where, -1),
                _core_fn=regions.get('occurrence_credit_observe') if regions else None)
            if term is not None:
                if (viterbi_local and model.training and torch.is_grad_enabled()
                        and torch.is_tensor(request) and request.requires_grad):
                    # 1-hop concept-space local error: trains LookNetwork directly
                    # without differentiating through all 5 concept-graph orders.
                    target_c = next_field.detach().transpose(0, 1).clamp(0., 1.)
                    v_c = min(request.shape[0], target_c.shape[0])
                    if v_c > 0:
                        target_c = target_c[:v_c]
                        pred_c = request[:v_c].to(target_c)
                        diff_sq = (pred_c - target_c).square()
                        pos = target_c > 0
                        concept_err = (torch.where(pos, diff_sq, 0.0).sum((0, 2))
                                       / pos.sum((0, 2)).clamp_min(1)
                                       + diff_sq.mean((0, 2)))
                        scaled_err = torch.where(found & rows, concept_err.to(term[0]) * term[1].detach(), 0.0)
                        term = (term[0] + scaled_err, term[1], term[2])
                measurements.update(zip(('error', 'mass', 'scored'), term, strict=True))
        before = None if primed is None else primed[0]
        trace_request = request if projected is None else (request, projected[1])
        kind_arg = torch.where(rows, kind, -1) if s.fragments else None
        with (torch.no_grad() if kind_arg is None else contextlib.nullcontext()):
            if regions and 'look_and_spread' in regions:
                with torch.no_grad():
                    from dataclasses import replace as _dc_replace
                    from ConceptSpread import structure as _spread_structure
                    alloc = getattr(owner, '_concept_allocator', None)
                    if alloc is not None:
                        alloc.layer(0)._symbol_members(own.device)
                    raw_graph = _spread_structure(owner, own.device)
                    cap = ((raw_graph.size + 4095) // 4096) * 4096
                    spread_graph = _dc_replace(
                        raw_graph,
                        part_keys=(),
                        node_capacity=cap,
                        has_symbols=bool(raw_graph.symbols),
                        has_percepts=min(raw_graph.percepts, 1),
                        has_parts=min(raw_graph.parts, 1),
                    )
                    for t in (spread_graph.parent, spread_graph.child, spread_graph.weight, spread_graph.swap):
                        if torch.is_tensor(t) and t.ndim >= 1 and t.shape[0] >= 2:
                            torch._dynamo.maybe_mark_dynamic(t, 0)
                    if spread_graph.routes is not None:
                        for t in (spread_graph.routes.parent, spread_graph.routes.child, spread_graph.routes.weight):
                            if torch.is_tensor(t) and t.ndim >= 1 and t.shape[0] >= 2:
                                torch._dynamo.maybe_mark_dynamic(t, 0)
                    for _t in (state.keys, state.delimiters, state.known, state.accepted,
                               state.descended, state.values, state.spans, extent, words, word_slots):
                        if torch.is_tensor(_t) and _t.ndim >= 2 and _t.shape[1] >= 2:
                            torch._dynamo.maybe_mark_dynamic(_t, 1)
                    if torch.is_tensor(look_field.evidence) and look_field.evidence.ndim >= 3 and look_field.evidence.shape[2] >= 2:
                        torch._dynamo.maybe_mark_dynamic(look_field.evidence, 2)
                    if torch.is_tensor(inventory_rows) and inventory_rows.ndim >= 1 and inventory_rows.shape[0] >= 2:
                        torch._dynamo.maybe_mark_dynamic(inventory_rows, 0)
                    # The narrow just published this look's percept field.
                    owner._mark_percept_field_dynamic()
                unit, own, memory, primed, fragment_leaf = s.look_fn(
                    model, owner, bank, state, where,
                    look_field, inventory_rows, extent, words, rows, index, found,
                    trace_request, own, memory, stream, word_slots, primed, kind_arg, spread_graph)
            else:
                unit, own, memory, primed, fragment_leaf = Attends._look_and_spread(
                    self, model, owner, bank, state, where,
                    look_field, inventory_rows, extent, words, rows, index, found,
                    trace_request,
                    own, memory, stream, word_slots, turn, primed,
                    kind=kind_arg)
        # The round's record: one row a round, a look's or a push's.
        choice = dict(pushed)
        if Attends._should_record_look_requests(self.model):
            choice['request'] = request.detach()
        next_field = torch.where(found[:, None, None], next_field, inputs.current)
        # The percepts stand as this look lit them: each occurrence's
        # activity on the look's ``.state``, or sought alone where the
        # model keeps no ``.state``.
        lit_state = look_state if bool(getattr(owner, 'open_state_attention', False)) else None
        after = LookInputs.of(own, memory, None if primed is None else primed[0], next_field,
                              where, observations, before, history,
                              opened=inputs.state.base(inputs.state.opened),
                              opening_before=inputs.opening_before)
        after = after._replace(state=after.state.light(
            torch.where(rows[:, None], looked, 0.), lit_state))
        return rounds, after, (
                                     entry, choice, costs, unit, fragment_leaf, percepts, kept, rows, index, look_state)

    @staticmethod
    def _seen(bank, lit, activity, previous, rows=None):
        """What a look has seen, shared by the open
        look and every look after its ``look``: the rows of the first Pi
        its map lit most (:func:`returned`),
        and the place observed, the extent of the occurrences it passed (a
        look that then takes an occurrence observes that occurrence's place
        in its stead, ``Proprioception.where_after``), in ``rows`` (every row where
        not given)."""
        percepts, kept = returned(bank, lit)
        passed = (activity > 0) & (bank.span[..., 1] > bank.span[..., 0])
        if rows is not None:
            passed = passed & rows[:, None]
        # One place past every occurrence, so that a bank of none has a least.
        span = bank.span
        high = torch.iinfo(span.dtype).max
        if span.size(1):
            start = span[..., 0].masked_fill(~passed, high).amin(-1)
            end = span[..., 1].masked_fill(~passed, -1).amax(-1).clamp_min(-1)
        else:
            start = span.new_full((len(span),), high)
            end = span.new_full((len(span),), -1)
        extent = torch.stack((start, end), -1)[:, None]
        from Proprioception import where_after
        where = where_after(extent, torch.where(passed.any(-1), 0, -1), previous)
        return percepts, kept, where

    @staticmethod
    def _trace(model, owner, observed, before, rows, request, *, previous=None, graph=None):
        """What a look's cycle leaves (:func:`LookNetwork.prime`): masked on
        the way down by ``request`` carried down
        (:func:`Salience.concepts_asked`), or, with no request (the open
        look, ``CognitiveState.everything``), nothing masked."""
        from LookNetwork import prime
        asked = None
        if isinstance(request, tuple):
            asked = request[1].detach().transpose(0, 1)
        elif request is not None:
            from Salience import concepts_asked
            asked = concepts_asked(owner, request[:model.inputSpace.look_network.rows].detach(), previous).transpose(0, 1)
        if graph is None:
            return prime(model, owner, observed, before, rows, asked=asked)
        return prime(model, owner, observed, before, rows, asked=asked, graph=graph)

    def _held_slot(self, stack, pushed, index):
        """The chunk of the leaf a ``enqueue`` placed for the word ``index``
        ``[B]``, found by the word's ``.where`` band
        (:meth:`Memory.ParseFrontier.locate`); ``-1`` where none."""
        from PrependedSymbols import word_view
        slot = torch.full_like(index, -1)
        bands = word_view(self.model.inputSpace, 'symbol_where')
        if torch.is_tensor(bands) and stack is not None:
            stream = torch.arange(len(index), device=index.device)
            band = bands[stream, index.clamp(0, bands.shape[1] - 1)].detach()
            slot = torch.where(pushed, ParseFrontier.locate(stack, band), -1)
        return slot

    def field_at_done(self):
        """The conceptual field as it stands when ``done`` is taken: the
        readings of every slot STM holds as the looks end, side by side on
        the reading axis (:meth:`_held_field`), made once, when it is first
        read. Attached: it is read by the single output
        (:func:`Output.single_output`), whose cost reaches the request
        through the activity a look's slot holds. The opening's field where
        the sentence has no bank."""
        if self.done_field is None and self._opening is not None:
            self.done_field = self._held_field()
        return self.done_field

    def _held_field(self):
        """The readings of every slot STM holds (:meth:`Memory.ParseFrontier.held_percepts`,
        as the looks ended), side by side, each slot one reading
        (:func:`slot_readings`): what was seen as an overview and in detail,
        nothing merged. Any readings beyond the bank retain their opening values."""
        opened = self._opening['field']
        s = self._walk_state
        if self.model.attention.control.motor_output_enabled():
            from Understanding import MotorCortex
            if self._painted is None:
                return MotorCortex.silent(opened, self.model.where_registry)
            from MotorCortex import motor_field
            return motor_field(self.model, self._painted)
        if s is None or self._held is None or not s.bank.token.shape[1]:
            # No bank, or a bank of no occurrence (an image alone): what
            # stands is what the opening read.
            return opened
        field = slot_readings(self.model, *self.output_readings())
        K = s.bank.where.shape[1]
        if opened is not None and opened.where.shape[1] > K:
            field = beside(field, opened, K)
        return field

    def output_readings(self):
        """Expose raw commands for motor output and held readings otherwise."""
        return self._painted[:3] if self._motor_output and self._painted is not None else self._held

    def _round_operator_map(self, width, columns=None):
        """Map compose-round action columns to operator names matching Proprioception.operator_slots."""
        control = getattr(getattr(self.model, 'attention', None), 'control', None)
        chooser = getattr(self.walk, 'chooser', None)
        rule_names = tuple(getattr(control, 'rule_names', ())) if control is not None else ()
        names = ['look', 'done']
        if chooser is not None:
            names.extend(getattr(chooser, 'fragment_kinds', ()))
            if getattr(control, '_compose_binary_availability', None) is not None:
                for col in (chooser._rule_menu_columns if columns is None else columns[0]).tolist():
                    names.append(rule_names[col] if 0 <= col < len(rule_names) else f'rule_{col}')
            push_cols = getattr(chooser, '_push_menu_column', None)
            first_push = len(names)
            if push_cols is not None and push_cols.numel():
                names.append(getattr(control, 'ENQUEUE_OPERATOR', 'enqueue'))
            first_tree = len(names)
            tree_cols = getattr(chooser, '_tree_menu_columns', None)
            tree_ops = tuple(getattr(control, 'TREE_OPERATORS', ())) if control is not None else ()
            if tree_cols is not None and tree_cols.numel():
                for idx, col in enumerate((tree_cols if columns is None else columns[1]).tolist()):
                    if idx < len(tree_ops):
                        names.append(tree_ops[idx])
                    elif 0 <= col < len(rule_names):
                        names.append(rule_names[col])
                    else:
                        names.append(f'tree_{idx}')
            first_rev = len(names)
        else:
            first_push = first_tree = first_rev = len(names)
            tree_ops = ()
        act_col = (first_tree + tree_ops.index('act')) if 'act' in tree_ops else -1
        return names, first_push, first_tree, first_rev, act_col, width

    def _log_round_csv(self):
        """Buffer this sentence's per-timestep operator rows and flush once at sentence end."""
        rounds = self._compose_rounds
        n = int(self._round_count)
        if rounds is None or n <= 0:
            return
        history = rounds.history
        width = int(history.logits.shape[-1])
        stages = getattr(rounds, 'stages', None)
        columns = [history.action[:n], history.push[:n], history.rule[:n]]
        if stages is not None:
            columns += [stages.actions[:n, :, 2], stages.failed[:n, :, 2]]
        block = torch.stack([column.to(dtype=torch.long) for column in columns]).detach()
        from BreakPacket import current
        packet = current()
        chooser = getattr(self.walk, 'chooser', None)
        if (getattr(packet, 'mlx_scan', None) is not None and not packet._was_read
                and getattr(packet, 'mlx_page', None) is None and chooser is not None):
            empty = block.new_empty(0)
            menu = [getattr(chooser, name, empty) for name in ('_rule_menu_columns', '_tree_menu_columns')]
            if all(torch.is_tensor(x) and x.device == block.device for x in menu):
                def finish(fields):
                    self._write_round_rows(fields[0].tolist(), self._round_operator_map(width, fields[1:]))
                packet.report_tensors([block, *menu], finish)
                return
        self._write_round_rows(block.cpu().tolist(), self._round_operator_map(width))

    @staticmethod
    def _write_round_rows(block, mapping):
        names, _, first_tree, first_rev, act_col, width = mapping
        actions, pushes, rules = block[:3]
        n = len(actions)
        motor_actions, motor_failed = block[3:] if len(block) > 3 else (None, None)
        sentence_id = DebugTrace.next_round_sentence()
        lanes = len(actions[0]) if actions else 0
        rows = []
        for lane in range(lanes):
            for step in range(n):
                action = int(actions[step][lane])
                if action < 0:
                    continue
                if action == width:
                    op_name = 'idle'
                elif action < len(names):
                    op_name = names[action]
                else:
                    op_name = f'op_{action}'
                tree_idx = action - first_tree if first_tree <= action < first_rev else -1
                rev_idx = action - first_rev if first_rev <= action < width else -1
                push_flag = 1 if pushes[step][lane] else 0
                rule_idx = int(rules[step][lane])
                motor_flag = (
                    1
                    if motor_actions is not None and act_col >= 0
                    and int(motor_actions[step][lane]) == act_col
                    and not motor_failed[step][lane]
                    else 0
                )
                done_flag = 1 if action == 1 else 0
                rows.append((sentence_id, lane, step, op_name, push_flag, motor_flag, rule_idx, tree_idx, rev_idx, done_flag))
        if rows:
            DebugTrace.buffer_round_rows(rows)
            DebugTrace.flush_round_csv()

    def end(self):
        """Close the path's looks: with the unit delay, its kept field is
        written into the delay; what STM holds of the looks is kept for the
        field at ``done`` (:meth:`field_at_done`); the walk's reading is
        returned."""
        s = self._walk_state
        if s is None:
            self.model.conceptualSpace.stm.proprioception.look_history = None
        else:
            # The field's activation as the looks left it: what every chooser
            # read after the looks reads of the activations over symbols
            # (stored via the unified symbolic CognitiveState).
            pool_tail = getattr(self, '_final_pool_tail', None)
            s.observation.set_cognitive_state(self._look_inputs.cognitive_state(
                s.held,
                tail_seats=pool_tail,
                bind_slots=(s.bind_slots if pool_tail is not None else 0),
            ))
            history = self._look_inputs.history
            if self._field_count and self.model.training and s.forecasts is not None:
                self.model.conceptualSpace.stm.model_state.look_costs = history.errors, history.active
            s.observation.look_history = None
        if s is not None and self._look_inputs.observed is not None:
            Attends._commit(s.owner, self.final, post=self._look_inputs.current.detach(), ring=self._look_inputs.state.trace)
        self.done_field = None
        if s is not None and self._stack is not None:
            self._held = ParseFrontier.held_percepts(self._stack())
        if DebugTrace.round_csv_on() and self._compose_rounds is not None and self._round_count > 0:
            self._log_round_csv()
        return self.reading()

    def _opening_primed(self, model, owner, B, held):
        """This sentence's look zero, ``(observed, trace)``, each ``[B, V,
        2]``: the field kept at the opening, and what the opening's cycle
        leaves from the current observation alone: the open look's cycle,
        attention fully open (:meth:`_trace`). The path's looks start from it."""
        owner._make_delay('concept', held.shape[1], B, held.device)
        observed = owner._concept_delay_opening.transpose(0, 1).clamp(0., 1.).clone()
        # The open look's cycle: attention fully open, nothing masked.
        self.opening_primed = (observed, Attends._trace(model, owner, observed, None, None, None))
        # What the opening had one step back: the opening before it.
        self.opening_before = owner._delay_state('concept')[1].transpose(0, 1).clone()
        return self.opening_primed

    @property
    def final(self):
        """The prior observation, current observation and priming trace of this path."""
        inputs = self._look_inputs
        if inputs is not None and inputs.observed is not None:
            return inputs.previous, inputs.observed, inputs.memory
        return None

    @staticmethod
    @torch.no_grad()
    def _commit(owner, final, post=None, ring=None):
        """Write a path's kept field into the unit delay: what is one step
        back, what the last look observed, and the trace."""
        before, observed, trace = final
        if ring is not None:
            owner._concept_ring.copy_(ring[:, :, :observed.size(1)])
        else:
            owner._delay_state('concept')[1].copy_(before.transpose(0, 1))
            owner._delay_state('concept')[0].copy_(observed.transpose(0, 1))
        owner._concept_trace.copy_(trace.transpose(0, 1))
        post_buf = getattr(owner, '_concept_delay_post', None)
        if post_buf is not None:
            src = observed if post is None else post
            post_buf.copy_(src.transpose(0, 1))

    def keep(self):
        """At a sentence's end the field its path kept is what the unit
        delay holds; a path that looked at nothing leaves it as it was."""
        final = getattr(self, 'final', None)
        if final is None:
            return
        post = getattr(getattr(self, '_look_inputs', None), 'current', None)
        Attends._commit(self.model._concept_owner(), tuple(final[part] for part in range(3)), post=post,
                        ring=getattr(getattr(self._look_inputs, "state", None), "trace", None))
        if getattr(self, '_packed_temporal', None) is not None and self.completed_sentences is not None:
            self._packed_temporal.keep(self.model._concept_owner(), self.completed_sentences)
        elif self._ucs_frames is not None and self.completed_sentences is not None:
            from Articulation import keep_packed_percepts
            keep_packed_percepts(self.model._concept_owner(), self.completed_sentences, *self._ucs_frames)


def aligned(to, ids, evidence):
    """``evidence`` ``[S, B, E, 2]`` of the concepts ``ids`` at the rows of
    the concepts ``to`` (each ``[S]`` or ``[S, B]``): itself where the two
    are the same, else each row of ``to`` given the row of ``ids`` with its
    identity, nothing where none has it. Found by a search in the sorted
    identities, with no read on the host."""
    B = evidence.shape[1]
    if not ids.shape[0]:
        return evidence.new_zeros(to.shape[0], *evidence.shape[1:])
    a = (to if to.ndim == 2 else to[:, None].expand(-1, B)).T.contiguous()       # [B, S0]
    b = (ids if ids.ndim == 2 else ids[:, None].expand(-1, B)).T                  # [B, S]
    ordered, order = b.sort(-1)
    at = torch.searchsorted(ordered.contiguous(), a).clamp_max(b.shape[1] - 1)
    source = order.gather(1, at)                                                  # [B, S0]
    found = (b.gather(1, source) == a) & (a >= 0)
    index = source.T[:, :, None, None].expand(-1, -1, *evidence.shape[2:])
    return evidence.gather(0, index) * found.T[:, :, None, None].to(evidence)


def returned(bank, values):
    """What a look returned, as its STM slot holds it: the
    requested number of rows of the first Pi of greatest value under its
    map ``values`` ``[R, B]`` (of ``bank.rows``, :func:`lit_rows`), each
    row, ``index`` ``[B, A]`` (``-1`` for none), and its value, ``activity``
    ``[B, A]``, which keeps its gradient to the request that made the map.
    What rows and where rows come back in one list."""
    from RoundTensors import row_table
    rows = getattr(bank, 'row_ids', None)
    if rows is None:
        rows = bank.rows
    if not torch.is_tensor(rows) and values.numel():
        rows = row_table(bank, 'percepts', rows, values.device)
    # The opening spans all extents. Only the selected leaf is restricted
    # to a single native length.
    return strongest(rows, values, len(rows) if bank.response_width else None)


def split_entry(language, stm, gate, choice):
    """A reverse rule on the STM tree: in each row of ``gate`` ``[B]`` with a
    root, the oldest entry's value is taken apart by ``.reverse()`` of the
    module of the rule ``choice`` ``[B]`` (an index of the generate faces,
    ``language._generate_binary_ops`` then ``_generate_unary_ops``), and the
    entry is replaced by its parts, first part oldest
    (:meth:`Memory.ParseFrontier.split`); a unary rule leaves one part. The
    module is the one whose ``.forward()`` composes in the rounds (each
    generate face is a view of it): the reverse of the forward pass, with no
    bank and no search (Alec, 2026-12-08: "the currying work entails apply()
    and process(), where process is just calling .forward() on the graph. so
    we need to call .reverse() on the graph."). It is run on the entry's
    value even where the tree composed the entry and kept its children ("The
    learned inverse"). A rule whose module has no ``.reverse()``, or one that
    raises without a bank (:meth:`Layers.GrammarLayer.raise_no_inverse`),
    does not split: its rows are unchanged. The parts keep their gradient to
    the entry's value and the module's weights. Returns the tree."""
    binary = len(language._generate_binary_ops)
    ops = (*language._generate_binary_ops, *language._generate_unary_ops)
    root = ParseFrontier.root(stm)
    live = gate.reshape(-1).bool() & (root >= 0) & (choice >= 0) & (choice < len(ops))
    parent = ParseFrontier.parse_read(stm[ParseFrontier.BUFFER], root)
    from Intensions import Intension
    idea = Intension.from_packed(ParseFrontier.parse_read(stm[ParseFrontier.INTENSION], root))
    neg = torch.zeros_like(parent)
    left, right, split = parent, parent, torch.zeros_like(live)
    indices = range(len(ops))
    for index in indices:
        selected = live & (choice == index)
        # Another row's value never enters this module's graph.
        options = {}
        if index == getattr(language, 'name_action', None):
            rows = ParseFrontier.parse_read(stm[ParseFrontier.ROWS], root)
            options['reference_rows'] = torch.where(selected, rows, -1)
        op = getattr(ops[index], 'gl', ops[index])
        if index >= binary:
            if getattr(op, 'intension_negation', False):
                content = Intension(*(op.content_operand(v) for v in idea)) if hasattr(op, "content_operand") else idea
                pair = op.reverse(content)
                parts, opposite = (pair.pos,), (pair.neg,)
            else:
                parts = reversed_parts(op, torch.where(selected[:, None], idea.pos, .5), **options)
                if parts is None or len(parts) != 1:
                    continue
                # A graph reference names the projected point. Applying
                # that same lookup on NEG would invent opposing evidence
                # and cancel the recovered word on a POS-only leaf.
                if 'reference_rows' in options:
                    options['reference_rows'] = torch.full_like(rows, -1)
                opposite = reversed_parts(op, torch.where(selected[:, None], idea.neg, .5), **options)
            neg = torch.where(selected[:, None], opposite[0].to(parent), neg)
        else:
            parts = reversed_parts(op, torch.where(selected[:, None], parent, .5), **options)
        if parts is None or len(parts) != (2 if index < binary else 1):
            continue
        left = torch.where(selected[:, None], parts[0].to(parent), left)
        right = torch.where(selected[:, None], parts[-1].to(parent), right)
        split = split | selected
    return ParseFrontier.split(stm, split, Intension(left, neg), right, choice < binary)


def reversed_parts(module, value, **options):
    """What ``module.reverse()`` gives of ``value`` ``[B, D]``, on the content
    its forward composes (``content_operand``): a tuple of the parts, or
    ``None`` where the module has no reverse without a bank."""
    reverse = getattr(module, 'reverse', None)
    if reverse is None:
        return None
    if hasattr(module, 'content_operand'):
        value = module.content_operand(value)
    try:
        parts = reverse(value, **options)
    except NotImplementedError:
        return None
    return tuple(parts) if isinstance(parts, (tuple, list)) else (parts,)


def select_readings(mask, selected, other):
    """Select complete first-Pi responses, aligning unequal widths only at the merge."""
    width = max(selected[0].size(-1), other[0].size(-1))
    def align(pair):
        ids, power = pair[:2]
        extra = width - ids.size(-1)
        if not extra:
            return ids, power
        return F.pad(ids, (0, extra), value=-1), F.pad(power, (0, extra))
    return tuple(torch.where(mask.reshape(-1, *([1] * (b.ndim - 1))), a.to(b), b)
                 for a, b in zip(align(selected), align(other)))


def strongest(row_ids, values, width=None):
    A = attended_capacity() if width is None else width
    if values.ndim == 3 and values.shape[-1] == 2:
        values = values.clamp_min(0.).sum(-1)
    R, B = values.shape
    k = min(A, R)
    if not k:
        return torch.full((B, A), -1, dtype=torch.long, device=values.device), values.new_zeros(B, A)
    from RoundTensors import as_index
    rows = as_index(row_ids, values.device)
    top, at = values.transpose(0, 1).topk(k, dim=-1)
    filled = top > 0
    index = torch.where(filled, rows.index_select(0, at.flatten()).reshape(B, k), -1)
    return F.pad(index, (0, A - k), value=-1), F.pad(top * filled, (0, A - k))


def look_place(bank, activity):
    """A look's 2-place ``.where`` band ``[B, WHERE_WIRES]``: the enclosing
    ``[min(start), max(stop))`` region over occurrences its map passed, weighed
    by the leading occurrence's share in the gradient alone."""
    if bank.registry is None:
        return None
    share = activity
    start, stop = bank.span.unbind(-1)
    passed = (share > 0) & (stop > start)
    # One place past every occurrence, so that a bank of none has a least.
    beyond = start.new_full((len(start), 1), bank.registry.capacity)
    least = torch.cat((torch.where(passed, start, beyond), beyond), -1).amin(-1)
    zero = stop.new_zeros((len(stop), 1))
    greatest = torch.cat((torch.where(passed, stop, zero), zero), -1).amax(-1)
    weight = F.pad(torch.where(passed & (start == least[:, None]), share, 0.), (0, 1)).amax(-1)
    span = torch.where(passed.any(-1)[..., None], torch.stack((least, greatest), -1), -1)
    wires = bank.registry.span_band(span).to(share)
    return wires * (1 + weight - weight.detach())[:, None]


def present_band(model, B, like):
    """The ``.when`` band of the present tick for ``B`` streams, ``[B,
    wires]``; ``None`` where the model has no when encoding."""
    encoding = getattr(model, 'when_encoding', None)
    if encoding is None:
        return None
    # The clock is read on the device, never on the host.
    tick = model.when_time.to(like.device, torch.long).reshape(-1)[:1].expand(B)
    return encoding.encode(tick).to(like)


def slot_readings(model, percepts, activity, wires, *, retained=False):
    """The slots STM holds as readings (plan §9.17.5.10, 4), each slot
    ``e`` one reading, made from the slots alone with no read of the bank:
    the rows of the first Pi it holds, ``percepts`` ``[B, C, A]`` (``-1``
    none), at their values ``activity`` ``[B, C, A]``, for alone; the
    order-zero Sigma over them and the orders above, as a look's field is
    read up (:func:`perceive`); its ``.where`` wires ``wires`` ``[B, C,
    wires]`` and the present tick. Returns the resulting :class:`Understanding.HeldField`."""
    from PerceptField import PerceptField
    from Understanding import HeldField
    owner = model._concept_owner()
    basic = owner.basic_percepts
    R = len(basic.index)
    B, C, A = percepts.shape
    # Each row's value in each slot, the greatest where a slot holds it twice.
    slot = torch.where(percepts >= 0, percepts.long(), R).permute(2, 0, 1)                   # [A, B, C]
    value = activity.permute(2, 0, 1)
    held = value.new_zeros(R + 1, B, C).scatter_reduce(0, slot, value, 'amax', include_self=True)[:R]
    values = torch.stack((held, torch.zeros_like(held)), -1)                          # [R, B, C, 2]
    filled = (percepts >= 0).any(-1)                                                  # [B, C]
    present = model.when_time.to(filled.device, torch.long).reshape(-1)[:1]
    tick = torch.where(filled, present, -1)
    when = torch.stack((tick, torch.where(filled, tick + 1, -1)), -1)
    where = torch.full_like(when, -1)
    band = present_band(model, B * C, activity)
    band = None if band is None else band.reshape(B, C, -1) * filled[..., None]
    token = torch.where(filled, torch.arange(C, device=filled.device)[None], -1)
    perception = PerceptField(tuple(('bp', row) for row in range(R)), values, values, where, where, when,
                              None, band, None, None, token, torch.arange(C, device=filled.device)[None].expand(B, -1))
    owner._open_read()
    if retained:
        # A retained slot already holds the admitted strengths. Keep them
        # in the Sigma chart through the round trip. A second sensory
        # competition or concept softmax would need its own reference
        # and loses weak edges when the near-equal probabilities round.
        from dataclasses import replace
        from SigmaPiOperator import divider
        perception = replace(perception, gain=divider.unity(values))
    knowing, binding, _, _, _ = owner.bound_content(perception, opening=True, retained=retained)
    args = binding[2], knowing, where, when, None, wires * filled[..., None]
    return HeldField(*args)


def beside(field, opened, start):
    """``field`` with the readings of ``opened`` from ``start`` on after its
    own, on its concepts (:func:`aligned`)."""
    def cat(a, b):
        return None if a is None or b is None else torch.cat((a, b[:, start:].to(a)), 1)
    evidence = aligned(field.concept_ids, opened.concept_ids, opened.evidence[:, :, start:])
    return type(field)(field.concept_ids, torch.cat((field.evidence, evidence.to(field.evidence)), 2),
                       cat(field.where, opened.where), cat(field.when, opened.when), None,
                       cat(field.wires, opened.wires))
